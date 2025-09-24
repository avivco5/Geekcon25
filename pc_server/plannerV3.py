#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
PLANNER (Detect-on-original -> Rectify -> Plan-on-rectified)
------------------------------------------------------------
- זיהוי YOLO-E + ArUco על הפריים המקורי (camera space).
- חישוב הומוגרפיה לפי ArUco, הטלת כל הפריים (warpPerspective) -> rectified space.
- מיפוי כל הדיטקציות (centroid/bbox) למרחב המשוטח.
- בניית גריד, A*, LOS prune, Catmull-Rom smoothing — במרחב המשוטח.
- שמירת overlay + planner_latest.jpg + path.json **במרחב המשוטח** (תאימות עתידית ל-Follower משוטח).

מקשים:
- SPACE: שמור path.json (במרחב המשוטח) וצא
- q: צא
"""

from __future__ import annotations
import os, cv2, time, json, math, heapq, sys
import numpy as np
from typing import Any, Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime

# ---------------- Paths ----------------
CAPTURES_DIR      = Path(r"C:\Users\Aviv\PycharmProjects\Geekcon\pc_server\captures")
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
OBS_JSON          = CAPTURES_DIR / "obs.json"
PATH_JSON         = CAPTURES_DIR / "path.json"            # <<< rectified coords
PATH_PNG          = CAPTURES_DIR / "path_overlay.png"     # <<< rectified image + path
PLANNER_JPEG      = CAPTURES_DIR / "planner_latest.jpg"   # <<< rectified annotated frame
PLANNER_CFG       = CAPTURES_DIR / "planner_config.json"  # --- Dynamic config ---

# ---------------- Defaults / ENV ----------------
CAM_INDEX         = int(os.getenv("CAM_INDEX", "0"))
CAP_BACKEND       = os.getenv("CAP_BACKEND", "dshow").lower()

# YOLO
CONF              = float(os.getenv("CONF", "0.5"))
IMG_SIZE          = int(os.getenv("IMG_SIZE", "640"))
PROC_WIDTH        = int(os.getenv("PROC_WIDTH", "640"))

# Prompts / obstacles
PROMPTS_ENV       = os.getenv("PROMPTS", "person,chair")
DEFAULT_TARGETS   = [s.strip() for s in PROMPTS_ENV.split(",") if s.strip()] or ["chair","bottle"]
OBSTACLE_CLASSES  = os.getenv("OBSTACLE_CLASSES", "bottle")
FORCED_OBSTACLES  = {s.strip().lower() for s in OBSTACLE_CLASSES.split(",") if s.strip()}

# ArUco + Rectify
ENABLE_ARUCO      = bool(int(os.getenv("ENABLE_ARUCO", "1")))
RECT_SIZE_PX      = int(os.getenv("RECT_SIZE_PX", "120"))  # קובעי קנה מידה של המרקר במישור היעד
RECT_MARGIN_PX    = int(os.getenv("RECT_MARGIN_PX", "80"))

# תיזמון + גריד
YOLO_INTERVAL_SEC = float(os.getenv("YOLO_INTERVAL_SEC", "5.0"))
YOLO_BURST_FRAMES = int(os.getenv("YOLO_BURST_FRAMES", "10"))
GRID_CELL_PX      = int(os.getenv("GRID_CELL_PX", "10"))
OBST_MARGIN_PX    = int(os.getenv("OBSTACLE_MARGIN_PX", "10"))
REPLAN_STRIDE     = int(os.getenv("PATH_REPLAN_STRIDE", "6"))

try: cv2.setUseOptimized(True)
except Exception: pass

# ---------------- Camera ----------------
def _open_camera(idx:int, backend:str):
    if os.name == "nt" and backend == "dshow":
        return cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    return cv2.VideoCapture(idx)

cap = _open_camera(CAM_INDEX, CAP_BACKEND)
if not cap.isOpened():
    raise RuntimeError(f"Unable to open camera index {CAM_INDEX}")
SRC_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
SRC_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

# ---------------- YOLO-E ----------------
YOLOE_AVAILABLE=False; model=None; _class_binding_key=""
try:
    from ultralytics import YOLOE
    model = YOLOE("yoloe-11l-seg.pt"); YOLOE_AVAILABLE=True
except Exception as e:
    print(f"[Model] YOLO-E unavailable: {e}"); model=None

try:
    import torch
except Exception:
    torch=None

def _bind_yolo_classes(targets: List[str]) -> None:
    global _class_binding_key
    if not (YOLOE_AVAILABLE and model): return
    key = "|".join([t.lower() for t in targets or []])
    if key == _class_binding_key:  # no change
        return
    try:
        if hasattr(model, "get_text_pe"):
            pe = model.get_text_pe(targets)
            model.set_classes(targets, pe)
        else:
            model.set_classes(targets)
        _class_binding_key = key
        print(f"[YOLO-E] classes bound: {targets}")
    except Exception as e:
        print(f"[YOLO-E] set_classes failed: {e}")

# ---------------- ArUco (detect on original) ----------------
HAVE_ARUCO=False; aruco=None; aruco_params=None; aruco_detector=None; aruco_dict=None
if ENABLE_ARUCO:
    try:
        import cv2.aruco as _aruco
        aruco=_aruco; HAVE_ARUCO=True
        aruco_dict=aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        ctor=getattr(aruco,"DetectorParameters",None)
        aruco_params=ctor() if callable(ctor) else aruco.DetectorParameters_create()
        aruco_params.cornerRefinementMethod=aruco.CORNER_REFINE_SUBPIX
        det_cls=getattr(aruco,"ArucoDetector",None)
        if callable(det_cls): aruco_detector=det_cls(aruco_dict, aruco_params)
    except Exception as e:
        print(f"[ArUco] Disabled: {e}"); HAVE_ARUCO=False

def _detect_aruco(frame)->List[Dict[str,Any]]:
    if not (ENABLE_ARUCO and HAVE_ARUCO and aruco_dict is not None): return []
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    try:
        if aruco_detector is not None and hasattr(aruco_detector,"detectMarkers"):
            corners, ids, _ = aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
    except Exception:
        corners, ids = [], None
    out=[]
    if ids is None or len(ids)==0: return out
    for i, pts in enumerate(corners):
        pts=np.array(pts).reshape(-1,2).astype(np.float32)
        cx,cy=float(pts[:,0].mean()), float(pts[:,1].mean())
        mid=int(ids[i][0]) if hasattr(ids[i],"__len__") else int(ids[i])
        out.append({"id":mid,"centroid":(cx,cy),"corners":pts})
    return out

def _order_tl_tr_br_bl(pts4:np.ndarray)->np.ndarray:
    s = pts4.sum(axis=1); d = pts4[:, 0] - pts4[:, 1]
    tl = pts4[np.argmin(s)]; br = pts4[np.argmax(s)]
    tr = pts4[np.argmin(d)]; bl = pts4[np.argmax(d)]
    return np.stack([tl,tr,br,bl], axis=0).astype(np.float32)

def _compute_H_square(marker_pts:np.ndarray, size:int)->np.ndarray:
    src = _order_tl_tr_br_bl(marker_pts)
    dst = np.array([[0,0],[size-1,0],[size-1,size-1],[0,size-1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)

def _warp_full(img_bgr:np.ndarray, H:np.ndarray, margin:int=80, border=(0,0,0)):
    """הטלת *כל* התמונה לפי H + תרגום (כדי שכל הפיקסלים חיוביים) + באונדים דינמיים."""
    h, w = img_bgr.shape[:2]
    corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32).reshape(-1,1,2)
    warped_corners = cv2.perspectiveTransform(corners, H).reshape(-1,2)
    x_min, y_min = warped_corners.min(axis=0); x_max, y_max = warped_corners.max(axis=0)
    x_min -= margin; y_min -= margin; x_max += margin; y_max += margin
    tx, ty = -x_min, -y_min
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)
    H_full = T @ H
    out_w = int(np.ceil(x_max - x_min)); out_h = int(np.ceil(y_max - y_min))
    out_w = max(1, out_w); out_h = max(1, out_h)
    rectified = cv2.warpPerspective(img_bgr, H_full, (out_w, out_h),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=border)
    return rectified, H_full, (out_w, out_h)

def _apply_H(H:np.ndarray, pts:List[Tuple[float,float]])->List[Tuple[int,int]]:
    if not pts: return []
    P = np.array(pts, dtype=np.float32).reshape(-1,1,2)
    Q = cv2.perspectiveTransform(P, H).reshape(-1,2)
    return [(int(round(x)), int(round(y))) for x,y in Q]

def _bbox_apply_H(H:np.ndarray, b:Dict[str,int])->Dict[str,int]:
    """ממפה תיבת bbox דרך H ע"י מיפוי 4 הפינות ולקיחת מעטפת מלבנית."""
    x1,y1,x2,y2 = b["x1"],b["y1"],b["x2"],b["y2"]
    pts = [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]
    pts2 = _apply_H(H, pts)
    xs = [p[0] for p in pts2]; ys = [p[1] for p in pts2]
    return {"x1":min(xs),"y1":min(ys),"x2":max(xs),"y2":max(ys)}

# ---------------- Dynamic config loader ----------------
_cfg_mtime = -1.0
def _load_dynamic_config():
    global DEFAULT_TARGETS, FORCED_OBSTACLES, _cfg_mtime
    try:
        if PLANNER_CFG.exists():
            st = PLANNER_CFG.stat()
            if st.st_mtime != _cfg_mtime:
                data = json.loads(PLANNER_CFG.read_text(encoding="utf-8"))
                prompts = data.get("prompts") or []
                forced  = data.get("forced_obstacles") or []
                new_targets = [str(s).strip() for s in prompts if str(s).strip()]
                new_forced  = {str(s).strip().lower() for s in forced if str(s).strip()}
                if new_targets:
                    DEFAULT_TARGETS = new_targets
                FORCED_OBSTACLES.clear(); FORCED_OBSTACLES.update(new_forced)
                _cfg_mtime = st.st_mtime
                _bind_yolo_classes(DEFAULT_TARGETS)
                print(f"[CFG] prompts={DEFAULT_TARGETS} | forced={sorted(FORCED_OBSTACLES)}")
        else:
            payload = {"prompts": DEFAULT_TARGETS, "forced_obstacles": sorted(FORCED_OBSTACLES)}
            PLANNER_CFG.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            _cfg_mtime = PLANNER_CFG.stat().st_mtime
            _bind_yolo_classes(DEFAULT_TARGETS)
            print(f"[CFG] created default {PLANNER_CFG.name}")
    except Exception as e:
        print(f"[CFG] load/update failed: {e}")

_load_dynamic_config()

# ---------------- Roles / IO ----------------
def _role_from_name(name:str)->str:
    n=(name or "").strip().lower()
    if n in FORCED_OBSTACLES: return "obstacle"
    low=[t.lower() for t in DEFAULT_TARGETS]
    try: i=low.index(n)
    except ValueError: return "obstacle"
    return "target" if i==0 else "obstacle"

def _is_obstacle(o:Dict[str,Any])->bool:
    return _role_from_name(o.get("class",""))=="obstacle"

def _write_json(p:Path, payload)->None:
    with open(p,"w",encoding="utf-8") as f: json.dump(payload,f,ensure_ascii=False,indent=2)

def _export_path(pts:List[Tuple[int,int]]):
    _write_json(PATH_JSON, [{"x":int(x),"y":int(y)} for (x,y) in pts])

def _write_obs(objs:List[Dict[str,Any]]):
    payload={"timestamp":datetime.utcnow().isoformat(timespec="seconds")+"Z",
             "prompts":DEFAULT_TARGETS,"forced_obstacles":sorted(FORCED_OBSTACLES),
             "count":len(objs or []),"instances":[]}
    for o in (objs or []):
        b=o.get("bbox",{}) or {}; c=o.get("centroid",{}) or {}
        payload["instances"].append({
            "type":0 if not _is_obstacle(o) else 1,
            "class":(o.get("class","") or "").lower(),
            "centroid":{"x":int(c.get("x",0)),"y":int(c.get("y",0))},
            "bbox":{"x1":int(b.get("x1",0)),"y1":int(b.get("y1",0)),"x2":int(b.get("x2",0)),"y2":int(b.get("y2",0))}
        })
    _write_json(OBS_JSON, payload)

# ---------------- YOLO wrapper (on original) ----------------
def _detect_yoloe(frame)->Tuple[List[Dict[str,Any]],np.ndarray]:
    if not YOLOE_AVAILABLE or model is None:
        return [], frame.copy()
    H,W=frame.shape[:2]
    if W>PROC_WIDTH:
        scale=PROC_WIDTH/float(W)
        fin=cv2.resize(frame,(PROC_WIDTH,int(H*scale)),interpolation=cv2.INTER_AREA)
        iw,ih=PROC_WIDTH,int(H*scale)
    else:
        fin=frame; iw,ih=W,H
    try:
        res=model.predict(fin, conf=CONF, imgsz=IMG_SIZE,
                          device=(0 if (torch and torch.cuda.is_available()) else "cpu"),
                          half=bool(torch and torch.cuda.is_available()), verbose=False)
    except Exception as e:
        print(f"[YOLO-E] infer err: {e}"); return [], frame.copy()
    ann=frame.copy(); objs=[]
    try:
        r0=res[0]
        if hasattr(r0,"boxes") and r0.boxes is not None and r0.boxes.xyxy is not None:
            boxes=r0.boxes.xyxy.detach().cpu().numpy()
            lbls =r0.boxes.cls.detach().cpu().numpy() if getattr(r0.boxes,"cls",None) is not None else None
            confa=r0.boxes.conf.detach().cpu().numpy() if getattr(r0.boxes,"conf",None) is not None else None
            names=getattr(r0,"names",None)
            sx=W/float(iw); sy=H/float(ih)
            for i,(x1,y1,x2,y2) in enumerate(boxes):
                X1,Y1=int(round(x1*sx)),int(round(y1*sy))
                X2,Y2=int(round(x2*sx)),int(round(y2*sy))
                cx,cy=int((X1+X2)/2),int((Y1+Y2)/2)
                cname="unknown"
                if lbls is not None and i<len(lbls) and names is not None:
                    cid=int(lbls[i])
                    if cid in names: cname=str(names[cid])
                confv=float(confa[i]) if confa is not None and i<len(confa) else None
                obj={"id":i+1,"class":cname,"confidence":confv,
                     "bbox":{"x1":X1,"y1":Y1,"x2":X2,"y2":Y2},
                     "centroid":{"x":cx,"y":cy}}
                objs.append(obj)
                color=(0,255,0) if _role_from_name(cname)=="target" else (0,165,255)
                cv2.rectangle(ann,(X1,Y1),(X2,Y2),color,2, lineType=cv2.LINE_AA)
                cv2.circle(ann,(cx,cy),4,(255,255,255),-1, lineType=cv2.LINE_AA)
                lab=cname+(f" {confv:.2f}" if confv is not None else "")
                (tw,th),_=cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
                cv2.rectangle(ann,(X1,max(0,Y1-th-6)),(X1+tw+6,Y1),color,-1)
                cv2.putText(ann,lab,(X1+3,Y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),2,cv2.LINE_AA)
    except Exception as e:
        print(f"[YOLO-E] post err: {e}")
    return objs, ann

# ---------------- Grid + A* (on rectified) ----------------
def _bbox_to_grid_rect(b:Dict[str,int], cell:int, W:int,H:int, m:int)->Tuple[int,int,int,int]:
    x1=max(0,b.get("x1",0)-m); y1=max(0,b.get("y1",0)-m)
    x2=min(W,b.get("x2",0)+m); y2=min(H,b.get("y2",0)+m)
    return x1//cell, y1//cell, x2//cell, y2//cell

def _build_grid(objs:List[Dict[str,Any]], W:int,H:int, cell:int, m:int)->np.ndarray:
    gw,gh=max(1,W//cell),max(1,H//cell)
    g=np.zeros((gh,gw),dtype=np.uint8)
    for o in objs or []:
        if _is_obstacle(o):
            gx1,gy1,gx2,gy2=_bbox_to_grid_rect(o.get("bbox",{}) or {}, cell,W,H,m)
            g[gy1:gy2+1,gx1:gx2+1]=1
    return g

def _neighbors8(x:int,y:int)->List[Tuple[int,int]]:
    return [(x+1,y),(x-1,y),(x,y+1),(x,y-1),(x+1,y+1),(x-1,y-1),(x+1,y-1),(x-1,y+1)]

def _astar(grid:np.ndarray, s:Tuple[int,int], g:Tuple[int,int])->List[Tuple[int,int]]:
    gh,gw=grid.shape; sx,sy=s; gx,gy=g
    if not(0<=sx<gw and 0<=sy<gh and 0<=gx<gw and 0<=gy<gh): return []
    if grid[sy,sx]==1 or grid[gy,gx]==1: return []
    def h(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])
    openh=[]; heapq.heappush(openh,(0.0,(sx,sy))); gscore={(sx,sy):0.0}; came={}
    while openh:
        _,cur=heapq.heappop(openh)
        if cur==(gx,gy):
            path=[cur]
            while cur in came: cur=came[cur]; path.append(cur)
            return list(reversed(path))
        x,y=cur
        for nx,ny in _neighbors8(x,y):
            if nx<0 or ny<0 or nx>=gw or ny>=gh: continue
            if grid[ny,nx]==1: continue
            step=math.hypot(nx-x, ny-y)
            new=gscore[cur]+step
            if new<gscore.get((nx,ny),1e18):
                gscore[(nx,ny)]=new; came[(nx,ny)]=cur
                heapq.heappush(openh,(new+h((nx,ny),(gx,gy)),(nx,ny)))
    return []

def _pix_to_cell(p:Tuple[int,int], cell:int, W:int,H:int)->Tuple[int,int]:
    x,y=p; return max(0,min((W-1)//cell,x//cell)), max(0,min((H-1)//cell,y//cell))
def _cell_to_pix(c:Tuple[int,int], cell:int)->Tuple[int,int]:
    cx,cy=c; return cx*cell+cell//2, cy*cell+cell//2

def _bres(x0,y0,x1,y1):
    cells=[]; dx=abs(x1-x0); dy=-abs(y1-y0); sx=1 if x0<x1 else -1; sy=1 if y0<y1 else -1; err=dx+dy; x,y=x0,y0
    while True:
        cells.append((x,y))
        if x==x1 and y==y1: break
        e2=2*err
        if e2>=dy: err+=dy; x+=sx
        if e2<=dx: err+=dx; y+=sy
    return cells

def _los(grid,a,b)->bool:
    gh,gw=grid.shape
    for cx,cy in _bres(a[0],a[1],b[0],b[1]):
        if not(0<=cx<gw and 0<=cy<gh): return False
        if grid[cy,cx]==1: return False
    return True

def _prune(grid,cells):
    if not cells: return []
    out=[cells[0]]; i=0
    while i<len(cells)-1:
        j=i+1; last=j
        while j<len(cells) and _los(grid,cells[i],cells[j]): last=j; j+=1
        out.append(cells[last]); i=last
    return out

def _catmull(points:List[Tuple[int,int]], samples:int=10)->List[Tuple[int,int]]:
    if len(points)<2: return points
    P=[points[0]]+points+[points[-1]]; out=[]
    for i in range(len(P)-3):
        p0,p1,p2,p3=P[i],P[i+1],P[i+2],P[i+3]
        for t in np.linspace(0,1,samples,endpoint=False):
            t2=t*t; t3=t2*t
            x=0.5*((2*p1[0])+(-p0[0]+p2[0])*t+(2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*t2+(-p0[0]+3*p1[0]-3*p2[0]+p3[0])*t3)
            y=0.5*((2*p1[1])+(-p0[1]+p2[1])*t+(2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*t2+(-p0[1]+3*p1[1]-3*p2[1]+p3[1])*t3)
            out.append((int(round(x)), int(round(y))))
    out.append(points[-1]); return out

def _draw_path(img, pts):
    if not pts or len(pts)<2: return
    for i in range(1,len(pts)): cv2.line(img, pts[i-1], pts[i], (0,255,0), 2, lineType=cv2.LINE_AA)
    cv2.circle(img, pts[0], 6, (0,255,0), -1)
    cv2.circle(img, pts[-1], 6, (0,0,255), -1)

def _choose_goal(objs, ref_xy)->Optional[Dict[str,Any]]:
    best=None; best_d2=1e18
    for o in objs or []:
        if _role_from_name(o.get("class",""))=="target":
            c=o.get("centroid",{}) or {}; x,y=int(c.get("x",0)),int(c.get("y",0))
            d2=(x-ref_xy[0])**2+(y-ref_xy[1])**2
            if d2<best_d2: best, best_d2=o, d2
    return best

# ---------------- Main loop ----------------
print("[Planner rectified] Detect on original -> Rectify -> Plan on rectified")
last_burst=0.0; burst_left=0
frame_i=0; last_objects=[]
last_path=[]

while True:
    ok, frame = cap.read()
    if not ok: break

    _load_dynamic_config()

    # --- 1) Detect (on original) ---
    markers = _detect_aruco(frame) if ENABLE_ARUCO else []
    if YOLOE_AVAILABLE and (burst_left<=0 and (time.time()-last_burst)>=YOLO_INTERVAL_SEC):
        burst_left=max(1, YOLO_BURST_FRAMES); last_burst=time.time()

    if burst_left>0 and YOLOE_AVAILABLE:
        objects, annotated_orig = _detect_yoloe(frame)
        burst_left -= 1
        last_objects = objects[:]
        try: _write_obs(last_objects)
        except Exception: pass
    else:
        annotated_orig = frame.copy()
        objects = last_objects

    # --- 2) Compute homography from ArUco (on original) ---
    rectified = None; H_full = None
    if markers:
        # נבחר את המרקר עם השטח הגדול ביותר
        def _area4(pts):
            x=pts[:,0]; y=pts[:,1]
            return 0.5*abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))
        m_big = max(markers, key=lambda m:_area4(m["corners"]))
        try:
            H = _compute_H_square(m_big["corners"], RECT_SIZE_PX)
            rectified, H_full, (W_rect,H_rect) = _warp_full(frame, H, margin=RECT_MARGIN_PX, border=(0,0,0))
        except Exception as e:
            print(f"[Rectify] warp failed: {e}")
            rectified=None; H_full=None

    # אם אין ArUco — נשתמש בפריים המקורי כ"משוטח" דמה (H=I)
    if rectified is None:
        rectified = frame.copy()
        H_full = np.eye(3, dtype=np.float64)
        W_rect, H_rect = rectified.shape[1], rectified.shape[0]

    # --- 3) Map detections to rectified space ---
    objects_rect = []
    for o in (objects or []):
        b = o.get("bbox",{}) or {}
        c = o.get("centroid",{}) or {}
        cx, cy = float(c.get("x",0)), float(c.get("y",0))
        cx2, cy2 = _apply_H(H_full, [(cx,cy)])[0]
        bb2 = _bbox_apply_H(H_full, {"x1":int(b.get("x1",0)),"y1":int(b.get("y1",0)),
                                     "x2":int(b.get("x2",0)),"y2":int(b.get("y2",0))})
        o2 = {
            "id": o.get("id"),
            "class": o.get("class",""),
            "confidence": o.get("confidence", None),
            "centroid": {"x": cx2, "y": cy2},
            "bbox": bb2
        }
        objects_rect.append(o2)

    # --- 4) Plan on rectified space ---
    annotated_rect = rectified.copy()
    # ציור דיטקציות במרחב המשוטח
    for o in objects_rect:
        b=o["bbox"]; cx,cy=int(o["centroid"]["x"]),int(o["centroid"]["y"])
        color=(0,255,0) if _role_from_name(o.get("class",""))=="target" else (0,165,255)
        cv2.rectangle(annotated_rect,(b["x1"],b["y1"]),(b["x2"],b["y2"]),color,2, lineType=cv2.LINE_AA)
        cv2.circle(annotated_rect,(cx,cy),4,(255,255,255),-1, lineType=cv2.LINE_AA)
        lbl=o["class"]; (tw,th),_=cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX,0.55,2)
        ylab=max(0,b["y1"]-4)
        cv2.rectangle(annotated_rect,(b["x1"],max(0,ylab-th-6)),(b["x1"]+tw+6,ylab),color,-1)
        cv2.putText(annotated_rect,lbl,(b["x1"]+3,ylab-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),2,cv2.LINE_AA)

    # נקודת ייחוס (start): מרכז המרקר במרחב המשוטח אם יש; אחרת מרכז התמונה
    if markers and not np.allclose(H_full, np.eye(3)):
        c0 = [markers[0]["centroid"]]
        ref = _apply_H(H_full, c0)[0]
    else:
        ref = (W_rect//2, H_rect//2)

    # בחירת יעד
    goal = _choose_goal(objects_rect, ref)

    # תכנון
    path=[]
    if goal:
        gx,gy = int(goal["centroid"]["x"]), int(goal["centroid"]["y"])
        sx,sy = ref
        grid=_build_grid(objects_rect, W_rect, H_rect, GRID_CELL_PX, OBST_MARGIN_PX)
        cs=_pix_to_cell((sx,sy), GRID_CELL_PX, W_rect, H_rect)
        cg=_pix_to_cell((gx,gy), GRID_CELL_PX, W_rect, H_rect)
        cells=_astar(grid, cs, cg)
        if cells:
            pr=_prune(grid, cells)
            coarse=[_cell_to_pix(c, GRID_CELL_PX) for c in pr]
            path=_catmull(coarse, samples=10)

    last_path = path

    # --- 5) Draw overlays (rectified) & save frames/files ---
    if last_path and len(last_path)>1: _draw_path(annotated_rect, last_path)

    # ציור פוליגון ArUco (במרחב המשוטח)
    if markers:
        pts = _apply_H(H_full, [tuple(p) for p in markers[0]["corners"]])
        poly=np.array(pts, dtype=np.int32).reshape(-1,1,2)
        cv2.polylines(annotated_rect,[poly],True,(255,0,0),2)

    # שמירה שוטפת
    try:
        cv2.imwrite(str(PLANNER_JPEG), annotated_rect, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        cv2.imwrite(str(PATH_PNG), annotated_rect, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    except Exception:
        pass

    # UI
    cv2.putText(annotated_rect,"Planner on RECTIFIED  (SPACE=save&exit, q=quit)",
                (6,26), cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,255,200),2)
    cv2.imshow("Planner (rectified)", annotated_rect)

    k=cv2.waitKey(1)&0xFF
    if k==ord('q'):
        break
    if k==32:  # SPACE
        if last_path:
            _export_path(last_path)  # <<< rectified coords
            print(f"[Planner] path saved to {PATH_JSON} (rectified space)")
        break

cap.release()
cv2.destroyAllWindows()
print("[Planner] done.")
