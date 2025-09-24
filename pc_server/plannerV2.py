#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
PLANNER (loop-until-SPACE): YOLO-E bursts + ArUco + A* (8-neigh) + LOS prune + Catmull-Rom smoothing.
- PROMPTS[0] = יעד; PROMPTS[1..] = מכשולים; FORCED_OBSTACLES עוקף שמות ספציפיים (למשל "bottle").
- נטען תצורה דינמית מ-captures/planner_config.json שמגיעה מה-GUI:
    {
      "prompts": ["person","chair"],
      "forced_obstacles": ["bottle","cup"]
    }
- שומר בכל איטרציה גם planner_latest.jpg לשידור MJPEG ע"י ה-Runner.
"""

from __future__ import annotations
import os, cv2, time, json, math, heapq
import numpy as np
from typing import Any, Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime

# ---------------- Paths ----------------
CAPTURES_DIR      = Path(r"C:\Users\Aviv\PycharmProjects\Geekcon\pc_server\captures")
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
OBS_JSON          = CAPTURES_DIR / "obs.json"
PATH_JSON         = CAPTURES_DIR / "path.json"
PATH_PNG          = CAPTURES_DIR / "path_overlay.png"
PLANNER_JPEG      = CAPTURES_DIR / "planner_latest.jpg"
PLANNER_CFG       = CAPTURES_DIR / "planner_config.json"  # --- Dynamic config ---

# ---------------- Defaults / ENV ----------------
CAM_INDEX         = int(os.getenv("CAM_INDEX", "0"))
CAP_BACKEND       = os.getenv("CAP_BACKEND", "dshow").lower()
CONF              = float(os.getenv("CONF", "0.5"))
IMG_SIZE          = int(os.getenv("IMG_SIZE", "640"))
PROC_WIDTH        = int(os.getenv("PROC_WIDTH", "640"))

# ברירת מחדל אם אין קובץ תצורה:
PROMPTS_ENV       = os.getenv("PROMPTS", "person,chair")
DEFAULT_TARGETS   = [s.strip() for s in PROMPTS_ENV.split(",") if s.strip()] or ["chair","bottle"]
OBSTACLE_CLASSES  = os.getenv("OBSTACLE_CLASSES", "bottle")
FORCED_OBSTACLES  = {s.strip().lower() for s in OBSTACLE_CLASSES.split(",") if s.strip()}

ENABLE_ARUCO      = bool(int(os.getenv("ENABLE_ARUCO", "1")))
YOLO_INTERVAL_SEC = float(os.getenv("YOLO_INTERVAL_SEC", "5.0"))
YOLO_BURST_FRAMES = int(os.getenv("YOLO_BURST_FRAMES", "10"))
GRID_CELL_PX      = int(os.getenv("GRID_CELL_PX", "10"))
OBST_MARGIN_PX    = int(os.getenv("OBSTACLE_MARGIN_PX", "10"))
REPLAN_STRIDE     = int(os.getenv("PATH_REPLAN_STRIDE", "6"))

# Perf
try: cv2.setUseOptimized(True)
except Exception: pass

# ---------------- Camera ----------------
if os.name == "nt" and CAP_BACKEND == "dshow":
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAM_INDEX)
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
    """קובע מחלקות ל-YOLO-E לפי prompts (אם זמין) — עושים זאת רק בעת שינוי."""
    global _class_binding_key
    if not (YOLOE_AVAILABLE and model): return
    key = "|".join([t.lower() for t in targets or []])
    if key == _class_binding_key:  # אין שינוי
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

# ---------------- ArUco ----------------
HAVE_ARUCO=False; aruco=None; aruco_params=None; aruco_detector=None; aruco_dict=None
if ENABLE_ARUCO:
    try:
        import cv2.aruco as _aruco
        aruco=_aruco; HAVE_ARUCO=True
        aruco_dict=aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        ctor=getattr(aruco,"DetectorParameters",None)
        aruco_params=ctor() if callable(ctor) else aruco.DetectorParameters_create()
        aruco_params.cornerRefinementMethod=aruco.CORNER_REFINE_NONE
        det_cls=getattr(aruco,"ArucoDetector",None)
        if callable(det_cls): aruco_detector=det_cls(aruco_dict, aruco_params)
    except Exception as e:
        print(f"[ArUco] Disabled: {e}"); HAVE_ARUCO=False

# ---------------- Dynamic config loader ----------------
_cfg_mtime = -1.0
def _load_dynamic_config():
    """טוען prompts ו-forced_obstacles מהקובץ (אם קיים), ומעדכן גלובליים + YOLO."""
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
            # פעם ראשונה: מייצרים קובץ ברירת מחדל מה-ENV
            payload = {
                "prompts": DEFAULT_TARGETS,
                "forced_obstacles": sorted(FORCED_OBSTACLES),
            }
            PLANNER_CFG.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            _cfg_mtime = PLANNER_CFG.stat().st_mtime
            _bind_yolo_classes(DEFAULT_TARGETS)
            print(f"[CFG] created default {PLANNER_CFG.name}")
    except Exception as e:
        print(f"[CFG] load/update failed: {e}")

# קריאה ראשונית
_load_dynamic_config()

# ---------------- Helpers ----------------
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
        pts=np.array(pts).reshape(-1,2)
        cx,cy=int(pts[:,0].mean()), int(pts[:,1].mean())
        mid=int(ids[i][0]) if hasattr(ids[i],"__len__") else int(ids[i])
        out.append({"id":mid,"centroid":{"x":cx,"y":cy},
                    "corners":[{"x":int(p[0]),"y":int(p[1])} for p in pts]})
    return out

def _detect_yoloe(frame)->Tuple[List[Dict[str,Any]],np.ndarray]:
    if not YOLOE_AVAILABLE or model is None:
        return [], frame
    H,W=frame.shape[:2]
    if SRC_W>PROC_WIDTH:
        scale=PROC_WIDTH/float(SRC_W)
        fin=cv2.resize(frame,(PROC_WIDTH,int(SRC_H*scale)),interpolation=cv2.INTER_AREA)
        iw,ih=PROC_WIDTH,int(SRC_H*scale)
    else:
        fin=frame; iw,ih=W,H
    try:
        res=model.predict(fin, conf=CONF, imgsz=IMG_SIZE,
                          device=(0 if (torch and torch.cuda.is_available()) else "cpu"),
                          half=bool(torch and torch.cuda.is_available()), verbose=False)
    except Exception as e:
        print(f"[YOLO-E] infer err: {e}"); return [], frame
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
    for i in range(1,len(pts)):
        cv2.line(img, pts[i-1], pts[i], (0,255,0), 2, lineType=cv2.LINE_AA)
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
print("[Planner] running. SPACE=save&exit, q=quit")
last_burst=0.0; burst_left=0
frame_i=0; last_objects=[]
last_path=[]

while True:
    ok, frame = cap.read()
    if not ok: break

    # --- Dynamic config check (reload if changed) ---
    _load_dynamic_config()

    # --- Detect ArUco ---
    markers=_detect_aruco(frame) if ENABLE_ARUCO else []

    # --- YOLO-E bursts scheduling ---
    now=time.time()
    if burst_left<=0 and (now-last_burst)>=YOLO_INTERVAL_SEC:
        burst_left=max(1, YOLO_BURST_FRAMES); last_burst=now

    # --- YOLO-E run or reuse last detections ---
    if burst_left>0 and YOLOE_AVAILABLE:
        objects, annotated=_detect_yoloe(frame); burst_left-=1; last_objects=objects[:]
        try: _write_obs(last_objects)
        except Exception: pass
    else:
        annotated=frame.copy(); objects=last_objects

    # --- Re-plan periodically ---
    frame_i+=1
    if frame_i % max(1, REPLAN_STRIDE)==0:
        W,H=annotated.shape[1],annotated.shape[0]
        ref=(W//2, H//2)
        if markers: ref=(markers[0]["centroid"]["x"], markers[0]["centroid"]["y"])
        goal=_choose_goal(objects, ref)
        path=[]
        if goal:
            gx,gy=int(goal["centroid"]["x"]), int(goal["centroid"]["y"])
            if markers:
                m=min(markers, key=lambda m:(m["centroid"]["x"]-gx)**2+(m["centroid"]["y"]-gy)**2)
                sx,sy=int(m["centroid"]["x"]),int(m["centroid"]["y"])
            else:
                sx,sy=ref
            grid=_build_grid(objects, W,H, GRID_CELL_PX, OBST_MARGIN_PX)
            cs=_pix_to_cell((sx,sy), GRID_CELL_PX, W,H)
            cg=_pix_to_cell((gx,gy), GRID_CELL_PX, W,H)
            cells=_astar(grid, cs, cg)
            if cells:
                pr=_prune(grid, cells)
                coarse=[_cell_to_pix(c, GRID_CELL_PX) for c in pr]
                path=_catmull(coarse, samples=10)
        last_path=path
        if path:
            try:
                img=annotated.copy(); _draw_path(img, path)
                cv2.imwrite(str(PATH_PNG), img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
                _export_path(path)
            except Exception: pass

    # --- Overlays ---
    if last_path and len(last_path)>1: _draw_path(annotated, last_path)
    for m in markers:
        poly=np.array([[p["x"],p["y"] ] for p in m["corners"]], dtype=np.int32).reshape(-1,1,2)
        cv2.polylines(annotated,[poly],True,(255,0,0),2)
        c=m["centroid"]; cv2.circle(annotated,(c["x"],c["y"]),5,(255,0,0),-1)
        cv2.putText(annotated,f"ArUco:{m['id']}",(c["x"]+6,c["y"]-6),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,0,0),2)

    # --- SAVE CURRENT FRAME FOR STREAMING (MJPEG source) ---
    try:
        cv2.imwrite(str(PLANNER_JPEG), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    except Exception:
        pass

    # --- UI ---
    cv2.putText(annotated,"Planner (one-shot)  SPACE=save&exit, q=quit",(6,26),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,255,200),2)
    cv2.imshow("Planner (one-shot)", annotated)
    k=cv2.waitKey(1)&0xFF
    if k==ord('q'):
        break
    if k==32:  # SPACE
        if last_path:
            _export_path(last_path)
            print(f"[Planner] path saved to {PATH_JSON}")
        break

cap.release()
cv2.destroyAllWindows()
print("[Planner] done.")
