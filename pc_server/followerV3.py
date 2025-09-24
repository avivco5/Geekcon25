#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Follower + Drive (PDM 1000..2000) + Built-in MJPEG server
- steering aligned to ESP: turn>0 ⇒ Right ⇒ Left↑ Right↓
- adaptive PD, pivot blend + hard-pivot (optional reverse)
- random PDM when no ArUco (optional)
- HUD + console state prints
- sleep after every UDP send
- safe defaults if path.json / camera calib are missing
- HTTP MJPEG server at FOLLOWER_HTTP_PORT (default 5055) + /snapshot
- Robust camera handling: reopen on failure, placeholder frame if camera missing
"""

from __future__ import annotations
import os, cv2, json, math, socket, time, random, threading, signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# ===================== UDP target =====================
ESP32_IP   = os.getenv("ESP32_IP", "10.229.114.13")
ESP32_PORT = int(os.getenv("ESP32_PORT", "3333"))

# ===================== Paths / Captures =====================
CAPTURES_DIR       = Path(os.getenv("CAPTURES_DIR", r"C:\Users\Aviv\PycharmProjects\Geekcon\pc_server\captures"))
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
PATH_JSON          = CAPTURES_DIR / "path.json"
FOLLOWER_JPEG      = CAPTURES_DIR / "follower_latest.jpg"

# ===================== Camera =====================
CAM_INDEX          = int(os.getenv("CAM_INDEX", "0"))
CAP_BACKEND        = os.getenv("CAP_BACKEND", "dshow").lower()
CAM_REOPEN_SECS    = float(os.getenv("CAM_REOPEN_SECS", "2.0"))

# ===================== Controller & Dynamics =====================
CONTROLLER         = os.getenv("CONTROLLER", "pure").strip().lower()   # "pure" | "pid"
LOOKAHEAD_PX       = float(os.getenv("LOOKAHEAD_PX", "140"))
BASE_FWD           = float(os.getenv("BASE_FWD", "0.55"))
K_PP               = float(os.getenv("K_PP", "1.2"))
KP                 = float(os.getenv("KP", "0.02"))
KI                 = float(os.getenv("KI", "0.0"))
KD                 = float(os.getenv("KD", "0.002"))
RAMP_PER_SEC       = float(os.getenv("RAMP_PER_SEC", "1.5"))
HEADING_PIVOT_DEG  = float(os.getenv("HEADING_PIVOT_DEG", "20"))

NO_ARUCO_STOP_FRAMES = int(os.getenv("NO_ARUCO_STOP_FRAMES", "10"))

# ---- Adaptive params ----
FORWARD_MIN       = float(os.getenv("FORWARD_MIN", "0.25"))
FORWARD_MAX       = float(os.getenv("FORWARD_MAX", "0.70"))
DIST_SPEED_MAX_PX = float(os.getenv("DIST_SPEED_MAX_PX", "300"))

KP_MIN            = float(os.getenv("KP_MIN", "0.010"))
KP_MAX            = float(os.getenv("KP_MAX", "0.050"))
KD_MIN            = float(os.getenv("KD_MIN", "0.000"))
KD_MAX            = float(os.getenv("KD_MAX", "0.010"))
HEADING_ERR_MAX_DEG = float(os.getenv("HEADING_ERR_MAX_DEG", "60"))

PIVOT_START_DEG   = float(os.getenv("PIVOT_START_DEG", str(HEADING_PIVOT_DEG)))
PIVOT_FULL_BAND   = float(os.getenv("PIVOT_FULL_BAND", "20"))

# ---- No-ArUco behavior ----
RANDOM_ON_NO_ARUCO = int(os.getenv("RANDOM_ON_NO_ARUCO", "1")) == 1
RANDOM_SEND_EVERY  = float(os.getenv("RANDOM_SEND_EVERY", "0.25"))

# ---- Pivot control ----
PIVOT_REVERSE = int(os.getenv("PIVOT_REVERSE", "0")) == 1
PIVOT_PWM_US  = int(os.getenv("PIVOT_PWM_US", "250"))  # 0..500

# ---- Sleep after each send ----
SEND_SLEEP_SEC    = float(os.getenv("SEND_SLEEP_SEC", "0.02"))

# ---- State thresholds ----
TURN_DEAD = float(os.getenv("TURN_DEAD", "0.08"))
FWD_DEAD  = float(os.getenv("FWD_DEAD", "0.05"))

# ===================== MJPEG server =====================
FOLLOWER_HTTP_PORT = int(os.getenv("FOLLOWER_HTTP_PORT", "5055"))
MJPEG_FPS          = float(os.getenv("MJPEG_FPS", "30"))
JPEG_QUALITY       = int(os.getenv("JPEG_QUALITY", "85"))

_latest_jpeg_lock = threading.Lock()
_latest_jpeg: Optional[bytes] = None
_shutdown_evt = threading.Event()

class _MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # שקט: לא מזהם את הקונסולה בכל בקשה
        return
    def do_GET(self):
        global _latest_jpeg
        if self.path.startswith("/video"):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                frame_interval = 1.0 / max(1e-3, MJPEG_FPS)
                while not _shutdown_evt.is_set():
                    with _latest_jpeg_lock:
                        frame = _latest_jpeg
                    if frame is not None:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"
                        )
                    time.sleep(frame_interval)
            except Exception:
                # הלקוח סגר/שבר — נצא בשקט
                pass
        elif self.path.startswith("/snapshot"):
            with _latest_jpeg_lock:
                frame = _latest_jpeg
            if frame is None:
                self.send_error(503, "No frame yet")
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            try:
                self.wfile.write(frame)
            except Exception:
                pass
        else:
            self.send_error(404, "Not found")

def _start_mjpeg_server(port: int):
    srv = ThreadingHTTPServer(("0.0.0.0", port), _MJPEGHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    print(f"[MJPEG] Serving follower video on http://127.0.0.1:{port}/video  (snapshot: /snapshot)")
    return srv

# ===================== UDP =====================
udp_sock = None
try:
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.setblocking(False)
    print(f"[UDP] Ready -> {ESP32_IP}:{ESP32_PORT}")
except Exception as e:
    print(f"[UDP] Failed: {e}")
    udp_sock = None

def _send_udp(payload:dict):
    if not udp_sock: return
    try:
        msg=json.dumps(payload, separators=(",",":")).encode("ascii", "ignore")
        udp_sock.sendto(msg, (ESP32_IP, ESP32_PORT))
        if SEND_SLEEP_SEC > 0: time.sleep(SEND_SLEEP_SEC)
    except Exception as e:
        print(f"[UDP] send err: {e}")

def _send_pdm_pair(left_pdm: int, right_pdm: int):
    if not udp_sock: return
    l = int(max(1000, min(2000, left_pdm)))
    r = int(max(1000, min(2000, right_pdm)))
    try:
        msg = f"[{l},{r}]".encode("ascii")
        udp_sock.sendto(msg, (ESP32_IP, ESP32_PORT))
        if SEND_SLEEP_SEC > 0: time.sleep(SEND_SLEEP_SEC)
    except Exception as e:
        print(f"[UDP] send err: {e}")

# ===================== Utils =====================
def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0

def mix_to_pdm(val: float) -> int:
    v = _clip(float(val), -1.0, 1.0)
    return int(round(1500.0 + v * 500.0))

def rate_limit(prev: float, target: float, dt: float, slope_per_sec: float) -> float:
    if dt <= 0 or slope_per_sec <= 0: return target
    max_step = slope_per_sec * dt
    if target > prev + max_step: return prev + max_step
    if target < prev - max_step: return prev - max_step
    return target

def _lerp(a: float, b: float, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return a + (b - a) * t

def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)

def angle_deg(vx: float, vy: float) -> float:
    return (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0

# ===================== Path =====================
path_pts: List[Tuple[float,float]] = []

def load_path_points(path_file: Path) -> List[Tuple[float, float]]:
    try:
        data = json.loads(path_file.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and all(("x" in p and "y" in p) for p in data):
            return [(float(p["x"]), float(p["y"])) for p in data]
    except Exception as e:
        print(f"[Path] load error: {e}")
    return []

def draw_path(img, pts: List[Tuple[float,float]]):
    if len(pts) < 2: return
    for i in range(1, len(pts)):
        x1,y1 = int(pts[i-1][0]), int(pts[i-1][1])
        x2,y2 = int(pts[i][0]),   int(pts[i][1])
        cv2.line(img, (x1,y1), (x2,y2), (0,255,0), 2, lineType=cv2.LINE_AA)
    cv2.circle(img, (int(pts[0][0]), int(pts[0][1])), 6, (0,255,0), -1)
    cv2.circle(img, (int(pts[-1][0]), int(pts[-1][1])), 6, (0,0,255), -1)

def nearest_idx(px: float, py: float, pts=None) -> Tuple[int, float]:
    pts = path_pts if pts is None else pts
    best_i = 0; best_d2 = 1e18
    for i,(x,y) in enumerate(pts):
        d2 = (x-px)**2 + (y-py)**2
        if d2 < best_d2: best_i, best_d2 = i, d2
    return best_i, best_d2

def path_tangent(idx: int) -> np.ndarray:
    n=len(path_pts)
    if n<2: return np.array([1.0,0.0],dtype=np.float32)
    i0=max(0, idx-1); i1=min(n-1, idx+1)
    p0=np.array(path_pts[i0],dtype=np.float32)
    p1=np.array(path_pts[i1],dtype=np.float32)
    v=p1-p0; nrm=np.linalg.norm(v)
    return (v/(nrm+1e-6)).astype(np.float32)

def find_lookahead_point(pos: Tuple[float,float], Ld: float) -> Tuple[float,float]:
    if not path_pts: return pos
    px,py = pos
    i_min,_ = nearest_idx(px,py)
    acc=0.0
    for j in range(i_min, len(path_pts)-1):
        x1,y1 = path_pts[j]; x2,y2 = path_pts[j+1]
        seg = math.hypot(x2-x1, y2-y1)
        if acc + seg >= Ld:
            t = (Ld-acc)/max(1e-6, seg)
            return (x1 + t*(x2-x1), y1 + t*(y2-y1))
        acc += seg
    return path_pts[-1] if path_pts else pos

# ===================== ArUco + calib =====================
HAVE_ARUCO=False; aruco=None; aruco_params=None; aruco_detector=None; aruco_dict=None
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

_have_calib=False; K=None; D=None
ARUCO_MARKER_LEN_M = float(os.getenv("ARUCO_MARKER_LEN_M", "0.05"))
CAMERA_CALIB_JSON  = os.getenv("CAMERA_CALIB_JSON", str(CAPTURES_DIR / "camera_calib.json"))
def _load_calib(fp: str):
    global _have_calib, K, D
    try:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        K = np.array(d["camera_matrix"], dtype=np.float32)
        D = np.array(d["dist_coeffs"], dtype=np.float32).reshape(-1,1)
        _have_calib = K.shape == (3,3) and D.size >= 4
    except Exception as e:
        print(f"[Calib] load fail: {e}"); _have_calib=False
_load_calib(CAMERA_CALIB_JSON)

def detect_aruco(frame) -> List[Dict]:
    if not (HAVE_ARUCO and aruco_dict is not None): return []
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
        pts=np.array(pts, dtype=np.float32).reshape(-1,2)
        cx,cy=int(pts[:,0].mean()), int(pts[:,1].mean())
        mid=int(ids[i][0]) if hasattr(ids[i],"__len__") else int(ids[i])
        out.append({"id":mid,"centroid":(cx,cy),"corners_f":pts})
    return out

def pose_x_axis(frame, corners_f: np.ndarray) -> Tuple[bool, Tuple[int,int], Tuple[int,int], float]:
    if not _have_calib or K is None or D is None: return False,(0,0),(0,0),0.0
    try:
        pts = corners_f.reshape(1,4,2).astype(np.float32)
        rvecs,tvecs,_ = aruco.estimatePoseSingleMarkers(pts, ARUCO_MARKER_LEN_M, K, D)
        if rvecs is None or tvecs is None: return False,(0,0),(0,0),0.0
        rvec,tvec = rvecs[0], tvecs[0]
        obj = np.array([[0.0,0.0,0.0], [ARUCO_MARKER_LEN_M,0.0,0.0]], dtype=np.float32)
        img,_ = cv2.projectPoints(obj, rvec, tvec, K, D)
        p0 = tuple(np.int32(img[0,0])); p1 = tuple(np.int32(img[1,0]))
        v = np.array([p1[0]-p0[0], p1[1]-p0[1]], dtype=np.float32)
        hdg = angle_deg(float(v[0]), float(v[1]))
        cv2.arrowedLine(frame, p0, p1, (0,0,255), 3, tipLength=0.25)
        return True, p0, p1, hdg
    except Exception:
        return False,(0,0),(0,0),0.0

def fallback_x_axis(frame, corners_f: np.ndarray, cxy: Tuple[int,int]) -> float:
    p0 = corners_f[0]; p1 = corners_f[1]
    v = p1 - p0; nrm = float(np.linalg.norm(v)) + 1e-6
    dir2d = (v / nrm) * 60.0
    start = (int(cxy[0]), int(cxy[1]))
    end   = (int(cxy[0]+dir2d[0]), int(cxy[1]+dir2d[1]))
    cv2.arrowedLine(frame, start, end, (0,0,255), 3, tipLength=0.25)
    return angle_deg(float(dir2d[0]), float(dir2d[1]))

# ===================== Adaptive logic =====================
def adaptive_forward_speed(dist_px: float) -> float:
    d = max(0.0, min(1.0, dist_px / max(1.0, DIST_SPEED_MAX_PX)))
    d = _smoothstep(d)
    return _lerp(FORWARD_MIN, FORWARD_MAX, d)

def adaptive_pd_gains(abs_heading_err_deg: float, dist_px: float) -> tuple[float,float]:
    e = max(0.0, min(1.0, abs_heading_err_deg / max(1.0, HEADING_ERR_MAX_DEG)))
    d = max(0.0, min(1.0, dist_px / max(1.0, DIST_SPEED_MAX_PX)))
    w = _smoothstep(0.6 * e + 0.4 * d)
    kp = _lerp(KP_MIN, KP_MAX, w)
    kd = _lerp(KD_MIN, KD_MAX, w)
    return kp, kd

def pivot_blend(abs_heading_err_deg: float) -> float:
    if abs_heading_err_deg <= PIVOT_START_DEG: return 0.0
    if abs_heading_err_deg >= (PIVOT_START_DEG + PIVOT_FULL_BAND): return 1.0
    t = (abs_heading_err_deg - PIVOT_START_DEG) / max(1e-6, PIVOT_FULL_BAND)
    return _smoothstep(t)

# ===================== Steering controllers =====================
def pure_pursuit_turn(robot_pos: Tuple[float,float], yaw_deg: float, target: Tuple[float,float], k_pp: float=1.0) -> float:
    x,y = robot_pos; tx,ty = target
    dx,dy = tx-x, ty-y
    yaw = math.radians(yaw_deg)
    c,s = math.cos(-yaw), math.sin(-yaw)
    xr = c*dx - s*dy
    yr = s*dx + c*dy
    Ld2 = max(1e-6, xr*xr + yr*yr)
    curvature = 2.0*yr / Ld2
    return _clip(k_pp * curvature, -1.0, 1.0)

# ===================== Buttons (optional) =====================
KEYMAP: Dict[int, Dict[str,str]] = {
    ord('H'): {"name":"horn",    "action":"press"},
    ord('L'): {"name":"lights",  "action":"toggle"},
    ord('B'): {"name":"brake",   "action":"press"},
    ord('E'): {"name":"e_stop",  "action":"press"},
    ord('G'): {"name":"gear",    "action":"toggle"},
    ord('M'): {"name":"mode",    "action":"toggle"},
    ord('C'): {"name":"camera",  "action":"toggle"},
    ord('R'): {"name":"reset",   "action":"press"},
    ord(' '): {"name":"stop",    "action":"press"},
}
SPEED_PRESETS = { ord('1'):0.30, ord('2'):0.40, ord('3'):0.50, ord('4'):0.60, ord('5'):0.70 }
def send_button(name: str, action: str): _send_udp({"cmd":"button","name":str(name),"action":str(action)})

# ===================== Camera helpers =====================
def _open_camera() -> Optional[cv2.VideoCapture]:
    if os.name == "nt" and CAP_BACKEND == "dshow":
        cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        try: cap.release()
        except Exception: pass
        return None
    return cap

def _placeholder_frame(w=640, h=480, msg="Camera not available"):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, msg, (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    return img

# ===================== Main loop =====================
print("[Follower-Drive PDM+Pivot Adaptive] running – q to quit")
no_aruco_frames = 0
last_send_t = time.time()
last_left_mix = 0.0
last_right_mix = 0.0
BASE_FWD = _clip(BASE_FWD, 0.0, 1.0)
prev_heading_err = None

last_random_sent = 0.0
last_motion_str = None

FONT_SCALE = 0.45
FONT_THICK = 1

srv = _start_mjpeg_server(FOLLOWER_HTTP_PORT)

# סיגנלים עדינים לסגירה
def _sig_handler(sig, frame):
    _shutdown_evt.set()
signal.signal(signal.SIGINT, _sig_handler)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _sig_handler)

try:
    # Camera (עם ניסיון פתיחה חוזר)
    cap = None
    while cap is None and not _shutdown_evt.is_set():
        cap = _open_camera()
        if cap is None:
            print(f"[Camera] Unable to open index {CAM_INDEX}. Retry in {CAM_REOPEN_SECS:.1f}s...")
            with _latest_jpeg_lock:
                _latest_jpeg = cv2.imencode(".jpg", _placeholder_frame(), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])[1].tobytes()
            time.sleep(CAM_REOPEN_SECS)

    if _shutdown_evt.is_set():
        raise KeyboardInterrupt

    SRC_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    SRC_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    # Path
    path_pts = load_path_points(PATH_JSON)
    if not path_pts:
        print("[Path] missing/empty – creating default diagonal path inside frame")
        m = 40
        path_pts = [(m, SRC_H-m), (SRC_W-m, m)]

    while not _shutdown_evt.is_set():
        ok, frame = cap.read()
        if not ok:
            # ננסה לפתוח מחדש את המצלמה
            print("[Camera] read() failed – reopening...")
            try: cap.release()
            except Exception: pass
            cap = None
            while cap is None and not _shutdown_evt.is_set():
                cap = _open_camera()
                if cap is None:
                    print(f"[Camera] reopen failed. Retry in {CAM_REOPEN_SECS:.1f}s")
                    with _latest_jpeg_lock:
                        _latest_jpeg = cv2.imencode(".jpg", _placeholder_frame(), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])[1].tobytes()
                    time.sleep(CAM_REOPEN_SECS)
            continue

        ann = frame.copy()
        draw_path(ann, path_pts)

        # ArUco
        markers = detect_aruco(frame)
        if markers:
            no_aruco_frames = 0
            last_random_sent = time.time()

            m = min(markers, key=lambda mm: nearest_idx(mm["centroid"][0], mm["centroid"][1])[1])
            cx,cy = m["centroid"]; cf = m["corners_f"]
            poly = np.array(cf, dtype=np.int32).reshape(-1,1,2)
            cv2.polylines(ann, [poly], True, (255,0,0), 2)
            cv2.circle(ann, (cx,cy), 5, (255,0,0), -1)
            cv2.putText(ann, f"ArUco:{m['id']}", (cx+6,cy-6), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255,0,0), FONT_THICK)

            ok_pose, p0, p1, yaw_img = pose_x_axis(ann, cf)
            if not ok_pose:
                yaw_img = fallback_x_axis(ann, cf, (cx,cy))

            target = find_lookahead_point((cx,cy), LOOKAHEAD_PX)
            cv2.circle(ann, (int(target[0]), int(target[1])), 5, (0,255,255), -1)

            desired_yaw = angle_deg(target[0]-cx, target[1]-cy)
            heading_err = _wrap_deg(desired_yaw - yaw_img)

            idx,_ = nearest_idx(cx,cy)
            tvec = path_tangent(idx)
            right_n = np.array([tvec[1], -tvec[0]], dtype=np.float32)
            ct_err = float(np.dot(np.array([cx,cy],dtype=np.float32) - np.array(path_pts[idx],dtype=np.float32), right_n))

            now = time.time()
            dt = now - last_send_t if last_send_t else 0.05

            dist_px = math.hypot(target[0] - cx, target[1] - cy)
            abs_err = abs(heading_err)

            # ---- adaptive PD ----
            kp_adapt, kd_adapt = adaptive_pd_gains(abs_err, dist_px)
            derr = 0.0 if prev_heading_err is None else (heading_err - prev_heading_err) / max(1e-3, dt)
            prev_heading_err = heading_err

            turn_pd = _clip(kp_adapt * heading_err + kd_adapt * derr, -1.0, 1.0)

            if CONTROLLER == "pure":
                turn_pp = pure_pursuit_turn((cx,cy), yaw_img, target, k_pp=K_PP)
                blend = max(0.0, min(1.0, abs_err / max(1.0, HEADING_ERR_MAX_DEG)))
                turn = _lerp(turn_pp, turn_pd, 0.5 + 0.5 * blend)
            else:
                turn = turn_pd
            turn = _clip(turn, -1.0, 1.0)

            pvt = pivot_blend(abs_err)
            base_fwd_adapt = adaptive_forward_speed(dist_px)
            forward = base_fwd_adapt * (1.0 - pvt)

            left_pdm = right_pdm = None

            if pvt >= 0.99:
                s = 1 if turn > 0 else -1
                if PIVOT_REVERSE: s *= -1
                left_pdm  = int(1500 + s * PIVOT_PWM_US)
                right_pdm = int(1500 - s * PIVOT_PWM_US)
                _send_pdm_pair(left_pdm, right_pdm)

                motion_str = "Pivot Right" if s > 0 else "Pivot Left"
                cv2.putText(ann, f"{motion_str}  PWM=({left_pdm},{right_pdm})",
                            (6, SRC_H-62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,255), 2)
            else:
                target_left_mix  = _clip(forward + turn)   # Right → L up
                target_right_mix = _clip(forward - turn)   # Right → R down

                left_mix  = rate_limit(last_left_mix,  target_left_mix,  dt, slope_per_sec=RAMP_PER_SEC)
                right_mix = rate_limit(last_right_mix, target_right_mix, dt, slope_per_sec=RAMP_PER_SEC)
                last_left_mix, last_right_mix = left_mix, right_mix
                last_send_t = now

                left_pdm  = mix_to_pdm(left_mix)
                right_pdm = mix_to_pdm(right_mix)
                _send_pdm_pair(left_pdm, right_pdm)

                if abs(forward) <= FWD_DEAD:
                    motion_str = "Stop"
                elif abs(turn) < TURN_DEAD:
                    motion_str = "Straight"
                else:
                    motion_str = "Turn Right" if turn > 0 else "Turn Left"

                cv2.putText(ann, f"{motion_str}  mix=({left_mix:+.2f},{right_mix:+.2f})  PDM=({left_pdm},{right_pdm})",
                            (6, SRC_H-62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,255), 2)

            if motion_str != last_motion_str:
                print(f"[STATE] {motion_str}")
                last_motion_str = motion_str

            mode = "PIVOT" if pvt >= 0.99 else ("BLEND" if pvt > 0.01 else "TRACK")
            cv3 = (0,255,255)
            cv2.putText(ann,
                f"mode={mode} dist={dist_px:.0f}px err={heading_err:+.1f}deg kp={kp_adapt:.3f} kd={kd_adapt:.3f}",
                (6, SRC_H-40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cv3, 1)
            cv2.putText(ann, f"fwd={forward:.2f} turn={turn:+.2f}",
                (6, SRC_H-18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cv3, 1)

        else:
            no_aruco_frames += 1
            cv2.putText(ann, "No ArUco", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            motion_str = "No ArUco (Neutral)"
            if RANDOM_ON_NO_ARUCO and no_aruco_frames >= NO_ARUCO_STOP_FRAMES:
                now = time.time()
                if (now - last_random_sent) >= RANDOM_SEND_EVERY:
                    randL = random.randint(1000, 2000)
                    randR = random.randint(1000, 2000)
                    _send_pdm_pair(randL, randR)
                    last_random_sent = now
                    motion_str = f"No ArUco (Random {randL},{randR})"
                    cv2.putText(ann, f"RANDOM PDM -> [{randL},{randR}]",
                                (6, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)
            else:
                _send_pdm_pair(1500, 1500)

            if motion_str != last_motion_str:
                print(f"[STATE] {motion_str}")
                last_motion_str = motion_str

        # OSD
        cv2.putText(ann,
            f"PDM+Pivot Adaptive  ctrl={CONTROLLER}  base_fwd={BASE_FWD:.2f}  Ld={LOOKAHEAD_PX:.0f}px  pivot>@{HEADING_PIVOT_DEG:.0f}deg",
            (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,255,200), 1)

        # --- Update MJPEG last frame ---
        try:
            ok_jpg, buf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if ok_jpg:
                jpg_bytes = buf.tobytes()
                with _latest_jpeg_lock:
                    _latest_jpeg = jpg_bytes
        except Exception:
            pass

        # --- Store snapshot to disk (used by Runner /overlay) ---
        try:
            cv2.imwrite(str(FOLLOWER_JPEG), ann, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        except Exception:
            pass

        # GUI (optional)
        try:
            cv2.imshow("Follower-Drive (PDM + Pivot + Adaptive)", ann)
            k = cv2.waitKey(1) & 0xFF
        except Exception:
            k = 255  # headless

        if k == ord('q'): break
        if k in (ord('+'), ord('=')):
            BASE_FWD = _clip(BASE_FWD + 0.05, 0.0, 1.0); print(f"[KEY] BASE_FWD + -> {BASE_FWD:.2f}")
            _send_udp({"cmd":"button","name":"speed_step","action":"up"})
        elif k == ord('-'):
            BASE_FWD = _clip(BASE_FWD - 0.05, 0.0, 1.0); print(f"[KEY] BASE_FWD - -> {BASE_FWD:.2f}")
            _send_udp({"cmd":"button","name":"speed_step","action":"down"})
        elif k in (ord('1'),ord('2'),ord('3'),ord('4'),ord('5')):
            preset = {ord('1'):0.30, ord('2'):0.40, ord('3'):0.50, ord('4'):0.60, ord('5'):0.70}[k]
            BASE_FWD = float(preset); print(f"[KEY] BASE_FWD preset -> {BASE_FWD:.2f}")
            _send_udp({"cmd":"button","name":"speed_preset","action":f"{BASE_FWD:.2f}"})
        elif k == ord(' '):
            last_left_mix = last_right_mix = 0.0
            _send_udp({"cmd":"button","name":"stop","action":"press"})
            _send_pdm_pair(1500, 1500)
        elif k in (ord('H'), ord('L'), ord('B'), ord('E'), ord('G'), ord('M'), ord('C'), ord('R')):
            name = {ord('H'):"horn", ord('L'):"lights", ord('B'):"brake", ord('E'):"e_stop",
                    ord('G'):"gear", ord('M'):"mode", ord('C'):"camera", ord('R'):"reset"}[k]
            _send_udp({"cmd":"button","name":name,"action":"press" if name in ("horn","brake","e_stop","reset") else "toggle"})
            if name in ("e_stop","brake"):
                last_left_mix = last_right_mix = 0.0
                _send_pdm_pair(1500, 1500)

finally:
    try: _send_pdm_pair(1500, 1500)
    except Exception: pass
    _shutdown_evt.set()
    try:
        if 'cap' in locals() and cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    except Exception:
        pass
    try:
        # ThreadingHTTPServer ייסגר אוטומטית עם יציאת התהליך; השארנו event לעצירה נקייה בלולאות
        pass
    except Exception:
        pass
    print("[Follower-Drive PDM+Pivot Adaptive] done.")
