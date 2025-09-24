#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ManualControl1.py
ברירת מחדל: וידאו מהמחשב (מצלמת ה-PC). מעבר ל-ESP/Upstream רק אם תבקש.
תואם ל-main (Runner): משרת /video_feed ו-/snapshot, ושומר שליטה ב-UDP ל-ESP.

ENV שימושיים:
  ESP32_IP=10.229.114.13
  ESP32_PORT=3333
  CAM_INDEX=0
  CAP_BACKEND=dshow            # ב-Windows: dshow או msmf
  MJPEG_FPS=25
  JPEG_QUALITY=85
  REOPEN_EVERY_S=2.0
  PREVIEW=0                    # 1 כדי לפתוח חלון OpenCV לאימות
  HTTP_HOST=0.0.0.0
  HTTP_PORT=5000

  # מוגדרים רק אם בוחרים 'upstream':
  UPSTREAM_SNAPSHOT_URL=http://127.0.0.1:5055/snapshot
  UPSTREAM_MJPEG_URL=http://127.0.0.1:5055/video

API:
  GET  /source            -> {"mode":"camera"|"upstream"}
  POST /source {"mode":..}-> החלפת מקור ריצה
  POST /cmd {"cmd":"W"}   -> שליחת פקודה ל-ESP
  GET  /video_feed        -> MJPEG
  GET  /snapshot          -> JPEG יחיד
"""

import os, time, threading, socket, cv2, atexit, requests
from flask import Flask, render_template_string, Response, request, jsonify, abort

# ===== תצורה =====
ESP32_IP        = os.getenv("ESP32_IP", "10.229.114.13")
ESP32_PORT      = int(os.getenv("ESP32_PORT", "3333"))

CAM_INDEX       = int(os.getenv("CAM_INDEX", "0"))
CAP_BACKEND     = os.getenv("CAP_BACKEND", "dshow").lower()   # "dshow" או "msmf" (Windows)
MJPEG_FPS       = float(os.getenv("MJPEG_FPS", "25"))
JPEG_QUALITY    = int(os.getenv("JPEG_QUALITY", "85"))
REOPEN_EVERY_S  = float(os.getenv("REOPEN_EVERY_S", "2.0"))
PREVIEW         = int(os.getenv("PREVIEW", "0")) == 1

HTTP_HOST       = os.getenv("HTTP_HOST", "0.0.0.0")
HTTP_PORT       = int(os.getenv("HTTP_PORT", "5000"))

UPSTREAM_SNAPSHOT_URL = os.getenv("UPSTREAM_SNAPSHOT_URL", "").strip()
UPSTREAM_MJPEG_URL    = os.getenv("UPSTREAM_MJPEG_URL", "").strip()

BOUNDARY        = b"frame"

# ===== UDP =====
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
def send_command(cmd: str):
    try:
        sock.sendto(cmd.encode("ascii", "ignore"), (ESP32_IP, ESP32_PORT))
        print(f"[UDP] sent '{cmd}' -> {ESP32_IP}:{ESP32_PORT}")
    except Exception as e:
        print(f"[UDP] error sending '{cmd}': {e}")

# ===== מצב מקור נוכחי (ברירת מחדל: מצלמה) =====
_source_lock = threading.Lock()
_source_mode = "camera"   # "camera" | "upstream"

def get_source_mode():
    with _source_lock:
        return _source_mode

def set_source_mode(m: str):
    global _source_mode
    m = (m or "").strip().lower()
    if m not in ("camera", "upstream"):
        return False
    with _source_lock:
        _source_mode = m
    print(f"[Source] switched to: {m}")
    return True

# ===== פריימים =====
_latest_jpeg = None
_latest_lock = threading.Lock()
_stop_evt    = threading.Event()

def _placeholder_frame(w=640, h=480, msg="Video source not available"):
    import numpy as np
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, msg, (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    return buf.tobytes() if ok else None

def _open_camera():
    # ב-Windows ננסה גם backend חלופי אם הראשון לא נפתח
    if os.name == "nt":
        if CAP_BACKEND == "dshow":
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
            if not (cap and cap.isOpened()):
                try: cap.release()
                except Exception: pass
                cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)
            return cap
        elif CAP_BACKEND in ("msmf", "mf"):
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)
            if not (cap and cap.isOpened()):
                try: cap.release()
                except Exception: pass
                cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
            return cap
    return cv2.VideoCapture(CAM_INDEX)

def _pull_snapshot(url: str, timeout=(1.5, 2.5)) -> bytes | None:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200 and r.headers.get("content-type","").startswith("image/"):
            return r.content
    except Exception:
        pass
    return None

def _iter_mjpeg_frames(url: str, timeout_connect=2.0):
    try:
        with requests.get(url, stream=True, timeout=(timeout_connect, None)) as r:
            r.raise_for_status()
            buf = b""
            for chunk in r.iter_content(chunk_size=4096):
                if _stop_evt.is_set(): return
                if not chunk:
                    time.sleep(0.01); continue
                buf += chunk
                # חתימות JPEG
                while True:
                    soi = buf.find(b'\xff\xd8')
                    eoi = buf.find(b'\xff\xd9')
                    if soi != -1 and eoi != -1 and eoi > soi:
                        frame = buf[soi:eoi+2]
                        yield frame
                        buf = buf[eoi+2:]
                    else:
                        break
    except Exception as e:
        print(f"[Upstream-MJPEG] error: {e}")
        return

def _loop_camera():
    """קולט מהמַצלמה של המחשב (ברירת מחדל). אין נפילה אוטומטית ל-ESP."""
    placeholder = _placeholder_frame()
    cap, last_try = None, 0.0

    while not _stop_evt.is_set() and get_source_mode() == "camera":
        now = time.time()
        if cap is None or not cap.isOpened():
            if now - last_try < REOPEN_EVERY_S:
                time.sleep(0.05); continue
            last_try = now
            try:
                cap = _open_camera()
                if not (cap and cap.isOpened()):
                    print(f"[Camera] failed to open (index={CAM_INDEX}); retry in {REOPEN_EVERY_S:.1f}s")
                    with _latest_lock: _latest_jpeg = placeholder
                    time.sleep(REOPEN_EVERY_S)
                    continue
                else:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    print(f"[Camera] opened idx={CAM_INDEX} {w}x{h} @~{fps:.1f}fps (backend={CAP_BACKEND})")
            except Exception as e:
                print(f"[Camera] open error: {e}")
                with _latest_lock: _latest_jpeg = placeholder
                time.sleep(REOPEN_EVERY_S)
                continue

        ok, frame = cap.read()
        if not ok or frame is None:
            print("[Camera] read() failed; keeping placeholder (no auto switch)")
            try: cap.release()
            except Exception: pass
            cap = None
            with _latest_lock: _latest_jpeg = placeholder
            time.sleep(REOPEN_EVERY_S)
            continue

        try:
            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if ok_jpg:
                with _latest_lock:
                    _latest_jpeg = buf.tobytes()
        except Exception:
            pass

        if PREVIEW:
            try:
                cv2.imshow("ManualControl Preview (camera)", frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    _stop_evt.set(); break
            except Exception:
                pass

        time.sleep(1.0 / max(1.0, MJPEG_FPS))

    try:
        if cap is not None: cap.release()
    except Exception:
        pass

def _loop_upstream():
    """קולט מהמַקור החיצוני (ESP/תהליך אחר) רק אם בחרת 'upstream' במפורש."""
    placeholder = _placeholder_frame()

    while not _stop_evt.is_set() and get_source_mode() == "upstream":
        # עדיפות ל-snapshot אם קיים
        if UPSTREAM_SNAPSHOT_URL:
            frame = _pull_snapshot(UPSTREAM_SNAPSHOT_URL)
            if frame is not None:
                with _latest_lock: _latest_jpeg = frame
            else:
                print("[Upstream] snapshot failed; will try MJPEG or wait")
                with _latest_lock: _latest_jpeg = placeholder
                # אם אין MJPEG, חכה ורענן
                if not UPSTREAM_MJPEG_URL:
                    time.sleep(REOPEN_EVERY_S)
                    continue

        # MJPEG (זורם)
        if UPSTREAM_MJPEG_URL:
            print(f"[Upstream-MJPEG] connecting: {UPSTREAM_MJPEG_URL}")
            for frame in _iter_mjpeg_frames(UPSTREAM_MJPEG_URL):
                if _stop_evt.is_set() or get_source_mode() != "upstream":
                    return
                if frame:
                    with _latest_lock: _latest_jpeg = frame
                if PREVIEW:
                    try:
                        import numpy as np
                        img = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            cv2.imshow("ManualControl Preview (upstream)", img)
                            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                                _stop_evt.set(); return
                    except Exception:
                        pass
                time.sleep(1.0 / max(1.0, MJPEG_FPS))
        else:
            # רק snapshot הוגדר – נעדכן בתדירות ה-FPS
            time.sleep(1.0 / max(1.0, MJPEG_FPS))

    if PREVIEW:
        try: cv2.destroyAllWindows()
        except Exception: pass

def _producer_loop():
    """
    thread עוטף שבוחר איזה לולאה להריץ לפי ה-mode.
    כשמחליפים mode דרך /source – החוט יחזור ויבחר.
    """
    placeholder = _placeholder_frame()
    with _latest_lock: _latest_jpeg = placeholder
    print("[Producer] started. default mode = camera")

    while not _stop_evt.is_set():
        mode = get_source_mode()
        if mode == "camera":
            _loop_camera()
        elif mode == "upstream":
            _loop_upstream()
        else:
            with _latest_lock: _latest_jpeg = placeholder
            time.sleep(0.25)

# ===== Flask =====
app = Flask("Manual2")

HTML_PAGE = """
<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
  <meta charset="UTF-8">
  <title>שליטה ידנית</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { text-align:center; font-family:Arial; background:#222; color:#eee; margin:0; padding:16px }
    img { border: 2px solid #555; border-radius:10px; margin:10px; max-width:100%; height:auto }
    .btn { font-size:16px; padding:10px 12px; margin:4px; border-radius:10px; border:1px solid #555; background:#333; color:#eee; cursor:pointer }
    .btn:hover{ filter:brightness(1.1) }
    .row{ margin:8px 0 }
    .hint{ color:#bbb; font-size:12px; margin-top:8px }
    .bar{margin:8px 0}
  </style>
  <script>
    async function send(c){
      const r = await fetch('/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({cmd:c})});
      console.log(await r.json()); return false;
    }
    async function setSource(m){
      const r = await fetch('/source', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({mode:m})});
      const j = await r.json();
      document.getElementById('mode').textContent = j.mode || '—';
      // רענון התמונה (שינוי כתובת כדי לשבור cache של הדפדפן)
      document.getElementById('img').src = '/video_feed?t=' + Date.now();
    }
    async function loadMode(){
      const r = await fetch('/source'); const j = await r.json();
      document.getElementById('mode').textContent = j.mode || '—';
    }
    window.onload = loadMode;
  </script>
</head>
<body>
  <h1>🚗 ניהוג ידני (מקור ברירת מחדל: מצלמת המחשב)</h1>
  <div class="bar">
    מצב מקור: <b id="mode">—</b>
    <button class="btn" onclick="setSource('camera')">Camera (PC)</button>
    <button class="btn" onclick="setSource('upstream')">Upstream/ESP</button>
  </div>
  <img id="img" src="/video_feed" width="900" alt="video">
  <div class="row">
    <button class="btn" onclick="return send('W')">קדימה (W)</button>
    <button class="btn" onclick="return send('S')">אחורה (S)</button>
    <button class="btn" onclick="return send('A')">שמאלה (A)</button>
    <button class="btn" onclick="return send('D')">ימינה (D)</button>
    <button class="btn" onclick="return send('X')">עצירה (X)</button>
    <button class="btn" onclick="return send('U')">⬆️ הרמה</button>
    <button class="btn" onclick="return send('J')">⬇️ הורדה</button>
    <button class="btn" onclick="return send('L')">🚨 צ'קלקה</button>
  </div>
  <div class="hint">ה-main צורך את הווידאו דרך ‎/video_feed‎ ואת הסנאפשוט דרך ‎/snapshot‎. ניתן להחליף מקור דרך ‎/source‎.</div>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/video_feed")
def video_feed():
    frame_interval = 1.0 / max(1.0, MJPEG_FPS)
    def gen():
        while not _stop_evt.is_set():
            with _latest_lock:
                frame = _latest_jpeg
            if frame is None:
                frame = _placeholder_frame()
            if frame is None:
                time.sleep(frame_interval); continue
            try:
                yield (b"--" + BOUNDARY + b"\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
                       frame + b"\r\n")
            except GeneratorExit:
                return
            except Exception:
                pass
            time.sleep(frame_interval)
    return Response(gen(), mimetype=b"multipart/x-mixed-replace; boundary=" + BOUNDARY)

@app.route("/snapshot")
def snapshot():
    with _latest_lock:
        frame = _latest_jpeg
    if frame is None:
        frame = _placeholder_frame()
    if frame is None:
        return abort(503)
    return Response(frame, mimetype="image/jpeg")

@app.route("/cmd", methods=["POST"])
def cmd():
    try:
        data = request.get_json(force=True, silent=True) or {}
        c = str(data.get("cmd", "")).strip().upper()
    except Exception:
        c = ""
    if not c:
        return jsonify({"ok": False, "msg": "חסר cmd"}), 400
    send_command(c)
    return jsonify({"ok": True, "cmd": c})

@app.route("/source", methods=["GET", "POST"])
def source():
    if request.method == "GET":
        return jsonify({"mode": get_source_mode()})
    try:
        data = request.get_json(force=True, silent=True) or {}
        m = str(data.get("mode","")).strip().lower()
    except Exception:
        m = ""
    if not set_source_mode(m):
        return jsonify({"ok": False, "msg": "mode must be 'camera' or 'upstream'"}), 400
    return jsonify({"ok": True, "mode": get_source_mode()})

def _shutdown():
    _stop_evt.set()
    try: sock.close()
    except Exception: pass
    if PREVIEW:
        try: cv2.destroyAllWindows()
        except Exception: pass
    print("[Manual] exit")

atexit.register(_shutdown)

# ===== main =====
if __name__ == "__main__":
    print(f"[Manual] UDP -> {ESP32_IP}:{ESP32_PORT}")
    print(f"[Manual] default source = camera (PC). Use POST /source {{\"mode\":\"upstream\"}} to switch.")
    # חוט יצרן פריימים (בוחר בין camera/upstream לפי המצב)
    t = threading.Thread(target=_producer_loop, daemon=True)
    t.start()
    try:
        # חשוב: use_reloader=False כדי למנוע תהליך כפול שסוגר ידיות מצלמה
        app.run(host=HTTP_HOST, port=HTTP_PORT, debug=False, threaded=True, use_reloader=False)
    finally:
        _stop_evt.set()
        t.join(timeout=2.0)
        print("[Manual] done")
