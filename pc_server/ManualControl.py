#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, time, threading, socket, cv2, atexit, signal
from flask import Flask, render_template_string, Response, request, jsonify, abort, stream_with_context

# ===== תצורה =====
ESP32_IP        = os.getenv("ESP32_IP", "10.229.114.13")
ESP32_PORT      = int(os.getenv("ESP32_PORT", "3333"))

CAM_INDEX       = int(os.getenv("CAM_INDEX", "0"))
CAP_BACKEND     = os.getenv("CAP_BACKEND", "dshow").lower()   # "dshow" או "msmf" ל-Windows
MJPEG_FPS       = float(os.getenv("MJPEG_FPS", "25"))
JPEG_QUALITY    = int(os.getenv("JPEG_QUALITY", "85"))
REOPEN_EVERY_S  = float(os.getenv("REOPEN_EVERY_S", "2.0"))

HTTP_HOST       = os.getenv("HTTP_HOST", "0.0.0.0")
HTTP_PORT       = int(os.getenv("HTTP_PORT", "5000"))

BOUNDARY        = "frame"

# ===== UDP =====
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_command(cmd: str):
    try:
        sock.sendto(cmd.encode("ascii", "ignore"), (ESP32_IP, ESP32_PORT))
        print(f"➡️ נשלחה פקודה {cmd} ל־{ESP32_IP}:{ESP32_PORT}")
    except Exception as e:
        print(f"⚠️ שגיאה בשליחת פקודה {cmd}: {e}")

# ===== מצלמה: לולאת לכידה רקע =====
_latest_jpeg = None
_latest_lock = threading.Lock()
_stop_evt    = threading.Event()
_cap_handle  = None          # נשמור כדי לשחרר בסגירה

def _placeholder_frame(w=640, h=480, msg="Camera not available"):
    import numpy as np
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, msg, (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    return buf.tobytes() if ok else None

def _open_camera():
    """נסה לפתוח מצלמה; ב-Windows נבצע גם fallback בין DSHOW↔MSMF"""
    if os.name == "nt":
        order = ["dshow", "msmf"] if CAP_BACKEND == "dshow" else ["msmf", "dshow"]
        for b in order:
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW if b=="dshow" else cv2.CAP_MSMF)
            if cap and cap.isOpened():
                print(f"[Camera] opened index={CAM_INDEX} (backend={b})")
                return cap
            try: cap.release()
            except Exception: pass
        return None
    else:
        cap = cv2.VideoCapture(CAM_INDEX)
        if cap and cap.isOpened():
            print(f"[Camera] opened index={CAM_INDEX}")
            return cap
        return None

def camera_loop():
    global _latest_jpeg, _cap_handle
    cap = None
    last_try = 0.0
    placeholder = _placeholder_frame()
    while not _stop_evt.is_set():
        # פתיחה/פתיחה מחדש
        if cap is None or not cap.isOpened():
            now = time.time()
            if now - last_try < REOPEN_EVERY_S:
                time.sleep(0.1); continue
            last_try = now
            try:
                cap = _open_camera()
                _cap_handle = cap
                if cap is None or not cap.isOpened():
                    print(f"[Camera] לא ניתן לפתוח מצלמה {CAM_INDEX}; ניסוי חוזר בעוד {REOPEN_EVERY_S:.1f}s")
                    with _latest_lock: _latest_jpeg = placeholder
                    time.sleep(REOPEN_EVERY_S)
                    continue
            except Exception as e:
                print(f"[Camera] שגיאת פתיחה: {e}")
                with _latest_lock: _latest_jpeg = placeholder
                time.sleep(REOPEN_EVERY_S)
                continue

        # קריאת פריים
        ok, frame = cap.read()
        if not ok or frame is None:
            if _stop_evt.is_set(): break
            print("[Camera] read() נכשל — סוגרים ומנסים לפתוח מחדש")
            try: cap.release()
            except Exception: pass
            cap = None
            _cap_handle = None
            with _latest_lock: _latest_jpeg = placeholder
            continue

        # קידוד ושמירה כ-JPEG אחרון
        try:
            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if ok_jpg:
                with _latest_lock:
                    _latest_jpeg = buf.tobytes()
        except Exception:
            pass

        # מהירות לכידה ≈ מהירות ההזרמה
        time.sleep(1.0 / max(1.0, MJPEG_FPS))

    # יציאה — ניקוי
    try:
        if cap is not None:
            cap.release()
    except Exception:
        pass
    _cap_handle = None
    print("[Camera] loop stopped")

# ===== Flask =====
app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
  <meta charset="UTF-8">
  <title>שליטה ברכב</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { text-align:center; font-family:Arial; background:#222; color:#eee; margin:0; padding:16px }
    img { border: 2px solid #555; border-radius:10px; margin:10px; max-width:100%; height:auto }
    .btn { font-size:18px; padding:12px 14px; margin:6px; border-radius:10px; border:1px solid #555; background:#333; color:#eee; cursor:pointer }
    .btn:hover{ filter:brightness(1.1) }
    .row{ margin:10px 0 }
  </style>
  <script>
    async function send(c){
      try{
        const r = await fetch('/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({cmd:c})});
        const j = await r.json();
        console.log('cmd', c, j);
      }catch(e){ console.error(e); }
      return false;
    }
    async function shutdown(){ await fetch('/shutdown',{method:'POST'}); }
  </script>
</head>
<body>
  <h1>🚗 שליטה ברכב</h1>
  <img src="/video_feed" width="800" alt="video">
  <div class="row">
    <button class="btn" onclick="return send('W')">קדימה (W)</button>
    <button class="btn" onclick="return send('S')">אחורה (S)</button>
    <button class="btn" onclick="return send('A')">שמאלה (A)</button>
    <button class="btn" onclick="return send('D')">ימינה (D)</button>
    <button class="btn" onclick="return send('X')">עצירה (X)</button>
  </div>
  <div class="row">
    <button class="btn" onclick="return send('U')">⬆️ הרמה</button>
    <button class="btn" onclick="return send('J')">⬇️ הורדה</button>
    <button class="btn" onclick="return send('L')">🚨 צ'קלקה</button>
    <!-- כפתור סגירה רכה אופציונלי -->
    <!-- <button class="btn" onclick="shutdown()">כבה שרת</button> -->
  </div>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/video_feed")
def video_feed():
    @stream_with_context
    def gen():
        # כמו ב-Follower: אין Content-Length, רק boundary
        header = (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n\r\n").encode()
        frame_interval = 1.0 / max(1.0, MJPEG_FPS)
        try:
            while not _stop_evt.is_set():
                with _latest_lock:
                    frame = _latest_jpeg
                if frame is None:
                    frame = _placeholder_frame()
                    if frame is None:
                        time.sleep(frame_interval); continue
                yield header + frame + b"\r\n"
                time.sleep(frame_interval)
        except GeneratorExit:
            # הלקוח סגר — יוצאים בשקט
            pass
        except Exception as e:
            print(f"[video_feed] error: {e}")
    resp = Response(gen(), mimetype=f"multipart/x-mixed-replace; boundary={BOUNDARY}")
    resp.headers["Cache-Control"] = "no-cache, private"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Age"] = "0"
    return resp

@app.route("/snapshot")
def snapshot():
    with _latest_lock:
        frame = _latest_jpeg
    if frame is None:
        frame = _placeholder_frame()
    if frame is None:
        return abort(503)
    resp = Response(frame, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-cache"
    return resp

@app.route("/cmd", methods=["POST"])
def cmd():
    try:
        data = request.get_json(force=True, silent=True) or {}
        c = str(data.get("cmd","")).strip().upper()
    except Exception:
        c = ""
    if not c:
        return jsonify({"ok": False, "msg": "חסר cmd"}), 400
    send_command(c)
    return jsonify({"ok": True, "cmd": c})

@app.route("/health")
def health():
    with _latest_lock:
        ok = _latest_jpeg is not None
    return jsonify({"ok": True, "camera_ok": ok})

# אופציונלי: סגירה רכה דרך HTTP (לשימוש בסביבה מקומית בלבד)
@app.route("/shutdown", methods=["POST"])
def shutdown():
    _request_shutdown()
    return jsonify({"ok": True})

def _request_shutdown():
    _stop_evt.set()
    func = request.environ.get("werkzeug.server.shutdown")
    if callable(func):
        try: func()
        except Exception: pass

# ===== סגירה נקייה =====
def _cleanup():
    _stop_evt.set()
    # שחרור מצלמה אם פתוחה
    try:
        global _cap_handle
        if _cap_handle is not None:
            _cap_handle.release()
            _cap_handle = None
    except Exception: pass
    # סגירת ה־UDP
    try: sock.close()
    except Exception: pass
    print("[Manual] cleanup done")

atexit.register(_cleanup)

def _signal_handler(signum, frame):
    print(f"[Manual] signal {signum} -> stopping…")
    _stop_evt.set()

signal.signal(signal.SIGINT,  _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

# ===== main =====
if __name__ == "__main__":
    print(f"[Manual] UDP -> {ESP32_IP}:{ESP32_PORT}")
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    try:
        # חשוב: בלי reloader כדי שלא יווצר תהליך נוסף שתופס מצלמה
        app.run(host=HTTP_HOST, port=HTTP_PORT, debug=False, threaded=True, use_reloader=False)
    finally:
        _stop_evt.set()
        t.join(timeout=2.0)
        _cleanup()
        print("[Manual] exit")
