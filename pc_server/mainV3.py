#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, sys, time, socket, threading, subprocess, signal, json
from pathlib import Path
from typing import Optional, Dict, Deque
from collections import deque
from flask import Flask, render_template_string, Response, request, jsonify, send_file, abort
import cv2
import requests

BASE_DIR = Path(__file__).resolve().parent

# ===== Scripts =====
SCRIPT_MANUAL   = str(BASE_DIR / "ManualControl.py")
SCRIPT_PLANNER  = str(BASE_DIR / "plannerV3.py")
SCRIPT_FOLLOWER = str(BASE_DIR / "followerV2.py")

# ===== Shared files =====
CAPTURES_DIR    = Path(r"C:\Users\Aviv\PycharmProjects\Geekcon\pc_server\captures")
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
FOLLOWER_FRAME  = CAPTURES_DIR / "follower_latest.jpg"
PLANNER_FRAME   = CAPTURES_DIR / "planner_latest.jpg"
OVERLAY_PATH    = CAPTURES_DIR / "path_overlay.png"
PLANNER_CFG     = CAPTURES_DIR / "planner_config.json"

# ===== Upstreams =====
MANUAL_MJPEG_URL       = os.getenv("MANUAL_MJPEG_URL",       "http://127.0.0.1:5000/video_feed")
MANUAL_SNAPSHOT_URL    = os.getenv("MANUAL_SNAPSHOT_URL",    "http://127.0.0.1:5000/snapshot")
MANUAL_SOURCE_URL      = os.getenv("MANUAL_SOURCE_URL",      "http://127.0.0.1:5000/source")  # אם לא קיים ב-Manual, פשוט יחזור 503
FOLLOWER_MJPEG_URL     = os.getenv("FOLLOWER_MJPEG_URL",     "http://127.0.0.1:5055/video")
FOLLOWER_SNAPSHOT_URL  = os.getenv("FOLLOWER_SNAPSHOT_URL",  "http://127.0.0.1:5055/snapshot")

# ===== Siren (ESP32) =====
ESP32_IP   = os.getenv("ESP32_IP", "10.229.114.13")
ESP32_PORT = int(os.getenv("ESP32_PORT", "3333"))

# ===== Proc mgmt =====
PROCS: Dict[str, Optional[subprocess.Popen]] = {"active": None}
ACTIVE_NAME = {"name": None}
LOCK = threading.Lock()

# ===== Logs ring buffer =====
LOG_BUF: Deque[str] = deque(maxlen=800)
def _pipe_reader(proc: subprocess.Popen):
    try:
        for line in iter(proc.stdout.readline, ''):
            if not line: break
            LOG_BUF.append(line.rstrip("\n"))
    except Exception: pass

def _spawn(pyfile: str) -> subprocess.Popen:
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen(
        [sys.executable, pyfile],
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=creationflags,
        bufsize=1
    )
    threading.Thread(target=_pipe_reader, args=(p,), daemon=True).start()
    return p

def _terminate(p: Optional[subprocess.Popen]):
    if not p: return
    try:
        if os.name == "nt":
            try: p.send_signal(signal.CTRL_BREAK_EVENT); time.sleep(0.2)
            except Exception: pass
        p.terminate()
        try: p.wait(timeout=1.0)
        except Exception: p.kill()
    except Exception: pass

def start_script(name: str):
    with LOCK:
        _terminate(PROCS["active"]); PROCS["active"] = None
        if name == "manual":    p = _spawn(SCRIPT_MANUAL)
        elif name == "planner": p = _spawn(SCRIPT_PLANNER)
        elif name == "follower":p = _spawn(SCRIPT_FOLLOWER)
        else: return False, "שם מצב לא מוכר"
        PROCS["active"] = p; ACTIVE_NAME["name"] = name
    return True, f"הורץ: {name}"

def stop_script():
    with LOCK:
        _terminate(PROCS["active"]); PROCS["active"] = None
        ACTIVE_NAME["name"] = None
    return True, "נעצר"

def send_siren():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(b"L", (ESP32_IP, ESP32_PORT)); s.close()
        return True, "צ'קלקה נשלחה"
    except Exception as e:
        return False, f"שגיאה בצ'קלקה: {e}"

# ===== Health checks =====
def _quick_check(url: Optional[str], timeout_connect=1.5) -> str:
    try:
        with requests.get(url, stream=True, timeout=(timeout_connect, 2)) as r:
            return "ok" if 200 <= r.status_code < 400 else "bad"
    except requests.exceptions.ConnectTimeout:
        return "bad"
    except requests.exceptions.ReadTimeout:
        return "ok"
    except Exception:
        return "bad"

# ===== Streams =====
def gen_proxy_mjpeg(url: str, retry_delay=1.0):
    while True:
        try:
            with requests.get(url, stream=True, timeout=(2, None)) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=4096):
                    if not chunk: time.sleep(0.01); continue
                    yield chunk
        except GeneratorExit:
            return
        except Exception:
            time.sleep(retry_delay)

def gen_mjpeg_from_file(file_path: Path, jpeg_quality: int = 85, fps: float = 12.0):
    last_mtime = None; last_jpeg = None
    while True:
        try:
            if file_path.exists():
                mtime = file_path.stat().st_mtime
                if mtime != last_mtime:
                    img = cv2.imread(str(file_path))
                    if img is not None:
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                        if ok:
                            last_jpeg = buf.tobytes(); last_mtime = mtime
            if last_jpeg is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(last_jpeg)).encode() + b"\r\n\r\n" + last_jpeg + b"\r\n")
            time.sleep(1.0/max(1.0, fps))
        except GeneratorExit:
            return
        except Exception:
            time.sleep(0.5)

# ===== Manual source helpers (proxy) =====
def _get_manual_source() -> Optional[str]:
    try:
        r = requests.get(MANUAL_SOURCE_URL, timeout=(1.5, 2))
        if r.ok:
            j = r.json()
            return (j or {}).get("mode")
    except Exception:
        pass
    return None

def _set_manual_source(mode: str) -> (bool, str, Optional[str]):
    try:
        r = requests.post(MANUAL_SOURCE_URL, json={"mode": mode}, timeout=(2, 3))
        if r.ok:
            j = r.json()
            return True, "הוחלף מקור הווידאו", (j or {}).get("mode")
        else:
            return False, f"שגיאה מה-Manual ({r.status_code})", None
    except Exception as e:
        return False, f"שגיאת חיבור ל-Manual: {e}", None

# ===== Flask =====
app = Flask(__name__)

HTML = """
<!doctype html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<title>Tank Runner GUI</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{
    --bg:#0e1013; --panel:#14181f; --muted:#1e2430; --border:#2a3142;
    --text:#e6ecf3; --sub:#9fb0c6; --accent:#6cc0ff;
    --ok:#2ecc71; --off:#4c5567; --warn:#ffb84d;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{width:100%;height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:Segoe UI,Arial,sans-serif}

  header{position:fixed;top:0;left:0;right:0;z-index:10;
         background:rgba(0,0,0,.6);padding:12px 18px;
         display:flex;justify-content:space-between;align-items:center}
  h1{font-size:16px;color:var(--accent)}

  .video-container{position:absolute;top:0;left:0;right:320px;bottom:40px}
  .video-container img{width:100%;height:100%;object-fit:cover}

  .floating-toolbar{
    position:absolute;top:70px;right:20px;z-index:15;
    display:flex;flex-direction:column;gap:8px
  }
  .btn{background:var(--muted);border:1px solid var(--border);
       color:var(--text);padding:8px 12px;border-radius:10px;
       cursor:pointer;font-size:14px}
  .btn:hover{filter:brightness(1.1)}

  .side-panel{
    position:absolute;top:0;right:0;bottom:40px;width:320px;
    background:var(--panel);border-left:1px solid var(--border);
    padding:12px;overflow-y:auto
  }
  .kv{background:#0d1117;border:1px solid var(--border);border-radius:12px;
      padding:10px;font-family:Consolas,monospace;color:#cbd5e1;font-size:12px;margin-bottom:10px}
  label{font-size:12px;color:#9fb0c6}
  input[type=text]{background:#0d1117;color:#e6ecf3;border:1px solid var(--border);
                   border-radius:10px;padding:6px 8px;width:100%;margin-bottom:6px}

  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-inline-start:6px;vertical-align:middle}
  .dot.on{background:var(--ok)} .dot.off{background:var(--off)}

  .tabs{position:fixed;bottom:0;left:0;right:0;background:var(--panel);
        display:flex;justify-content:center;z-index:20;border-top:1px solid var(--border)}
  .tab{padding:10px 20px;cursor:pointer;color:var(--sub)}
  .tab.active{color:var(--text);border-top:2px solid var(--accent)}
  .tabpanel{display:none;position:absolute;top:0;left:0;right:0;bottom:40px;background:var(--bg)}
  .tabpanel.active{display:block}
  pre.logs{white-space:pre-wrap;font-size:12px;padding:14px;color:#cfd8e3}

  .toast{
    position:fixed;bottom:18px;left:18px;z-index:30;
    background:#222;padding:10px 14px;border-radius:8px;
    border:1px solid var(--border);color:#fff;box-shadow:0 6px 16px rgba(0,0,0,.35);
    opacity:0;transform:translateY(20px);transition:all .3s ease;
  }
  .toast.show{opacity:1;transform:translateY(0)}
</style>
<script>
let activeTab = 'video';
let lastActive = null;

function setTab(t){
  activeTab = t;
  document.querySelectorAll('.tab').forEach(el=>el.classList.remove('active'));
  document.querySelectorAll('.tabpanel').forEach(el=>el.classList.remove('active'));
  document.getElementById('tab-'+t).classList.add('active');
  document.getElementById('panel-'+t).classList.add('active');
  if (t==='video'){ reloadVideo(true); }
  if (t==='logs'){ loadLogs(); }
}

function reloadVideo(force=false){
  const img = document.getElementById('img-video');
  if (force){
    img.src = '';
    setTimeout(()=>{ img.src = '/video?t=' + Date.now(); }, 80);
  }else{
    img.src = '/video?t=' + Date.now();
  }
}

async function call(path){
  try{
    const r = await fetch(path,{method:'POST'}); 
    const j = await r.json();
    showToast(j.msg, j.ok);
    // מיד לאחר פעולה: רענון סטטוס, ואם אנחנו על וידאו – פתיחת זרם מחדש
    await refreshStatus();
    if (activeTab==='video') reloadVideo(true);
    if (activeTab==='logs')  loadLogs();
  }catch(e){showToast('שגיאת רשת', false);}
}

async function refreshStatus(){
  try{
    const r = await fetch('/status');
    const j = await r.json();

    // שינוי מצב? טען מחדש את הווידאו
    if (j.active !== lastActive){
      lastActive = j.active;
      if (activeTab==='video') reloadVideo(true);
    }

    // טקסטים
    document.getElementById('st-active').textContent = j.active || '—';
    document.getElementById('st-plan').textContent   = j.has_planner ? 'קיים' : '—';
    document.getElementById('st-foll').textContent   = j.has_follower ? 'קיים' : '—';
    document.getElementById('st-src').textContent    = j.manual_source || '—';

    // חיווי מצב (ירוק=פעיל, אפור=כבוי)
    setModeDot('dot-manual-mode',   j.active === 'manual');
    setModeDot('dot-follower-mode', j.active === 'follower');

    // שדות פרומפטים
    document.getElementById('prompts').value = (j.prompts||[]).join(',');
    document.getElementById('forced').value  = (j.forced_obstacles||[]).join(',');
  }catch(e){}
}

function setModeDot(id, on){
  const el = document.getElementById(id);
  el.className = 'dot ' + (on ? 'on' : 'off');
}

async function savePlannerConfig(){
  const prompts=document.getElementById('prompts').value;
  const forced=document.getElementById('forced').value;
  const body={prompts,forced_obstacles:forced};
  const r=await fetch('/config/planner',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();
  showToast(j.msg||'שמור',j.ok);
  refreshStatus();
}

async function loadLogs(){
  try{
    const r = await fetch('/logs');
    const txt = await r.text();
    document.getElementById('logs-content').textContent = txt;
  }catch(e){document.getElementById('logs-content').textContent='שגיאה בטעינת לוגים';}
}

function showToast(msg, ok){
  const t=document.createElement('div');
  t.className='toast';
  t.textContent=msg;
  if(ok===false){t.style.background='#742d2d';}
  document.body.appendChild(t);
  setTimeout(()=>t.classList.add('show'),10);
  setTimeout(()=>{t.classList.remove('show');setTimeout(()=>t.remove(),300);},2000);
}

// פולינג עדין: סטטוס תמיד; לוגים רק כשהטאב פתוח
setInterval(refreshStatus, 1000);
setInterval(()=>{ if (activeTab==='logs') loadLogs(); }, 1500);

document.addEventListener('visibilitychange', ()=>{
  if (!document.hidden){
    refreshStatus();
    if (activeTab==='video') reloadVideo(true);
  }
});
</script>
</head>
<body onload="setTab('video');refreshStatus();">

<header>
  <h1>Tank Runner GUI</h1>
</header>

<!-- Video Panel -->
<div id="panel-video" class="tabpanel active">
  <div class="video-container">
    <img id="img-video" src="" alt="video">
    <div class="floating-toolbar">
      <button class="btn" onclick="call('/start/manual')">▶ ניהוג ידני</button>
      <button class="btn" onclick="call('/start/planner')">🛫 תכנון מסלול</button>
      <button class="btn" onclick="call('/start/follower')">▶ אוטונומי</button>
      <button class="btn" onclick="call('/siren')">🚨 צ'קלקה</button>
      <button class="btn" onclick="call('/stop')">🛑 עצור</button>
    </div>
  </div>
  <div class="side-panel">
    <div class="kv">
      <div>מצב פעיל: <span id="st-active">—</span></div>
      <div>Planner frame: <span id="st-plan">—</span></div>
      <div>Follower frame: <span id="st-foll">—</span></div>
      <div>Manual src: <span id="st-src">—</span></div>
      <div style="margin-top:6px">
        מצב ניהוג ידני <span id="dot-manual-mode" class="dot off"></span> ·
        מצב אוטונומי <span id="dot-follower-mode" class="dot off"></span>
      </div>
    </div>

    <div>
      <label>Prompts (יעד ראשון, אח"כ מכשולים) — מופרד בפסיקים</label>
      <input id="prompts" type="text" placeholder="person,chair,bottle,lamp,remote,window,picture">
      <label>Forced Obstacles — תמיד מכשולים, מופרד בפסיקים</label>
      <input id="forced" type="text" placeholder="chair,bottle,lamp,remote,window,picture">
      <button class="btn" style="margin-top:6px" onclick="savePlannerConfig()">שמור</button>
    </div>
  </div>
</div>

<!-- Logs Panel -->
<div id="panel-logs" class="tabpanel">
  <pre id="logs-content" class="logs">טוען לוגים...</pre>
</div>

<!-- Tabs -->
<div class="tabs">
  <div id="tab-video" class="tab" onclick="setTab('video')">🎥 וידאו</div>
  <div id="tab-logs"  class="tab" onclick="setTab('logs')">📜 לוגים</div>
</div>

</body>
</html>
"""
def nocache(resp):
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp

@app.route("/")
def index():
    return render_template_string(HTML)

# ========= Video route (דינמי יחיד) =========
@app.route("/video")
def video():
    with LOCK: active = ACTIVE_NAME["name"]
    if active == "manual":
        return nocache(Response(gen_proxy_mjpeg(MANUAL_MJPEG_URL),
                               mimetype="multipart/x-mixed-replace; boundary=frame"))
    if active == "follower":
        return nocache(Response(gen_proxy_mjpeg(FOLLOWER_MJPEG_URL),
                               mimetype="multipart/x-mixed-replace; boundary=frame"))
    return nocache(Response(gen_mjpeg_from_file(PLANNER_FRAME),
                            mimetype="multipart/x-mixed-replace; boundary=frame"))

@app.route("/overlay")
def overlay():
    if OVERLAY_PATH.exists():
        return nocache(send_file(OVERLAY_PATH, mimetype="image/png", cache_timeout=0))
    if FOLLOWER_FRAME.exists():
        return nocache(send_file(FOLLOWER_FRAME, mimetype="image/jpeg", cache_timeout=0))
    if PLANNER_FRAME.exists():
        return nocache(send_file(PLANNER_FRAME, mimetype="image/jpeg", cache_timeout=0))
    return abort(404)


# ========= Config endpoints =========
def _read_planner_cfg():
    if PLANNER_CFG.exists():
        try: return json.loads(PLANNER_CFG.read_text(encoding="utf-8"))
        except Exception: pass
    return {"prompts": [], "forced_obstacles": []}

def _write_planner_cfg(prompts: list[str], forced: list[str]):
    payload = {
        "prompts": [s for s in prompts if s],
        "forced_obstacles": [s for s in forced if s],
    }
    PLANNER_CFG.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload

@app.route("/config/planner", methods=["GET"])
def get_planner_cfg():
    return jsonify(_read_planner_cfg())

@app.route("/config/planner", methods=["POST"])
def set_planner_cfg():
    try:
        data = request.get_json(force=True, silent=True) or {}
        prompts = data.get("prompts", [])
        forced  = data.get("forced_obstacles", [])
        if isinstance(prompts, str):
            prompts = [s.strip() for s in prompts.split(",") if s.strip()]
        if isinstance(forced, str):
            forced = [s.strip().lower() for s in forced.split(",") if s.strip()]
        payload = _write_planner_cfg(prompts, forced)
        return jsonify({"ok": True, "msg": "תצורת Planner נשמרה", **payload})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"שגיאה בשמירה: {e}"}), 400

# ========= Manual source proxy =========
@app.route("/manual/source", methods=["GET", "POST"])
def manual_source():
    if request.method == "GET":
        mode = _get_manual_source()
        if mode is None:
            return jsonify({"ok": False, "msg": "Manual לא זמין", "mode": None}), 503
        return jsonify({"ok": True, "mode": mode})
    # POST
    try:
        data = request.get_json(force=True, silent=True) or {}
        mode = str(data.get("mode", "")).strip().lower()
    except Exception:
        mode = ""
    if mode not in ("camera", "upstream"):
        return jsonify({"ok": False, "msg": "mode חייב להיות 'camera' או 'upstream'"}), 400
    ok, msg, ret_mode = _set_manual_source(mode)
    status = 200 if ok else 502
    return jsonify({"ok": ok, "msg": msg, "mode": ret_mode}), status

# ========= Status / Health / Logs =========
def _health_state():
    return {
        "manual":   _quick_check(MANUAL_SNAPSHOT_URL or MANUAL_MJPEG_URL),
        "follower": _quick_check(FOLLOWER_SNAPSHOT_URL or FOLLOWER_MJPEG_URL),
    }

@app.route("/status")
def status():
    with LOCK: active = ACTIVE_NAME["name"]
    h = _health_state()
    cfg = _read_planner_cfg()
    manual_src = _get_manual_source()
    return jsonify({
        "active": active,
        "has_planner": PLANNER_FRAME.exists(),
        "has_follower": FOLLOWER_FRAME.exists(),
        "health_manual": h["manual"],
        "health_follower": h["follower"],
        "prompts": cfg.get("prompts", []),
        "forced_obstacles": cfg.get("forced_obstacles", []),
        "manual_source": manual_src,
    })

@app.route("/logs")
def logs():
    tail = list(LOG_BUF)[-400:]
    return Response("\n".join(tail) + "\n", mimetype="text/plain; charset=utf-8")

# ========= Controls =========
@app.route("/start/<name>", methods=["POST"])
def start(name):
    ok, msg = start_script(name)
    return jsonify({"ok": ok, "msg": msg})

@app.route("/stop", methods=["POST"])
def stop():
    ok, msg = stop_script()
    return jsonify({"ok": ok, "msg": msg})

@app.route("/siren", methods=["POST"])
def siren():
    ok, msg = send_siren()
    return jsonify({"ok": ok, "msg": msg})

if __name__ == "__main__":
    print("[Runner] http://0.0.0.0:7200")
    app.run(host="0.0.0.0", port=7200, debug=False, threaded=True)
