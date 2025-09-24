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
SCRIPT_PLANNER  = str(BASE_DIR / "plannerV2.py")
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
  :root{ --bg:#0e1013; --panel:#14181f; --muted:#1e2430; --border:#2a3142;
         --text:#e6ecf3; --sub:#9fb0c6; --accent:#6cc0ff; --ok:#2ecc71; --bad:#ff6b6b; --warn:#ffb84d; }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font-family:Segoe UI,Arial,Helvetica,sans-serif}
  header{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;background:linear-gradient(180deg,#10141b,#0e1117);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:5}
  h1{margin:0;font-size:18px;color:var(--accent);letter-spacing:.2px}
  .status{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
  .pill{padding:6px 10px;border:1px solid var(--border);border-radius:20px;background:var(--panel);font-size:12px;color:var(--sub)}
  .pill b{color:var(--text)}
  .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-inline-start:6px}
  .dot.ok{background:var(--ok)} .dot.bad{background:var(--bad)} .dot.warn{background:var(--warn)}
  main{padding:18px;display:grid;gap:18px}
  .toolbar{display:flex;gap:10px;flex-wrap:wrap}
  .btn{background:var(--muted);border:1px solid var(--border);color:var(--text);padding:10px 14px;border-radius:12px;cursor:pointer;font-weight:600}
  .btn:hover{filter:brightness(1.08)}
  .btn.primary{background:#18314f;border-color:#2e5a8a}
  .btn.danger{background:#3b1f25;border-color:#7a3845}
  .btn.icon{display:inline-flex;align-items:center;gap:8px}
  .grid{display:grid;grid-template-columns:1.6fr 1fr;gap:18px}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:16px;overflow:hidden}
  .card .hd{display:flex;align-items:center;justify-content:space-between;padding:12px 14px;border-bottom:1px solid var(--border);background:rgba(255,255,255,0.02)}
  .card h3{margin:0;font-size:15px;color:#cfe6ff}
  .body{padding:14px}
  .kv{background:#0d1117;border:1px solid var(--border);border-radius:12px;padding:10px;font-family:Consolas,monospace;color:#cbd5e1;font-size:12px}
  img.feed{width:100%;height:420px;object-fit:contain;background:#0b0d11;border:1px solid var(--border);border-radius:12px}
  .tabs{display:flex;gap:6px;background:var(--panel);border:1px solid var(--border);padding:6px;border-radius:12px}
  .tab{padding:8px 12px;border-radius:8px;cursor:pointer;color:var(--sub)}
  .tab.active{background:var(--muted);color:var(--text);border:1px solid var(--border)}
  footer{padding:10px 18px;color:var(--sub)}
  .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  input[type=text]{background:#0d1117;color:#e6ecf3;border:1px solid var(--border);border-radius:10px;padding:8px 10px;min-width:220px}
  label{font-size:12px;color:#9fb0c6}
  @media (max-width:1100px){ .grid{grid-template-columns:1fr} img.feed{height:360px} }
</style>
<script>
let activeTab = localStorage.getItem('activeTab') || 'auto';

async function call(path){
  const r = await fetch(path,{method:'POST'}); const j = await r.json();
  toast((j.ok?'✔ ':'✖ ')+j.msg, j.ok?'ok':'bad'); refresh();
}

async function loadPlannerConfig(){
  try{
    const r = await fetch('/config/planner');
    const j = await r.json();
    document.getElementById('prompts').value = (j.prompts||[]).join(',');
    document.getElementById('forced').value = (j.forced_obstacles||[]).join(',');
  }catch(e){}
}

async function savePlannerConfig(){
  const prompts = document.getElementById('prompts').value;
  const forced  = document.getElementById('forced').value;
  const body = {prompts, forced_obstacles: forced};
  const r = await fetch('/config/planner', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)
  });
  const j = await r.json();
  toast(j.msg || (j.ok?'נשמר':'שגיאה'), j.ok?'ok':'bad');
  refresh();
}

// --- Manual video source (proxy ל-ManualControl, אם זמין) ---
async function setManualSource(mode){
  try{
    const r = await fetch('/manual/source', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({mode})
    });
    const j = await r.json();
    toast(j.msg || (j.ok?'בוצע':'שגיאה'), j.ok?'ok':'bad');
    refresh();
  }catch(e){ toast('שגיאת רשת', 'bad'); }
}

// סטטוסים; לא נוגעים ב-src של MJPEG
async function refresh(){
  try{
    const r = await fetch('/status'); const j = await r.json();
    document.getElementById('pill-active').innerHTML = '<b>מצב:</b> ' + (j.active || '—');
    document.getElementById('pill-plan').innerHTML   = '<b>Planner frame:</b> ' + (j.has_planner?'קיים':'—');
    document.getElementById('pill-foll').innerHTML   = '<b>Follower frame:</b> ' + (j.has_follower?'קיים':'—');
    document.getElementById('pill-src').innerHTML    = '<b>Manual src:</b> ' + (j.manual_source || '—');

    document.getElementById('active').textContent       = j.active || '—';
    document.getElementById('has_planner').textContent  = j.has_planner ? 'קיים' : '—';
    document.getElementById('has_follower').textContent = j.has_follower ? 'קיים' : '—';

    document.getElementById('curr-prompts').textContent = (j.prompts||[]).join(',');
    document.getElementById('curr-forced').textContent  = (j.forced_obstacles||[]).join(',');

    setDot('dot-manual',   j.health_manual);
    setDot('dot-follower', j.health_follower);

    if (activeTab==='overlay'){
      document.getElementById('img-overlay').src = '/overlay?t=' + Date.now();
    }
  }catch(e){}
}

function setDot(id, state){
  const el = document.getElementById(id);
  if(!el) return;
  el.className = 'dot ' + (state==='ok'?'ok':(state==='warn'?'warn':'bad'));
}

function setTab(t){
  activeTab = t; localStorage.setItem('activeTab', t);
  document.querySelectorAll('.tab').forEach(el=>el.classList.remove('active'));
  document.getElementById('tab-'+t).classList.add('active');
  document.querySelectorAll('.tabpanel').forEach(el=>el.style.display='none');
  document.getElementById('panel-'+t).style.display='block';
  if (t==='auto' && !document.getElementById('img-auto').src) document.getElementById('img-auto').src = '/video';
  if (t==='overlay') document.getElementById('img-overlay').src = '/overlay?t=' + Date.now();
  refresh();
}

function toast(msg, kind){
  const el = document.createElement('div');
  el.textContent = msg;
  el.style.position='fixed'; el.style.bottom='18px'; el.style.left='18px';
  el.style.padding='10px 14px'; el.style.borderRadius='10px';
  el.style.border='1px solid var(--border)'; el.style.background= kind==='ok'?'#12381f':'#3b1f25';
  el.style.color='#fff'; el.style.zIndex='20'; el.style.boxShadow='0 8px 24px rgba(0,0,0,.35)';
  document.body.appendChild(el);
  setTimeout(()=>{ el.remove(); }, 1600);
}

setInterval(refresh, 1500);
window.onload = ()=>{
  document.getElementById('panel-auto').style.display='none';
  document.getElementById('panel-overlay').style.display='none';
  document.getElementById('tab-'+activeTab).classList.add('active');
  document.getElementById('panel-'+activeTab).style.display='block';
  if (activeTab==='auto')      document.getElementById('img-auto').src = '/video';
  if (activeTab==='overlay')   document.getElementById('img-overlay').src = '/overlay?t=' + Date.now();
  loadPlannerConfig();
  refresh();
};
</script>
</head>
<body>

<header>
  <h1>Tank Runner GUI · Manual · Planner · Follower</h1>
  <div class="status">
    <span class="pill"><span id="pill-active"><b>מצב:</b> —</span></span>
    <span class="pill" id="pill-plan"><b>Planner frame:</b> —</span>
    <span class="pill" id="pill-foll"><b>Follower frame:</b> —</span>
    <span class="pill" id="pill-src"><b>Manual src:</b> —</span>
  </div>
</header>

<main>
  <div class="toolbar">
    <div class="tabs" role="tablist" aria-label="מצבים">
      <div id="tab-auto"     class="tab" onclick="setTab('auto')"     role="tab">וידאו דינמי</div>
      <div id="tab-overlay"  class="tab" onclick="setTab('overlay')"  role="tab">Overlay / Snapshot</div>
    </div>
    <button class="btn icon primary" onclick="call('/start/manual')">▶ ניהוג ידני</button>
    <button class="btn icon"         onclick="call('/start/planner')">🛫 תכנון מסלול</button>
    <button class="btn icon primary" onclick="call('/start/follower')">▶ ניהוג אוטונומי</button>
    <button class="btn icon"         onclick="call('/siren')">🚨 צ'קלקה</button>
    <button class="btn icon danger"  onclick="call('/stop')">🛑 עצור תהליך</button>
    <span style="margin-left:auto"></span>
    <button class="btn" onclick="setManualSource('camera')">מקור וידאו: PC</button>
    <button class="btn" onclick="setManualSource('upstream')">מקור וידאו: ESP/Upstream</button>
  </div>

  <div class="grid">
    <section class="card">
      <div class="hd">
        <h3>פיד וידאו</h3>
        <div class="kv" style="padding:6px 10px">
          /video מתחלף לפי מצב · בריאות:
          ידני <span id="dot-manual" class="dot bad"></span> ·
          אוטונומי <span id="dot-follower" class="dot bad"></span>
        </div>
      </div>
      <div class="body">
        <div id="panel-auto" class="tabpanel" style="display:none">
          <img id="img-auto" class="feed" alt="video"/>
          <div class="kv" style="margin-top:10px">
            Manual src: <b id="kv-manual-src">מתעדכן אוטומטית (ראה למעלה)</b> ·
            Planner source: <b>planner_latest.jpg</b> ·
            Prompts (יעד ראשון): <span id="curr-prompts">—</span> · Forced: <span id="curr-forced">—</span>
          </div>
        </div>
        <div id="panel-overlay" class="tabpanel" style="display:none">
          <img id="img-overlay" class="feed" alt="overlay/snapshot"/>
          <div class="kv" style="margin-top:10px">Planner: <b>path_overlay.png</b> · Follower: <b>follower_latest.jpg</b></div>
        </div>
      </div>
    </section>

    <aside class="card">
      <div class="hd"><h3>סטטוס & תצורת Planner</h3></div>
      <div class="body">
        <div class="kv" style="margin-bottom:10px">
          <div>מצב פעיל: <span id="active">—</span></div>
          <div>Planner frame: <span id="has_planner">—</span></div>
          <div>Follower frame: <span id="has_follower">—</span></div>
        </div>

        <div class="row" style="margin-top:8px">
          <div style="display:flex;flex-direction:column">
            <label>Prompts (יעד ראשון, אח"כ מכשולים) — מופרד בפסיקים</label>
            <input id="prompts" type="text" placeholder="person,chair,table">
          </div>
        </div>
        <div class="row">
          <div style="display:flex;flex-direction:column">
            <label>Forced Obstacles — תמיד מכשולים, מופרד בפסיקים</label>
            <input id="forced" type="text" placeholder="bottle,cup">
          </div>
        </div>
        <div class="row">
          <button class="btn primary" onclick="savePlannerConfig()">שמור תצורה</button>
        </div>

        <div style="height:12px"></div>
        <div class="kv">
          <div><a href="/logs" target="_blank">פתח לוגים חיים</a></div>
        </div>
      </div>
    </aside>
  </div>
</main>

<footer>Geekcon · Runner Master GUI · v1.6</footer>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

# ========= Video route (דינמי יחיד) =========
@app.route("/video")
def video():
    with LOCK: active = ACTIVE_NAME["name"]
    if active == "manual":
        return Response(gen_proxy_mjpeg(MANUAL_MJPEG_URL), mimetype="multipart/x-mixed-replace; boundary=frame")
    if active == "follower":
        return Response(gen_proxy_mjpeg(FOLLOWER_MJPEG_URL), mimetype="multipart/x-mixed-replace; boundary=frame")
    # מצב ברירת מחדל (planner לא רץ): הצג תמונת Planner עדכנית כ-MJPEG איטי
    return Response(gen_mjpeg_from_file(PLANNER_FRAME), mimetype="multipart/x-mixed-replace; boundary=frame")

# אין טאב/ראוט נפרד ל-follower וידאו

@app.route("/overlay")
def overlay():
    if OVERLAY_PATH.exists():
        try: return send_file(OVERLAY_PATH, mimetype="image/png", cache_timeout=0)
        except Exception: pass
    if FOLLOWER_FRAME.exists():
        try: return send_file(FOLLOWER_FRAME, mimetype="image/jpeg", cache_timeout=0)
        except Exception: pass
    if PLANNER_FRAME.exists():
        try: return send_file(PLANNER_FRAME, mimetype="image/jpeg", cache_timeout=0)
        except Exception: pass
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
