# control_center.py
"""
Flask control center עבור תצוגת MJPEG (camera + ArUco + path) ו־API
- מספק / (indexClear.html)
- /live_path_feed -> MJPEG feed שמגיע מ־generate_live_path_frames()
- /set_target (POST) -> קובע יעד (normalized 0..1 או פיקסלים)
- /clear_target -> מנקה את היעד
- /robot_state, /angle_error -> סטטוס
"""
import sys
import os
import logging
from flask import Flask, render_template, Response, jsonify, request

# נסיונות ליבוא מודולים מתוך חבילה או מתוך אותה תיקייה
try:
    from pc_server.overhead_camera import get_robot_position
except Exception:
    try:
        from overhead_camera import get_robot_position
    except Exception as e:
        raise ImportError("לא ניתן לייבא get_robot_position מ־overhead_camera. ודא שהקובץ overhead_camera.py בנמצא ב-PATH.") from e

try:
    from pc_server.realtime_path_planner import generate_live_path_frames, set_target_point, current_angle_error
except Exception:
    try:
        from realtime_path_planner import generate_live_path_frames, set_target_point, current_angle_error
    except Exception as e:
        raise ImportError("לא ניתן לייבא generate_live_path_frames/set_target_point/current_angle_error מ־realtime_path_planner. ודא שהקובץ realtime_path_planner.py בנמצא ב-PATH.") from e

# Flask app
app = Flask(__name__, template_folder=os.path.dirname(__file__) or ".")

# מצב נוכחי של היעד (להחזר ל־frontend)
current_target_position = None

# הגדרות לוגים פשוטות
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


@app.route("/")
def index():
    """
    טען את indexClear.html (שים לב שמיקום הקובץ חייב להיות נכון ביחס ל־template_folder)
    """
    try:
        return render_template("indexClear.html")
    except Exception as e:
        logging.exception("טעות בטעינת התבנית indexClear.html")
        return "<h3>Error loading index page. Check indexClear.html location.</h3>", 500


@app.route("/live_path_feed")
def live_path_feed():
    """
    החזר MJPEG stream שמתקבל מתוך generate_live_path_frames()
    """
    try:
        return Response(generate_live_path_frames(),
                        mimetype="multipart/x-mixed-replace; boundary=frame")
    except Exception:
        logging.exception("שגיאה ביצירת live_path_feed")
        return "Internal Server Error", 500


def _parse_coord(value):
    """נסה להמיר ערך למספר ממשי; החזרה None אם לא תקין"""
    if value is None:
        return None
    try:
        # לקבל גם סטרינגים "0.5" או מספרים
        if isinstance(value, str):
            value = value.strip()
        f = float(value)
        return f
    except Exception:
        return None


@app.route("/set_target", methods=["POST"])
def set_target():
    """
    קבלת יעד דרך JSON:
    {"x": 0.6, "y": 0.4} -> normalized (0..1)
    או {"x": 320, "y": 200} -> פיקסלים
    מחזיר JSON status.
    """
    global current_target_position
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"ok": False, "error": "missing json body"}), 400

    x_raw = data.get("x")
    y_raw = data.get("y")
    x = _parse_coord(x_raw)
    y = _parse_coord(y_raw)

    if x is None or y is None:
        return jsonify({"ok": False, "error": "invalid x/y"}), 400

    try:
        ok = set_target_point(x, y)
    except Exception:
        # set_target_point צריך להחזיר True/False, אך אם היא זורקת - נתפוס את זה
        logging.exception("set_target_point() גרמה לחריגה")
        return jsonify({"ok": False, "error": "exception in set_target_point"}), 500

    # עדכן מצב נוכחי לשימוש ב־/robot_state
    current_target_position = {"x": x, "y": y}
    return jsonify({"ok": True, "target": current_target_position})


@app.route("/clear_target", methods=["POST", "GET"])
def clear_target_route():
    """
    מנקה את היעד — מגדיר target ל־None דרך קריאה לפונקציה בקובץ ה־planner (אם קיימת).
    כאן פשוט מעדכן את משתנה המצב המקומי; אם יש בפונקציית planner גם clear_target כדאי לקרוא לה.
    """
    global current_target_position
    # נסה לקרוא לפונקציה clear_target אם קיימת
    try:
        from pc_server.realtime_path_planner import clear_target as _ct  # optional
    except Exception:
        try:
            from realtime_path_planner import clear_target as _ct
        except Exception:
            _ct = None

    if _ct:
        try:
            _ct()
        except Exception:
            logging.exception("clear_target internal raised exception")

    current_target_position = None
    return jsonify({"ok": True})


@app.route("/angle_error")
def get_angle_error():
    try:
        return jsonify({"angle_error": float(current_angle_error)})
    except Exception:
        return jsonify({"angle_error": None}), 200


@app.route("/robot_state")
def robot_state():
    """
    מחזיר את מצב הרובוט: x,y (נורמליזציה 0..1 כפי שמחזירה get_robot_position),
    זווית, טעות בזווית, ומיקום יעד נוכחי.
    """
    try:
        robot_data, _frame = get_robot_position()
    except Exception:
        logging.exception("שגיאה בקבלת robot_position")
        return jsonify({"status": "error", "error": "failed to get robot position"}), 500

    if not robot_data or robot_data.get("x") is None:
        return jsonify({"status": "no robot"}), 200

    return jsonify({
        "status": "ok",
        "x": robot_data.get("x"),
        "y": robot_data.get("y"),
        "angle": robot_data.get("angle"),
        "angle_diff": current_angle_error,
        "target": current_target_position
    })


if __name__ == "__main__":
    host = "0.0.0.0"
    port = int(os.environ.get("PORT", 5000))
    logging.info(f"Starting control_center on http://{host}:{port}")
    # debug=False על מנת למנוע use_reloader שיכול להכפיל imports
    app.run(host=host, port=port, debug=False, use_reloader=False)
