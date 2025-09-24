import cv2
import cv2.aruco as aruco
import numpy as np
import threading
import socket
import json

# פתיחת מצלמת USB
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # DirectShow (נפוץ ב-Windows)


last_frame = None
last_robot_position = {"x": None, "y": None, "angle": None, "tvec": None, "rvec": None}

def get_robot_position():
    global last_robot_position, last_frame
    return last_robot_position, last_frame

# הגדרת ArUco Dictionary
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
try:
    parameters = aruco.DetectorParameters_create()  # Older versions
except AttributeError:
    parameters = aruco.DetectorParameters()         # Newer versions

# Camera Calibration — placeholder values! יש להחליף בערכים אמיתיים
camera_matrix = np.array([[800, 0, 320],
                          [0, 800, 240],
                          [0,   0,   1]], dtype=float)
dist_coeffs = np.zeros((5, 1))  # ללא עיוות עדשה לצורך דוגמה

# הגדרות שידור מיקום לסימולטור
SIM_IP = '172.24.73.24'
SIM_PORT = 7000
sim_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_sim_position():
    if last_robot_position["x"] is not None:
        pos_data = {
            "x": last_robot_position["x"],
            "y": last_robot_position["y"],
            "angle": last_robot_position["angle"]
        }
        sim_sock.sendto(json.dumps(pos_data).encode(), (SIM_IP, SIM_PORT))

def detect_robot_aruco_pose(frame):
    global last_frame, last_robot_position

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    if ids is not None:
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, 0.05, camera_matrix, dist_coeffs)
        for i in range(len(ids)):
            # נניח שזה הרובוט (או לבדוק לפי ID אם תרצה)
            if hasattr(aruco, 'drawAxis'):
                aruco.drawAxis(frame, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], 0.03)
            else:
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], 0.03)

            aruco.drawDetectedMarkers(frame, corners)

            # חישוב מרכז
            c = corners[i][0]
            center = c.mean(axis=0).astype(int)

            # חישוב זווית Yaw מתוך rvec
            rotation_matrix, _ = cv2.Rodrigues(rvecs[i])
            yaw_rad = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
            yaw_deg = np.degrees(yaw_rad)

            # עדכון מיקום אחרון
            last_robot_position["x"] = center[0] / frame.shape[1]
            last_robot_position["y"] = center[1] / frame.shape[0]
            last_robot_position["angle"] = yaw_deg
            last_robot_position["tvec"] = tvecs[i][0].tolist()
            last_robot_position["rvec"] = rvecs[i][0].tolist()

    # בכל מקרה נעדכן את הפריים האחרון (גם אם לא מצא ArUco)
    last_frame = frame.copy()
    send_sim_position()

def generate_overhead_frames():
    while True:
        success, frame = camera.read()
        if not success:
            continue

        detect_robot_aruco_pose(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def camera_loop():
    while True:
        success, frame = camera.read()
        if not success:
            continue
        detect_robot_aruco_pose(frame)

# Start camera loop in background
threading.Thread(target=camera_loop, daemon=True).start()
