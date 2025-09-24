import cv2
import json
from overhead_camera import get_robot_position
from dynamic_path_planner import plan_dynamic_path
import numpy as np

def compute_angle_error(robot_pos, robot_yaw_deg, next_path_point):
    dx = next_path_point[0] - robot_pos[0]
    dy = next_path_point[1] - robot_pos[1]
    path_angle_deg = np.degrees(np.arctan2(dy, dx))
    angle_error = path_angle_deg - robot_yaw_deg
    angle_error = (angle_error + 180) % 360 - 180
    return angle_error

# Load Obstacles
with open("assets/photos/obstacles_yolo.json", "r") as f:
    obstacles = json.load(f)["obstacles"]

target_point = None
current_angle_error = 0

def set_target_point(x, y):
    global target_point
    target_point = (x, y)
    print(f"Target set to: {target_point}")

def generate_live_path_frames():
    global current_angle_error

    while True:
        robot_data, frame = get_robot_position()
        if frame is None:
            continue

        # ציור מיקום הרובוט
        if robot_data["x"] is not None:
            robot_px = int(robot_data["x"] * frame.shape[1])
            robot_py = int(robot_data["y"] * frame.shape[0])
            robot_pos = (robot_px, robot_py)

            cv2.circle(frame, robot_pos, 6, (0, 255, 0), -1)
            cv2.putText(frame, "Robot", (robot_px - 20, robot_py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # ציור מכשולים
        for obs in obstacles:
            if "x1" in obs:  # obstacles_detections
                x1, y1, x2, y2 = obs["x1"], obs["y1"], obs["x2"], obs["y2"]
            else:  # obstacles_yolo.json (normalized)
                x1 = int(obs["x"] * frame.shape[1])
                y1 = int(obs["y"] * frame.shape[0])
                x2 = int((obs["x"] + obs["width"]) * frame.shape[1])
                y2 = int((obs["y"] + obs["height"]) * frame.shape[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # ציור מסלול אם יש יעד
        path = []
        if target_point is not None and robot_data["x"] is not None:
            robot_px = int(robot_data["x"] * frame.shape[1])
            robot_py = int(robot_data["y"] * frame.shape[0])
            robot_pos = (robot_px, robot_py)

            path = plan_dynamic_path(robot_pos, target_point, frame.shape)
            for i in range(1, len(path)):
                cv2.line(frame, path[i-1], path[i], (0, 0, 255), 2)
            cv2.circle(frame, target_point, 6, (255, 0, 0), -1)

        # חישוב Angle Error
        if robot_data["x"] is not None and len(path) >= 2:
            next_point = path[1]
            angle_error = compute_angle_error(
                (robot_px, robot_py), robot_data["angle"], next_point
            )
            current_angle_error = angle_error
            cv2.putText(frame, f"Angle Error: {angle_error:.1f}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # שידור פריים
        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
