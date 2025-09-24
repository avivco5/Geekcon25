import cv2

def get_camera_frame(cap):
    ret, frame = cap.read()
    if not ret:
        return None
    frame = cv2.flip(frame, 1)  # הפיכה כדי שיהיה טבעי
    return frame
