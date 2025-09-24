# Face Detection Logic Here
import cv2
import mediapipe as mp

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# אתחול ה־Face Detector פעם אחת
face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.6)

def detect_faces(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb_frame)

    face_locations = []

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, _ = frame.shape
            bbox = (
                int(bboxC.xmin * iw),
                int(bboxC.ymin * ih),
                int(bboxC.width * iw),
                int(bboxC.height * ih)
            )
            # נצייר ריבוע סביב הפנים
            mp_drawing.draw_detection(frame, detection)

            # נוסיף את המיקום לרשימה
            face_locations.append({
                "bbox": bbox,
                "score": detection.score[0]
            })

    return face_locations
