import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hand_detector = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6)

def calculate_angle(p1, p2):
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    return abs(angle_deg)  # 0° או 180° נחשבים אופקי

def detect_hand_gesture(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(rgb_frame)

    gestures = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # נקודות עזר
            wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
            index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
            middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
            ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
            ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
            pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
            pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
            pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]

            # גובה היד לצורך התאמות פרופורציונליות
            hand_height = abs(middle_tip.y - wrist.y)
            closed_threshold = hand_height * 0.08  # אגרוף סגור מאוד (מפית)
            open_threshold = hand_height * 0.3     # פתיחה (פלפל)

            # מחווה של מלח: OK (אגודל ואצבע נוגעים)
            thumb_index_dist = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
            if thumb_index_dist < 0.03:
                gestures.append("request_salt")

            # מחווה של מפית: אגרוף סגור הדוק (כל האצבעות מקופלות)
            index_closed = abs(index_tip.y - index_pip.y) < closed_threshold
            middle_closed = abs(middle_tip.y - middle_pip.y) < closed_threshold
            ring_closed = abs(ring_tip.y - ring_pip.y) < closed_threshold
            pinky_closed = abs(pinky_tip.y - pinky_pip.y) < closed_threshold

            if index_closed and middle_closed and ring_closed and pinky_closed:
                gestures.append("request_napkin")

            # מחווה של פלפל: יד פתוחה אופקית (מבוסס זווית)
            index_open = index_tip.y < index_pip.y - open_threshold
            middle_open = middle_tip.y < middle_pip.y - open_threshold
            ring_open = ring_tip.y < ring_pip.y - open_threshold
            pinky_open = pinky_tip.y < pinky_pip.y - open_threshold

            angle_index = calculate_angle(wrist, index_mcp)
            angle_pinky = calculate_angle(wrist, pinky_mcp)

            if index_open and middle_open and ring_open and pinky_open:
                if angle_index < 20 and angle_pinky < 20:
                    gestures.append("request_pepper")

    return gestures


"""
import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hand_detector = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6)

def detect_hand_gesture(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(rgb_frame)

    gestures = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]

            fingers_status = []

            for finger_name, tip_id, pip_id in [
                ("thumb", mp_hands.HandLandmark.THUMB_TIP, mp_hands.HandLandmark.THUMB_IP),
                ("index", mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP),
                ("middle", mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
                ("ring", mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP),
                ("pinky", mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP),
            ]:
                tip = hand_landmarks.landmark[tip_id]
                pip = hand_landmarks.landmark[pip_id]
                # נחשב את גובה היד לצורך סף דינמי
                hand_height = abs(hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y - wrist.y)
                closed_threshold = hand_height * 0.08  # אגרוף סגור
                open_threshold = hand_height * 0.25    # אצבע פרושה

                if abs(tip.y - pip.y) < closed_threshold:
                    fingers_status.append("closed")
                elif tip.y < pip.y - open_threshold:
                    fingers_status.append("open")
                else:
                    fingers_status.append("half")

            # מחווה של מפית (אגרוף קמוץ)
            if all(status == "closed" for status in fingers_status):
                gestures.append("request_napkin")

            # מחווה של פלפל (כף יד פתוחה)
            if all(status == "open" for status in fingers_status):
                gestures.append("request_pepper")

    return gestures


"""