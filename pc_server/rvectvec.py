#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
live_aruco_orient_full.py
-------------------------
וידאו לייב מהמצלמה + זיהוי ArUco + הטלת כל התמונה (לא חיתוך ROI) לתצוגה עילית ע"פ הומוגרפיה.
- חלון "camera" מציג את המקור עם TL/TR/BR/BL וחץ כיוון (TL→TR).
- חלון "rectified_full" מציג את כל הפריים לאחר שינוי האוריינטציה (warpPerspective על כל התמונה),
  עם גודל שמתאים לבאונדים של התמונה לאחר ההטלה (כולל תיקון היסט).
- תומך ב-OpenCV ArUco API ישן/חדש.

CLI:
  python live_aruco_orient_full.py --cam 0 --size 700 --dict 4X4_50
"""

import cv2
import numpy as np
import argparse
import time
import sys
import os

# ---------- ArUco helpers ----------

def get_aruco_detector(dict_name: str):
    try:
        import cv2.aruco as aruco
    except Exception:
        print("ERROR: התקנת OpenCV ללא מודול aruco. התקן opencv-contrib-python.", file=sys.stderr)
        sys.exit(1)

    dict_map = {
        "4X4_50":  aruco.DICT_4X4_50,
        "4X4_100": aruco.DICT_4X4_100,
        "5X5_50":  aruco.DICT_5X5_50,
        "6X6_50":  aruco.DICT_6X6_50,
        "7X7_50":  aruco.DICT_7X7_50,
        "APRILTAG_36h11": getattr(aruco, "DICT_APRILTAG_36h11", aruco.DICT_4X4_50)
    }
    if dict_name not in dict_map:
        print(f"WARNING: dict '{dict_name}' לא נתמך, עובר ל-4X4_50")
        dict_name = "4X4_50"

    aruco_dict = aruco.getPredefinedDictionary(dict_map[dict_name])

    # פרמטרים/דטקטור – תמיכה גם ב-API חדש
    ctor = getattr(aruco, "DetectorParameters", None)
    params = ctor() if callable(ctor) else aruco.DetectorParameters_create()
    det_cls = getattr(aruco, "ArucoDetector", None)
    detector = det_cls(aruco_dict, params) if callable(det_cls) else None

    return aruco, aruco_dict, detector, params


def detect_markers(img_bgr, aruco, aruco_dict, detector, params):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if detector is not None and hasattr(detector, "detectMarkers"):
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=params)
    return corners, ids


def choose_largest_marker(corners):
    if not corners:
        return None
    def area_of(c):
        c = np.array(c).reshape(-1, 2).astype(np.float32)
        x = c[:, 0]; y = c[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    idx = int(np.argmax([area_of(c) for c in corners]))
    return np.array(corners[idx]).reshape(-1, 2).astype(np.float32)  # (4,2)


def order_corners_tl_tr_br_bl(pts4):
    """
    סדר קנוני TL,TR,BR,BL לפי sum/diff.
    """
    assert pts4.shape == (4, 2)
    s = pts4.sum(axis=1)
    d = (pts4[:, 0] - pts4[:, 1])
    tl = pts4[np.argmin(s)]
    br = pts4[np.argmax(s)]
    tr = pts4[np.argmin(d)]
    bl = pts4[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def draw_marker_overlay(img_bgr, pts4, color=(0, 255, 0)):
    p = order_corners_tl_tr_br_bl(pts4).astype(int)
    cv2.polylines(img_bgr, [p.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
    labels = ["TL", "TR", "BR", "BL"]
    for i, (x, y) in enumerate(p):
        cv2.circle(img_bgr, (x, y), 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img_bgr, labels[i], (x+5, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    # חץ כיוון TL→TR (ציר X של המרקר)
    cv2.arrowedLine(img_bgr, tuple(p[0]), tuple(p[1]), (255, 0, 0), 2, tipLength=0.25)


def compute_homography_to_square(marker_pts, size=600):
    """
    הומוגרפיה שממפה את 4 פינות המרקר לסקוויר יעד בגודל size×size.
    """
    src = order_corners_tl_tr_br_bl(marker_pts)
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return H


def warp_full_image(img_bgr, H, border_value=(0,0,0)):
    """
    מטיל את כל התמונה בעזרת H, בלי לחתוך ל-ROI:
    - מחשב את נקודות הפינה של התמונה לאחר הטרנספורמציה.
    - מזיז (translation) כך שכל התמונה תיכנס לפריים חיובי.
    - קובע גודל יעד שמתאים לבאונדים החדשים.
    """
    h, w = img_bgr.shape[:2]
    # פינות המקור
    corners = np.array([
        [0, 0],
        [w-1, 0],
        [w-1, h-1],
        [0, h-1]
    ], dtype=np.float32).reshape(-1,1,2)

    # המרת פינות ע"י H
    warped_corners = cv2.perspectiveTransform(corners, H).reshape(-1,2)
    min_xy = warped_corners.min(axis=0)
    max_xy = warped_corners.max(axis=0)

    # תיקון היסט כדי שמינימום יהיה 0,0
    tx, ty = -min_xy[0], -min_xy[1]
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=np.float64)
    H_full = T @ H

    out_w = int(np.ceil(max_xy[0] - min_xy[0]))
    out_h = int(np.ceil(max_xy[1] - min_xy[1]))
    out_w = max(out_w, 1)
    out_h = max(out_h, 1)

    rectified_full = cv2.warpPerspective(
        img_bgr, H_full, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value
    )
    return rectified_full, H_full, (out_w, out_h)

# ---------- Camera open helper ----------

def open_camera(cam_index: int, backend: str = "auto"):
    """
    מנסה לפתוח מצלמה. ב-Windows ננסה DSHOW ואז MSMF (או להפך).
    """
    if os.name == "nt":
        order = ["dshow", "msmf"] if backend.lower() in ("auto", "dshow") else ["msmf", "dshow"]
        for b in order:
            cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW if b == "dshow" else cv2.CAP_MSMF)
            if cap and cap.isOpened():
                print(f"[Camera] opened index={cam_index} backend={b}")
                return cap
            try: cap.release()
            except Exception: pass
        return None
    else:
        cap = cv2.VideoCapture(cam_index)
        if cap and cap.isOpened():
            print(f"[Camera] opened index={cam_index}")
            return cap
        return None

# ---------- Main loop ----------

def main():
    ap = argparse.ArgumentParser(description="Live ArUco orientation (warp full frame)")
    ap.add_argument("--cam", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--backend", type=str, default="auto", help="windows: auto|dshow|msmf")
    ap.add_argument("--size", type=int, default=100, help="marker target square size that sets scale")
    ap.add_argument("--dict", type=str, default="4X4_50",
                    help="ArUco dict: 4X4_50,4X4_100,5X5_50,6X6_50,7X7_50,APRILTAG_36h11")
    args = ap.parse_args()

    aruco, aruco_dict, detector, params = get_aruco_detector(args.dict)

    cap = open_camera(args.cam, args.backend)
    if not cap or not cap.isOpened():
        print(f"ERROR: לא ניתן לפתוח מצלמה {args.cam}", file=sys.stderr)
        sys.exit(1)

    prev_t = time.time()
    fps = 0.0

    print("Running… לחץ q כדי לצאת.")
    last_H = None  # אופציונלי: לשימור אוריינטציה אחרונה כשמאבדים מרקר

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            cv2.waitKey(10)
            continue

        # זיהוי
        corners, ids = detect_markers(frame, aruco, aruco_dict, detector, params)

        vis = frame.copy()
        rectified_full = None

        if ids is not None and len(ids) > 0:
            pts = choose_largest_marker(corners)
            if pts is not None:
                draw_marker_overlay(vis, pts)
                # H ממפה את המרקר לריבוע יעד בגודל args.size (זה קובע את קנה המידה)
                H = compute_homography_to_square(pts, size=args.size)
                last_H = H.copy()
                # הטלת כל התמונה (כולה) לאוריינטציה של המרקר
                rectified_full, H_full, out_sz = warp_full_image(frame, H, border_value=(0,0,0))
                cv2.putText(vis, "ArUco detected", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "Detection error", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(vis, "No ArUco", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            # אופציונלי: אם אין מרקר כרגע אבל יש H אחרון – אפשר להמשיך להציג אוריינטציה אחרונה
            # אם לא רוצים – השאר כ-None כדי להציג מסך שחור בחלון rectified_full
            # if last_H is not None:
            #     rectified_full, _, _ = warp_full_image(frame, last_H, border_value=(0,0,0))

        # FPS
        now = time.time()
        dt = max(1e-6, now - prev_t)
        fps = 0.9 * fps + 0.1 * (1.0 / dt)
        prev_t = now
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # תצוגה
        cv2.imshow("camera", vis)
        if rectified_full is not None:
            cv2.imshow("rectified_full", rectified_full)
        else:
            # אם אין מרקר – הצג חלון ריק שחור בגודל יחסי למסך (שומר שם החלון)
            blank = np.zeros((min(800, frame.shape[0]), min(1200, frame.shape[1]), 3), dtype=np.uint8)
            cv2.putText(blank, "No ArUco", (20, blank.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("rectified_full", blank)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break

    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
