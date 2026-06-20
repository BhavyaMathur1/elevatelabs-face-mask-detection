"""
Face Mask Detection - Real-Time Webcam Detection with Alert System
===================================================================
Requires: trained model at model/mask_detector.keras

Usage:
    python detect_realtime.py

Controls:
    Q  -> Quit
    S  -> Save screenshot
"""

import cv2 # type: ignore
import numpy as np
import tensorflow.keras.models # type: ignore
import time
import os
import winsound  # Windows only — comment out on Linux/Mac and use playsound or beep

# ─── CONFIG ──────────────────────────────────────────────
MODEL_PATH     = "model/mask_detector.keras"
CASCADE_PATH   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE       = 100
CATEGORIES     = ["With Mask", "Without Mask"]
ALERT_COOLDOWN = 3     # seconds between beep alerts
CONF_THRESHOLD = 0.70  # minimum confidence to show label

# Colors (BGR)
COLOR_MASK    = (0, 200, 0)    # green
COLOR_NO_MASK = (0, 0, 220)    # red
COLOR_LOW     = (0, 165, 255)  # orange (low confidence)

os.makedirs("screenshots", exist_ok=True)


def play_alert():
    """Beep alert for no-mask detection. Windows only."""
    try:
        winsound.Beep(1000, 400)
    except Exception:
        print("\a", end="", flush=True)  # terminal bell on Linux/Mac


def preprocess_face(face_img):
    face = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype("float32") / 255.0
    return np.expand_dims(face, axis=0)


def draw_overlay(frame, label, confidence, x, y, w, h):
    color = COLOR_MASK if label == "With Mask" else COLOR_NO_MASK
    if confidence < CONF_THRESHOLD:
        color = COLOR_LOW

    # Bounding box
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    # Label background
    label_text = f"{label}: {confidence*100:.1f}%"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - th - 14), (x + tw + 6, y), color, -1)
    cv2.putText(frame, label_text, (x+3, y-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame


def draw_hud(frame, stats, fps):
    h, w = frame.shape[:2]

    # Semi-transparent HUD bar at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    hud = (f"FPS: {fps:.1f}   |   "
           f"Faces: {stats['total']}   |   "
           f"With Mask: {stats['masked']}   |   "
           f"No Mask: {stats['unmasked']}")
    cv2.putText(frame, hud, (10, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Alert bar
    if stats["alert"]:
        cv2.rectangle(frame, (0, h-45), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "⚠  ALERT: Person detected WITHOUT mask!",
                    (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Controls hint
    cv2.putText(frame, "Q: Quit  |  S: Screenshot",
                (w - 230, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return frame


def run_detection():
    print("Loading model...")
    model = tensorflow.keras.models.load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Detection running. Press Q to quit, S to save screenshot.")

    last_alert_time = 0
    fps_counter, fps_time = 0, time.time()
    fps = 0.0
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        stats = {"total": len(faces), "masked": 0, "unmasked": 0, "alert": False}

        for (x, y, w, h) in faces:
            # Add padding around face ROI
            pad = 10
            x1 = max(0, x - pad); y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            processed = preprocess_face(face_roi)
            preds = model.predict(processed, verbose=0)[0]
            class_idx = np.argmax(preds)
            confidence = preds[class_idx]
            label = CATEGORIES[class_idx]

            if label == "With Mask":
                stats["masked"] += 1
            else:
                stats["unmasked"] += 1
                stats["alert"] = True

            frame = draw_overlay(frame, label, confidence, x1, y1,
                                 x2 - x1, y2 - y1)

        # Alert beep
        if stats["alert"] and (time.time() - last_alert_time > ALERT_COOLDOWN):
            play_alert()
            last_alert_time = time.time()

        # FPS calc
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps = fps_counter / (time.time() - fps_time)
            fps_counter = 0
            fps_time = time.time()

        frame = draw_hud(frame, stats, fps)
        cv2.imshow("Face Mask Detector - Live", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            screenshot_count += 1
            path = f"screenshots/screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(path, frame)
            print(f"Screenshot saved: {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")


if __name__ == "__main__":
    run_detection()
