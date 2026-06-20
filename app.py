"""
Face Mask Detection - Flask Web App
=====================================
Allows uploading an image and detecting masks via browser.

Usage:
    python app.py
Then open: http://localhost:5000
"""

import flask # type: ignore
import numpy as np # type: ignore
import cv2 # type: ignore
import base64
import tensorflow.keras.models # type: ignore

app = flask.Flask(__name__)

MODEL_PATH   = "model/mask_detector.keras"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE     = 100
CATEGORIES   = ["With Mask", "Without Mask"]

# Load once at startup
print("Loading model...")
model        = tensorflow.keras.models.load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
print("Model ready.")


def detect_masks_in_image(img_array):
    """Run detection and draw boxes. Returns annotated image + result list."""
    gray  = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))

    results = []
    for (x, y, w, h) in faces:
        pad = 10
        x1 = max(0, x-pad); y1 = max(0, y-pad)
        x2 = min(img_array.shape[1], x+w+pad)
        y2 = min(img_array.shape[0], y+h+pad)

        face_roi = img_array[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        face_rs  = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE)).astype("float32") / 255.0
        preds    = model.predict(np.expand_dims(face_rs, 0), verbose=0)[0]
        idx      = np.argmax(preds)
        label    = CATEGORIES[idx]
        conf     = float(preds[idx])

        color = (0, 200, 0) if label == "With Mask" else (0, 0, 220)
        cv2.rectangle(img_array, (x1, y1), (x2, y2), color, 2)
        text = f"{label}: {conf*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_array, (x1, y1 - th - 12), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img_array, text, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        results.append({"label": label, "confidence": round(conf * 100, 1)})

    return img_array, results


@app.route("/")
def index():
    return flask.render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in flask.request.files:
        return flask.jsonify({"error": "No image uploaded"}), 400

    file   = flask.request.files["image"]
    npimg  = np.frombuffer(file.read(), np.uint8)
    img    = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        return flask.jsonify({"error": "Could not decode image"}), 400

    # Resize if too large
    h, w = img.shape[:2]
    if max(h, w) > 1200:
        scale = 1200 / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)))

    annotated, results = detect_masks_in_image(img.copy())

    # Encode annotated image to base64
    _, buffer  = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_b64    = base64.b64encode(buffer).decode("utf-8")

    summary = {
        "total"    : len(results),
        "masked"   : sum(1 for r in results if r["label"] == "With Mask"),
        "unmasked" : sum(1 for r in results if r["label"] == "Without Mask"),
    }

    return flask.jsonify({
        "image"   : f"data:image/jpeg;base64,{img_b64}",
        "results" : results,
        "summary" : summary
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
