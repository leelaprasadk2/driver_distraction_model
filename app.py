from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import cv2
from collections import Counter
import os
import gdown

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

app = Flask(__name__)

CORS(
    app,
    resources={r"/*": {"origins": "*"}}
)

# ================= MODEL =================

MODEL_FILE = "driver_distraction_model.h5"
model = None


def get_model():
    global model

    if model is None:

        print("Loading model...")

        if not os.path.exists(MODEL_FILE):
            print("Downloading model...")

            gdown.download(
                "https://drive.google.com/uc?id=1NR0Rw-vaD-7Tf-fEV4_o-AVfMQNupZ33",
                MODEL_FILE,
                quiet=False
            )

        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            MaxPooling2D(2, 2),

            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),

            Flatten(),
            Dense(128, activation='relu'),
            Dense(10, activation='softmax')
        ])

        model.load_weights(MODEL_FILE)

        print("✅ Model loaded successfully")

    return model


# ================= IMAGE PREDICTION =================

def predict_image(img):

    model = get_model()

    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)

    class_id = np.argmax(pred)

    if class_id == 0:
        return "Safe Driving"

    return "Distracted"


# ================= VIDEO PREDICTION =================

def predict_video(video_path):

    model = get_model()

    cap = cv2.VideoCapture(video_path)

    predictions = []
    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % 5 != 0:
            frame_count += 1
            continue

        img = cv2.resize(frame, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        pred = model.predict(img, verbose=0)

        class_id = np.argmax(pred)

        if class_id == 0:
            predictions.append("Safe")
        else:
            predictions.append("Distracted")

        frame_count += 1

    cap.release()

    if not predictions:
        return "Unable to process video"

    final = Counter(predictions).most_common(1)[0][0]

    if final == "Safe":
        return "Safe Driving"

    return "Distracted"


# ================= ROUTES =================

@app.route("/")
def home():
    return jsonify({
        "status": "running"
    })


@app.route("/predict-image", methods=["POST"])
def image_route():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    img = Image.open(file).convert("RGB")

    result = predict_image(img)

    return jsonify({
        "prediction": result
    })


@app.route("/predict-video", methods=["POST"])
def video_route():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    path = "temp.mp4"

    file.save(path)

    try:
        result = predict_video(path)

    finally:
        if os.path.exists(path):
            os.remove(path)

    return jsonify({
        "prediction": result
    })


# ================= RUN =================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )