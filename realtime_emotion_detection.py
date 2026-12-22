
"""
realtime_emotion_detection.py
------------------------------
Loads the trained CNN (emotion_model.h5) and runs real-time emotion
detection on your webcam feed using OpenCV's Haar Cascade for face
detection.

BEFORE RUNNING:
- Make sure emotion_model.h5 (produced by train_emotion_model.py)
  is in the same folder as this script.

Run with:
    python realtime_emotion_detection.py

Press 'q' to quit the webcam window.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
MODEL_PATH = "emotion_model.h5"
IMG_SIZE = 48
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Colors for each emotion label (BGR) — purely cosmetic
EMOTION_COLORS = {
    "Angry": (0, 0, 255),
    "Disgust": (0, 128, 0),
    "Fear": (128, 0, 128),
    "Happy": (0, 255, 255),
    "Neutral": (200, 200, 200),
    "Sad": (255, 0, 0),
    "Surprise": (0, 165, 255),
}

# ---------------------------------------------------------------------
# 2. LOAD MODEL AND FACE DETECTOR
# ---------------------------------------------------------------------
print("Loading emotion recognition model...")
model = load_model(MODEL_PATH)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------------------------------------------------------------
# 3. START WEBCAM
# ---------------------------------------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot open webcam. Check that it's connected and not used by another app.")

print("Starting webcam feed. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        face_roi = gray[y:y + h, x:x + w]

        # Preprocess to match training input: 48x48 grayscale, normalized
        face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
        face_normalized = face_resized / 255.0
        face_input = face_normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        # Predict emotion
        predictions = model.predict(face_input, verbose=0)[0]
        emotion_index = np.argmax(predictions)
        emotion_label = EMOTION_LABELS[emotion_index]
        confidence = predictions[emotion_index] * 100

        color = EMOTION_COLORS.get(emotion_label, (255, 255, 255))

        # Draw bounding box and label
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label_text = f"{emotion_label} ({confidence:.1f}%)"
        cv2.putText(
            frame, label_text, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

    cv2.imshow("Real-Time Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
