"""
train_emotion_model.py
-----------------------
Trains a CNN on the FER-2013 dataset to classify 7 emotions:
Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.

BEFORE RUNNING:
1. Download the FER-2013 dataset from Kaggle:
   https://www.kaggle.com/datasets/msambare/fer2013
2. Unzip it. You should get a folder structure like:

   dataset/
       train/
           angry/
           disgust/
           fear/
           happy/
           neutral/
           sad/
           surprise/
       test/
           angry/
           disgust/
           fear/
           happy/
           neutral/
           sad/
           surprise/

3. Place this "dataset" folder in the same directory as this script
   (or update TRAIN_DIR / TEST_DIR below to point to it).

Run with:
    python train_emotion_model.py

Output:
    emotion_model.h5   -> the trained model, used by realtime_emotion_detection.py
    training_history.png -> accuracy/loss plots
"""

import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
IMG_SIZE = 48          # FER-2013 images are 48x48 grayscale
BATCH_SIZE = 64
EPOCHS = 30
NUM_CLASSES = 7
MODEL_SAVE_PATH = "emotion_model.h5"

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# ---------------------------------------------------------------------
# 2. DATA LOADING & AUGMENTATION
# ---------------------------------------------------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

print("Class indices:", train_generator.class_indices)
# ---------------------------------------------------------------------
# 2b. CLASS WEIGHTS (fixes FER-2013's class imbalance, e.g. Happy/Neutral
# having far more images than Disgust/Fear/Angry)
# ---------------------------------------------------------------------
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes,
)
class_weight_dict = dict(enumerate(class_weights_array))
print("Class weights (higher = rarer class, weighted more heavily):", class_weight_dict)

# ---------------------------------------------------------------------
# 3. CNN MODEL ARCHITECTURE
# ---------------------------------------------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ---------------------------------------------------------------------
# 4. CALLBACKS
# ---------------------------------------------------------------------
early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)

# ---------------------------------------------------------------------
# 5. TRAINING
# ---------------------------------------------------------------------
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    callbacks=[early_stop, checkpoint],
    class_weight=class_weight_dict,
)

# Final save (in case checkpoint wasn't triggered on the last epoch)
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved to {MODEL_SAVE_PATH}")

# ---------------------------------------------------------------------
# 6. PLOT TRAINING RESULTS
# ---------------------------------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_history.png")
print("Training plots saved to training_history.png")