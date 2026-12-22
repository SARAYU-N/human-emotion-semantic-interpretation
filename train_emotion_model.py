"""
train_emotion_model.py  (cnn2)
-------------------------------
Trains a CNN on the Roboflow-exported emotion dataset to classify 7 emotions:
Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

Class imbalance is handled by pre-balancing the TRAIN set via image
duplication + augmentation (see balance_train_data.py), NOT by
sklearn's compute_class_weight().

BEFORE RUNNING THIS SCRIPT:
    1. Run balance_train_data.py once to create dataset2/train_balanced
    2. Then run this script

Expected folder structure (relative to this script):
    dataset2/
        train_balanced/  <7 class subfolders, created by balance_train_data.py>
        valid/           <7 class subfolders, untouched original data>
        test/            <7 class subfolders, untouched original data>

Run with:
    python train_emotion_model.py

Output:
    emotion_model.h5      -> the trained model, used by realtime_emotion_detection.py
    training_history.png  -> accuracy/loss plots
"""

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
# NOTE: TRAIN_DIR now points at the pre-balanced folder, not the raw one.
TRAIN_DIR = "dataset2/train_balanced"
VALID_DIR = "dataset2/valid"
TEST_DIR = "dataset2/test"

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 35
NUM_CLASSES = 7
MODEL_SAVE_PATH = "emotion_model.h5"

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# ---------------------------------------------------------------------
# 2. DATA LOADING & AUGMENTATION
# ---------------------------------------------------------------------
# Light augmentation is still applied on top of train_balanced at
# training time too -- this is normal and helps generalization further.
# It's separate from the one-time duplication that balanced the class
# counts in balance_train_data.py.
# Valid/test just get rescaled -- no augmentation, because they're
# meant to reflect real, unaltered performance.
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
)

valid_datagen = ImageDataGenerator(rescale=1.0 / 255)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
)

valid_generator = valid_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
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
# 5. TRAINING (validated against VALID set, never TEST)
# ---------------------------------------------------------------------
# NOTE: no class_weight argument here anymore -- the dataset itself
# is already balanced via duplication/augmentation, so every class
# contributes equally to the loss without needing to be re-weighted.
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=valid_generator,
    callbacks=[early_stop, checkpoint],
)

# Final save (in case checkpoint wasn't triggered on the last epoch)
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved to {MODEL_SAVE_PATH}")

# ---------------------------------------------------------------------
# 6. FINAL EVALUATION ON TEST SET (touched only once, here, at the end)
# ---------------------------------------------------------------------
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"\nFinal TEST accuracy: {test_accuracy:.4f}")
print(f"Final TEST loss: {test_loss:.4f}")

# ---------------------------------------------------------------------
# 7. PLOT TRAINING RESULTS
# ---------------------------------------------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Valid Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Valid Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_history.png")
print("Training plots saved to training_history.png")
