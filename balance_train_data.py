

"""
balance_train_data.py
----------------------
Balances the TRAIN split of the emotion dataset by duplicating images
from under-represented classes (Disgust, Fear, Angry, etc.) using
augmentation, instead of using sklearn's compute_class_weight().
 
IMPORTANT: only the TRAIN folder is balanced. valid/ and test/ must
stay exactly as they are, so evaluation reflects real-world performance.
 
Expected input:
    dataset2/train/<7 class subfolders>
 
Output:
    dataset2/train_balanced/<7 class subfolders>
    -> use this folder in train_emotion_model.py instead of dataset2/train
 
Run once, before training:
    python balance_train_data.py
"""
 
import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
 
# ----------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------
TRAIN_DIR = "dataset2/train"
OUTPUT_DIR = "dataset2/train_balanced"
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
 
# Same style of augmentation used in training (kept mild since faces
# are sensitive to distortion — big rotations/shears can make an
# expression look like a different emotion)
augmentor = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
)
 
# ----------------------------------------------------------------------
# 2. HELPERS
# ----------------------------------------------------------------------
def list_images(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTENSIONS)
    ]
 
 
def copy_original_images(src_folder, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    for img_path in list_images(src_folder):
        img = cv2.imread(img_path)
        if img is None:
            continue
        fname = os.path.basename(img_path)
        cv2.imwrite(os.path.join(dst_folder, fname), img)
 
 
def augment_and_save(img_path, save_dir, prefix, n_augmented):
    img = cv2.imread(img_path)
    if img is None:
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
 
    gen = augmentor.flow(img, batch_size=1)
 
    for i in range(n_augmented):
        batch = next(gen)
        aug_img = batch[0].astype(np.uint8)
        aug_img = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
        save_path = os.path.join(save_dir, f"{prefix}_aug_{i}.jpg")
        cv2.imwrite(save_path, aug_img)
 
 
# ----------------------------------------------------------------------
# 3. MAIN BALANCING LOGIC
# ----------------------------------------------------------------------
def balance_dataset(dataset_dir, output_dir):
    class_names = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
 
    class_counts = {
        cls: len(list_images(os.path.join(dataset_dir, cls)))
        for cls in class_names
    }
 
    print("Original TRAIN class distribution:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")
 
    max_count = max(class_counts.values())
    print(f"\nTarget count per class (majority class size): {max_count}\n")
 
    for cls in class_names:
        src_folder = os.path.join(dataset_dir, cls)
        dst_folder = os.path.join(output_dir, cls)
 
        copy_original_images(src_folder, dst_folder)
 
        current_count = class_counts[cls]
        needed = max_count - current_count
 
        if needed <= 0:
            print(f"[{cls}] already at target ({current_count}). No augmentation needed.")
            continue
 
        print(f"[{cls}] has {current_count}, needs {needed} more -> augmenting...")
 
        images = list_images(src_folder)
        img_idx = 0
        generated = 0
 
        while generated < needed:
            img_path = images[img_idx % len(images)]
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            augment_and_save(img_path, dst_folder, f"{base_name}_{img_idx}", n_augmented=1)
            generated += 1
            img_idx += 1
 
        print(f"[{cls}] done. Total images now: {max_count}")
 
    print("\nBalancing complete. Balanced TRAIN set saved to:", output_dir)
    print("valid/ and test/ were NOT touched.")
 
 
if __name__ == "__main__":
    balance_dataset(TRAIN_DIR, OUTPUT_DIR)
 
