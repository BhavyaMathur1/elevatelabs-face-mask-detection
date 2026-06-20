"""
Face Mask Detection - Dataset Preparation
==========================================
Dataset: Use Kaggle Face Mask Detection Dataset
Link: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset

Expected folder structure after download:
data/
  with_mask/    -> images of people WITH mask
  without_mask/ -> images of people WITHOUT mask

Run this script first before training.
"""

import os
import numpy as np
import cv2 # type: ignore
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical # type: ignore
import pickle

# ─── CONFIG ──────────────────────────────────────────────
DATA_DIR = "data"          # root folder with with_mask / without_mask
IMG_SIZE = 64            # resize to 64x64
CATEGORIES = ["with_mask", "without_mask"]
OUTPUT_FILE = "processed_data.pkl"


def load_and_preprocess():
    data = []
    labels = []

    for label, category in enumerate(CATEGORIES):
        path = os.path.join(DATA_DIR, category)
        if not os.path.exists(path):
            print(f"[ERROR] Folder not found: {path}")
            print("Please download the dataset and place it in the 'data/' folder.")
            return None, None

        print(f"Loading '{category}' images...")
        count = 0
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            data.append(img)
            labels.append(label)
            count += 1

        print(f"  -> Loaded {count} images for '{category}'")

    data = np.array(data, dtype="float32") / 255.0   # normalize to [0, 1]
    labels = np.array(labels)

    # one-hot encode: [1,0] = with_mask, [0,1] = without_mask
    labels_encoded = to_categorical(labels, num_classes=2)

    X_train, X_test, y_train, y_test = train_test_split(
        data, labels_encoded, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nDataset Summary:")
    print(f"  Total samples : {len(data)}")
    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}")
    print(f"  Image shape   : {X_train[0].shape}")

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump((X_train, X_test, y_train, y_test), f)
    print(f"\nSaved processed data to '{OUTPUT_FILE}'")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_and_preprocess()
