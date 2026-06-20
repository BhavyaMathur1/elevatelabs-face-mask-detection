"""
Face Mask Detection - CNN Model Training
=========================================
Run prepare_data.py first to generate processed_data.pkl

Usage:
    python train_model.py
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

from tensorflow.keras.models import Sequential # type: ignore
import tensorflow.keras.layers # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ─── CONFIG ──────────────────────────────────────────────
DATA_FILE   = "processed_data.pkl"
MODEL_PATH  = "model/mask_detector.keras"
PLOT_PATH   = "model/training_history.png"
IMG_SIZE    = 64
EPOCHS      = 20
BATCH_SIZE  = 16
LR          = 1e-4
CATEGORIES  = ["with_mask", "without_mask"]

os.makedirs("model", exist_ok=True)


# ─── LOAD DATA ───────────────────────────────────────────
print("Loading preprocessed data...")
with open(DATA_FILE, "rb") as f:
    X_train, X_test, y_train, y_test = pickle.load(f)
    print("Train Labels Distribution:")
print(np.unique(np.argmax(y_train, axis=1), return_counts=True))

print("Test Labels Distribution:")
print(np.unique(np.argmax(y_test, axis=1), return_counts=True))

print(f"Train: {X_train.shape}  Test: {X_test.shape}")


# ─── BUILD CNN MODEL ─────────────────────────────────────
def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    model = Sequential([
        # Block 1
        tensorflow.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape),
        tensorflow.keras.layers.BatchNormalization(),
        tensorflow.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tensorflow.keras.layers.MaxPooling2D(2, 2),
        tensorflow.keras.layers.Dropout(0.25),

        # Block 2
        tensorflow.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tensorflow.keras.layers.BatchNormalization(),
        tensorflow.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tensorflow.keras.layers.MaxPooling2D(2, 2),
        tensorflow.keras.layers.Dropout(0.25),

        # Block 3
        tensorflow.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        tensorflow.keras.layers.BatchNormalization(),
        tensorflow.keras.layers.MaxPooling2D(2, 2),
        tensorflow.keras.layers.Dropout(0.25),

        # Classifier
        tensorflow.keras.layers.GlobalAveragePooling2D(),
        tensorflow.keras.layers.Dense(256, activation="relu"),
        tensorflow.keras.layers.BatchNormalization(),
        tensorflow.keras.layers.Dropout(0.5),
        tensorflow.keras.layers.Dense(2, activation="softmax")   # 2 classes: with_mask / without_mask
    ])
    return model


model = build_model()
model.compile(
    optimizer=Adam(learning_rate=LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()


# ─── CALLBACKS ───────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)
]


# ─── TRAIN ───────────────────────────────────────────────
print("\nTraining CNN model...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)


# ─── EVALUATE ────────────────────────────────────────────
print("\nEvaluating on test set...")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy : {acc*100:.2f}%")
print(f"Test Loss     : {loss:.4f}")

y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CATEGORIES))


# ─── PLOTS ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Face Mask Detection - Training Results", fontsize=14, fontweight="bold")

# Accuracy
axes[0].plot(history.history["accuracy"], label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Accuracy Over Epochs")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid(True)

# Loss
axes[1].plot(history.history["loss"], label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Loss Over Epochs")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid(True)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=axes[2])
axes[2].set_title("Confusion Matrix")
axes[2].set_ylabel("True Label"); axes[2].set_xlabel("Predicted Label")

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
print(f"\nPlots saved to '{PLOT_PATH}'")
print(f"Model saved to '{MODEL_PATH}'")
print("\nTraining complete! Next step: run detect_realtime.py")
