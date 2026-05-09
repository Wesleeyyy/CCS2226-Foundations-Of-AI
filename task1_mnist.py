"""
CCS 2226 Foundations of AI - 2026
Task One: MNIST Dataset
(a) Download and load the MNIST dataset
(b) Write a program to distinguish digits 0-9 using MNIST dataset
Author: [Kariuki Samuel Wesley Ngigi- CIT-227-114/2024]
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import time
 
# (a) Download and Load MNIST Dataset

print("=" * 55)
print("  CCS 2226 - Task 1: MNIST Digit Classification")
print("=" * 55)

print("\n[STEP 1] Downloading and loading MNIST dataset...")

# --- How MNIST is loaded ---
# On your own machine (with internet) Keras downloads MNIST automatically:
#   (X_train, y_train), (X_test, y_test) = mnist.load_data()
#
# Here we load from a local .npz file (same format):
import os
LOCAL_PATH = os.path.join(os.path.dirname(__file__), "mnist_data.npz")

try:
    # Try Keras auto-download first (works when you run this on your machine)
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    print("  Loaded via Keras (auto-download)")
except Exception:
    # Fall back to local file
    data = np.load(LOCAL_PATH)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test,  y_test  = data["X_test"],  data["y_test"]
    print("  Loaded from local file: mnist_data.npz")

print(f"  Training samples : {X_train.shape[0]}")
print(f"  Test samples     : {X_test.shape[0]}")
print(f"  Image shape      : {X_train.shape[1:]} (28x28 pixels)")
print(f"  Digit classes    : {np.unique(y_train).tolist()} (digits 0-9)")

# Visualise sample digits from the dataset

print("\n[STEP 2] Saving sample digit images...")
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
fig.suptitle("CCS 2226 – Task 1(a): Sample MNIST Digits (0–9)", fontsize=13, fontweight='bold')

for digit in range(10):
    # Pick one example of each digit from training set
    idx = np.where(y_train == digit)[0][0]
    axes[0, digit].imshow(X_train[idx], cmap='gray')
    axes[0, digit].set_title(f"Digit: {digit}", fontsize=9)
    axes[0, digit].axis('off')

    # Pick a second example
    idx2 = np.where(y_train == digit)[0][1]
    axes[1, digit].imshow(X_train[idx2], cmap='gray')
    axes[1, digit].axis('off')

plt.tight_layout()
plt.savefig("task1_sample_digits.png", dpi=120)
plt.close()
print("  Saved: task1_sample_digits.png")

# (b) Build CNN to distinguish digits 0-9

print("\n[STEP 3] Pre-processing data...")

# Normalise pixel values to 0-1 range
X_train_norm = X_train.reshape(-1, 28, 28, 1) / 255.0
X_test_norm  = X_test.reshape(-1, 28, 28, 1)  / 255.0

# One-hot encode labels (e.g. digit 3 → [0,0,0,1,0,0,0,0,0,0])
y_train_cat = to_categorical(y_train, 10)
y_test_cat  = to_categorical(y_test,  10)
print("  Pixels normalised to [0, 1]")
print("  Labels one-hot encoded (10 classes)")

# Build CNN model
print("\n[STEP 4] Building CNN model...")
model = Sequential([
    # Convolutional block 1 – learn low-level features (edges, curves)
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolutional block 2 – learn higher-level features
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    # Flatten and classify
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')   # 10 output neurons for digits 0-9
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model
print("\n[STEP 5] Training the model (5 epochs)...")
start = time.time()
history = model.fit(
    X_train_norm, y_train_cat,
    epochs=5,
    batch_size=128,
    validation_split=0.1,
    verbose=1
)
elapsed = time.time() - start
print(f"\n  Training completed in {elapsed:.1f} seconds")

# Evaluate the model
print("\n[STEP 6] Evaluating on test set...")
test_loss, test_acc = model.evaluate(X_test_norm, y_test_cat, verbose=0)
print(f"  Test Accuracy : {test_acc * 100:.2f}%")
print(f"  Test Loss     : {test_loss:.4f}")

# Detailed classification report per digit
y_pred = np.argmax(model.predict(X_test_norm, verbose=0), axis=1)
print("\n  Per-digit Classification Report:")
print(classification_report(y_test, y_pred, target_names=[f"Digit {i}" for i in range(10)]))

# Plot training curves
print("[STEP 7] Saving training curves...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("CCS 2226 – Task 1(b): CNN Training Results", fontsize=13, fontweight='bold')

ax1.plot(history.history['accuracy'],     label='Train Accuracy')
ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
ax1.set_title("Model Accuracy per Epoch")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
ax1.legend(); ax1.grid(True)

ax2.plot(history.history['loss'],     label='Train Loss', color='orange')
ax2.plot(history.history['val_loss'], label='Val Loss',   color='red')
ax2.set_title("Model Loss per Epoch")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.legend(); ax2.grid(True)

plt.tight_layout()
plt.savefig("task1_training_curves.png", dpi=120)
plt.close()
print("  Saved: task1_training_curves.png")

# Visualise predictions
print("[STEP 8] Saving prediction samples...")
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
fig.suptitle("CCS 2226 – Task 1(b): Predictions vs True Labels", fontsize=13, fontweight='bold')

for i in range(10):
    for row in range(2):
        idx = i + row * 10
        axes[row, i].imshow(X_test[idx], cmap='gray')
        pred  = y_pred[idx]
        true  = y_test[idx]
        color = 'green' if pred == true else 'red'
        axes[row, i].set_title(f"P:{pred} T:{true}", fontsize=8, color=color)
        axes[row, i].axis('off')

plt.tight_layout()
plt.savefig("task1_predictions.png", dpi=120)
plt.close()
print("  Saved: task1_predictions.png")

print("\n" + "=" * 55)
print("  Task 1 Complete!")
print(f"  Final Test Accuracy: {test_acc * 100:.2f}%")
print("=" * 55)
