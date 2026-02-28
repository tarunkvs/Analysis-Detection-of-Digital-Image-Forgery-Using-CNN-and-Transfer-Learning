import os
import time
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from src.data_loader import load_dataset
from src.model import CNN, get_resnet18
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict_image
from src.batch_predict import batch_predict

# -----------------------------
# CONFIGURATION
# -----------------------------
DATASET_PATH = "dataset"
TEST_IMAGE_PATH = "test2.jpg"
BATCH_FOLDER = "batch_images"
EPOCHS = 5

print("=" * 60)
print("IMAGE FORGERY DETECTION SYSTEM")
print("=" * 60)

# -----------------------------
# LOAD DATASET
# -----------------------------
print("\n[1] Loading dataset...")
X, y = load_dataset(DATASET_PATH)

print(f"Total Images      : {len(X)}")
print(f"Original Images (0)   : {(y == 0).sum()}")
print(f"Forged Images (1)   : {(y == 1).sum()}")

# Convert to tensors
X = torch.tensor(X).permute(0, 3, 1, 2).float()
y = torch.tensor(y).long()

# -----------------------------
# SPLIT DATASET
# -----------------------------
print("\n[2] Splitting dataset into train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training Samples  : {len(X_train)}")
print(f"Testing Samples   : {len(X_test)}")

# -----------------------------
# MODEL 1: CUSTOM CNN
# -----------------------------
print("\n[3] Training Custom CNN Model")
cnn = CNN()

start_time = time.time()
cnn_acc = train_model(cnn, X_train, y_train, epochs=EPOCHS)
cnn_time = time.time() - start_time

print(f"Custom CNN Training Time: {cnn_time:.2f} seconds")

# -----------------------------
# MODEL 2: RESNET18
# -----------------------------
print("\n[4] Training ResNet18 Model (Transfer Learning)")
resnet = get_resnet18()

start_time = time.time()
resnet_acc = train_model(resnet, X_train, y_train, epochs=EPOCHS)
resnet_time = time.time() - start_time

print(f"ResNet18 Training Time: {resnet_time:.2f} seconds")

# -----------------------------
# MODEL COMPARISON
# -----------------------------
print("\n[5] Model Comparison Results")
print("-" * 40)
print(f"CNN Accuracy      : {cnn_acc[-1]*100:.2f}%")
print(f"ResNet Accuracy   : {resnet_acc[-1]*100:.2f}%")
print(f"CNN Time (sec)    : {cnn_time:.2f}")
print(f"ResNet Time (sec) : {resnet_time:.2f}")

# Accuracy comparison graph (saved only)
plt.figure()
plt.plot(cnn_acc, label="CNN")
plt.plot(resnet_acc, label="ResNet18")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.legend()
plt.savefig("graphs/model_comparison.png")
plt.close()

print("Model comparison graph saved.")

# -----------------------------
# EVALUATION (BEST MODEL)
# -----------------------------
print("\n[6] Evaluating Best Model (ResNet18)")
evaluate_model(resnet, X_test, y_test)

# -----------------------------
# SAVE TRAINED MODEL
# -----------------------------
print("\n[9] Saving trained model...")
torch.save(resnet.state_dict(), "forgery_model.pth")
print("Model saved as forgery_model.pth")


# -----------------------------
# SINGLE IMAGE PREDICTION
# -----------------------------
print("\n[7] Single Image Prediction")
if os.path.exists(TEST_IMAGE_PATH):
    predict_image(resnet, TEST_IMAGE_PATH)
else:
    print("Test image not found.")

# -----------------------------
# BATCH IMAGE PREDICTION
# -----------------------------
print("\n[8] Batch Image Prediction")
if os.path.exists(BATCH_FOLDER):
    batch_predict(resnet, BATCH_FOLDER)
else:
    print("Batch image folder not found.")

print("\nPROJECT EXECUTION COMPLETED SUCCESSFULLY")
print("=" * 60)
