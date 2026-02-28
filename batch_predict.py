import os
import cv2
import torch

IMG_SIZE = 128

def batch_predict(model, folder_path):
    print("\nBatch Prediction Results:\n")

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_tensor = torch.tensor(img / 255.0)\
            .permute(2, 0, 1).unsqueeze(0).float()

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
            conf = probs.max().item() * 100
            pred = output.argmax(1).item()

        label = "FAKE" if pred == 1 else "REAL"
        print(f"{img_name} → {label} ({conf:.2f}%)")
