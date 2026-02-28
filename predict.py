import cv2
import torch
import matplotlib.pyplot as plt
import os

IMG_SIZE = 128

def predict_image(model, image_path):
    img = cv2.imread(image_path)

    if img is None:
        print("ERROR: Image not found")
        return

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_tensor = torch.tensor(img / 255.0)\
        .permute(2, 0, 1)\
        .unsqueeze(0)\
        .float()

    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(1).item()

    label = "FORGED (Manipulated)" if pred == 1 else "REAL (Authentic)"

    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title(f"Prediction: {label}")
    plt.axis("off")

    # SAVE WITH IMAGE NAME
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    save_path = f"experiments/prediction_{img_name}.png"
    plt.savefig(save_path)
    plt.show()

    print(f"Prediction saved as {save_path}")
