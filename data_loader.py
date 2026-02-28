import os
import cv2
import numpy as np
IMG_SIZE = 128
def load_dataset(dataset_path):
    data, labels = [], []

    for category in ["real", "fake"]:
        folder = os.path.join(dataset_path, category)
        label = 0 if category == "real" else 1

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            data.append(img)
            labels.append(label)

    return np.array(data) / 255.0, np.array(labels)
