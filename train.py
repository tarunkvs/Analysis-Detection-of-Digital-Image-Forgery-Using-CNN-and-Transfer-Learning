import torch
from torch import nn, optim

def train_model(model, X_train, y_train, epochs=6):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    acc_list = []

    for epoch in range(epochs):
        model.train()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc = (outputs.argmax(1) == y_train).float().mean().item()
        acc_list.append(acc)

        print(f"Epoch {epoch+1}/{epochs} | Accuracy: {acc:.4f}")

    return acc_list
