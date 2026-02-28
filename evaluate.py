import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the trained model and saves confusion matrix
    """
    model.eval()

    with torch.no_grad():
        outputs = model(X_test)
        predictions = outputs.argmax(1)

    # Print metrics to terminal
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig("experiments/confusion_matrix.png")
    plt.close()

    print("Confusion matrix saved to experiments/confusion_matrix.png")
