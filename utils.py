import os
import matplotlib.pyplot as plt

def ensure_dir(folder_path):
    """
    Create folder if it does not exist
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def save_training_graph(values, title, filename):
    """
    Save accuracy/loss graphs
    """
    plt.figure()
    plt.plot(values)
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel(title)
    plt.grid(True)
    plt.savefig(filename)
    plt.close()
