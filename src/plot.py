import matplotlib.pyplot as plt
from pathlib import Path

def plot_history(info, run_dir):
    losses = info["history"]["train"]
    epochs = range(1, info["epochs"] + 1)

    plt.plot(epochs, losses, label="train")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (log price)")
    plt.yscale("log")
    plt.legend()

    out_path = run_dir / "train_loss.png"
    plt.savefig(out_path)
    plt.close()