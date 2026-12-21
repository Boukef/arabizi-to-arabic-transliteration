# ============================================================
# 📈 VISUALIZATION
# ============================================================

from typing import Dict, List

import matplotlib.pyplot as plt


def plot_training_history(history: Dict, revival_points: List[int], title: str,
                          save_path: str, figsize=(12, 4), dpi=150, show=False):
    if not history or not history.get("epochs"):
        return
    epochs = history["epochs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(epochs, history["train_loss"], "b-", lw=2, label="Train")
    ax1.plot(epochs, history["val_loss"], "r-", lw=2, label="Val")
    for rp in revival_points:
        ax1.axvline(rp, color="gray", ls="--", alpha=0.5)
    ax1.set_title(f"Loss - {title}")
    ax1.set_xlabel("Epoch")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-", lw=2, label="Train")
    ax2.plot(epochs, history["val_acc"], "r-", lw=2, label="Val")
    for rp in revival_points:
        ax2.axvline(rp, color="gray", ls="--", alpha=0.5)
    ax2.set_title(f"Accuracy - {title}")
    ax2.set_xlabel("Epoch")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
