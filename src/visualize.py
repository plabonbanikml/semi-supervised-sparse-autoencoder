from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_weight_mosaic(
    weight_tensor: torch.Tensor,
    title: str,
    save_path: str | Path,
    n_filters: int = 100,
) -> None:
    """Plot a 10x10 mosaic of encoder weight vectors reshaped to 28x28."""
    weights = weight_tensor.detach().cpu().numpy()[:n_filters]
    grid_size = int(np.ceil(np.sqrt(len(weights))))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(8, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(weights):
            w_img = weights[idx].reshape(28, 28)
            vmax = np.max(np.abs(w_img)) + 1e-8
            ax.imshow(w_img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reconstructions(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    title: str,
    save_path: str | Path,
    n_samples: int = 10,
) -> None:
    """Plot original MNIST digits (top) vs. reconstructed digits (bottom)."""
    orig = originals.detach().cpu().numpy()[:n_samples]
    recon = reconstructions.detach().cpu().numpy()[:n_samples]

    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 1.4, 3.2))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i in range(n_samples):
        axes[0, i].imshow(orig[i].reshape(28, 28), cmap="gray")
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Original", fontsize=10)

        axes[1, i].imshow(recon[i].reshape(28, 28), cmap="gray")
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Reconstructed", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    history_pretrained: dict[str, list[float]],
    history_baseline: dict[str, list[float]],
    test_acc_pretrained: float,
    test_acc_baseline: float,
    save_path: str | Path,
) -> None:
    """Plot test accuracy curves and final accuracy bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = range(1, len(history_pretrained["test_acc"]) + 1)
    ax1.plot(
        epochs,
        [a * 100 for a in history_pretrained["test_acc"]],
        label="SAE Pre-trained + Fine-tuned",
        linewidth=2.2,
        color="#2563eb",
    )
    ax1.plot(
        epochs,
        [a * 100 for a in history_baseline["test_acc"]],
        label="Random Init Baseline MLP",
        linewidth=2.2,
        linestyle="--",
        color="#dc2626",
    )
    ax1.set_title("Test Accuracy Over Epochs (1,000 Labeled Samples)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    models = ["SAE Fine-tuned", "Random Baseline"]
    scores = [test_acc_pretrained * 100, test_acc_baseline * 100]
    bars = ax2.bar(models, scores, color=["#2563eb", "#dc2626"], width=0.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Final Test Accuracy (%)")
    ax2.set_title("Final MNIST Test Accuracy Comparison")
    ax2.grid(axis="y", alpha=0.3)

    for bar, score in zip(bars, scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            score + 1.5,
            f"{score:.2f}%",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
