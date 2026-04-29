import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_training_history(history, save_dir="outputs"):
    ensure_dir(save_dir)
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history.history["loss"], label="Train Loss", linewidth=2)
    ax.plot(epochs, history.history["val_loss"], label="Validation Loss", linewidth=2, linestyle="--")
    ax.set_title("Training vs Validation Loss", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=150)
    plt.close(fig)
    if "dice_coefficient" in history.history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history.history["dice_coefficient"], label="Train Dice", linewidth=2)
        ax.plot(epochs, history.history["val_dice_coefficient"], label="Validation Dice", linewidth=2, linestyle="--")
        ax.set_title("Dice Coefficient", fontsize=14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice Score")
        ax.set_ylim([0, 1])
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "dice_curve.png"), dpi=150)
        plt.close(fig)
    print(f"[Utils] Plots saved to '{save_dir}/'")


def visualize_predictions(images, masks, preds, num_samples=5,
                           save_path="outputs/predictions.png", threshold=0.5):
    ensure_dir(os.path.dirname(save_path) or ".")
    n = min(num_samples, len(images))
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5 * n))
    if n == 1:
        axes = [axes]
    axes[0][0].set_title("Original MRI",   fontsize=12, fontweight="bold")
    axes[0][1].set_title("Ground Truth",   fontsize=12, fontweight="bold")
    axes[0][2].set_title("Predicted Mask", fontsize=12, fontweight="bold")
    for i in range(n):
        axes[i][0].imshow(images[i, :, :, 0], cmap="gray")
        axes[i][0].axis("off")
        axes[i][1].imshow(masks[i, :, :, 0], cmap="hot", vmin=0, vmax=1)
        axes[i][1].axis("off")
        axes[i][2].imshow((preds[i, :, :, 0] > threshold).astype(float), cmap="hot", vmin=0, vmax=1)
        axes[i][2].axis("off")
    fig.suptitle("Brain Tumor Segmentation Results", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Utils] Prediction grid saved to '{save_path}'")


def overlay_mask_on_image(image, mask, alpha=0.4, color=(0, 255, 0)):
    if image.ndim == 3:
        image = image[:, :, 0]
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    img_rgb = (image * 255).astype(np.uint8)
    img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    overlay = img_rgb.copy()
    overlay[mask > 0.5] = color
    return cv2.addWeighted(img_rgb, 1 - alpha, overlay, alpha, 0)


def save_overlay(image, mask, save_path, alpha=0.4):
    ensure_dir(os.path.dirname(save_path) or ".")
    result = overlay_mask_on_image(image, mask, alpha=alpha)
    cv2.imwrite(save_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f"[Utils] Overlay saved to '{save_path}'")