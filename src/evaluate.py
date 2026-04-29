"""
evaluate.py
-----------
Evaluation module for the trained Brain Tumor Segmentation U-Net.

Computes
--------
    - Dice Score (F1 for segmentation)
    - IoU  (Intersection over Union / Jaccard Index)
    - Pixel-level Accuracy

Produces
--------
    outputs/evaluation_metrics.txt   — text summary of all metrics
    outputs/eval_predictions.png     — sample prediction grid
    outputs/confusion_overlay.png    — TP / FP / FN coloured overlay

Usage
-----
    python src/evaluate.py                         # default paths
    python src/evaluate.py --dataset path/to/ds --model models/best_model.h5
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_dataset
from model_unet  import dice_coefficient, iou_score, bce_dice_loss
from utils       import ensure_dir, visualize_predictions


# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
DEFAULT_MODEL   = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.h5")
DEFAULT_DATASET = "dataset"
OUTPUTS_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs")


# ──────────────────────────────────────────────
# Metric Helpers (NumPy — not graph-mode)
# ──────────────────────────────────────────────

def np_dice(y_true: np.ndarray,
            y_pred_bin: np.ndarray,
            smooth: float = 1e-6) -> float:
    """Dice coefficient computed in NumPy on binarised predictions."""
    intersection = np.sum(y_true * y_pred_bin)
    return (2.0 * intersection + smooth) / (
        np.sum(y_true) + np.sum(y_pred_bin) + smooth
    )


def np_iou(y_true: np.ndarray,
           y_pred_bin: np.ndarray,
           smooth: float = 1e-6) -> float:
    """IoU (Jaccard) computed in NumPy on binarised predictions."""
    intersection = np.sum(y_true * y_pred_bin)
    union        = np.sum(y_true) + np.sum(y_pred_bin) - intersection
    return (intersection + smooth) / (union + smooth)


def np_accuracy(y_true: np.ndarray, y_pred_bin: np.ndarray) -> float:
    """Pixel-wise accuracy."""
    return np.mean(y_true == y_pred_bin)


# ──────────────────────────────────────────────
# Confusion-Colour Overlay
# ──────────────────────────────────────────────

def plot_confusion_overlay(images: np.ndarray,
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            num_samples: int = 4,
                            save_path: str = "outputs/confusion_overlay.png",
                            threshold: float = 0.5) -> None:
    """
    Create a colour-coded overlay showing TP / FP / FN regions.

        Green  → True Positive  (correct tumour detection)
        Red    → False Positive (over-segmented / false alarm)
        Blue   → False Negative (missed tumour / under-segmented)

    Parameters
    ----------
    images      : np.ndarray  (N, H, W, 1) normalised MRI images.
    y_true      : np.ndarray  (N, H, W, 1) ground-truth binary masks.
    y_pred      : np.ndarray  (N, H, W, 1) model probability outputs.
    num_samples : int         Number of samples to visualise.
    save_path   : str         Where to save the figure.
    threshold   : float       Binarisation threshold.
    """
    ensure_dir(os.path.dirname(save_path) or ".")
    n = min(num_samples, len(images))
    fig, axes = plt.subplots(n, 2, figsize=(9, 4 * n))

    if n == 1:
        axes = [axes]

    axes[0][0].set_title("Original MRI", fontsize=11, fontweight="bold")
    axes[0][1].set_title("TP=Green  FP=Red  FN=Blue", fontsize=11, fontweight="bold")

    for i in range(n):
        img  = images[i, :, :, 0]
        gt   = (y_true[i, :, :, 0] > 0.5).astype(np.uint8)
        pred = (y_pred[i, :, :, 0] > threshold).astype(np.uint8)

        # Build RGB overlay
        rgb = np.stack([img, img, img], axis=-1)   # (H, W, 3)
        rgb = (rgb * 255).astype(np.uint8)

        tp_mask = (gt == 1) & (pred == 1)
        fp_mask = (gt == 0) & (pred == 1)
        fn_mask = (gt == 1) & (pred == 0)

        overlay = rgb.copy()
        overlay[tp_mask] = [0,   200, 0  ]   # Green
        overlay[fp_mask] = [220, 0,   0  ]   # Red
        overlay[fn_mask] = [0,   0,   220]   # Blue

        blended = (rgb * 0.55 + overlay * 0.45).astype(np.uint8)

        axes[i][0].imshow(img,     cmap="gray")
        axes[i][0].axis("off")
        axes[i][1].imshow(blended)
        axes[i][1].axis("off")

    fig.suptitle("Segmentation Error Analysis\n(TP=Green, FP=Red, FN=Blue)",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Confusion overlay saved to '{save_path}'")


# ──────────────────────────────────────────────
# Main Evaluation Function
# ──────────────────────────────────────────────

def evaluate(dataset_dir: str = DEFAULT_DATASET,
             model_path: str = DEFAULT_MODEL,
             threshold: float = 0.5) -> dict:
    """
    Load trained model, run inference on the test split, and report metrics.

    Parameters
    ----------
    dataset_dir : str   Root dataset directory.
    model_path  : str   Path to saved ``best_model.h5``.
    threshold   : float Binarisation threshold for predictions.

    Returns
    -------
    dict  Keys: "dice", "iou", "accuracy" — float values.
    """
    ensure_dir(OUTPUTS_DIR)

    print("\n" + "=" * 55)
    print("  BRAIN TUMOR SEGMENTATION — Evaluation")
    print("=" * 55)

    # ── Load model ──────────────────────────────
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Run train.py first to generate the model."
        )

    print(f"\n[Evaluate] Loading model from '{model_path}' ...")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "bce_dice_loss":    bce_dice_loss,
            "dice_coefficient": dice_coefficient,
            "iou_score":        iou_score,
        },
        compile=False,
    )
    model.compile(
        optimizer="adam",
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_score, "accuracy"],
    )

    # ── Load dataset (test split) ─────────────────
    _, _, _, _, X_test, y_test = load_dataset(dataset_dir, augment_train=False)
    print(f"[Evaluate] Test set: {X_test.shape[0]} samples")

    # ── Inference ───────────────────────────────
    print("[Evaluate] Running inference...")
    y_pred = model.predict(X_test, batch_size=16, verbose=1)

    # ── Per-sample metrics ───────────────────────
    dice_scores, iou_scores, acc_scores = [], [], []
    y_pred_bin = (y_pred > threshold).astype(np.float32)

    for i in range(len(X_test)):
        gt   = y_test[i, :, :, 0].flatten()
        pred = y_pred_bin[i, :, :, 0].flatten()
        dice_scores.append(np_dice(gt, pred))
        iou_scores.append(np_iou(gt, pred))
        acc_scores.append(np_accuracy(gt, pred))

    mean_dice = float(np.mean(dice_scores))
    mean_iou  = float(np.mean(iou_scores))
    mean_acc  = float(np.mean(acc_scores))

    # ── Print Results ────────────────────────────
    print("\n" + "─" * 40)
    print(f"  Dice Score (F1)  : {mean_dice:.4f}")
    print(f"  IoU  (Jaccard)   : {mean_iou:.4f}")
    print(f"  Pixel Accuracy   : {mean_acc:.4f}")
    print("─" * 40)

    # ── Save Metrics to File ─────────────────────
    metrics_path = os.path.join(OUTPUTS_DIR, "evaluation_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("Brain Tumor Segmentation — Evaluation Results\n")
        f.write("=" * 45 + "\n")
        f.write(f"Model        : {model_path}\n")
        f.write(f"Dataset      : {dataset_dir}\n")
        f.write(f"Test samples : {len(X_test)}\n")
        f.write(f"Threshold    : {threshold}\n\n")
        f.write(f"Dice Score   : {mean_dice:.4f}\n")
        f.write(f"IoU Score    : {mean_iou:.4f}\n")
        f.write(f"Accuracy     : {mean_acc:.4f}\n")
    print(f"[Evaluate] Metrics saved to '{metrics_path}'")

    # ── Visualise Predictions ────────────────────
    visualize_predictions(
        X_test, y_test, y_pred,
        num_samples=min(5, len(X_test)),
        save_path=os.path.join(OUTPUTS_DIR, "eval_predictions.png"),
        threshold=threshold,
    )

    # ── Confusion Overlay ────────────────────────
    plot_confusion_overlay(
        X_test, y_test, y_pred,
        num_samples=min(4, len(X_test)),
        save_path=os.path.join(OUTPUTS_DIR, "confusion_overlay.png"),
        threshold=threshold,
    )

    print("\n[Evaluate] Done ✓")
    return {"dice": mean_dice, "iou": mean_iou, "accuracy": mean_acc}


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the trained U-Net Brain Tumor Segmentation model."
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--model",   type=str, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    metrics = evaluate(
        dataset_dir=args.dataset,
        model_path=args.model,
        threshold=args.threshold,
    )
