"""
predict.py
----------
Inference / prediction module for the Brain Tumor Segmentation U-Net.

Given a new MRI image, this module:
    1. Loads the saved model (models/best_model.h5).
    2. Preprocesses the input image.
    3. Generates the segmentation mask.
    4. Overlays the predicted mask on the original image.
    5. Saves both the raw mask and the colour overlay to outputs/.

Usage
-----
    # Single image
    python src/predict.py --image path/to/mri.png

    # With custom model / output directory
    python src/predict.py --image mri.png --model models/best_model.h5 --output outputs/

    # Programmatic use
    from src.predict import predict_single
    mask, overlay = predict_single("mri.png")
"""

import os
import sys
import argparse
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))

from model_unet import dice_coefficient, iou_score, bce_dice_loss
from utils      import ensure_dir, overlay_mask_on_image, save_overlay

# ──────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────
DEFAULT_MODEL  = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.h5")
OUTPUT_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs")
IMG_SIZE       = 128
THRESHOLD      = 0.5


# ──────────────────────────────────────────────
# Model Loader (singleton cache)
# ──────────────────────────────────────────────
_model_cache: dict = {}

def load_model(model_path: str = DEFAULT_MODEL) -> tf.keras.Model:
    """
    Load (or retrieve from cache) the trained U-Net model.

    Parameters
    ----------
    model_path : str
        Path to the saved ``.h5`` model file.

    Returns
    -------
    tf.keras.Model
    """
    if model_path not in _model_cache:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: '{model_path}'. "
                "Please run train.py first."
            )
        print(f"[Predict] Loading model from '{model_path}' ...")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "bce_dice_loss":    bce_dice_loss,
                "dice_coefficient": dice_coefficient,
                "iou_score":        iou_score,
            },
            compile=False,
        )
        _model_cache[model_path] = model
        print("[Predict] Model loaded successfully.")
    return _model_cache[model_path]


# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────

def preprocess_image(image_path: str) -> tuple:
    """
    Load and preprocess a single MRI image for inference.

    Parameters
    ----------
    image_path : str
        Path to the input image (any OpenCV-supported format).

    Returns
    -------
    original : np.ndarray  float32 (H, W) — original normalised image.
    batch    : np.ndarray  float32 (1, 128, 128, 1) — model-ready batch.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: '{image_path}'")

    original = img.astype(np.float32) / 255.0          # keep original for overlay
    resized  = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    resized  = resized.astype(np.float32) / 255.0
    batch    = resized[np.newaxis, :, :, np.newaxis]    # (1, H, W, 1)

    return original, batch


# ──────────────────────────────────────────────
# Core Prediction Function
# ──────────────────────────────────────────────

def predict_single(image_path: str,
                   model_path: str = DEFAULT_MODEL,
                   threshold: float = THRESHOLD,
                   output_dir: str = OUTPUT_DIR,
                   save_results: bool = True) -> tuple:
    """
    Run inference on a single MRI image and return the predicted mask.

    Parameters
    ----------
    image_path  : str    Path to the input MRI image.
    model_path  : str    Path to the trained ``.h5`` model.
    threshold   : float  Binarisation threshold (default 0.5).
    output_dir  : str    Directory to save output files.
    save_results: bool   Whether to write output images to disk.

    Returns
    -------
    mask_bin : np.ndarray  uint8 (128, 128) binary mask {0, 255}.
    overlay  : np.ndarray  uint8 (H, W, 3) RGB overlay image.
    """
    ensure_dir(output_dir)

    # ── Preprocess ──────────────────────────────
    original, batch = preprocess_image(image_path)

    # ── Inference ───────────────────────────────
    model    = load_model(model_path)
    pred_raw = model.predict(batch, verbose=0)          # (1, 128, 128, 1)
    pred_map = pred_raw[0, :, :, 0]                     # (128, 128)

    # ── Binarise ────────────────────────────────
    mask_bin_01  = (pred_map > threshold).astype(np.float32)    # {0, 1} float
    mask_bin_255 = (mask_bin_01 * 255).astype(np.uint8)         # {0, 255} uint8

    # ── Resize mask back to original dimensions ──
    h_orig, w_orig = original.shape[:2]
    mask_resized = cv2.resize(
        mask_bin_255,
        (w_orig, h_orig),
        interpolation=cv2.INTER_NEAREST,
    )

    # ── Colour Overlay ───────────────────────────
    overlay = overlay_mask_on_image(
        original,
        mask_resized.astype(np.float32) / 255.0,
        alpha=0.45,
        color=(0, 255, 0),
    )

    # ── Save Outputs ─────────────────────────────
    if save_results:
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        mask_path    = os.path.join(output_dir, f"{base_name}_mask.png")
        overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
        grid_path    = os.path.join(output_dir, f"{base_name}_prediction_grid.png")

        cv2.imwrite(mask_path, mask_resized)
        cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        _save_prediction_grid(
            original, pred_map, mask_bin_01, overlay,
            save_path=grid_path,
            image_name=base_name,
        )

        print(f"[Predict] Mask saved    → '{mask_path}'")
        print(f"[Predict] Overlay saved → '{overlay_path}'")
        print(f"[Predict] Grid saved    → '{grid_path}'")

    return mask_resized, overlay


# ──────────────────────────────────────────────
# Visualisation Grid
# ──────────────────────────────────────────────

def _save_prediction_grid(original: np.ndarray,
                           prob_map: np.ndarray,
                           mask_bin: np.ndarray,
                           overlay: np.ndarray,
                           save_path: str,
                           image_name: str = "") -> None:
    """
    Save a 4-panel visualisation: Original | Probability | Binary Mask | Overlay.

    Parameters
    ----------
    original   : np.ndarray  float32 (H, W) — normalised MRI.
    prob_map   : np.ndarray  float32 (128, 128) — raw sigmoid output.
    mask_bin   : np.ndarray  float32 (128, 128) — binarised mask {0, 1}.
    overlay    : np.ndarray  uint8   (H, W, 3)  — colour overlay.
    save_path  : str
    image_name : str         Optional label for suptitle.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    panels = [
        (original,  "gray", "Original MRI"),
        (prob_map,  "hot",  "Probability Map"),
        (mask_bin,  "hot",  "Binary Mask"),
        (overlay,   None,   "Tumour Overlay"),
    ]

    for ax, (data, cmap, title) in zip(axes, panels):
        if cmap:
            ax.imshow(data, cmap=cmap, vmin=0, vmax=1)
        else:
            ax.imshow(data)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    suptitle = f"Prediction: {image_name}" if image_name else "Prediction Result"
    fig.suptitle(suptitle, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────
# Batch Prediction
# ──────────────────────────────────────────────

def predict_batch(image_paths: list,
                  model_path: str = DEFAULT_MODEL,
                  threshold: float = THRESHOLD,
                  output_dir: str = OUTPUT_DIR) -> list:
    """
    Run prediction on a list of image paths.

    Parameters
    ----------
    image_paths : list of str   Paths to input MRI images.
    model_path  : str
    threshold   : float
    output_dir  : str

    Returns
    -------
    list of tuples  [(mask, overlay), ...]
    """
    results = []
    for path in image_paths:
        print(f"\n[Predict] Processing: {path}")
        try:
            mask, overlay = predict_single(
                path, model_path, threshold, output_dir, save_results=True
            )
            results.append((mask, overlay))
        except Exception as e:
            print(f"  [WARN] Failed for '{path}': {e}")
            results.append((None, None))
    return results


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Brain Tumor Segmentation inference on MRI images."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input MRI image (or comma-separated list for batch).",
    )
    parser.add_argument("--model",     type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--output",    type=str,   default=OUTPUT_DIR)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    # Support comma-separated batch input
    image_list = [p.strip() for p in args.image.split(",")]

    if len(image_list) == 1:
        mask, overlay = predict_single(
            image_list[0],
            model_path=args.model,
            threshold=args.threshold,
            output_dir=args.output,
        )
        print(f"\n[Predict] Tumour pixels: {int(np.sum(mask > 0))}")
    else:
        predict_batch(
            image_list,
            model_path=args.model,
            threshold=args.threshold,
            output_dir=args.output,
        )
