"""
train.py  (fixed)
-----------------
Training script for Brain Tumor U-Net segmentation model.
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf

# ── Make src/ importable ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset
from model_unet  import build_unet, compile_model
from utils       import ensure_dir, plot_training_history, visualize_predictions

# ──────────────────────────────────────────────
# Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE    = 16       # reduced to be safe on most PCs
EPOCHS        = 10
LEARNING_RATE = 1e-4
INPUT_SHAPE   = (128, 128, 1)

# Resolve paths relative to this file's location
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


def train(dataset_dir: str = None) -> None:

    # Default dataset dir = project_root/dataset
    if dataset_dir is None:
        dataset_dir = os.path.join(BASE_DIR, "dataset")

    # Convert to absolute path
    dataset_dir = os.path.abspath(dataset_dir)

    ensure_dir(MODELS_DIR)
    ensure_dir(OUTPUTS_DIR)

    model_save_path = os.path.join(MODELS_DIR, "best_model.h5")

    print("\n" + "=" * 60)
    print("   BRAIN TUMOR SEGMENTATION — U-Net Training")
    print("=" * 60)
    print(f"\n[Train] Project root  : {BASE_DIR}")
    print(f"[Train] Dataset path  : {dataset_dir}")
    print(f"[Train] Models dir    : {MODELS_DIR}")
    print(f"[Train] Outputs dir   : {OUTPUTS_DIR}")

    # ── Verify dataset exists ──────────────────
    images_dir = os.path.join(dataset_dir, "images")
    masks_dir  = os.path.join(dataset_dir, "masks")

    if not os.path.isdir(images_dir):
        print(f"\n[ERROR] Images folder not found: {images_dir}")
        sys.exit(1)

    if not os.path.isdir(masks_dir):
        print(f"\n[ERROR] Masks folder not found: {masks_dir}")
        sys.exit(1)

    n_images = len(os.listdir(images_dir))
    n_masks  = len(os.listdir(masks_dir))
    print(f"\n[Train] Found {n_images} images and {n_masks} masks")

    if n_images == 0:
        print("[ERROR] No images found! Run brats_preprocessor.py first.")
        sys.exit(1)

    # ── 1. Load Data ───────────────────────────
    print("\n[Train] Loading dataset...")
    try:
        X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
            dataset_dir, augment_train=False
        )
    except Exception as e:
        print(f"\n[ERROR] Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print(f"\n[Train] Dataset loaded successfully:")
    print(f"  Train  : {X_train.shape}  |  Masks: {y_train.shape}")
    print(f"  Val    : {X_val.shape}    |  Masks: {y_val.shape}")
    print(f"  Test   : {X_test.shape}   |  Masks: {y_test.shape}")

    # ── 2. Build Model ─────────────────────────
    print("\n[Train] Building U-Net model...")
    try:
        model = build_unet(input_shape=INPUT_SHAPE)
        model = compile_model(model, learning_rate=LEARNING_RATE)
    except Exception as e:
        print(f"\n[ERROR] Failed to build model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    model.summary()
    print(f"\n[Train] Total parameters: {model.count_params():,}")

    # ── 3. Callbacks ───────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # ── 4. Train ───────────────────────────────
    print(f"\n[Train] Starting training...")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print("-" * 60)

    try:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── 5. Save Outputs ────────────────────────
    print("\n[Train] Training complete! Saving outputs...")

    try:
        plot_training_history(history, save_dir=OUTPUTS_DIR)
    except Exception as e:
        print(f"[WARN] Could not save plots: {e}")

    try:
        preds = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
        visualize_predictions(
            X_test, y_test, preds,
            num_samples=min(5, len(X_test)),
            save_path=os.path.join(OUTPUTS_DIR, "train_predictions.png"),
        )
    except Exception as e:
        print(f"[WARN] Could not save prediction images: {e}")

    # ── 6. Final Test Metrics ──────────────────
    print("\n[Train] Final evaluation on test set:")
    try:
        test_results = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=0)
        for name, val in zip(model.metrics_names, test_results):
            print(f"  {name:25s}: {val:.4f}")
    except Exception as e:
        print(f"[WARN] Could not evaluate: {e}")

    print(f"\n[Train] Best model saved → {model_save_path}")
    print("[Train] Done ✓")


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset root containing images/ and masks/",
    )
    args = parser.parse_args()

    # GPU memory growth
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[Train] GPU detected: {len(gpus)} device(s)")
    else:
        print("[Train] No GPU detected, using CPU")

    train(dataset_dir=args.dataset)