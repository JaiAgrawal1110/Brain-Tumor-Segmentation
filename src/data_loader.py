"""
data_loader.py
--------------
Dataset loader for Brain Tumor Segmentation using MRI images.

Handles:
- Loading images and masks from dataset/images/ and dataset/masks/
- Preprocessing: resize to 128x128, normalize to [0, 1]
- Train/Validation/Test splitting (70/15/15)
- Data augmentation using Albumentations
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A
from tqdm import tqdm


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
IMG_SIZE     = 128
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
MAX_SAMPLES  = 3000   # limit to avoid RAM crash on low-memory PCs


# ──────────────────────────────────────────────
# Augmentation Pipeline
# ──────────────────────────────────────────────
def get_augmentation_pipeline() -> A.Compose:
    """
    Build an Albumentations augmentation pipeline.

    Augmentations applied:
        - Horizontal flip  (p=0.5)
        - Vertical flip    (p=0.5)
        - Rotation 30 deg  (p=0.5)
        - Random zoom/scale (p=0.5)
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomScale(scale_limit=0.2, p=0.5),
        A.PadIfNeeded(min_height=IMG_SIZE, min_width=IMG_SIZE,
                      border_mode=cv2.BORDER_CONSTANT, p=1.0),
        A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE, p=1.0),
    ])


# ──────────────────────────────────────────────
# Image / Mask Loading
# ──────────────────────────────────────────────
def load_image(path: str) -> np.ndarray:
    """
    Load and preprocess a single MRI image.

    Steps:
        1. Read as grayscale
        2. Resize to IMG_SIZE x IMG_SIZE
        3. Normalize pixel values to [0, 1]
        4. Expand dims to (H, W, 1)
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)
    return img


def load_mask(path: str) -> np.ndarray:
    """
    Load and preprocess a segmentation mask.

    Steps:
        1. Read as grayscale
        2. Resize to IMG_SIZE x IMG_SIZE
        3. Binarize at threshold 0.5
        4. Expand dims to (H, W, 1)
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                      interpolation=cv2.INTER_NEAREST)
    mask = (mask / 255.0).astype(np.float32)
    mask = (mask > 0.5).astype(np.float32)
    mask = np.expand_dims(mask, axis=-1)
    return mask


# ──────────────────────────────────────────────
# Dataset Builder
# ──────────────────────────────────────────────
def load_dataset(dataset_dir: str,
                 augment_train: bool = False,
                 seed: int = 42,
                 max_samples: int = MAX_SAMPLES):
    """
    Load the full dataset from disk and split into train/val/test sets.

    Expected directory layout:
        dataset_dir/
            images/   <- MRI scans  (.png / .jpg)
            masks/    <- Binary masks (same filenames as images)

    Parameters
    ----------
    dataset_dir  : str   Root directory containing images/ and masks/
    augment_train: bool  If True, apply augmentation to training samples
    seed         : int   Random seed for reproducible splits
    max_samples  : int   Maximum number of images to load (RAM protection)

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test  as np.ndarray
    """
    images_dir = os.path.join(dataset_dir, "images")
    masks_dir  = os.path.join(dataset_dir, "masks")

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.isdir(masks_dir):
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    # Collect matched file pairs
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    image_files = sorted([
        f for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in valid_exts
    ])

    # ── Limit samples to avoid RAM crash ──────
    if len(image_files) > max_samples:
        print(f"[DataLoader] Limiting to {max_samples} samples "
              f"(found {len(image_files)}, RAM protection)")
        # Use evenly spaced indices so we get diverse patients
        indices = np.linspace(0, len(image_files) - 1,
                              max_samples, dtype=int)
        image_files = [image_files[i] for i in indices]

    images_list, masks_list = [], []
    skipped = 0

    print(f"[DataLoader] Loading {len(image_files)} samples "
          f"from {dataset_dir} ...")

    for fname in tqdm(image_files, unit="img"):
        img_path  = os.path.join(images_dir, fname)
        mask_path = os.path.join(masks_dir,  fname)

        if not os.path.exists(mask_path):
            skipped += 1
            continue

        try:
            img  = load_image(img_path)
            mask = load_mask(mask_path)
            images_list.append(img)
            masks_list.append(mask)
        except Exception as e:
            print(f"  [WARN] Skipping {fname}: {e}")
            skipped += 1

    if len(images_list) == 0:
        raise ValueError(
            "No valid image-mask pairs found. "
            "Check your dataset directory structure."
        )

    print(f"[DataLoader] Loaded {len(images_list)} pairs "
          f"({skipped} skipped).")

    X = np.array(images_list, dtype=np.float32)
    y = np.array(masks_list,  dtype=np.float32)

    print(f"[DataLoader] RAM used by arrays: "
          f"{(X.nbytes + y.nbytes) / 1024**2:.1f} MB")

    # ── Split: 70% train / 15% val / 15% test ──
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(1.0 - TRAIN_RATIO), random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=seed
    )

    print(f"[DataLoader] Split — "
          f"Train: {len(X_train)}, "
          f"Val: {len(X_val)}, "
          f"Test: {len(X_test)}")

    # ── Augment training set if requested ──────
    if augment_train and len(X_train) > 0:
        X_train, y_train = _augment_dataset(X_train, y_train)
        print(f"[DataLoader] After augmentation — Train: {len(X_train)}")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ──────────────────────────────────────────────
# Internal Augmentation Helper
# ──────────────────────────────────────────────
def _augment_dataset(X: np.ndarray,
                     y: np.ndarray) -> tuple:
    """
    Apply the augmentation pipeline to every sample and append
    augmented copies to the original data (doubles training set).
    """
    aug_pipeline = get_augmentation_pipeline()
    aug_images, aug_masks = [], []

    for img, mask in zip(X, y):
        img_uint8  = (img[:, :, 0]  * 255).astype(np.uint8)
        mask_uint8 = (mask[:, :, 0] * 255).astype(np.uint8)

        result = aug_pipeline(image=img_uint8, mask=mask_uint8)

        aug_img  = result["image"].astype(np.float32) / 255.0
        aug_mask = (result["mask"].astype(np.float32) / 255.0 > 0.5).astype(np.float32)

        aug_images.append(np.expand_dims(aug_img,  axis=-1))
        aug_masks.append(np.expand_dims(aug_mask, axis=-1))

    X_aug = np.concatenate([X, np.array(aug_images, dtype=np.float32)], axis=0)
    y_aug = np.concatenate([y, np.array(aug_masks,  dtype=np.float32)], axis=0)

    return X_aug, y_aug


# ──────────────────────────────────────────────
# Quick sanity-check entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(dataset_path)
    print("Shapes:")
    print(f"  X_train : {X_train.shape}  y_train : {y_train.shape}")
    print(f"  X_val   : {X_val.shape}    y_val   : {y_val.shape}")
    print(f"  X_test  : {X_test.shape}   y_test  : {y_test.shape}")