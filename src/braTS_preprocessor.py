"""
brats_preprocessor.py
---------------------
Converts BraTS2020 3D NIfTI volumes → 2D PNG slices
compatible with the existing data_loader.py pipeline.

Run ONCE before training:
    python src/brats_preprocessor.py --brats_dir MICCAI_BraTS2020_TrainingData
"""

import os
import sys
import argparse
import numpy as np
import cv2
import nibabel as nib
from tqdm import tqdm

# ── Output directories (matches data_loader.py expectations) ──
OUTPUT_IMAGES = "dataset/images"
OUTPUT_MASKS  = "dataset/masks"

# ── Which MRI modality to use as the grayscale input ──
# Options: "flair" | "t1" | "t1ce" | "t2"
# FLAIR is best for whole-tumour visibility
MODALITY = "flair"

# ── Only save slices where tumour occupies at least this % of pixels ──
MIN_TUMOUR_FRACTION = 0.005   # 0.5%  — filters out almost-empty slices


def normalise_volume(vol: np.ndarray) -> np.ndarray:
    """Min-max normalise a 3D MRI volume to [0, 1]."""
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    return ((vol - vmin) / (vmax - vmin)).astype(np.float32)


def convert_brats(brats_dir: str,
                  modality: str = MODALITY,
                  min_frac: float = MIN_TUMOUR_FRACTION) -> None:
    """
    Walk BraTS2020 training directory, extract 2D axial slices,
    and save them as PNG files in dataset/images/ and dataset/masks/.

    Parameters
    ----------
    brats_dir : str   Path to MICCAI_BraTS2020_TrainingData/
    modality  : str   MRI modality key ('flair', 't1', 't1ce', 't2')
    min_frac  : float Minimum tumour pixel fraction to keep a slice
    """
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_MASKS,  exist_ok=True)

    patient_dirs = sorted([
        d for d in os.listdir(brats_dir)
        if os.path.isdir(os.path.join(brats_dir, d))
        and d.startswith("BraTS20_Training_")
    ])

    if not patient_dirs:
        print(f"[ERROR] No BraTS20_Training_* folders found in '{brats_dir}'")
        print("  Make sure you point to the folder that contains BraTS20_Training_001, etc.")
        sys.exit(1)

    print(f"Found {len(patient_dirs)} patient volumes.")
    print(f"Modality: {modality.upper()} | Min tumour fraction: {min_frac:.3f}")
    print("Extracting 2D slices...\n")

    total_saved = 0
    total_skipped = 0

    for patient_id in tqdm(patient_dirs, desc="Patients"):
        patient_path = os.path.join(brats_dir, patient_id)

        # ── Locate NIfTI files ────────────────────
        img_file  = os.path.join(patient_path, f"{patient_id}_{modality}.nii")
        seg_file  = os.path.join(patient_path, f"{patient_id}_seg.nii")

        # Also try .nii.gz
        if not os.path.exists(img_file):
            img_file = img_file + ".gz"
        if not os.path.exists(seg_file):
            seg_file = seg_file + ".gz"

        if not os.path.exists(img_file) or not os.path.exists(seg_file):
            print(f"  [WARN] Missing files for {patient_id}, skipping.")
            continue

        # ── Load volumes ──────────────────────────
        img_vol = nib.load(img_file).get_fdata().astype(np.float32)
        seg_vol = nib.load(seg_file).get_fdata().astype(np.uint8)

        # Normalise image to [0, 1]
        img_vol = normalise_volume(img_vol)

        # BraTS label remapping: {0,1,2,4} → binary tumour mask {0,1}
        # All non-zero labels = tumour
        seg_bin = (seg_vol > 0).astype(np.uint8)

        # ── Extract axial slices (axis=2 = Z axis) ──
        num_slices = img_vol.shape[2]

        for z in range(num_slices):
            img_slice  = img_vol[:, :, z]   # (240, 240)
            mask_slice = seg_bin[:, :, z]   # (240, 240)

            # Skip slices with very little/no tumour
            tumour_frac = mask_slice.sum() / mask_slice.size
            if tumour_frac < min_frac:
                total_skipped += 1
                continue

            # Convert to uint8 PNG
            img_png  = (img_slice  * 255).astype(np.uint8)
            mask_png = (mask_slice * 255).astype(np.uint8)

            # Unique filename: patientID_sliceZ
            fname = f"{patient_id}_z{z:03d}.png"

            cv2.imwrite(os.path.join(OUTPUT_IMAGES, fname), img_png)
            cv2.imwrite(os.path.join(OUTPUT_MASKS,  fname), mask_png)
            total_saved += 1

    print(f"\n✅ Done!")
    print(f"   Slices saved  : {total_saved}")
    print(f"   Slices skipped: {total_skipped} (below tumour threshold)")
    print(f"   Images → {OUTPUT_IMAGES}/")
    print(f"   Masks  → {OUTPUT_MASKS}/")
    print(f"\nYou can now run:  python src/train.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--brats_dir",
        type=str,
        required=True,
        help="Path to MICCAI_BraTS2020_TrainingData/ folder"
    )
    parser.add_argument(
        "--modality",
        type=str,
        default="flair",
        choices=["flair", "t1", "t1ce", "t2"],
        help="MRI modality to use as input image (default: flair)"
    )
    parser.add_argument(
        "--min_tumour",
        type=float,
        default=0.005,
        help="Min tumour pixel fraction to keep a slice (default: 0.005)"
    )
    args = parser.parse_args()

    convert_brats(args.brats_dir, args.modality, args.min_tumour)