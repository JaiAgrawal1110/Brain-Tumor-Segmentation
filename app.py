"""
app.py
------
Streamlit web interface for the Brain Tumor Segmentation system.

Features
--------
- Upload any MRI scan (PNG / JPG / JPEG / TIFF / BMP)
- Display the original image, probability heat-map, binary mask, and overlay
- Download the predicted mask or overlay with one click
- Shows confidence percentage and a tumour-area estimate

Run
---
    streamlit run app.py

Requirements
------------
    pip install streamlit tensorflow opencv-python matplotlib numpy Pillow
"""

import io
import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Allow importing from src/ ──────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from predict    import predict_single, load_model
from model_unet import dice_coefficient, iou_score, bce_dice_loss
from utils      import overlay_mask_on_image


# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }

    /* Cards */
    .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }

    /* Metric badges */
    .metric-badge {
        display: inline-block;
        background: rgba(0,200,150,0.15);
        border: 1px solid rgba(0,200,150,0.4);
        border-radius: 8px;
        padding: 0.35rem 0.9rem;
        font-size: 1rem;
        font-weight: 600;
        color: #00e6b0;
        margin: 0.25rem 0.4rem 0.25rem 0;
    }

    .metric-label {
        font-size: 0.72rem;
        color: #8899aa;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.15rem;
    }

    /* Section headings */
    .section-head {
        font-size: 1.05rem;
        font-weight: 700;
        color: #c8d6e5;
        border-left: 3px solid #00e6b0;
        padding-left: 0.65rem;
        margin: 1rem 0 0.6rem;
    }

    /* Warning banner */
    .warn-box {
        background: rgba(255, 170, 0, 0.12);
        border: 1px solid rgba(255,170,0,0.4);
        border-radius: 8px;
        padding: 0.7rem 1rem;
        color: #ffd280;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar — Configuration
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    model_path = st.text_input(
        "Model path",
        value=os.path.join("models", "best_model.h5"),
        help="Relative or absolute path to the trained .h5 model file.",
    )

    threshold = st.slider(
        "Segmentation threshold",
        min_value=0.10, max_value=0.90,
        value=0.50, step=0.05,
        help="Pixels with predicted probability above this value are labelled as tumour.",
    )

    overlay_alpha = st.slider(
        "Overlay opacity",
        min_value=0.10, max_value=0.90,
        value=0.40, step=0.05,
    )

    overlay_color = st.selectbox(
        "Overlay colour",
        options=["Green", "Red", "Cyan", "Yellow"],
    )

    st.markdown("---")
    st.markdown(
        "📂 **Dataset**: `dataset/images/` & `dataset/masks/`\n\n"
        "📖 [Documentation](https://github.com/)\n\n"
        "🔧 Model: U-Net (TensorFlow/Keras)"
    )


# Colour map
COLOR_MAP = {
    "Green":  (0, 255, 0),
    "Red":    (255, 50, 50),
    "Cyan":   (0, 230, 255),
    "Yellow": (255, 230, 0),
}
_ov_color = COLOR_MAP[overlay_color]


# ──────────────────────────────────────────────
# Model Loader (cached)
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading U-Net model…")
def get_model(path: str):
    """Cache model across Streamlit reruns."""
    try:
        return load_model(path), None
    except FileNotFoundError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Unexpected error loading model: {e}"


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("# 🧠 Brain Tumor Segmentation")
st.markdown(
    "Upload an MRI scan and the U-Net model will automatically identify "
    "and highlight potential tumour regions."
)

# Model status
model, load_error = get_model(model_path)
if load_error:
    st.markdown(
        f'<div class="warn-box">⚠️ {load_error}<br>'
        'Run <code>python src/train.py</code> to generate the model first.</div>',
        unsafe_allow_html=True,
    )
else:
    st.success("✅ Model loaded and ready.", icon="✅")

st.markdown("---")


# ──────────────────────────────────────────────
# File Upload
# ──────────────────────────────────────────────
st.markdown('<div class="section-head">Upload MRI Scan</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Choose an MRI image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    help="Supported: PNG, JPG, JPEG, TIFF, BMP",
)

if uploaded is not None and model is not None:

    # ── Save upload to temp file ──────────────
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    # ── Inference ────────────────────────────
    with st.spinner("🔬 Running segmentation…"):
        try:
            mask_raw, _ = predict_single(
                tmp_path,
                model_path=model_path,
                threshold=threshold,
                save_results=False,
            )

            # Load original for display
            orig_bgr = cv2.imread(tmp_path)
            orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
            orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
            orig_norm = orig_gray.astype(np.float32) / 255.0

            # Resize mask to original dimensions
            h, w = orig_norm.shape
            mask_resized = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_float = (mask_resized > 0).astype(np.float32)

            # Probability map (model output before binarisation)
            import tensorflow as tf
            img_resized = cv2.resize(orig_gray, (128, 128)).astype(np.float32) / 255.0
            batch = img_resized[np.newaxis, :, :, np.newaxis]
            prob_map_raw = model.predict(batch, verbose=0)[0, :, :, 0]
            prob_map = cv2.resize(prob_map_raw, (w, h))

            # Colour overlay
            overlay_rgb = overlay_mask_on_image(
                orig_norm, mask_float,
                alpha=overlay_alpha,
                color=_ov_color,
            )

            success = True
        except Exception as e:
            st.error(f"Segmentation failed: {e}")
            success = False

    if success:
        # ── Metrics ──────────────────────────────
        tumour_px    = int(np.sum(mask_float > 0))
        total_px     = int(mask_float.size)
        tumour_pct   = tumour_px / total_px * 100
        max_conf     = float(np.max(prob_map)) * 100
        mean_conf    = float(np.mean(prob_map[mask_float > 0])) * 100 if tumour_px > 0 else 0.0

        st.markdown('<div class="section-head">Segmentation Results</div>',
                    unsafe_allow_html=True)

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.markdown('<div class="metric-label">Tumour Area</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-badge">{tumour_pct:.2f}%</div>',
                        unsafe_allow_html=True)
        with col_m2:
            st.markdown('<div class="metric-label">Peak Confidence</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-badge">{max_conf:.1f}%</div>',
                        unsafe_allow_html=True)
        with col_m3:
            st.markdown('<div class="metric-label">Mean Confidence (ROI)</div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="metric-badge">{mean_conf:.1f}%</div>',
                        unsafe_allow_html=True)

        st.markdown("---")

        # ── Image Grid ───────────────────────────
        st.markdown('<div class="section-head">Visual Analysis</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.image(orig_rgb, caption="Original MRI", use_column_width=True)
        with c2:
            prob_display = (prob_map * 255).astype(np.uint8)
            prob_colour  = cv2.applyColorMap(prob_display, cv2.COLORMAP_HOT)
            prob_colour  = cv2.cvtColor(prob_colour, cv2.COLOR_BGR2RGB)
            st.image(prob_colour, caption="Probability Heat-Map", use_column_width=True)
        with c3:
            mask_display = (mask_float * 255).astype(np.uint8)
            st.image(mask_display, caption=f"Binary Mask (t={threshold})",
                     use_column_width=True)
        with c4:
            st.image(overlay_rgb, caption="Tumour Overlay", use_column_width=True)

        st.markdown("---")

        # ── Download Section ──────────────────────
        st.markdown('<div class="section-head">Download Results</div>', unsafe_allow_html=True)
        dl1, dl2, dl3 = st.columns(3)

        # Helper: convert numpy image → bytes
        def _to_png_bytes(arr: np.ndarray) -> bytes:
            pil_img = Image.fromarray(arr.astype(np.uint8))
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            return buf.getvalue()

        with dl1:
            st.download_button(
                "⬇ Download Mask",
                data=_to_png_bytes(mask_display),
                file_name=f"{os.path.splitext(uploaded.name)[0]}_mask.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "⬇ Download Overlay",
                data=_to_png_bytes(overlay_rgb),
                file_name=f"{os.path.splitext(uploaded.name)[0]}_overlay.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "⬇ Download Heat-Map",
                data=_to_png_bytes(prob_colour),
                file_name=f"{os.path.splitext(uploaded.name)[0]}_heatmap.png",
                mime="image/png",
                use_container_width=True,
            )

        # ── Disclaimer ────────────────────────────
        st.markdown("""
<div class="warn-box">
⚕️ <strong>Medical Disclaimer:</strong> This tool is for educational and research purposes only.
It is <em>not</em> a certified medical diagnostic device. Always consult a qualified radiologist
or medical professional for clinical decisions.
</div>
""", unsafe_allow_html=True)

    # Cleanup temp file
    try:
        os.unlink(tmp_path)
    except OSError:
        pass

elif uploaded is not None and model is None:
    st.warning("Please ensure the model is loaded before uploading an image.")
else:
    # Placeholder info when no image is uploaded
    st.markdown("""
<div class="card">
<p style="color:#8899aa; text-align:center; padding: 1.5rem 0;">
    📤 Upload an MRI image using the panel above to begin segmentation.
</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("### How it works")
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.markdown("**1. Upload**\n\nDrop your MRI scan (PNG/JPG) into the uploader.")
    with col_b:
        st.markdown("**2. Preprocess**\n\nImage is resized to 128×128 and normalised.")
    with col_c:
        st.markdown("**3. U-Net Inference**\n\nThe trained model predicts a pixel-wise tumour probability map.")
    with col_d:
        st.markdown("**4. Visualise**\n\nResults are displayed as mask and colour overlay — downloadable instantly.")
