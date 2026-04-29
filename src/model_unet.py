"""
model_unet.py
-------------
U-Net architecture for Brain Tumor Segmentation built with TensorFlow/Keras.

Architecture Overview
---------------------
    Input (128×128×1)
        │
        ├─ Encoder Block 1 → Skip 1 → MaxPool
        ├─ Encoder Block 2 → Skip 2 → MaxPool
        ├─ Encoder Block 3 → Skip 3 → MaxPool
        ├─ Encoder Block 4 → Skip 4 → MaxPool
        │
        ├─ Bottleneck
        │
        ├─ Decoder Block 4 ← UpSample + Skip 4
        ├─ Decoder Block 3 ← UpSample + Skip 3
        ├─ Decoder Block 2 ← UpSample + Skip 2
        ├─ Decoder Block 1 ← UpSample + Skip 1
        │
        └─ Output Conv (1×1, sigmoid) → (128×128×1)

Loss Functions:
    - Dice Loss
    - Binary Cross-Entropy + Dice Loss (combined)

Metrics:
    - Dice Coefficient
    - IoU (Intersection over Union)
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ──────────────────────────────────────────────
# Custom Metrics & Loss Functions
# ──────────────────────────────────────────────

def dice_coefficient(y_true: tf.Tensor,
                     y_pred: tf.Tensor,
                     smooth: float = 1e-6) -> tf.Tensor:
    """
    Compute the Dice Similarity Coefficient (DSC).

    DSC = (2 * |A ∩ B|) / (|A| + |B|)

    Parameters
    ----------
    y_true : tf.Tensor  Binary ground-truth mask.
    y_pred : tf.Tensor  Predicted probability mask.
    smooth : float      Smoothing factor to avoid division by zero.

    Returns
    -------
    tf.Tensor  Scalar dice coefficient in [0, 1].
    """
    y_true_flat = tf.keras.backend.flatten(y_true)
    y_pred_flat = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_flat * y_pred_flat)
    return (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_flat) +
        tf.keras.backend.sum(y_pred_flat) + smooth
    )


def dice_loss(y_true: tf.Tensor,
              y_pred: tf.Tensor) -> tf.Tensor:
    """
    Dice Loss = 1 − Dice Coefficient.

    Parameters
    ----------
    y_true : tf.Tensor
    y_pred : tf.Tensor

    Returns
    -------
    tf.Tensor  Scalar loss value.
    """
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true: tf.Tensor,
                  y_pred: tf.Tensor) -> tf.Tensor:
    """
    Combined Binary Cross-Entropy + Dice Loss.

    Using BCE alone can lead to class-imbalance issues in segmentation;
    adding Dice Loss helps the model focus on the tumour region.

    Parameters
    ----------
    y_true : tf.Tensor
    y_pred : tf.Tensor

    Returns
    -------
    tf.Tensor  Scalar combined loss.
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def iou_score(y_true: tf.Tensor,
              y_pred: tf.Tensor,
              threshold: float = 0.5,
              smooth: float = 1e-6) -> tf.Tensor:
    """
    Intersection over Union (Jaccard Index).

    IoU = |A ∩ B| / |A ∪ B|

    Parameters
    ----------
    y_true     : tf.Tensor  Ground-truth mask.
    y_pred     : tf.Tensor  Raw prediction (probabilities).
    threshold  : float      Binarisation threshold.
    smooth     : float      Smoothing constant.

    Returns
    -------
    tf.Tensor  Scalar IoU in [0, 1].
    """
    y_pred_bin = tf.cast(y_pred > threshold, tf.float32)
    y_true_f   = tf.keras.backend.flatten(y_true)
    y_pred_f   = tf.keras.backend.flatten(y_pred_bin)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    union        = tf.keras.backend.sum(y_true_f) + \
                   tf.keras.backend.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


# ──────────────────────────────────────────────
# Building Blocks
# ──────────────────────────────────────────────

def conv_block(x: tf.Tensor,
               filters: int,
               kernel_size: int = 3,
               dropout_rate: float = 0.1) -> tf.Tensor:
    """
    Double Convolution Block: Conv → BN → ReLU → Conv → BN → ReLU.

    Each convolution uses 'same' padding to preserve spatial dimensions.
    Batch Normalisation accelerates convergence and acts as regulariser.
    An optional Dropout layer reduces overfitting.

    Parameters
    ----------
    x            : tf.Tensor  Input feature map.
    filters      : int        Number of convolutional filters.
    kernel_size  : int        Size of the convolution kernel (default 3).
    dropout_rate : float      Dropout probability (0 = disabled).

    Returns
    -------
    tf.Tensor  Processed feature map (same H×W, `filters` channels).
    """
    # First convolution
    x = layers.Conv2D(filters, kernel_size, padding="same",
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Second convolution
    x = layers.Conv2D(filters, kernel_size, padding="same",
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)

    return x


def encoder_block(x: tf.Tensor,
                  filters: int,
                  dropout_rate: float = 0.1):
    """
    Encoder block: Conv Block followed by MaxPooling.

    Returns both the skip-connection feature map (before pooling) and
    the downsampled output (after pooling).

    Parameters
    ----------
    x            : tf.Tensor  Input tensor.
    filters      : int        Number of filters for conv_block.
    dropout_rate : float      Dropout probability inside conv_block.

    Returns
    -------
    skip : tf.Tensor  Feature map before pooling (used as skip connection).
    pool : tf.Tensor  Downsampled feature map (H/2 × W/2).
    """
    skip = conv_block(x, filters, dropout_rate=dropout_rate)
    pool = layers.MaxPooling2D(pool_size=(2, 2))(skip)
    return skip, pool


def decoder_block(x: tf.Tensor,
                  skip: tf.Tensor,
                  filters: int,
                  dropout_rate: float = 0.1) -> tf.Tensor:
    """
    Decoder block: UpSampling → Concatenate skip → Conv Block.

    Bilinear upsampling doubles spatial resolution then the skip
    connection from the matching encoder level is concatenated to
    restore fine-grained spatial information.

    Parameters
    ----------
    x            : tf.Tensor  Input from previous decoder level.
    skip         : tf.Tensor  Skip connection from encoder.
    filters      : int        Number of filters for conv_block.
    dropout_rate : float      Dropout probability inside conv_block.

    Returns
    -------
    tf.Tensor  Decoded feature map.
    """
    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
    x = layers.Concatenate()([x, skip])
    x = conv_block(x, filters, dropout_rate=dropout_rate)
    return x


# ──────────────────────────────────────────────
# U-Net Model
# ──────────────────────────────────────────────

def build_unet(input_shape: tuple = (128, 128, 1),
               base_filters: int = 64) -> Model:
    """
    Construct the complete U-Net model.

    The network follows the classic U-Net layout with four encoder
    levels, a bottleneck, and four symmetric decoder levels.

    Filter progression (encoder → bottleneck):
        64 → 128 → 256 → 512 → 1024

    Parameters
    ----------
    input_shape  : tuple  (H, W, C) — default (128, 128, 1) for
                           single-channel MRI.
    base_filters : int    Filters at the first encoder level; each
                          subsequent level doubles this count.

    Returns
    -------
    tf.keras.Model
        Compiled-ready U-Net model.  Output shape: (H, W, 1).
    """
    inputs = layers.Input(shape=input_shape, name="mri_input")

    # ── Encoder ────────────────────────────────
    # Level 1: 64 filters, 128×128
    s1, p1 = encoder_block(inputs, base_filters,       dropout_rate=0.1)
    # Level 2: 128 filters, 64×64
    s2, p2 = encoder_block(p1,     base_filters * 2,   dropout_rate=0.1)
    # Level 3: 256 filters, 32×32
    s3, p3 = encoder_block(p2,     base_filters * 4,   dropout_rate=0.2)
    # Level 4: 512 filters, 16×16
    s4, p4 = encoder_block(p3,     base_filters * 8,   dropout_rate=0.2)

    # ── Bottleneck ─────────────────────────────
    # 1024 filters, 8×8
    b = conv_block(p4, base_filters * 16, dropout_rate=0.3)

    # ── Decoder ────────────────────────────────
    # Level 4: 512 filters, 16×16
    d4 = decoder_block(b,  s4, base_filters * 8,  dropout_rate=0.2)
    # Level 3: 256 filters, 32×32
    d3 = decoder_block(d4, s3, base_filters * 4,  dropout_rate=0.2)
    # Level 2: 128 filters, 64×64
    d2 = decoder_block(d3, s2, base_filters * 2,  dropout_rate=0.1)
    # Level 1:  64 filters, 128×128
    d1 = decoder_block(d2, s1, base_filters,       dropout_rate=0.1)

    # ── Output Head ────────────────────────────
    # 1×1 convolution collapses channels; sigmoid produces [0,1] probability
    outputs = layers.Conv2D(1, kernel_size=1, padding="same",
                            activation="sigmoid",
                            name="segmentation_mask")(d1)

    model = Model(inputs, outputs, name="BrainTumorUNet")
    return model


def compile_model(model: Model,
                  learning_rate: float = 1e-4) -> Model:
    """
    Compile the U-Net with Adam optimiser and combined BCE+Dice loss.

    Parameters
    ----------
    model         : tf.keras.Model  Uncompiled U-Net.
    learning_rate : float           Initial learning rate.

    Returns
    -------
    tf.keras.Model  Compiled model ready for training.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_score, "accuracy"],
    )
    return model


# ──────────────────────────────────────────────
# Entry point: print model summary
# ──────────────────────────────────────────────
if __name__ == "__main__":
    unet = build_unet()
    unet = compile_model(unet)
    unet.summary()
    print(f"\nTotal parameters: {unet.count_params():,}")
