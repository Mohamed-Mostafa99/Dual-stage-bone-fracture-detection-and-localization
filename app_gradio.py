"""
Dual-Stage Bone Fracture Detection & Localization System
--------------------------------------------------------
Stage 1: Three-model CNN ensemble (DenseNet201 + ResNet152V2 + VGG16) for binary
         fracture screening with an 80% confidence clinical safety gate.
Stage 2: YOLOv8m object detector with 2D-FFT High-Frequency Emphasis (HFE)
         preprocessing for precise fracture localization.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# ==============================================================================
# Configuration & Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

STAGE1_INPUT_SIZE = (224, 224)
STAGE2_MAX_DIM = 640
CONFIDENCE_GATE_PCT = 80.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
FFT_CUTOFF_RATIO = 0.05
FFT_BOOST_FACTOR = 0.5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CLAHE_FILTER = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP_LIMIT,
    tileGridSize=CLAHE_TILE_GRID_SIZE,
)


# ==============================================================================
# Model Discovery & Initialization
# ==============================================================================
def _discover_model(directory: Path, pattern: str) -> Optional[Path]:
    """Return the first matching model file in the target directory, if present."""
    if not directory.exists():
        return None
    matches = sorted(directory.glob(pattern))
    return matches[0] if matches else None


STAGE1_PATH = _discover_model(MODELS_DIR, "*.keras")
STAGE2_PATH = _discover_model(MODELS_DIR, "*.pt")

logger.info("Loading Stage 1 classifier: %s", STAGE1_PATH or "Not found in ./models/")
cls_model: Optional[tf.keras.Model] = (
    tf.keras.models.load_model(str(STAGE1_PATH), compile=False) if STAGE1_PATH else None
)

logger.info("Loading Stage 2 detector: %s", STAGE2_PATH or "Not found in ./models/")
yolo_model: Optional[YOLO] = YOLO(str(STAGE2_PATH)) if STAGE2_PATH else None


@tf.function(reduce_retracing=True)
def _stage1_forward(input_tensor: tf.Tensor) -> tf.Tensor:
    """Graph-compiled forward pass for faster single-image CPU inference."""
    return cls_model(input_tensor, training=False)


# Warm up TensorFlow graph at startup to eliminate first-request compilation overhead
if cls_model is not None:
    logger.info("Warming up Stage 1 inference graph...")
    _ = _stage1_forward(tf.zeros((1, *STAGE1_INPUT_SIZE, 3), dtype=tf.float32))
    logger.info("Stage 1 ready.")


# ==============================================================================
# Digital Image Processing (DIP) Pipelines
# ==============================================================================
def normalize_photometric_polarity(gray: np.ndarray) -> np.ndarray:
    """Invert radiographs with bright backgrounds to ensure consistent dark-background polarity."""
    border_mean = float(
        np.mean([gray[0, :].mean(), gray[-1, :].mean(), gray[:, 0].mean(), gray[:, -1].mean()])
    )
    return (255 - gray) if border_mean > 127.0 else gray


def preprocess_stage1(gray: np.ndarray) -> np.ndarray:
    """Resize, denoise (3x3 median filter), and enhance contrast (CLAHE) for Stage 1."""
    resized = cv2.resize(gray, STAGE1_INPUT_SIZE, interpolation=cv2.INTER_AREA)
    denoised = cv2.medianBlur(resized, 3)
    return CLAHE_FILTER.apply(denoised)


def preprocess_fft_hfe(gray: np.ndarray, max_dim: int = STAGE2_MAX_DIM) -> np.ndarray:
    """
    Apply 2D-FFT High-Frequency Emphasis (HFE) to sharpen cortical bone edges
    and hairline fracture lines prior to Stage 2 YOLO localization.
    """
    height, width = gray.shape
    scale = min(1.0, max_dim / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    img_float = gray.astype(np.float32)
    freq_shifted = np.fft.fftshift(np.fft.fft2(img_float))

    rows, cols = img_float.shape
    y_grid, x_grid = np.ogrid[:rows, :cols]
    dist_sq = (y_grid - rows // 2) ** 2 + (x_grid - cols // 2) ** 2
    cutoff_d0 = max(1.0, FFT_CUTOFF_RATIO * min(rows, cols))

    gaussian_highpass = 1.0 - np.exp(-dist_sq / (2.0 * cutoff_d0**2))
    hfe_filter = 1.0 + FFT_BOOST_FACTOR * gaussian_highpass

    enhanced = np.real(np.fft.ifft2(np.fft.ifftshift(freq_shifted * hfe_filter)))
    return np.clip(enhanced, 0, 255).astype(np.uint8)


# ==============================================================================
# Dual-Stage Clinical Inference Pipeline
# ==============================================================================
def analyze_radiograph(
    img_rgb: Optional[np.ndarray],
    conf_threshold: float = 0.25,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Run the dual-stage fracture screening and localization pipeline on an input X-ray."""
    if img_rgb is None:
        return None, None, "Please upload an X-ray radiograph to begin analysis."

    t_start = time.perf_counter()

    # Convert to grayscale and standardize background polarity
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = normalize_photometric_polarity(gray)

    # Generate decoupled CLAHE display image for clinician review
    clinician_display = cv2.cvtColor(CLAHE_FILTER.apply(gray), cv2.COLOR_GRAY2RGB)
    t_prep = time.perf_counter()

    # Stage 1: Binary classification + 80% clinical safety gate
    run_stage2 = True
    if cls_model is not None:
        s1_gray = preprocess_stage1(gray)
        s1_input = np.expand_dims(
            cv2.cvtColor(s1_gray, cv2.COLOR_GRAY2RGB).astype(np.float32), axis=0
        )
        preds = _stage1_forward(tf.convert_to_tensor(s1_input)).numpy()[0]

        if len(preds) == 1:
            prob_normal = float(preds[0])
            prob_fracture = 1.0 - prob_normal
        else:
            prob_fracture, prob_normal = float(preds[0]), float(preds[1])

        confidence_pct = max(prob_fracture, prob_normal) * 100.0

        if confidence_pct < CONFIDENCE_GATE_PCT:
            decision = (
                f"UNCERTAIN ({confidence_pct:.1f}% < {CONFIDENCE_GATE_PCT:.0f}% Safety Gate)\n"
                "Action: Radiologist review required — Stage 2 localization activated."
            )
            run_stage2 = True
        elif prob_fracture >= 0.5:
            decision = (
                f"FRACTURE DETECTED (Confidence: {confidence_pct:.1f}%)\n"
                "Action: Stage 2 localization activated."
            )
            run_stage2 = True
        else:
            decision = (
                f"NORMAL BONE (Confidence: {confidence_pct:.1f}%)\n"
                "Action: Cleared by Stage 1 — Stage 2 skipped."
            )
            run_stage2 = False
    else:
        decision = "Warning: Stage 1 model (.keras) not found in ./models/."

    t_stage1 = time.perf_counter()

    # Stage 2: YOLOv8m localization on 2D-FFT HFE enhanced radiograph
    localization_display = clinician_display.copy()
    if yolo_model is not None and run_stage2:
        fft_bgr = cv2.cvtColor(preprocess_fft_hfe(gray), cv2.COLOR_GRAY2BGR)
        result = yolo_model.predict(fft_bgr, conf=conf_threshold, verbose=False)[0]
        localization_display = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
        decision += f"\nStage 2 Detections (YOLOv8m): {len(result.boxes)} region(s)"
    elif yolo_model is None:
        decision += "\nWarning: Stage 2 YOLO weights (.pt) not found in ./models/."

    t_stage2 = time.perf_counter()

    logger.info(
        "Inference timing | Prep: %.2fs | Stage 1: %.2fs | Stage 2: %.2fs | Total: %.2fs",
        t_prep - t_start,
        t_stage1 - t_prep,
        t_stage2 - t_stage1,
        t_stage2 - t_start,
    )
    return clinician_display, localization_display, decision


# ==============================================================================
# Gradio User Interface
# ==============================================================================
def build_interface() -> gr.Blocks:
    """Construct the Gradio web application for local clinical demonstration."""
    with gr.Blocks(title="Dual-Stage Bone Fracture Detection System") as app:
        gr.Markdown("## Dual-Stage Bone Fracture Detection & Localization System")
        gr.Markdown(
            "Upload an X-ray radiograph to run Stage 1 ensemble screening (80% safety gate) "
            "and Stage 2 YOLOv8m localization with 2D-FFT High-Frequency Emphasis."
        )

        with gr.Row():
            input_image = gr.Image(
                type="numpy",
                label="Input X-Ray Radiograph",
                height=260,
            )
            with gr.Column():
                conf_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.80,
                    value=0.25,
                    step=0.05,
                    label="Stage 2 YOLO Confidence Threshold",
                )
                analyze_btn = gr.Button("Analyze Radiograph", variant="primary")
                decision_box = gr.Textbox(
                    label="Clinical Decision & Safety Gate Status",
                    lines=4,
                    interactive=False,
                )

        with gr.Row():
            output_display = gr.Image(
                label="1. Clinician Display (CLAHE Enhanced)",
                height=380,
            )
            output_yolo = gr.Image(
                label="2. Stage 2 Fracture Localization (YOLOv8m)",
                height=380,
            )

        analyze_btn.click(
            fn=analyze_radiograph,
            inputs=[input_image, conf_slider],
            outputs=[output_display, output_yolo, decision_box],
        )

    return app


if __name__ == "__main__":
    demo = build_interface()
    demo.launch(inbrowser=True)