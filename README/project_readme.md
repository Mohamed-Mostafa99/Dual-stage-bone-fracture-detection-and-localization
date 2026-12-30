# Dual-Stage Bone Fracture Detection & Localization System

A computer-aided diagnosis (CAD) pipeline for radiographic bone fracture screening and spatial localization. The system decouples global fracture classification (**Stage 1**) from precise bounding-box localization (**Stage 2**), linked by an **80% Clinical Safety Gate** and an independent **CLAHE Clinician Display**.

---

## System Architecture

1. **Automated Polarity Check:** Standardizes input radiographs by inverting grayscale intensities if the mean border intensity exceeds `127`.
2. **Stage 1 — Global Fracture Screening:**
   - **Model:** 3-Model Feature Fusion Ensemble (`DenseNet201` + `ResNet152V2` + `VGG16`).
   - **Preprocessing:** Resize (`224×224`) → Median Filter (`3×3`) → CLAHE (`8×8`, clip `2.0`).
   - **Data Integrity:** Audited via rotation-invariant perceptual hashing (pHash) to eliminate duplicate and leakage-prone scans.
3. **Clinical Safety Gate (`80.0%` Threshold):**
   - **Uncertain (`< 80%`):** Flagged for radiologist review; Stage 2 is automatically activated.
   - **Fractured (`≥ 80%`):** Flagged as positive; Stage 2 is activated.
   - **Normal (`≥ 80%`):** Cleared by Stage 1; Stage 2 is skipped.
4. **Stage 2 — Fracture Localization:**
   - **Model:** `YOLOv8m` trained on patient-isolated `GRAZPEDWRI-DX` wrist radiographs (`GroupShuffleSplit` on `patient_id`).
   - **Preprocessing:** 2D-FFT High-Frequency Emphasis (HFE) to sharpen cortical bone edges.
5. **Clinician Display:** Full-resolution CLAHE-enhanced radiograph displayed independently for human inspection.

---

## Project Structure

```text
Fracture_Project/
├── app_gradio.py                 # Local Gradio web interface for dual-stage inference
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation and setup guide
├── fracture_project_report.pdf   # Full technical report
├── training_notebook.ipynb       # Google Colab training & evaluation notebook
├── models/
│   ├── *.keras                   # Stage 1 ensemble model weights
│   └── *.pt                      # Stage 2 YOLOv8m localization weights
└── validation_samples/           # Sample inference screenshots & demo video
```

---

## Local Setup & Execution

### Prerequisites
- Python 3.10 – 3.13
- Trained model weights placed inside the `models/` directory (`.keras` for Stage 1 and `.pt` for Stage 2).

### 1. Install Dependencies
Open a terminal inside the project folder and run:

```bash
pip install -r requirements.txt
```

*(Note: If you encounter a NumPy/TensorFlow compatibility error on Python 3.13, run `pip install "numpy<2.2"`.)*

### 2. Launch the Application
```bash
python app_gradio.py
```

The Gradio interface will automatically open in your browser at `http://127.0.0.1:7860`. Upload any X-ray radiograph and click **Analyze X-Ray** to view the Stage 1 decision, Safety Gate status, Clinician Display, and Stage 2 YOLOv8m localization.

---

## Performance & Hardware Notes

- **Local CPU Inference:** On a standard Windows workstation running CPU-only TensorFlow execution, the complete dual-stage pipeline takes approximately **148.6 seconds per radiograph** due to sequential execution of the three deep backbones in Stage 1.
- **GPU Acceleration:** On GPU-enabled environments (e.g., Google Colab T4/L4/A100 or Linux with CUDA), end-to-end inference completes in a few seconds.
- **Future Optimization:** Planned improvements include exporting Stage 1 to **ONNX Runtime / TensorRT**, applying **FP16/INT8 quantization**, and **knowledge distillation** for faster local deployment.