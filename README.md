# 🚗 PlateScan Pro — Numeric-Only ALPR System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11-green.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B.svg?logo=Streamlit&logoColor=white)](https://streamlit.io/)

**PlateScan Pro** is a high-performance, two-stage Automatic License Plate Recognition (ALPR) system specialized for license plates that contain only numbers. Built with **YOLOv11** for spatial plate localization and a custom **CRNN (CNN + Bi-LSTM + CTC Loss)** for sequence transcription, the platform provides an interactive Streamlit-based web dashboard for real-time inference, security audits, and data exporting.

---



*   **Two-Stage Deep Learning Pipeline:** Combining state-of-the-art spatial detection (YOLOv11) with temporal sequence recognition (CRNN).
*   **Numeric Typographic Fine-Tuning:** The OCR reader is specifically fine-tuned on numeric-only plate formatting, resolving standard ambiguities (e.g., distinguishing between `0` and `8`).
*   **Interactive Web Dashboard:** Clean, responsive UI built with Streamlit offering:
    *   **Inference Methods:** Real-time webcam feed integration and drag-and-drop image uploads.
    *   **Live Metrics:** Computes inference speed in milliseconds and model confidence scores in real-time.
    *   **Security Blacklist Alerts:** Real-time warning alarms if a vehicle on the security blacklist is detected.
    *   **Session History:** Keeps a live audit log of scanned plates, exportable directly to **Excel/CSV**.
    *   **Model Performance Tab:** Dynamic dashboards displaying training losses, mAP curves, confusion matrices, and validation batches.

---

## 🧠 System Architecture

The pipeline processes input images in a sequential workflow:

```mermaid
graph TD
    A[Vehicle Image Input] --> B[YOLOv11 Nano Detector]
    B -->|Bounding Box Coords| C[ROI Extraction & Crop]
    C --> D[OpenCV Preprocessing & CLAHE Contrast Filter]
    D -->|128x32 Grayscale Tensor| E[CRNN Feature Extractor - CNN]
    E --> F[Sequence Modeler - Bidirectional LSTM]
    F --> G[CTC Loss Decoder]
    G --> H[Final Decoded Plate Text]
```

### 1. Detection Stage (YOLOv11 Nano)
- Trained on **35,000 vehicle images** to generalize detection across various weather, lighting conditions, and angles.
- Extracted license plate bounding boxes are processed in `< 50ms`.

### 2. Recognition Stage (CRNN + CTC)
- **CNN Backbone:** Extracts visual features from the cropped plate image.
- **Bidirectional LSTM:** Captures temporal patterns and dependencies of numbers from left-to-right and right-to-left.
- **CTC Loss:** Decodes variable-length sequences without requiring manual per-character alignment coordinates.

---

## 📈 Performance & Data Augmentation

A critical focus of this project was combating model overfitting and handling noisy environmental images. Initially, training the OCR model on 2,000 real license plate crops yielded a **52.25% "Perfect Match" accuracy** (where 100% of characters must be read correctly).

By implementing **Dynamic Data Augmentation** at training time, we simulated various real-world camera artifacts:
*   **Gaussian Noise & Motion Blur:** Simulating low-light CCTV noise and high-speed motion.
*   **Random Affine Transformations:** Adjusting shearing and rotation to handle camera angles.
*   **CLAHE Filter:** Enhancing local contrasts prior to OCR inference.

> [!TIP]
> **Key Result:** This data optimization strategy boosted the validation "Perfect Match" accuracy from **52.25% to 75%**, proving that structured data prep outperforms simple model parameter tuning.



```directory
DEEPLEARNINGPROJECT/
├── README.md                              # Main documentation (this file)
├── app.py                                 # Streamlit Web Dashboard application
├── alpr_pipeline.py                       # Unified YOLO + CRNN inference pipeline
├── model_ocr.py                           # PyTorch CRNN architecture definition
├── requirements.txt                       # Project python dependencies
├── data.yaml                              # YOLOv11 training config
├── plate_ocr_digits.pth                   # Fine-tuned PyTorch OCR weights (33MB)
├── Script_Presentation_Oral.md            # Speech notes for oral presentation
├── ETAT_DU_PROJET.md                      # Project timeline and tracking status
├── Rapport_ALPR_Final_40Pages.md          # Full 40-page academic report (French)
├── figures/                               # UML and architecture figures
│   ├── Figure_12_UML_Classes.png
│   └── Figure_CNN_Tenseurs.png
├── runs/detect/license_plate_detector/    # YOLOv11 training output, metrics & weights
│   ├── weights/best.pt                    # Best YOLOv11 weights (5.4MB)
│   ├── confusion_matrix_normalized.png    # Validation confusion matrix
│   └── results.png                        # Training loss curves
└── scripts_entrainement/                  # PyTorch & YOLO training scripts
    ├── generate_synthetic_plates.py       # Data generator for synthetic training
    ├── generate_0_8_focus.py              # Focused synthetic generator for 0/8 distinction
    ├── train_pytorch_ocr.py               # CRNN OCR training pipeline
    └── test_ocr_accuracy.py               # OCR validation and metrics test script
```

---

## Setup & Installation

### Prerequisites
*   Python 3.12+
*   NVIDIA GPU + CUDA Toolkit (Recommended for accelerated training/inference)

### Step-by-Step Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/your-username/PlateScan-Pro.git
    cd PlateScan-Pro
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Streamlit Dashboard:**
    ```bash
    py -3.12 -m streamlit run app.py
    ```





