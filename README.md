# Real-Time ALPR — YOLOv11s + Fast-Plate-OCR + Streamlit

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11s](https://img.shields.io/badge/YOLO-v11s-0B6B2E.svg)](https://docs.ultralytics.com/models/yolo11/)
[![Fast-Plate-OCR](https://img.shields.io/badge/OCR-Fast--Plate--OCR%20GPU-0B6B2E.svg)](https://github.com/ankandrew/fast-plate-ocr)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=Streamlit&logoColor=white)](https://streamlit.io/)

Real-time Automatic License Plate Recognition (ALPR) system for Latin-alphabet plates (`0–9`, `A–Z`), built with **YOLOv11s** for plate localization, **Fast-Plate-OCR** (`cct-s-v2-global-model` on ONNX Runtime GPU) for character recognition, and an interactive **Streamlit** interface.

**Authors:** Taha AKAJJAJ & Mohamed Rayan SOULEIMANI (EMSI — 5th Year IIR, Computer Vision & Intelligent Applications).

---

## Architecture & Pipeline

```text
Image / Webcam (OpenCV CAP_DSHOW)
  └──▶ YOLOv11s (640×640, cuda:0, conf ≥ 0.30)
         └──▶ Crop (+4% margin)
                └──▶ Fast-Plate-OCR (ONNX CUDAExecutionProvider)
                       └──▶ SIV Formatting (AA-123-AA) + Streamlit History / Excel Export
```

---

## Key Verified Results

### 1. Plate Detection (`YOLOv11s`, `640×640`, 30 epochs on RTX 4060 Laptop)
- **Clean Dataset (`data_v2_clean.yaml`, `16 339` images):** merged from `DATASETIDPLATES` (`14 334` images) and `DZDATASET2.0` (`2 005` images, detection only).
- **Inter-Split Deduplication:** perceptual `dHash` (`≤ 4`) + `SHA-256` audit removed `21` near-duplicates from validation (`val_clean = 1 164` images, `test_clean = 497` images / `623` plates, `0` leak).

| Split | Images | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`val_clean`** | 1 164 | 87.02 % | 84.20 % | **87.76 %** | 46.60 % |
| **`test_clean`** | 497 | **94.55 %** | **86.52 %** | **93.00 %** | **63.93 %** |

### 2. OCR Benchmark (`kaggle_ds6/test` — `73` European plates, `505` chars)
Compared a custom PyTorch **CRNN** (`7 Conv + 2×BiLSTM + CTC`, trained on `20 000` synthetic `kaggle_ds5` + `588×8` `kaggle_ds6/train`, selected on `74` `val`) against **Fast-Plate-OCR**:

| OCR Engine | Exact Plate Match (`x / 73`) | Exact Match (%) | Char Accuracy (%) |
| :--- | :---: | :---: | :---: |
| Custom CRNN (`0–9, A–Z`) | 38 / 73 | 52.05 % | 88.91 % |
| **Fast-Plate-OCR (`cct-s-v2-global-model`)** | **66 / 73** | **90.41 %** | **97.03 %** |

### 3. End-to-End Latency (`batch=1`, RTX 4060 Laptop)
- **Pure Python GPU pipeline (`alpr_pipeline_v2.py`):** `77.59 ms` median (`18.98 ms` imread + `39.82 ms` YOLO GPU + `0.40 ms` crop + `13.90 ms` OCR GPU).
- **Live Streamlit App (`app_v2_only.py`):** `~130 – 190 ms` (`128–191 ms` observed in steady state, `5–8 FPS`, excluding cold-start initialization).

---

## Project Structure

```text
DEEPLEARNINGPROJECT/
├── app_v2_only.py                  # Main Streamlit web app (YOLOv11s + Fast-Plate-OCR)
├── alpr_pipeline_v2.py             # Inference pipeline (GPU YOLO + CUDA ONNX OCR + SIV formatting)
├── model_ocr.py                    # Custom PyTorch CRNN architecture
├── data_v2_clean.yaml              # Deduplicated YOLO dataset config
├── requirements.txt                # Python dependencies
├── figures/                        # Confusion matrices, OCR charts & Streamlit screenshots
├── models/                         # Saved JSON benchmarks & weights (ignored if > limit)
├── scripts_entrainement/           # Training, deduplication & evaluation scripts
├── RAPPORT_PROJET_ALPR_V10.pdf     # Final project report (19 pages)
├── SOUTENANCE_ALPR_GPU.pptx        # Defense presentation (PowerPoint)
└── SOUTENANCE_ALPR_GPU.html        # Interactive web defense presentation
```

---

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app_v2_only.py
```
