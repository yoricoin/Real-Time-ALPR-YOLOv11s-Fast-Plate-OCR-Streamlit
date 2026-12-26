import os
import re
import time
import torch

if os.name == "nt":
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

import onnxruntime as ort
import cv2
import numpy as np
from ultralytics import YOLO
from fast_plate_ocr import LicensePlateRecognizer


def format_plate_display(raw_text: str, region: str | None = None) -> str:
    """Formate lisiblement les plaques françaises SIV (AA-123-AA) si reconnu."""
    clean = re.sub(r"[^A-Z0-9]", "", (raw_text or "").upper())
    if re.fullmatch(r"[A-Z]{2}\d{3}[A-Z]{2}", clean):
        return f"{clean[:2]}-{clean[2:5]}-{clean[5:]}"
    return clean


class ALPRPipeline:
    def __init__(
        self,
        yolo_path,
        fast_ocr_model_name="cct-s-v2-global-model",
    ):
        # 1. Load YOLO Detection model
        self.detector = YOLO(yolo_path)
        if torch.cuda.is_available():
            self.detector.to("cuda:0")

        # 2. Load Fast-Plate-OCR v2 model (alphanumeric 0-9 + A-Z)
        self.fast_ocr_model_name = fast_ocr_model_name
        ocr_dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        try:
            self.fast_ocr = LicensePlateRecognizer(hub_ocr_model=fast_ocr_model_name, device=ocr_dev)
            self.ocr_device = ocr_dev
        except Exception:
            self.fast_ocr = LicensePlateRecognizer(hub_ocr_model=fast_ocr_model_name, device="cpu")
            self.ocr_device = "cpu"

    def _predict_fast_ocr(self, crop_bgr):
        t0 = time.perf_counter()
        if self.fast_ocr.config.image_color_mode == "rgb":
            crop_input = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        else:
            crop_input = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        predictions = self.fast_ocr.run(
            crop_input,
            return_confidence=True,
            remove_pad_char=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not predictions:
            return "", 0.0, None, 0.0, elapsed_ms

        pred = predictions[0]
        raw_text = (pred.plate or "").strip()
        ocr_conf = 0.0
        if pred.char_probs is not None and len(pred.char_probs) > 0:
            n_chars = len(raw_text)
            valid_probs = pred.char_probs[:n_chars] if n_chars > 0 else pred.char_probs
            if len(valid_probs) > 0:
                ocr_conf = float(np.mean(valid_probs)) * 100.0

        region = pred.region
        region_conf = float(pred.region_prob) * 100.0 if pred.region_prob is not None else 0.0
        return raw_text, ocr_conf, region, region_conf, elapsed_ms

    def _crop_with_padding(self, image, x1, y1, x2, y2, pad_ratio=0.04):
        h, w = image.shape[:2]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_y)
        return image[py1:py2, px1:px2]

    def run(self, image, conf_threshold=0.25, format_siv=True):
        """
        image: numpy array (BGR)
        """
        results = self.detector(image, verbose=False, conf=conf_threshold)
        plates = []

        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box[:4])

                crop_tight = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop_tight.size == 0:
                    continue

                crop_padded = self._crop_with_padding(image, x1, y1, x2, y2, pad_ratio=0.04)
                raw_text, ocr_conf, region, region_conf, ocr_ms = self._predict_fast_ocr(crop_padded)
                display_text = format_plate_display(raw_text, region) if format_siv else raw_text

                plates.append({
                    'box': [x1, y1, x2, y2],
                    'crop': crop_padded,
                    'crop_rgb': cv2.cvtColor(crop_padded, cv2.COLOR_BGR2RGB),
                    'text': display_text,
                    'raw_text': raw_text,
                    'conf': float(conf) * 100.0,
                    'ocr_conf': ocr_conf,
                    'ocr_ms': ocr_ms,
                    'region': region,
                    'region_conf': region_conf,
                })

        return plates
