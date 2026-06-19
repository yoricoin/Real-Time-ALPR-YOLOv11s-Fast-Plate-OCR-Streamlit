import torch
import cv2
import numpy as np
import os
from ultralytics import YOLO
from model_ocr import CRNN

class ALPRPipeline:
    def __init__(self, yolo_path, ocr_path):
        # 1. Load YOLO Detection model
        self.detector = YOLO(yolo_path)
        
        # 2. Load PyTorch OCR model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.alphabet = '0123456789'
        self.num_classes = len(self.alphabet) + 1
        self.idx_to_char = {i + 1: char for i, char in enumerate(self.alphabet)}
        
        self.ocr_model = CRNN(32, 1, self.num_classes, 256).to(self.device)
        self.ocr_model.load_state_dict(torch.load(ocr_path, map_location=self.device))
        self.ocr_model.eval()

    def decode_greedy(self, preds):
        preds = preds.permute(1, 0, 2) # [B, T, C]
        _, max_indices = torch.max(preds, 2)
        batch_texts = []
        for i in range(max_indices.size(0)):
            indices = max_indices[i].cpu().numpy()
            decoded_text = ""
            last_idx = 0
            for idx in indices:
                if idx != 0 and idx != last_idx:
                    decoded_text += self.idx_to_char[idx]
                last_idx = idx
            batch_texts.append(decoded_text)
        return batch_texts

    def run(self, image, conf_threshold=0.25):
        # image: numpy array (BGR)
        
        # 1. Detect
        results = self.detector(image, verbose=False, conf=conf_threshold)
        plates = []
        
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box[:4])
                
                # 2. Crop
                crop = image[y1:y2, x1:x2]
                if crop.size == 0: continue
                
                # 3. OCR Preprocess
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                
                # --- ASTUCE : Améliorer le contraste pour mieux séparer le 0 et le 8 ---
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
                gray = clahe.apply(gray)
                
                resized = cv2.resize(gray, (128, 32))
                resized = resized.astype(np.float32) / 255.0
                normalized = (resized - 0.5) / 0.5
                tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)
                
                # 4. OCR Predict
                with torch.no_grad():
                    preds = self.ocr_model(tensor)
                    text = self.decode_greedy(preds)[0]
                
                plates.append({
                    'box': [x1, y1, x2, y2],
                    'crop': crop,
                    'text': text,
                    'conf': float(conf) * 100
                })
        
        return plates
