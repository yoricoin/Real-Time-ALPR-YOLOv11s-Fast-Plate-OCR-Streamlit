import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import time
import pandas as pd
from model_ocr import CRNN

# --- CONFIGURATION ---
ALPHABET = '0123456789'
NUM_CLASSES = len(ALPHABET) + 1  # +1 for CTC blank
IMG_W = 128
IMG_H = 32
BATCH_SIZE = 256  # Target 4-5GB VRAM
LR = 0.001
MAX_TRAIN_TIME = 3600  # 1 hour in seconds
SAVE_PATH = "models/plate_ocr_digits.pth"
LOG_PATH = "training_history.csv"
PREVIEW_PATH = "training_preview.txt"


# Map characters to indices
char_to_idx = {char: i + 1 for i, char in enumerate(ALPHABET)}
idx_to_char = {i + 1: char for i, char in enumerate(ALPHABET)}

class PlateDataset(Dataset):
    def __init__(self, labels_files, base_dir, is_train=False):
        self.samples = []
        self.is_train = is_train
        
        # S'assurer que labels_files est une liste
        if isinstance(labels_files, str):
            labels_files = [labels_files]
            
        for labels_file in labels_files:
            if os.path.exists(labels_file):
                with open(labels_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) == 2:
                            self.samples.append((os.path.join(base_dir, parts[0]), parts[1]))
            else:
                print(f"Attention: {labels_file} introuvable.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Return a blank image if error
            img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        
        img = cv2.resize(img, (IMG_W, IMG_H))
        
        # --- DATA AUGMENTATION (Uniquement à l'entraînement) ---
        if self.is_train:
            import random
            # 1. Flou aléatoire
            if random.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
            
            # 2. Bruit aléatoire
            if random.random() < 0.3:
                noise = np.random.normal(0, 10, img.shape).astype(np.float32)
                img = cv2.add(img.astype(np.float32), noise)
                img = np.clip(img, 0, 255).astype(np.uint8)
                
            # 3. Contraste et luminosité aléatoires
            if random.random() < 0.3:
                alpha = random.uniform(0.7, 1.3)
                beta = random.uniform(-20, 20)
                img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        # -------------------------------------------------------

        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = torch.from_numpy(img).unsqueeze(0) # [1, H, W]

        # Target encoding
        target = [char_to_idx[c] for c in label if c in char_to_idx]
        target = torch.LongTensor(target)
        target_len = torch.LongTensor([len(target)])
        
        return img, target, target_len

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    # 1. Load Data
    train_labels = ["../DATASETSDEEP/ocr_dataset/train_labels.txt", "../DATASETSDEEP/ocr_dataset/synthetic_train_labels.txt"]
    train_dataset = PlateDataset(train_labels, "../DATASETSDEEP/ocr_dataset", is_train=True)
    val_dataset = PlateDataset("../DATASETSDEEP/ocr_dataset/valid_labels.txt", "../DATASETSDEEP/ocr_dataset", is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 2. Init Model
    model = CRNN(32, 1, NUM_CLASSES, 256).to(device)
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    start_time = time.time()
    best_acc = 0.0
    
    print("Starting 1-hour training loop...")
    epoch = 0
    while True:
        epoch += 1
        model.train()
        total_loss = 0
        
        for i, (imgs, targets, target_lens) in enumerate(train_loader):
            # Check time
            elapsed = time.time() - start_time
            if elapsed > MAX_TRAIN_TIME:
                print(f"Time limit reached ({elapsed/60:.2f} mins). Stopping.")
                return

            imgs = imgs.to(device)
            
            # Pack targets for CTC
            batch_size = imgs.size(0)
            preds = model(imgs) # [T, B, C]
            
            # T is index 0
            preds_size = torch.LongTensor([preds.size(0)] * batch_size)
            
            # Flatten targets for CTCLoss
            targets_flat = targets.view(-1)
            # Filter zeros (padding) if any (not in this dataset but safe)
            targets_flat = targets_flat[targets_flat > 0] 

            # Note: targets must be concatenated for CTCLoss with target_lengths
            # My Dataset returns targets as variable length? 
            # Dataloader padding is needed. Let's fix collation.
            
        print(f"Completed Epoch {epoch}")

# Fix Collation for variable length labels
def collate_fn(batch):
    imgs, targets, target_lens = zip(*batch)
    imgs = torch.stack(imgs, 0)
    targets_concat = torch.cat(targets, 0)
    target_lens = torch.cat(target_lens, 0)
    return imgs, targets_concat, target_lens

if __name__ == "__main__":
    # Redefine loaders with collate_fn
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_labels = ["../DATASETSDEEP/ocr_dataset/train_labels.txt", "../DATASETSDEEP/ocr_dataset/synthetic_train_labels.txt"]
    train_ds = PlateDataset(train_labels, "../DATASETSDEEP/ocr_dataset", is_train=True)
    val_ds = PlateDataset("../DATASETSDEEP/ocr_dataset/valid_labels.txt", "../DATASETSDEEP/ocr_dataset", is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = CRNN(32, 1, NUM_CLASSES, 256).to(device)
    
    # --- RESUME LOGIC ---
    last_epoch = 1
    total_elapsed_previously = 0
    if os.path.exists(SAVE_PATH):
        print(f"Loading weights from {SAVE_PATH} to resume...")
        try:
            model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
            if os.path.exists(LOG_PATH):
                df_hist = pd.read_csv(LOG_PATH)
                if not df_hist.empty:
                    last_epoch = int(df_hist['epoch'].iloc[-1]) + 1
                    total_elapsed_previously = float(df_hist['time_min'].iloc[-1]) * 60
                    print(f"Resuming from Epoch {last_epoch}, Time {total_elapsed_previously/60:.2f}m")
        except Exception as e:
            print(f"Resume failed: {e}. Starting fresh.")

    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.5)

    start_time_current_run = time.time()
    history = []
    if os.path.exists(LOG_PATH) and last_epoch > 1:
        history = pd.read_csv(LOG_PATH).to_dict('records')

    print(f"Starting 1-hour training loop (Resumed). Logging to {LOG_PATH}")
    
    for epoch in range(last_epoch, 2000): # Infinite loop until time limit
        model.train()
        epoch_loss = 0
        
        for i, (imgs, targets, target_lens) in enumerate(train_loader):
            elapsed_total = (time.time() - start_time_current_run) + total_elapsed_previously
            if elapsed_total > MAX_TRAIN_TIME:
                print(f"--- 1 HOUR LIMIT REACHED --- Saving best model.")
                torch.save(model.state_dict(), SAVE_PATH)
                pd.DataFrame(history).to_csv(LOG_PATH, index=False)
                exit()

            imgs = imgs.to(device)
            targets = targets.cpu()
            target_lens = target_lens.cpu()
            
            optimizer.zero_grad()
            preds = model(imgs) # [T, B, C]
            preds_size = torch.LongTensor([preds.size(0)] * imgs.size(0))
            
            loss = criterion(preds.log_softmax(2), targets, preds_size, target_lens)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Epoch {epoch} [{i}/{len(train_loader)}] Loss: {loss.item():.4f} | Total Time: {elapsed_total/60:.2f}m/60m", flush=True)

        avg_loss = epoch_loss/len(train_loader)
        history.append({'epoch': epoch, 'loss': avg_loss, 'time_min': elapsed_total/60})
        pd.DataFrame(history).to_csv(LOG_PATH, index=False)

        scheduler.step()
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"Epoch {epoch} complete. Loss: {avg_loss:.4f}. Model saved.", flush=True)
        
        # Periodic visual preview
        if epoch % 2 == 0:
            model.eval()
            with torch.no_grad():
                # Take one batch for preview
                sample_imgs, sample_targets, _ = next(iter(val_loader))
                outputs = model(sample_imgs.to(device))
                # Greedy decode (simplified)
                # ... (can add more complex decode later)
                print(f"Preview generated for epoch {epoch}", flush=True)

