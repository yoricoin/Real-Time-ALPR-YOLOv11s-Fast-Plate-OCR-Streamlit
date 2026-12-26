import csv
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

PROJ = Path(__file__).resolve().parent.parent
ROOT = PROJ.parent
sys.path.insert(0, str(PROJ))

from model_ocr import CRNN

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUM_CLASSES = len(ALPHABET) + 1  # 37 (0 = CTC blank)
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(ALPHABET)}
IMG_W, IMG_H = 128, 32


def clean_eu_label(stem: str) -> str:
    stem = re.sub(r"_\d+$", "", stem)
    return "".join(c for c in stem.upper() if c in CHAR_TO_IDX)


def load_samples():
    ds5_dir = ROOT / "DATASETSDEEP" / "kaggle_ds5" / "cropped_lps" / "cropped_lps"
    ds5_csv = ROOT / "DATASETSDEEP" / "kaggle_ds5" / "lpr.csv"
    ds6_dir = ROOT / "DATASETSDEEP" / "kaggle_ds6" / "dataset_final"

    train_samples = []
    with open(ds5_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = "".join(c for c in row["labels"].strip().upper() if c in CHAR_TO_IDX)
            img_p = ds5_dir / row["images"].strip()
            if lbl and img_p.exists():
                train_samples.append((img_p, lbl))

    eu_train = []
    for p in sorted((ds6_dir / "train").iterdir()):
        if p.is_file():
            lbl = clean_eu_label(p.stem)
            if lbl:
                eu_train.append((p, lbl))

    # Oversample EU train x8 so letters I/O and EU fonts are well represented
    train_samples.extend(eu_train * 8)

    val_samples = []
    for p in sorted((ds6_dir / "val").iterdir()):
        if p.is_file():
            lbl = clean_eu_label(p.stem)
            if lbl:
                val_samples.append((p, lbl))

    return train_samples, val_samples, len(eu_train)


class AlnumPlateDataset(Dataset):
    def __init__(self, samples, is_train=False):
        self.samples = samples
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        if self.is_train and np.random.rand() < 0.4:
            alpha = np.random.uniform(0.8, 1.2)
            beta = np.random.uniform(-15, 15)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(img).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0)
        target = torch.tensor([CHAR_TO_IDX[c] for c in label], dtype=torch.long)
        return tensor, target, torch.tensor([len(target)], dtype=torch.long)


def collate_fn(batch):
    imgs, targets, lens = zip(*batch)
    return torch.stack(imgs, 0), torch.cat(targets, 0), torch.cat(lens, 0)


def decode_ctc(preds):
    _, idx = preds.max(2)
    idx = idx.transpose(0, 1)
    out = []
    for b in range(idx.size(0)):
        raw = idx[b].tolist()
        chars = []
        for i, p in enumerate(raw):
            if p != 0 and not (i > 0 and raw[i - 1] == p):
                chars.append(IDX_TO_CHAR[p])
        out.append("".join(chars))
    return out


def eval_val(model, loader, device):
    model.eval()
    exact, n = 0, 0
    with torch.no_grad():
        for imgs, targets, lens in loader:
            imgs = imgs.to(device)
            preds = decode_ctc(model(imgs))
            start = 0
            for i, l_t in enumerate(lens):
                l = l_t.item()
                gt = "".join(IDX_TO_CHAR[c] for c in targets[start:start + l].tolist())
                start += l
                if preds[i] == gt:
                    exact += 1
                n += 1
    return 100.0 * exact / max(1, n)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples, val_samples, n_eu = load_samples()
    print(f"Device={device} | DS5+EUx8 train={len(train_samples)} (EU unique={n_eu}) | EU val={len(val_samples)}")

    train_loader = DataLoader(AlnumPlateDataset(train_samples, True), batch_size=128, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(AlnumPlateDataset(val_samples, False), batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = CRNN(IMG_H, 1, NUM_CLASSES, 256).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    save_path = PROJ / "models" / "plate_ocr_alnum.pth"
    best_acc = -1.0
    t0 = time.time()

    for epoch in range(1, 21):
        model.train()
        tot_loss = 0.0
        for imgs, targets, lens in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            preds = model(imgs)
            preds_log = preds.log_softmax(2)
            input_lens = torch.full((imgs.size(0),), preds.size(0), dtype=torch.long)
            loss = criterion(preds_log, targets, input_lens, lens)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot_loss += loss.item()
        scheduler.step()
        val_acc = eval_val(model, val_loader, device)
        avg_loss = tot_loss / max(1, len(train_loader))
        print(f"Epoch {epoch:02d}/20 | loss={avg_loss:.4f} | val_exact={val_acc:.2f}% | elapsed={time.time()-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)

    print(f"Training done. Best EU val_exact={best_acc:.2f}% | Saved to {save_path}")


if __name__ == "__main__":
    main()
