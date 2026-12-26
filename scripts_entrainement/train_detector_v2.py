"""
Entraînement du détecteur de plaques YOLOv11s v2 (640px, 30 époques)
sur le dataset nettoyé et fusionné (data_v2.yaml).
Sauvegarde les meilleurs poids dans models/best_v2.pt sans écraser models/best.pt.
"""

import argparse
import atexit
import os
import shutil
import time
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
YOLO_CFG_DIR = PROJECT_DIR / ".ultralytics"
YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CFG_DIR))

PID_FILE = PROJECT_DIR / ".train_v2.pid"

from ultralytics import YOLO


def _write_pid_file():
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    def _cleanup():
        try:
            if PID_FILE.exists():
                PID_FILE.unlink()
        except OSError:
            pass

    atexit.register(_cleanup)


def _configure_quiet_mode(model: YOLO, sleep_ms: int):
    if sleep_ms <= 0:
        return

    torch.set_num_threads(2)
    sleep_sec = sleep_ms / 1000.0

    # Baisse la priorité Windows pour garder le PC fluide et silencieux
    if os.name == "nt":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass

    def _throttle_batch(_trainer):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time.sleep(sleep_sec)

    model.add_callback("on_train_batch_end", _throttle_batch)
    print(f"[MODE SILENCIEUX] Pause GPU de {sleep_ms} ms après chaque batch (PID={os.getpid()}).")


def train_model(
    base_model: str = "yolo11s.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    resume: bool = False,
    quiet: bool = False,
    sleep_ms: int = 0,
):
    data_yaml = PROJECT_DIR / "data_v2.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} introuvable. Exécute d'abord scripts_entrainement/prepare_yolo_v2.py"
        )

    effective_sleep_ms = sleep_ms if sleep_ms > 0 else (200 if quiet else 0)
    _write_pid_file()

    runs_project = PROJECT_DIR / "runs" / "detect"
    run_name = "license_plate_detector_v2"

    if resume:
        last_pt = runs_project / run_name / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Checkpoint introuvable pour reprise : {last_pt}")
        model = YOLO(str(last_pt))
        _configure_quiet_mode(model, effective_sleep_ms)
        results = model.train(resume=True)
    else:
        local_weights = PROJECT_DIR / base_model
        model_arg = str(local_weights) if local_weights.exists() else base_model
        model = YOLO(model_arg)
        _configure_quiet_mode(model, effective_sleep_ms)
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=0,
            workers=2 if effective_sleep_ms > 0 else 4,
            amp=True,
            cos_lr=True,
            patience=15,
            close_mosaic=8,
            # Augmentations robustes pour conditions réelles variées
            degrees=15.0,
            translate=0.15,
            scale=0.6,
            perspective=0.0005,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.5,
            fliplr=0.5,
            mosaic=1.0,
            project=str(runs_project),
            name=run_name,
            exist_ok=True,
            plots=True,
        )

    best_weights = runs_project / run_name / "weights" / "best.pt"
    target_weights = PROJECT_DIR / "models" / "best_v2.pt"
    if best_weights.exists():
        target_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, target_weights)
        print(f"\n[OK] Meilleur modèle copié vers : {target_weights}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Mode silencieux (pause 200ms entre chaque batch)")
    parser.add_argument("--sleep-ms", type=int, default=0, help="Pause personnalisée en ms entre chaque batch (ex: 200 ou 350)")
    args = parser.parse_args()

    train_model(
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        resume=args.resume,
        quiet=args.quiet,
        sleep_ms=args.sleep_ms,
    )
