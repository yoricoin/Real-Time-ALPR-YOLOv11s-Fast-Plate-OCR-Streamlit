"""
Évalue un ou plusieurs modèles YOLO sur data_v2.yaml (val et/ou test)
pour comparer objectivement v1 (best.pt) vs v2 (best_v2.pt).
"""

import argparse
import json
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
YOLO_CFG_DIR = PROJECT_DIR / ".ultralytics"
YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CFG_DIR))

from ultralytics import YOLO


def evaluate_model(weights_path: Path, data_yaml: Path, split: str, imgsz: int, batch: int):
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        plots=False,
        verbose=False,
    )
    box = metrics.box
    speed = metrics.speed
    result = {
        "weights": weights_path.name,
        "split": split,
        "imgsz": imgsz,
        "precision": round(float(box.mp) * 100, 2),
        "recall": round(float(box.mr) * 100, 2),
        "map50": round(float(box.map50) * 100, 2),
        "map50_95": round(float(box.map) * 100, 2),
        "inference_ms": round(float(speed.get("inference", 0.0)), 2),
    }
    print(
        f"[{result['weights']} | {split} @ {imgsz}px] "
        f"P={result['precision']:.2f}% | R={result['recall']:.2f}% | "
        f"mAP@50={result['map50']:.2f}% | mAP@50-95={result['map50_95']:.2f}% | "
        f"Speed={result['inference_ms']:.1f}ms/img"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="models/best.pt")
    parser.add_argument("--data", type=str, default="data_v2.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--save-json", type=str, default="models/benchmark_yolo.json")
    args = parser.parse_args()

    weights_path = (PROJECT_DIR / args.weights).resolve()
    data_yaml = (PROJECT_DIR / args.data).resolve()

    res = evaluate_model(weights_path, data_yaml, args.split, args.imgsz, args.batch)

    out_path = PROJECT_DIR / args.save_json
    history = []
    if out_path.exists():
        try:
            history = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history = [
        h for h in history
        if not (h.get("weights") == res["weights"] and h.get("split") == res["split"] and h.get("imgsz") == res["imgsz"])
    ]
    history.append(res)
    out_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Résultat sauvegardé dans : {out_path}")


if __name__ == "__main__":
    main()
