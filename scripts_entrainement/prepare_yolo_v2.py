"""
Prépare un dataset YOLO v2 propre et fusionné sans dupliquer les images sur le disque :
- Déduplique DATASETIDPLATES/train (garde l'originale HD quand elle existe, sinon 1 seule copie .rf.)
- Fusionne DZDATASET2.0 (train / valid / test)
- Vérifie que chaque label existe, utilise la classe 0 et a des coordonnées valides [0, 1]
- Génère dataset_v2_splits/{train,val,test}.txt et data_v2.yaml
"""

import glob
import os
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
DATASETS_DIR = WORKSPACE_DIR / "DATASETSDEEP"

IDPLATES_DIR = DATASETS_DIR / "DATASETIDPLATES"
DZ_DIR = DATASETS_DIR / "DZDATASET2.0" / "Algerian License Plate Dataset"

SPLITS_OUT_DIR = PROJECT_DIR / "dataset_v2_splits"
YAML_OUT_PATH = PROJECT_DIR / "data_v2.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_valid_yolo_label(label_path: Path) -> tuple[bool, bool]:
    """
    Retourne (is_valid, has_boxes).
    Un fichier vide est considéré valide (image négative / background) mais has_boxes=False.
    """
    if not label_path.exists():
        return False, False
    try:
        content = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return False, False

    if not content:
        return True, False

    for line in content.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            return False, False
        try:
            cls_id = int(float(parts[0]))
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            return False, False
        if cls_id != 0:
            return False, False
        if any(v < 0.0 or v > 1.0 for v in vals) or vals[2] <= 0.0 or vals[3] <= 0.0:
            return False, False

    return True, True


def index_nonempty_labels(lbl_dir: Path) -> set[str]:
    """Indexe rapidement (via os.scandir) tous les fichiers labels non vides."""
    valid = set()
    if not lbl_dir.exists():
        return valid
    with os.scandir(lbl_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".txt"):
                if entry.stat().st_size > 0:
                    valid.add(entry.name[:-4])
    return valid


def collect_dedup_idplates(split: str) -> tuple[list[Path], dict]:
    img_dir = IDPLATES_DIR / "images" / split
    lbl_dir = IDPLATES_DIR / "labels" / split
    stats = {"raw": 0, "unique_bases": 0, "kept_hd": 0, "kept_rf": 0, "skipped_invalid": 0}

    valid_labels = index_nonempty_labels(lbl_dir)
    grouped: dict[str, list[Path]] = defaultdict(list)

    with os.scandir(img_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            ext = os.path.splitext(name)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            stats["raw"] += 1
            if "_jpg.rf." in name:
                base = name.split("_jpg.rf.")[0]
            elif ".rf." in name:
                base = name.split(".rf.")[0]
            else:
                base = os.path.splitext(name)[0]
            grouped[base].append(Path(entry.path))

    stats["unique_bases"] = len(grouped)
    kept: list[Path] = []

    for base, candidates in sorted(grouped.items()):
        originals = [c for c in candidates if ".rf." not in c.name]
        ordered = originals + [c for c in candidates if ".rf." in c.name]

        chosen = None
        for cand in ordered:
            if cand.stem in valid_labels:
                chosen = cand
                break

        if chosen is None:
            stats["skipped_invalid"] += 1
            continue

        kept.append(chosen)
        if ".rf." in chosen.name:
            stats["kept_rf"] += 1
        else:
            stats["kept_hd"] += 1

    return kept, stats


def collect_dz_split(split_name: str) -> tuple[list[Path], dict]:
    img_dir = DZ_DIR / split_name / "images"
    lbl_dir = DZ_DIR / split_name / "labels"
    stats = {"raw": 0, "kept": 0, "skipped_invalid": 0}
    kept: list[Path] = []

    if not img_dir.exists():
        return kept, stats

    valid_labels = index_nonempty_labels(lbl_dir)
    with os.scandir(img_dir) as it:
        entries = sorted(it, key=lambda e: e.name)

    for entry in entries:
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        if ext not in IMAGE_EXTS:
            continue
        stats["raw"] += 1
        stem = os.path.splitext(entry.name)[0]
        if stem in valid_labels:
            kept.append(Path(entry.path))
            stats["kept"] += 1
        else:
            stats["skipped_invalid"] += 1

    return kept, stats


def main():
    SPLITS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = [
        ("train", "train", "train"),
        ("val", "val", "valid"),
        ("test", "test", "test"),
    ]

    print("=== Préparation du dataset YOLO v2 (nettoyé + fusionné) ===")
    totals = {}
    for out_split, idp_split, dz_split in mapping:
        idp_imgs, idp_stats = collect_dedup_idplates(idp_split)
        dz_imgs, dz_stats = collect_dz_split(dz_split)
        combined = idp_imgs + dz_imgs

        split_file = SPLITS_OUT_DIR / f"{out_split}.txt"
        with split_file.open("w", encoding="utf-8") as f:
            for img_path in combined:
                f.write(str(img_path.resolve()) + "\n")

        totals[out_split] = len(combined)
        print(f"\n[{out_split.upper()}] Total retenu : {len(combined)} images")
        print(
            f"  - DATASETIDPLATES : {len(idp_imgs)} retenues "
            f"(HD={idp_stats['kept_hd']}, RF_uniques={idp_stats['kept_rf']}, "
            f"brut={idp_stats['raw']}, ignorées={idp_stats['skipped_invalid']})"
        )
        print(
            f"  - DZDATASET2.0    : {len(dz_imgs)} retenues "
            f"(brut={dz_stats['raw']}, ignorées={dz_stats['skipped_invalid']})"
        )

    yaml_content = (
        f"path: {SPLITS_OUT_DIR.resolve().as_posix()}\n"
        f"train: train.txt\n"
        f"val: val.txt\n"
        f"test: test.txt\n"
        f"\n"
        f"nc: 1\n"
        f"names: ['license-plate']\n"
    )
    YAML_OUT_PATH.write_text(yaml_content, encoding="utf-8")
    print(f"\nFichier généré : {YAML_OUT_PATH}")
    print(f"Splits enregistrés dans : {SPLITS_OUT_DIR}")


if __name__ == "__main__":
    main()
