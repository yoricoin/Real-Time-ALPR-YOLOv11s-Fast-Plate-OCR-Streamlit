# Journal de Nuit — Projet ALPR (v2 uniquement & Rapport V4 Final)

## État initial vérifié
- Étapes 1 et 2 déjà terminées (`val_clean.txt`, `test_clean.txt`, `data_v2_clean.yaml`, `alpr_pipeline_v2.py`, `app_v2.py`, `models/benchmark_yolo_v2_clean.json`, `models/benchmark_latency_v2.json`).
- `models/plate_ocr_alnum.pth` entraîné sur `kaggle_ds5` + `kaggle_ds6/train` et évalué sur `kaggle_ds6/test` (`models/benchmark_ocr_eu_test.json`).
- Note quota hebdomadaire : non vérifiable par outil dans cet environnement ; exécution étape par étape sans logs superflus.

## Étape 3 : Passage à v2 uniquement
- Création de `app_v2_only.py` (sans sélecteur de modèle, `best_v2.pt` + `fast-plate-ocr` uniquement, filtrage des lectures OCR vides).
- Archivage des fichiers v1 dans `archive/` (`best.pt`, `data.yaml`, `train_detector.py`).
- Vérification d'indépendance : 0 dépendance de `app_v2_only.py`, `alpr_pipeline_v2.py`, `train_detector_v2.py`, `prepare_yolo_v2.py`, `train_crnn_alnum.py` envers `archive/`.
- Test lecture d'image (`003a5aaf6d17c917.jpg`) : `text=C63AMG`, `conf=77.2%`, `ocr_conf=89.5%`.
- Test démarrage Streamlit (`app_v2_only.py` sur port 8502) : `HTTP 200 OK`.

## Étape 4 : Rapport V4 Final (`RAPPORT_PROJET_ALPR_V4_FINAL.pdf`)
- Remplacement de l'ancien essai chiffres seuls par le CRNN alphanumérique (`0–9, A–Z + blank CTC`, 37 classes, `plate_ocr_alnum.pth`) : `38/73` (`52,05 %` exact, `88,91 %` char) contre `66/73` (`90,41 %` exact, `97,03 %` char) pour `fast-plate-ocr`.
- `kaggle_ds5` qualifié d'origine synthétique (CC0: Public Domain, `I` et `O` absentes) ; `kaggle_ds6` avec licence non précisée (conditions standard Kaggle).
- Analyse des Figures 2 à 6, `IoU`/`mAP`, seuil `0,30`, environnement RTX 4060, tableau `v1/v2` sur `test_clean` @ `640 px`, tailles `val_clean` (`71,6 %` < 1 %, médiane `0,213 %`) en hypothèse, et précision que Figure 5 date de l'ancienne validation (`1 185` images).

## Étape 5 : Relecture page par page
- Relecture complète des 16 pages de `RAPPORT_PROJET_ALPR_V4_FINAL.pdf`.
- Correction de la pagination dans la Liste des Figures (`Figure 7` : p. 12 -> p. 13) et dans la Table des Matières (`5.3` : p. 13 -> p. 12 ; `Chapitre 7` : p. 15 -> p. 16).
- Vérification finale : aucun reste de l'ancien essai chiffres seuls, aucune contradiction chiffrée.

## Récapitulatif final de la session (2026-12-23)
- **Code & Déduplication :**
  - `dataset_v2_splits/{val_clean.txt,test_clean.txt}` + `data_v2_clean.yaml` (21 doublons/quasi-doublons `dHash <= 4` retirés de `val`, `0` de `test`, `train` intact à `14 678` images).
  - `alpr_pipeline_v2.py` (YOLO sur `cuda:0`, `fast-plate-ocr` avec repli automatique sur `cpu`) et `app_v2_only.py` (sans sélecteur de modèle, `best_v2.pt` uniquement, filtrage des lectures vides, onglet Statistiques sur `benchmark_yolo_v2_clean.json`).
  - Fichiers `v1` déplacés dans `archive/` (`best.pt`, `data.yaml`, `train_detector.py`) — suppression définitive en attente d'accord.
- **Modèles & Benchmarks :**
  - `models/benchmark_yolo_v2_clean.json` : `val_clean` (`87,76 %` mAP@50), `test_clean` (`93,00 %` mAP@50, `94,55 %` P, `86,52 %` R).
  - `models/benchmark_latency_v2.json` : médiane `42,05 ms` en `batch=1` (`imread=10,67 ms`, `YOLO=14,43 ms`, `crop=0,19 ms`, `OCR=14,32 ms`).
  - `models/plate_ocr_alnum.pth` entraîné sur `kaggle_ds5` (`20 000`) + `kaggle_ds6/train` (`588` x8), validé sur `kaggle_ds6/val` (`54,05 %`), puis évalué sur `kaggle_ds6/test` (`73` plaques) : CRNN `38/73` (`52,05 %` exact, `88,91 %` char) vs `fast-plate-ocr` `66/73` (`90,41 %` exact, `97,03 %` char) (`models/benchmark_ocr_eu_test.json`, `models/ocr_eu_alignment_stats.json`).
- **Rapports & Figures :**
  - Dernier rapport complet : `DEEPLEARNINGPROJECT/RAPPORT_PROJET_ALPR_V9.pdf` (18 pages, page de garde EMSI, Liste des Figures, Table des Matières, Intro, Loi 09-08, Bibliographie, et matrices de confusion ciblées 14 caractères + `Autre / Manquant` en 300 dpi : `figures/crnn_alnum_cm_eu.png` et `figures/fast_ocr_cm_eu.png`).
