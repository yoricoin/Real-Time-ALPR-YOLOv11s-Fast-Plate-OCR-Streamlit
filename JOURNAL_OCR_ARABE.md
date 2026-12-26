# Journal — Support des plaques marocaines / arabes (v3)

Ce fichier trace les changements, tests, benchmarks et problèmes rencontrés lors de l'ajout du support des plaques marocaines (chiffres + lettres arabes) dans le projet ALPR (`DEEPLEARNINGPROJECT/`).

---

## 1. État initial (avant v3)
- **Détecteur** : `models/best_v2.pt` (YOLOv11s @ 640px, mAP@50 = 93.00 %, Rappel = 86.52 %, Précision = 94.55 %).
- **OCR actuel** : `fast-plate-ocr` (`cct-s-v2-global-model`).
  - **Alphabet vérifié** : `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_` (aucun caractère arabe).
  - **Régions vérifiées (`plate_regions`)** : inclut `France`, `Bahrain`, `Qatar`, `Unknown`, etc., mais **pas** le Maroc, l'Algérie, la Tunisie ou l'Égypte.
  - **Post-traitement** : `format_plate_display` dans `alpr_pipeline.py` filtre avec `[^A-Z0-9]`, supprimant tout caractère non-ASCII.

---

## 2. Architecture cible retenue
1. **Détection de plaque** : `models/best_v2.pt` (YOLO).
2. **Classifieur de type de plaque** : `yolo11n-cls` entraîné sur 2 classes :
   - `plaque_arabe` (crops de plaques marocaines)
   - `plaque_latine` (crops de plaques FR / EU / DZ)
3. **Routage OCR** :
   - `plaque_latine` → `fast-plate-ocr` (`cct-s-v2-global-model`)
   - `plaque_arabe` → `PaddleOCR (lang='ar')` (ou modèle OCR fine-tuné sur les lettres arabes marocaines si nécessaire).

---

## 3. Datasets utilisés
- **`DATASETSDEEP/MOROCCO_PLATES/`** (extrait de `archive (5).zip`) :
  - **Contenu** : 1 596 images de véhicules/plaques marocaines + 1 596 fichiers d'annotations YOLO (`.txt`, classe unique `license_plate` dans `obj.names`) + 1 image `test_img/car.jpg`.
  - **Format des plaques** : plaques marocaines standard (`chiffres | lettre arabe | code préfecture`, ex. `40 | ب | 40781`, `75876 | أ | 40`).
- **`DATASETSDEEP/DATASETIDPLATES/`** (via `DEEPLEARNINGPROJECT/dataset_v2_splits/test.txt`) :
  - Utilisé comme référence pour les plaques latines / FR / EU.

---

## 4. Journal des actions, bugs et résultats de tests
- **[OK] Compatibilité PaddleOCR + PyTorch CUDA** :
  - `paddlepaddle==3.3.1` et `paddleocr==3.4.1` déjà présents et accessibles depuis `.venv` (via Python 3.12).
  - Test d'import combiné (`torch`, `ultralytics`, `fast_plate_ocr`, `paddle`, `paddleocr`) réussi : `torch: 2.5.1+cu121`, `cuda: True`, aucun conflit DLL/dépendance.
  - Note : `PaddleOCR` effectue un check réseau au démarrage (`Checking connectivity to the model hosters`) ; utiliser `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` une fois les poids téléchargés.
- **[BUG + FIX] Crash `oneDNN` / `PIR` sous Windows CPU (`paddlepaddle==3.3.1`)** :
  - **Erreur** : `NotImplementedError: (Unimplemented) ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]` dans `onednn_instruction.cc:118` lors de l'appel à `ocr.predict()`.
  - **Solution** : passer `enable_mkldnn=False` à `PaddleOCR(...)` (et `FLAGS_use_mkldnn=0`).
- **[TEST] Comparaison `YOLO best_v2.pt` → `PaddleOCR (lang='ar')` vs `fast-plate-ocr` (`cct-s-v2-global-model`)** :
  - **Détection YOLO `best_v2.pt` sur plaques marocaines** : 6/6 images détectées (confiance 65.0 % à 80.5 %) sans réentraînement.
  - **Résultats sur 6 images Maroc (`MOROCCO_PLATES`)** :
    - `car.jpg#1` : `PaddleAR='10758=16'` (83.3%, 1399ms) | `FastOCR='10758J'` (85.2%, 24ms)
    - `IMG-20200725-WA0000.jpg#1` : `PaddleAR='7587611/ 40'` (80.7%, 1715ms) | `FastOCR='75876I140'` (96.7%, 14ms)
    - `IMG-20200725-WA0001.jpg#1` : `PaddleAR='94687 | i /40'` (82.9%, 2008ms) | `FastOCR='94687II4'` (89.8%, 15ms)
    - `IMG-20200725-WA0002.jpg#1` : `PaddleAR='7833811|40'` (85.8%, 1149ms) | `FastOCR='78338II'` (89.8%, 19ms)
    - `IMG-20200725-WA0004.jpg#1` : `PaddleAR='40|ب|40781 | KIA OCANIO'` (85.8%, 2315ms) | `FastOCR='40781II'` (90.8%, 14ms)
    - `IMG-20200725-WA0037.jpg#1` : `PaddleAR='94687 | 40'` (89.6%, 1156ms) | `FastOCR='94687I4'` (95.2%, 13ms)
  - **Résultats sur 5 images FR/EU (`test_v2`)** :
    - `003a5aaf6d17c917.jpg#1` : `PaddleAR='C63 AMG | Affalterbach Edition'` (99.9%, 1226ms) | `FastOCR='C63AMG'` (89.5%, 16ms)
    - `00723dac8201a83e.jpg#1` : `PaddleAR='ADZ 79W'` (98.3%, 875ms) | `FastOCR='ADZ79W'` (99.9%, 16ms)
    - `008637722500f239.jpg#1` : `PaddleAR='BKHT-146'` (94.8%, 718ms) | `FastOCR='BKHT146'` (99.8%, 13ms)
    - `008637722500f239.jpg#2` : `PaddleAR='BEDD-193 | YRNWG'` (75.8%, 1185ms) | `FastOCR='BEDD193'` (100.0%, 16ms)
    - `0170ea8e1a33375a.jpg#1` : `PaddleAR='BEATTLE | WASRINRTON | 729-XRV | ARTEA'` (91.4%, 1828ms) | `FastOCR='729XRV'` (100.0%, 17ms)
    - `017527da8bfeb97d.jpg#1` : `PaddleAR='B 76 ZHN | RO'` (99.1%, 1887ms) | `FastOCR='B76ZHN'` (100.0%, 16ms)
  - **Conclusions clés** :
    1. `FastOCR` garde une confiance élevée (85–97 %) sur les plaques marocaines tout en confondant `أ`/`ب` avec `I`/`J` : un seuil de confiance seul ne suffit pas pour détecter une plaque marocaine.
    2. Sur FR/EU, `FastOCR` est nettement meilleur (~15 ms, sans bruit de cadre).
    3. Sur le Maroc, `PaddleOCR(lang='ar')` lit bien `ب` (`40|ب|40781`), mais confond souvent `أ` (alif) avec `11` ou `i`, capte le texte du support (`KIA OCANIO`), et est lent sur CPU (~1 à 2,3 s par plaque).
- **[OK] Entraînement du classifieur `yolo11n-cls` (`models/plate_script_cls.pt`)** :
  - **Script** : `scripts_entrainement/train_plate_classifier.py`.
  - **Dataset généré (`dataset_cls_plate_script/`)** : 3 192 crops équilibrés (padding 4 %) :
    - `plaque_maroc` : 1 276 train / 159 val / 161 test (depuis `MOROCCO_PLATES`).
    - `plaque_latine` : 1 276 train / 159 val / 161 test (depuis `DATASETIDPLATES`).
  - **Entraînement** : 20 époques @ `imgsz=128`, `batch=64`, RTX 4060 CUDA (`0.022 h` ≈ 1 min 20 s).
  - **Note technique** : téléchargement préalable de `yolo11n-cls.pt` (5.5 MB) hors sandbox requis car la sandbox bloque l'accès réseau.
  - **Résultats sur le Test set (322 crops)** :
    - **Val Top-1 Accuracy** : `99.0 %`
    - **Test Top-1 Accuracy** : **`98.14 %`** (`158/161` sur chaque classe, seulement 3 erreurs par classe).
    - **Vitesse d'inférence** : `0.2 ms preprocess + 1.2 ms inference` par plaque.
    - **Poids sauvegardés** : `models/plate_script_cls.pt` (3.2 MB).
- **[OK] Intégration complète dans `alpr_pipeline.py` et `app.py`** :
  - `ALPRPipeline` charge `models/plate_script_cls.pt` et propose 3 modes OCR (`auto`, `fast`, `paddle_ar`).
  - En mode `auto` : `plaque_maroc` est routée vers `PaddleOCR(lang='ar')` (lazy-load, `enable_mkldnn=False`), et `plaque_latine` vers `fast-plate-ocr`.
  - Interface Streamlit (`app.py`) mise à jour avec le sélecteur de moteur OCR, affichage du type/OCR dans la carte résultat et l'historique, et gestion ASCII sécurisée pour `cv2.putText` sur l'image annotée.
- **[TEST] Validation end-to-end `ALPRPipeline(ocr_mode='auto')`** :
  - `car.jpg` (Maroc) → `plaque_maroc` (`99.5%`) → `PaddleOCR (ar)` → `'10758=16'` (`83.3%`)
  - `IMG-20200725-WA0004.jpg` (Maroc) → `plaque_maroc` (`99.9%`) → `PaddleOCR (ar)` → `'40|ب|40781 | KIA OCANIO'` (`85.8%`)
  - `00723dac8201a83e.jpg` (FR/EU) → `plaque_latine` (`99.8%`) → `fast-plate-ocr` → `'ADZ79W'` (`99.9%`)
  - `008637722500f239.jpg` (FR/EU) → `plaque_latine` (`98.9%` / `100.0%`) → `fast-plate-ocr` → `'BKHT146'` (`99.8%`), `'BEDD193'` (`100.0%`)
- **[ROLLBACK] Retour à `YOLO + fast-plate-ocr` uniquement** :
  - Suite aux tests visuels dans Streamlit, les résultats de `PaddleOCR(lang='ar')` sur plaques marocaines se sont révélés insuffisants (erreurs de lecture sur `أ`, bruit autour de la plaque, latence élevée).
  - `alpr_pipeline.py` et `app.py` ont été restaurés exactement à l'état v2 initial (`YOLO` + `fast-plate-ocr` `cct-s-v2-global-model` uniquement, sans `PaddleOCR` ni routage `plate_script_cls.pt`).
  - Nettoyage effectué : suppression de `DATASETSDEEP/MOROCCO_PLATES/`, `dataset_cls_plate_script/`, `runs/classify/`, `models/plate_script_cls.pt`, `yolo11n-cls.pt`, `scripts_entrainement/train_plate_classifier.py`, ainsi que désinstallation de `paddleocr`, `paddlepaddle` et `paddlex`.
