import os
import cv2
import numpy as np
import random
from PIL import Image, ImageDraw, ImageFont

# --- CONFIGURATION ---
NUM_IMAGES_TO_GENERATE = 5000  # Nombre d'images à générer
OUTPUT_DIR = "../DATASETSDEEP/ocr_dataset/synthetic_train"
LABELS_FILE = "../DATASETSDEEP/ocr_dataset/synthetic_train_labels.txt"

# Dimensions cibles pour l'OCR (tu pourras redimensionner pendant l'entraînement)
IMG_W = 128
IMG_H = 32

# On utilise une police système Windows (Arial Bold est très proche si on l'étire un peu)
FONT_PATH = "C:\\Windows\\Fonts\\arialbd.ttf"
try:
    # Taille de la police
    FONT = ImageFont.truetype(FONT_PATH, 45)
except IOError:
    print(f"Attention: Police {FONT_PATH} introuvable. On utilise la police par défaut.")
    FONT = ImageFont.load_default()

def generate_numeric_plate_number():
    """
    Génère un numéro de plaque d'immatriculation numérique valide.
    Format: [1 à 5 chiffres] [3 chiffres] [2 chiffres]
    """
    part1 = str(random.randint(1, 99999))
    part2 = str(random.randint(100, 123))  # Année ou type (ex: 123 pour 2023)
    part3 = str(random.randint(1, 58)).zfill(2) # Wilaya (01 à 58)
    
    # Avec espaces pour le rendu visuel
    display_text = f"{part1} {part2} {part3}"
    # Sans espaces pour le label (ce que l'OCR doit prédire)
    label_text = f"{part1}{part2}{part3}"
    
    return display_text, label_text

def apply_augmentations(img):
    """
    Applique des déformations pour rendre l'image plus réaliste et robuste.
    """
    # Convertir PIL en OpenCV (numpy)
    img_cv = np.array(img)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

    h, w = img_cv.shape[:2]

    # 1. Perspective (Warp) extrême - Caméra très de biais
    if random.random() < 0.6:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        # Déformation beaucoup plus forte (jusqu'à 25% de la largeur et 35% de la hauteur)
        dx1 = random.uniform(0, w * 0.25)
        dy1 = random.uniform(0, h * 0.35)
        dx2 = random.uniform(0, w * 0.25)
        dy2 = random.uniform(0, h * 0.35)
        pts2 = np.float32([[dx1, dy1], [w - dx2, random.uniform(0, dy1)], 
                           [random.uniform(0, dx1), h - dy2], [w - random.uniform(0, dx2), h]])
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        img_cv = cv2.warpPerspective(img_cv, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Rotation forte (Plaques très inclinées / quasi-verticales)
    if random.random() < 0.6:
        # On peut aller jusqu'à 30 degrés. Attention : à 90 degrés (totalement vertical),
        # l'OCR (CRNN) ne pourra jamais le lire car il scanne uniquement de gauche à droite.
        angle = random.uniform(-30, 30)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        img_cv = cv2.warpAffine(img_cv, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 3. Flou extrême (Caméra qui bouge ou mauvaise mise au point)
    if random.random() < 0.5:
        # Un kernel plus grand = plus de flou (allant jusqu'à 7x7)
        k_size = random.choice([3, 5, 7, 9])
        img_cv = cv2.GaussianBlur(img_cv, (k_size, k_size), 0)
    
    if random.random() < 0.4:
        noise = np.random.normal(0, random.randint(5, 15), img_cv.shape).astype(np.float32)
        img_cv = cv2.add(img_cv.astype(np.float32), noise)
        img_cv = np.clip(img_cv, 0, 255).astype(np.uint8)

    # 4. Variation de luminosité/contraste
    if random.random() < 0.5:
        alpha = random.uniform(0.5, 1.5) # Contraste
        beta = random.uniform(-40, 40)   # Luminosité (plaques très sombres ou éblouies)
        img_cv = cv2.convertScaleAbs(img_cv, alpha=alpha, beta=beta)

    # 5. Simuler "Plaque très loin" (Pixelisation / Basse Résolution)
    if random.random() < 0.4:
        # On réduit violemment l'image à quelques pixels
        small_w = random.randint(30, 80)
        small_h = random.randint(10, 20)
        img_cv = cv2.resize(img_cv, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        # Puis on la remet à la taille normale (ça va créer de gros pixels carrés illisibles)
        img_cv = cv2.resize(img_cv, (w, h), interpolation=cv2.INTER_NEAREST)

    # Revenir à PIL
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))


def create_synthetic_plate():
    display_text, label_text = generate_numeric_plate_number()
    
    # Couleurs de fond (Blanc pour avant, Jaune pour arrière)
    bg_colors = [(255, 255, 255), (250, 210, 1)] 
    bg_color = random.choice(bg_colors)

    # Créer une image de base plus grande (pour l'espace)
    base_w, base_h = 400, 100
    img = Image.new('RGB', (base_w, base_h), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Calculer la taille du texte pour le positionner
    bbox = draw.textbbox((0, 0), display_text, font=FONT)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    
    # POSITION ALÉATOIRE : Parfois collé à gauche (aide pour le 1er zéro), parfois au centre, parfois à droite
    x_min = 5
    x_max = max(10, base_w - text_w - 5)
    y_min = 5
    y_max = max(10, base_h - text_h - 15)
    
    x = random.uniform(x_min, x_max)
    y = random.uniform(y_min, y_max)

    # Dessiner le texte en noir
    draw.text((x, y), display_text, font=FONT, fill=(0, 0, 0))

    # Appliquer les augmentations (Perspective, bruit, rotation)
    img = apply_augmentations(img)

    # Redimensionner vers la taille attendue par le modèle OCR
    img = img.resize((IMG_W, IMG_H), Image.Resampling.LANCZOS)
    
    # Conversion en niveaux de gris (car le modèle prend du grayscale)
    img = img.convert('L')

    return img, label_text

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Génération de {NUM_IMAGES_TO_GENERATE} images en cours...")
    
    with open(LABELS_FILE, 'w', encoding='utf-8') as f:
        for i in range(NUM_IMAGES_TO_GENERATE):
            img, label = create_synthetic_plate()
            
            # Nom de fichier unique
            filename = f"synth_{i:05d}_{label}.jpg"
            filepath = os.path.join(OUTPUT_DIR, filename)
            
            # Sauvegarder l'image
            img.save(filepath)
            
            # Pour le label file (le format attendu par ton dataset: chemin \t label)
            # Puisque base_dir dans train_pytorch_ocr.py est "ocr_dataset", le chemin relatif est "synthetic_train/..."
            rel_path = f"synthetic_train/{filename}"
            f.write(f"{rel_path}\t{label}\n")
            
            if (i+1) % 500 == 0:
                print(f"{i+1} / {NUM_IMAGES_TO_GENERATE} générées.")
                
    print(f"Terminé ! Les images sont dans {OUTPUT_DIR}")
    print(f"Le fichier d'annotations est: {LABELS_FILE}")
    print("\n--- POUR UTILISER CES DONNÉES ---")
    print("Ouvre 'train_pytorch_ocr.py' et fusionne ce fichier avec ton train_labels.txt,")
    print("ou modifie ton code pour charger les deux fichiers !")

if __name__ == "__main__":
    main()
