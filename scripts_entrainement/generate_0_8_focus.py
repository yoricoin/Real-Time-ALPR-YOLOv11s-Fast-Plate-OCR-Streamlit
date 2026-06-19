import os
import cv2
import numpy as np
import random
from PIL import Image, ImageDraw, ImageFont

# --- CONFIGURATION ---
NUM_IMAGES_TO_GENERATE = 2000  # 2000 images spécialisées
OUTPUT_DIR = "../DATASETSDEEP/ocr_dataset/synthetic_train_08"
LABELS_FILE = "../DATASETSDEEP/ocr_dataset/synthetic_train_08_labels.txt"
IMG_W, IMG_H = 128, 32

FONT_PATH = "C:\\Windows\\Fonts\\arialbd.ttf"
try:
    FONT = ImageFont.truetype(FONT_PATH, 45)
except IOError:
    FONT = ImageFont.load_default()

def generate_numeric_plate_08():
    """Génère un numéro avec presque QUE des 0 et des 8 pour forcer l'apprentissage."""
    # On choisit avec 90% de probabilité un 0 ou un 8
    choices = ['0', '8', '0', '8', '0', '8', '0', '8', '1', '9']
    
    part1_len = random.randint(3, 5)
    part1 = "".join(random.choice(choices) for _ in range(part1_len))
    part2 = "".join(random.choice(choices) for _ in range(3))
    part3 = "".join(random.choice(choices) for _ in range(2))
    
    display_text = f"{part1} {part2} {part3}"
    label_text = f"{part1}{part2}{part3}"
    
    return display_text, label_text

def apply_augmentations(img):
    img_cv = np.array(img)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]

    # Déformations, flous et bruits (pour rendre les 0 et 8 très durs à lire)
    if random.random() < 0.6:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        dx1, dy1 = random.uniform(0, w * 0.25), random.uniform(0, h * 0.35)
        dx2, dy2 = random.uniform(0, w * 0.25), random.uniform(0, h * 0.35)
        pts2 = np.float32([[dx1, dy1], [w - dx2, random.uniform(0, dy1)], 
                           [random.uniform(0, dx1), h - dy2], [w - random.uniform(0, dx2), h]])
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        img_cv = cv2.warpPerspective(img_cv, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if random.random() < 0.5:
        k_size = random.choice([3, 5, 7])
        img_cv = cv2.GaussianBlur(img_cv, (k_size, k_size), 0)
        
    if random.random() < 0.5:
        noise = np.random.normal(0, random.randint(5, 15), img_cv.shape).astype(np.float32)
        img_cv = cv2.add(img_cv.astype(np.float32), noise)
        img_cv = np.clip(img_cv, 0, 255).astype(np.uint8)

    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Génération de 2000 plaques spécialisées [0 et 8]...")
    
    with open(LABELS_FILE, 'w', encoding='utf-8') as f:
        for i in range(NUM_IMAGES_TO_GENERATE):
            display_text, label = generate_numeric_plate_08()
            bg_color = random.choice([(255, 255, 255), (250, 210, 1)])
            
            base_w, base_h = 400, 100
            img = Image.new('RGB', (base_w, base_h), color=bg_color)
            draw = ImageDraw.Draw(img)

            bbox = draw.textbbox((0, 0), display_text, font=FONT)
            x = random.uniform(5, max(10, base_w - (bbox[2] - bbox[0]) - 5))
            y = random.uniform(5, max(10, base_h - (bbox[3] - bbox[1]) - 15))

            draw.text((x, y), display_text, font=FONT, fill=(0, 0, 0))

            img = apply_augmentations(img)
            img = img.resize((IMG_W, IMG_H), Image.Resampling.LANCZOS).convert('L')
            
            filename = f"synth08_{i:04d}_{label}.jpg"
            filepath = os.path.join(OUTPUT_DIR, filename)
            img.save(filepath)
            
            # rel_path pour le dataset
            rel_path = f"synthetic_train_08/{filename}"
            f.write(f"{rel_path}\t{label}\n")

if __name__ == "__main__":
    main()
