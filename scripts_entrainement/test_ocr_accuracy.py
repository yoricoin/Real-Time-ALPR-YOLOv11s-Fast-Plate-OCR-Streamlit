import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch.utils.data import DataLoader
from model_ocr import CRNN
from train_pytorch_ocr import PlateDataset, char_to_idx, idx_to_char, NUM_CLASSES, collate_fn

def decode_predictions(preds):
    """
    Décodage de la sortie du réseau CRNN (CTC Decode)
    Enlève les doublons et les caractères "blank" (0)
    """
    _, preds_idx = preds.max(2) # [T, B]
    preds_idx = preds_idx.transpose(0, 1) # [B, T]
    
    decoded_strings = []
    for batch_idx in range(preds_idx.size(0)):
        pred = preds_idx[batch_idx, :]
        raw_chars = [p.item() for p in pred]
        decoded = []
        for i in range(len(raw_chars)):
            if raw_chars[i] != 0 and (not (i > 0 and raw_chars[i - 1] == raw_chars[i])):
                decoded.append(idx_to_char[raw_chars[i]])
        decoded_strings.append(''.join(decoded))
    return decoded_strings

def test_accuracy():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Test en cours sur: {device}")

    # Charger uniquement les VRAIES images de validation (pas les synthétiques)
    val_dataset = PlateDataset("../DATASETSDEEP/ocr_dataset/valid_labels.txt", "../DATASETSDEEP/ocr_dataset", is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, collate_fn=collate_fn)

    # Charger le modèle avec les poids qu'on vient d'entraîner
    model = CRNN(32, 1, NUM_CLASSES, 256).to(device)
    model.load_state_dict(torch.load("models/plate_ocr_digits.pth", map_location=device))
    model.eval()

    total_correct = 0
    total_samples = 0

    print("Évaluation en cours...")
    with torch.no_grad():
        for imgs, targets_concat, target_lens in val_loader:
            imgs = imgs.to(device)
            preds = model(imgs) # [T, B, C]
            
            # Décoder les prédictions
            predicted_texts = decode_predictions(preds)
            
            # Reconstruire les vrais labels (targets)
            start_idx = 0
            for i in range(len(target_lens)):
                l = target_lens[i].item()
                true_chars = targets_concat[start_idx:start_idx+l].tolist()
                true_text = ''.join([idx_to_char[c] for c in true_chars])
                start_idx += l
                
                pred_text = predicted_texts[i]
                
                if true_text == pred_text:
                    total_correct += 1
                total_samples += 1

    accuracy = (total_correct / total_samples) * 100
    print("-" * 30)
    print(f"RÉSULTAT FINAL SUR {total_samples} VRAIES PLAQUES :")
    print(f"Précision Exacte (Plaque complète sans erreur) : {accuracy:.2f}%")
    print("-" * 30)
    
    if accuracy > 52.25:
        print("[SUCCESS] FELICITATIONS ! Ton modele a battu son ancien record de 52.25% !")
    else:
        print("[WARNING] Le modele fait du surapprentissage (Overfitting). Il a appris les synthetiques mais oublie les vraies.")

if __name__ == "__main__":
    test_accuracy()
