import json
import os
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
import pandas as pd

# --- PAGE CONFIG ---
st.set_page_config(page_title="ALPR Project", page_icon="🤖", layout="centered")

# --- CUSTOM CSS (Rich Aesthetics) ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stHeader { color: #00d2ff; font-family: 'Outfit', sans-serif; text-align: center; }
    .result-card {
        background-color: #1a1c24;
        padding: 30px;
        border-radius: 15px;
        border: 1px solid #00d2ff;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.2);
    }
    .big-font { font-size: 45px !important; font-weight: bold; color: #ffffff; letter-spacing: 2px; }
    .speed-tag { color: #888; font-size: 14px; margin-top: 10px; }
    @keyframes blinker {
        50% { opacity: 0; }
    }
    </style>
""", unsafe_allow_html=True)

# --- LOAD MODELS (Cached & lazy-imported for faster initial render) ---
@st.cache_resource(show_spinner="Chargement des modèles IA (YOLO + Fast-Plate-OCR)...")
def load_pipeline(yolo_path: str):
    from alpr_pipeline_v2 import ALPRPipeline
    return ALPRPipeline(yolo_path)


# --- INITIALIZE HISTORY ---
if 'history' not in st.session_state:
    st.session_state.history = []

# --- UI DESIGN ---
st.markdown('<h1 class="stHeader">Reconnaissance Automatique de Plaques d’Immatriculation</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888;'>Projet de Fin de Module : Détection et OCR par Deep Learning</p>", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Options")

page = st.sidebar.radio("Navigation", ["🔍 Détection en direct", "📊 Statistiques & Performances"])

st.sidebar.markdown("---")
st.sidebar.subheader("🎚️ Paramètres")
selected_yolo_path = "models/best_v2.pt" if os.path.exists("models/best_v2.pt") else "models/best.pt"

format_siv = st.sidebar.checkbox("Formater plaques FR (AA-123-AA)", value=True)
conf_threshold = st.sidebar.slider("Seuil de Confiance YOLO", min_value=0.10, max_value=0.99, value=0.30, step=0.05)
st.sidebar.markdown("<small style='color:gray;'>Filtre les détections incertaines.</small>", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Modèles chargés")
st.sidebar.metric(label="YOLOv11s (mAP@50 Test)", value="93.0 %", delta="640px")
st.sidebar.markdown("<small style='color:gray;'>Precision : 94.6 % | Recall : 86.5 % (497 images test)</small>", unsafe_allow_html=True)
st.sidebar.metric(label="OCR Fast-Plate-OCR", value="CCT-S v2", delta="0-9 & A-Z")
st.sidebar.markdown("---")

if st.sidebar.button("🗑️ Réinitialiser Tout"):
    st.session_state.history = []
    st.rerun()

st.sidebar.markdown(f"<div style='margin-top: 15px; padding: 10px; background-color: #1a1c24; border-radius: 5px; border-left: 3px solid #00d2ff;'>"
                    f"🚙 <b>Total plaques (Session) : {len(st.session_state.history)}</b></div>", unsafe_allow_html=True)

def draw_detections(img_rgb: np.ndarray, results: list[dict]) -> np.ndarray:
    """Dessine les bounding boxes et le texte reconnu sur une image RGB."""
    annotated_rgb = img_rgb.copy()
    for res in results:
        x1, y1, x2, y2 = res['box']
        cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (0, 210, 255), 3)
        label_txt = res['text'] or "Plaque"
        cv2.putText(
            annotated_rgb,
            label_txt,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 210, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated_rgb


if page == "🔍 Détection en direct":
    # Input options
    input_method = st.radio(
        "Méthode d'entrée :",
        ["📁 Importer une image", "📷 Photo Webcam", "🎥 Caméra en direct (Temps réel)"],
        horizontal=True,
    )
    
    uploaded_file = None
    if input_method == "📁 Importer une image":
        uploaded_file = st.file_uploader(
            "Glissez une photo de véhicule ici...",
            type=['jpg', 'jpeg', 'png', 'webp', 'avif', 'jfif', 'bmp', 'tiff'],
        )
    elif input_method == "📷 Photo Webcam":
        uploaded_file = st.camera_input("Prenez en photo une plaque d'immatriculation avec votre Webcam")
    else:
        run_live = st.toggle("▶️ Démarrer la caméra en direct", value=False)

        if run_live:
            pipeline = load_pipeline(selected_yolo_path)
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                st.error("Impossible d'ouvrir la caméra. Vérifiez qu'elle est branchée et qu'aucune autre application ne l'utilise.")
            else:
                frame_placeholder = st.empty()
                info_placeholder = st.empty()
                last_seen: dict[str, float] = {}
                try:
                    while True:
                        ret, frame_bgr = cap.read()
                        if not ret:
                            st.warning("Flux caméra interrompu.")
                            break

                        t0 = time.perf_counter()
                        results = pipeline.run(
                            frame_bgr,
                            conf_threshold=conf_threshold,
                            format_siv=format_siv,
                        )
                        ms = (time.perf_counter() - t0) * 1000.0

                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        annotated_rgb = draw_detections(frame_rgb, results)
                        frame_placeholder.image(annotated_rgb, channels="RGB", width=700)

                        now = time.time()
                        detected_labels = []
                        for res in results:
                            txt = res['text']
                            if txt:
                                detected_labels.append(f"**{txt}** (YOLO {res['conf']:.0f}% | OCR {res['ocr_conf']:.0f}%)")
                                if now - last_seen.get(txt, 0.0) > 5.0:
                                    last_seen[txt] = now
                                    st.session_state.history.append({
                                        'Heure': time.strftime("%H:%M:%S"),
                                        'Numéro de Plaque': txt,
                                        'Confiance YOLO': f"{res['conf']:.1f}%",
                                        'Confiance OCR': f"{res['ocr_conf']:.1f}%",
                                        'Performance (ms)': f"{ms:.0f}"
                                    })

                        if detected_labels:
                            info_placeholder.success(f"⚡ {ms:.0f} ms — Plaques : " + " | ".join(detected_labels))
                        else:
                            info_placeholder.info(f"⚡ {ms:.0f} ms — En attente d'une plaque...")
                finally:
                    cap.release()

    if uploaded_file is not None:
        # Read Image
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert('RGB'))
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        # Process specialized pipeline
        pipeline = load_pipeline(selected_yolo_path)
        with st.spinner("Analyse en cours..."):
            start_time = time.time()
            results = pipeline.run(
                img_bgr,
                conf_threshold=conf_threshold,
                format_siv=format_siv,
            )
            end_time = time.time()
            process_speed = (end_time - start_time) * 1000

        # Draw detections on image preview
        annotated_rgb = draw_detections(img_array, results)

        st.image(annotated_rgb, width=600)

        # Display Results
        st.markdown("---")
        
        if results:
            for res in results:
                # --- BLACKLIST SECURITY CHECK ---
                blacklist = ["12345 116 16", "99999 999 99", "00000 000 00", "01234 567 89", "AB-123-CD"]
                # We check if the text loosely matches any blacklisted plate
                clean_detected = res['text'].replace(" ", "").replace("-", "")
                is_alert = any(b.replace(" ", "").replace("-", "") in clean_detected for b in blacklist if clean_detected)
                
                alert_html = ""
                if is_alert:
                    alert_html = """
                    <div style="background-color: #ff3333; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; margin-bottom: 20px; animation: blinker 1.5s linear infinite; box-shadow: 0 0 15px #ff3333;">
                        🚨 ALERTE SÉCURITÉ : VÉHICULE SUR LISTE NOIRE DÉTECTÉ ! 🚨
                    </div>
                    """

                meta_parts = [
                    f"Temps total : {process_speed:.0f} ms",
                    f"Confiance YOLO : {res.get('conf', 0):.1f}%",
                ]
                if res.get('ocr_conf') is not None:
                    meta_parts.append(f"Confiance OCR : {res['ocr_conf']:.1f}%")
                if res.get('region'):
                    meta_parts.append(f"Région : {res['region']} ({res.get('region_conf', 0):.0f}%)")
                meta_line = " | ".join(meta_parts)

                st.markdown(f"""
                {alert_html}
                <div class="result-card">
                    <p style="color: #00d2ff; text-transform: uppercase; font-weight: bold;">Plaque Détectée</p>
                    <p class="big-font">{res['text'] or '—'}</p>
                    <div class="speed-tag">{meta_line}</div>
                </div>
                """, unsafe_allow_html=True)

                st.write("") # Spacer
                col_a, col_b, col_c = st.columns([1, 2, 1])
                with col_b:
                    st.image(res['crop_rgb'], caption="Zoom sur la plaque", width='stretch')
                
                # Save to history (ignore empty OCR reads)
                if res.get('text'):
                    st.session_state.history.append({
                        'Heure': time.strftime("%H:%M:%S"),
                        'Numéro de Plaque': res['text'],
                        'Confiance YOLO': f"{res.get('conf', 0):.1f}%",
                        'Confiance OCR': f"{res['ocr_conf']:.1f}%",
                        'Performance (ms)': f"{process_speed:.0f}"
                    })
        else:
            st.error("Aucune plaque d'immatriculation n'a été détectée sur cette image.")

    # History Section
    if st.session_state.history:
        st.markdown("---")
        st.subheader("📜 Historique de la session")
        df = pd.DataFrame(st.session_state.history)
        st.table(df)
        
        # Export Button
        if st.button("📥 Exporter l'historique (Excel)"):
            df.to_excel("resultats_alpr.xlsx", index=False)
            st.success("Fichier 'resultats_alpr.xlsx' créé avec succès !")

elif page == "📊 Statistiques & Performances":
    st.markdown("## 📊 Analyse des Performances (YOLOv11 & OCR)")
    st.markdown("Cette section présente les métriques d'entraînement et les résultats quantitatifs du modèle de détection sur le jeu de données.")

    if os.path.exists("models/benchmark_yolo.json"):
        try:
            bench_data = json.loads(open("models/benchmark_yolo.json", encoding="utf-8").read())
            if bench_data:
                st.markdown("### 🏆 Comparatif Officiel sur le Jeu de Test (497 images / 623 plaques)")
                df_bench = pd.DataFrame(bench_data).rename(columns={
                    "weights": "Modèle",
                    "split": "Split",
                    "imgsz": "Taille (px)",
                    "precision": "Precision (%)",
                    "recall": "Recall (%)",
                    "map50": "mAP@50 (%)",
                    "map50_95": "mAP@50-95 (%)",
                    "inference_ms": "Vitesse (ms/img)",
                })
                st.dataframe(df_bench, use_container_width=True, hide_index=True)
        except Exception:
            pass

    runs_dir = (
        "runs/detect/license_plate_detector_v2"
        if os.path.exists("runs/detect/license_plate_detector_v2")
        else "runs/detect/license_plate_detector"
    )
    
    with st.expander("📖 Comprendre les Métriques d'Évaluation"):
        st.markdown("""
        * **Matrice de Confusion** : Outil permettant de visualiser la performance de l'algorithme. Elle montre les Vrais Positifs, Faux Positifs, etc., pour chaque classe.
        * **Precision (Précision)** : La proportion des plaques détectées qui sont *réellement* des plaques (**94,6 %** sur le jeu de test v2).
        * **Recall (Rappel)** : La capacité du modèle à trouver *toutes* les plaques présentes dans l'image (**86,5 %** sur test, +11,9 pts sur val).
        * **F1-Score** : Moyenne harmonique entre la Precision et le Recall (idéal pour les données déséquilibrées).
        * **mAP (Mean Average Precision)** : Métrique de détection évaluant si la boîte (Bounding Box) encadre parfaitement la plaque (**93,0 %** mAP@50 sur test).
        * **CER (Character Error Rate)** : Taux d'erreur par caractère pour la partie OCR.
        """)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Matrice de Confusion", "Courbes d'Entraînement", "Précision & Rappel", "Exemples de Validation", "⚡ Temps Réel"])
    
    with tab1:
        st.markdown("### Matrice de Confusion (Normalisée)")
        st.markdown("Permet d'évaluer la proportion de fausses détections et de classes confondues par le modèle.")
        try:
            st.image(f"{runs_dir}/confusion_matrix_normalized.png", use_container_width=True)
        except Exception as e:
            st.warning("Image introuvable. Entraînez le modèle pour générer ce graphique.")
            
    with tab2:
        st.markdown("### Courbes de Perte et Métriques")
        st.markdown("Évolution des pertes (Loss) et du mAP durant les 30 époques d'entraînement (YOLOv11s v2).")
        try:
            st.image(f"{runs_dir}/results.png", use_container_width=True)
        except Exception as e:
            st.warning("Image introuvable.")

    with tab3:
        st.markdown("### Courbes F1-Score et Precision-Recall")
        try:
            col1, col2 = st.columns(2)
            with col1:
                st.image(f"{runs_dir}/BoxF1_curve.png", caption="F1-Score", use_container_width=True)
            with col2:
                st.image(f"{runs_dir}/BoxPR_curve.png", caption="Precision-Recall", use_container_width=True)
        except Exception as e:
            st.warning("Images introuvables.")

    with tab4:
        st.markdown("### Prédictions sur le jeu de validation")
        st.markdown("Comparaison visuelle : le modèle (YOLOv11s v2) a tracé les boîtes de détection sur des images qu'il n'avait jamais vues.")
        try:
            st.image(f"{runs_dir}/val_batch0_pred.jpg", use_container_width=True)
        except Exception as e:
            st.warning("Image introuvable.")

    with tab5:
        st.markdown("### ⚡ Statistiques Dynamiques (Session Actuelle)")
        st.markdown("Ces graphiques interactifs sont générés en **temps réel** à partir des données que vous collectez via la détection.")
        
        if st.session_state.history:
            df_history = pd.DataFrame(st.session_state.history)
            
            # Clean data for plotting
            df_history['Vitesse (ms)'] = df_history['Performance (ms)'].astype(float)
            df_history['Confiance (%)'] = df_history['Confiance YOLO'].str.replace('%', '').astype(float)
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("#### Vitesse de Traitement par Image")
                st.line_chart(df_history['Vitesse (ms)'], use_container_width=True)
                
            with col_b:
                st.markdown("#### Taux de Confiance YOLO")
                st.bar_chart(df_history['Confiance (%)'], use_container_width=True)
                
        else:
            st.info("Aucune donnée pour le moment. Scannez quelques plaques sur la première page pour voir les graphiques s'animer !")

# Footer
st.markdown("""
<div style="text-align: center; color: #444; margin-top: 80px; font-size: 12px; border-top: 1px solid #333; padding-top: 20px;">
    Projet Reconnaissance de Plaques d'Immatriculation © 2026
</div>
""", unsafe_allow_html=True)
