import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
import os
import time
import pandas as pd
import requests
from alpr_pipeline import ALPRPipeline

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

# --- LOAD MODELS (Cached) ---
@st.cache_resource
def load_pipeline():
    yolo_path = "models/best.pt"
    ocr_path = "models/plate_ocr_digits.pth"
    return ALPRPipeline(yolo_path, ocr_path)

pipeline = load_pipeline()

# --- INITIALIZE HISTORY ---
if 'history' not in st.session_state:
    st.session_state.history = []

# --- UI DESIGN ---
st.markdown('<h1 class="stHeader">Reconnaissance Automatique de Plaques d’Immatriculation</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888;'>Projet de Fin de Module : Détection et OCR par Deep Learning</p>", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Options")

page = st.sidebar.radio("Navigation", ["🔍 Détection en direct", "📊 Statistiques & Performances", "🤖 Assistant IA (Ollama)"])

st.sidebar.markdown("---")
st.sidebar.subheader("🎚️ Paramètres")
conf_threshold = st.sidebar.slider("Seuil de Confiance YOLO", min_value=0.10, max_value=0.99, value=0.30, step=0.05)
st.sidebar.markdown("<small style='color:gray;'>Filtre les détections incertaines.</small>", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Performances Modèles")
st.sidebar.metric(label="Précision Détection YOLOv11", value="99.0 %")
st.sidebar.metric(label="Précision OCR Globale (CRNN)", value="75.0 %", delta="+23.0 % (Post-Augmentation)")
st.sidebar.markdown("<small style='color:gray;'>* Évalué sur le dataset de test complet.</small>", unsafe_allow_html=True)
st.sidebar.markdown("---")

if st.sidebar.button("🗑️ Réinitialiser Tout"):
    st.session_state.history = []
    st.rerun()

st.sidebar.markdown(f"<div style='margin-top: 15px; padding: 10px; background-color: #1a1c24; border-radius: 5px; border-left: 3px solid #00d2ff;'>"
                    f"🚙 <b>Total plaques (Session) : {len(st.session_state.history)}</b></div>", unsafe_allow_html=True)

if page == "🔍 Détection en direct":
    # Input options
    input_method = st.radio("Méthode d'entrée :", ["📁 Importer une image", "📷 Utiliser la Webcam"], horizontal=True)
    
    uploaded_file = None
    if input_method == "📁 Importer une image":
        uploaded_file = st.file_uploader("Glissez une photo de véhicule ici...", type=['jpg', 'jpeg', 'png'])
    else:
        uploaded_file = st.camera_input("Prenez en photo une plaque d'immatriculation avec votre Webcam")

    if uploaded_file is not None:
        # Read Image
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert('RGB'))
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        st.image(image, width=600)

        # Process specialized pipeline
        with st.spinner("Analyse en cours..."):
            start_time = time.time()
            results = pipeline.run(img_bgr, conf_threshold=conf_threshold)
            end_time = time.time()
            process_speed = (end_time - start_time) * 1000

        # Display Results
        st.markdown("---")
        
        if results:
            for res in results:
                # --- BLACKLIST SECURITY CHECK ---
                blacklist = ["12345 116 16", "99999 999 99", "00000 000 00", "01234 567 89"]
                # We check if the text loosely matches any blacklisted plate
                is_alert = any(b.replace(" ", "") in res['text'].replace(" ", "") for b in blacklist)
                
                alert_html = ""
                if is_alert:
                    alert_html = """
                    <div style="background-color: #ff3333; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; margin-bottom: 20px; animation: blinker 1.5s linear infinite; box-shadow: 0 0 15px #ff3333;">
                        🚨 ALERTE SÉCURITÉ : VÉHICULE SUR LISTE NOIRE DÉTECTÉ ! 🚨
                    </div>
                    """

                st.markdown(f"""
                {alert_html}
                <div class="result-card">
                    <p style="color: #00d2ff; text-transform: uppercase; font-weight: bold;">Plaque Détectée</p>
                    <p class="big-font">{res['text']}</p>
                    <div class="speed-tag">Temps de traitement : {process_speed:.0f}ms | Confiance Détection (YOLO) : {res.get('conf', 0):.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("") # Spacer
                col_a, col_b, col_c = st.columns([1, 2, 1])
                with col_b:
                    st.image(res['crop'], caption="Zoom sur la plaque", width='stretch')
                
                # Save to history
                st.session_state.history.append({
                    'Heure': time.strftime("%H:%M:%S"),
                    'Numéro de Plaque': res['text'],
                    'Confiance YOLO': f"{res.get('conf', 0):.1f}%",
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
    
    with st.expander("📖 Comprendre les Métriques d'Évaluation"):
        st.markdown("""
        * **Matrice de Confusion** : Outil permettant de visualiser la performance de l'algorithme. Elle montre les Vrais Positifs, Faux Positifs, etc., pour chaque classe.
        * **Precision (Précision)** : La proportion des plaques détectées qui sont *réellement* des plaques. (YOLO atteint **99%**)
        * **Recall (Rappel)** : La capacité du modèle à trouver *toutes* les plaques présentes dans l'image.
        * **F1-Score** : Moyenne harmonique entre la Precision et le Recall (idéal pour les données déséquilibrées).
        * **mAP (Mean Average Precision)** : Métrique de détection évaluant si la boîte (Bounding Box) encadre parfaitement la plaque.
        * **CER (Character Error Rate)** : Taux d'erreur par caractère pour la partie OCR.
        """)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Matrice de Confusion", "Courbes d'Entraînement", "Précision & Rappel", "Exemples de Validation", "⚡ Temps Réel"])
    
    with tab1:
        st.markdown("### Matrice de Confusion (Normalisée)")
        st.markdown("Permet d'évaluer la proportion de fausses détections et de classes confondues par le modèle.")
        try:
            st.image("runs/detect/license_plate_detector/confusion_matrix_normalized.png", use_container_width=True)
        except Exception as e:
            st.warning("Image introuvable. Entraînez le modèle pour générer ce graphique.")
            
    with tab2:
        st.markdown("### Courbes de Perte et Métriques")
        st.markdown("Évolution des pertes (Loss) et du mAP durant les époques d'entraînement.")
        try:
            st.image("runs/detect/license_plate_detector/results.png", use_container_width=True)
        except Exception as e:
            st.warning("Image introuvable.")

    with tab3:
        st.markdown("### Courbes F1-Score et Precision-Recall")
        try:
            col1, col2 = st.columns(2)
            with col1:
                st.image("runs/detect/license_plate_detector/BoxF1_curve.png", caption="F1-Score", use_container_width=True)
            with col2:
                st.image("runs/detect/license_plate_detector/BoxPR_curve.png", caption="Precision-Recall", use_container_width=True)
        except Exception as e:
            st.warning("Images introuvables.")

    with tab4:
        st.markdown("### Prédictions sur le jeu de validation")
        st.markdown("Comparaison visuelle : le modèle (YOLOv11) a tracé les boîtes de détection sur des images qu'il n'avait jamais vues.")
        try:
            st.image("runs/detect/license_plate_detector/val_batch0_pred.jpg", use_container_width=True)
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

elif page == "🤖 Assistant IA (Ollama)":
    st.markdown("## 🤖 Assistant IA - Analyse des données")
    st.markdown("Discutez avec votre modèle local **Llama 3** (via Ollama). L'IA a accès en temps réel aux plaques que vous venez de détecter dans cet historique de session !")
    
    # Initialize chat history for the interface
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Posez une question sur les plaques détectées..."):
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Generate response from Ollama
        with st.chat_message("assistant"):
            with st.spinner("Llama 3 réfléchit..."):
                # Prepare context
                context = "Voici l'historique des plaques d'immatriculation détectées dans la base de données de cette session de péage :\n"
                if st.session_state.history:
                    for item in st.session_state.history:
                        context += f"- Heure: {item.get('Heure', 'N/A')}, Plaque: {item.get('Numéro de Plaque', 'N/A')}, Confiance: {item.get('Confiance YOLO', 'N/A')}\n"
                else:
                    context += "Aucune plaque n'a encore été détectée. La base de données est vide pour le moment.\n"
                    
                full_prompt = f"Tu es un agent d'Intelligence Artificielle expert en trafic routier. {context}\n\nQuestion de l'utilisateur : {prompt}\n\nRéponds obligatoirement en français, sois concis et professionnel."
                
                url = "http://localhost:11434/api/generate"
                data = {
                    "model": "llama3",
                    "prompt": full_prompt,
                    "stream": False
                }
                
                try:
                    response = requests.post(url, json=data)
                    if response.status_code == 200:
                        bot_reply = response.json().get("response", "Erreur de génération.")
                    else:
                        bot_reply = f"Erreur de connexion à Ollama (Code {response.status_code})"
                except Exception as e:
                    bot_reply = "Impossible de se connecter à Ollama. Veuillez vérifier que l'application Ollama est bien lancée en arrière-plan et que llama3 est disponible."

                st.markdown(bot_reply)
        
        st.session_state.messages.append({"role": "assistant", "content": bot_reply})

# Footer
st.markdown("""
<div style="text-align: center; color: #444; margin-top: 80px; font-size: 12px; border-top: 1px solid #333; padding-top: 20px;">
    Projet Reconnaissance de Plaques d'Immatriculation © 2026
</div>
""", unsafe_allow_html=True)
