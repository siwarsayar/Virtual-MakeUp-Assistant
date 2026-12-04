"""Virtual Makeup Assistant — page d'accueil.   Lancement :  streamlit run app.py"""
import importlib.metadata as md

import streamlit as st

from src import ui_components as ui
from src.face_landmarks import MODEL_FILENAME
from src.utils import MODELS_DIR

ui.setup_page("Accueil", "💄")

st.markdown(
    '<div class="hero"><div class="eyebrow">Beauty Tech · Landmark Tracking · Sujet 6</div>'
    '<h1>Virtual Makeup Assistant</h1>'
    '<p>Essayez rouge à lèvres, blush, fards, eye-liner, sourcils, mascara et fond de teint en temps réel. '
    'Les effets sont ancrés sur 468 points du visage (MediaPipe Face Mesh) et suivent chaque mouvement de la tête.</p></div>',
    unsafe_allow_html=True)
st.write("")

c = st.columns(3, gap="large")
cards = [
    ("💄", "Makeup Studio", "Webcam ou vidéo locale, 7 catégories, palettes, intensité, Before / After, capture photo."),
    ("✨", "Complete Looks", "Natural, Soft Glam, Evening Glam, Romantic, Nude, Bold : un clic, une vraie combinaison."),
    ("💖", "My Looks", "Sauvegardez vos créations, gérez vos favoris et retrouvez vos photos."),
]
for col, (icon, title, text) in zip(c, cards):
    col.markdown(f'<div class="card"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
st.write("")
n1, n2, n3 = st.columns(3)
n1.page_link("pages/1_Makeup_Studio.py", label="Ouvrir le Studio →")
n2.page_link("pages/2_Complete_Looks.py", label="Voir les looks →")
n3.page_link("pages/3_My_Looks.py", label="Mes looks →")

with st.expander("🔧 Diagnostic technique"):
    def _v(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return "non installé"
    st.write({
        "mediapipe": _v("mediapipe"), "opencv": _v("opencv-python") if _v("opencv-python") != "non installé" else _v("opencv-python-headless"),
        "numpy": _v("numpy"), "streamlit": _v("streamlit"), "Pillow": _v("Pillow"),
        "modèle FaceLandmarker présent": (MODELS_DIR / MODEL_FILENAME).exists()
        or "téléchargé automatiquement au premier lancement (si MediaPipe récent)",
    })
    st.caption("Astuce : `python scripts/download_model.py` pré-télécharge le modèle avant une démonstration hors ligne.")
