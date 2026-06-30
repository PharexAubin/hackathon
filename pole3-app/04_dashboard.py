"""
Dashboard d'analyse d'audience & prédiction de rétention.
Lancer avec : streamlit run 04_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from importlib import import_module
import sys
sys.path.append(".")
from importlib.util import spec_from_file_location, module_from_spec

# Import des fonctions du script de traitement (02_process_data.py)
spec = spec_from_file_location("process_data", "02_process_data.py")
process_data = module_from_spec(spec)
spec.loader.exec_module(process_data)

st.set_page_config(page_title="Analyse d'Audience & Prédiction", layout="wide")

st.title("📊 Analyse d'Audience & Prédiction de Rétention")
st.caption("Pôle 3 — Sujet B · Plateforme Vidéo B2B · Hackathon 42c × ESTIAM 2026")

VIDEOS = [
    {"video_id": "video_001", "duration_sec": 300},
    {"video_id": "video_002", "duration_sec": 600},
    {"video_id": "video_003", "duration_sec": 180},
]

# --- Chargement des données ---
try:
    df = process_data.load_logs("viewing_logs.csv")
except FileNotFoundError:
    st.error("Fichier viewing_logs.csv introuvable. Lance d'abord `python 01_generate_data.py`.")
    st.stop()

st.sidebar.header("Sélection de la vidéo")
video_ids = [v["video_id"] for v in VIDEOS]
selected_id = st.sidebar.selectbox("Vidéo", video_ids)
selected_video = next(v for v in VIDEOS if v["video_id"] == selected_id)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Données :** simulées pour la démo, format aligné avec les événements "
    "attendus du lecteur vidéo (Pôle 1) : `play / pause / seek / abandon / ended`."
)

# --- Courbe de rétention ---
st.subheader(f"Courbe de rétention — {selected_id}")
curve = process_data.compute_retention_curve(df, selected_id, selected_video["duration_sec"])
st.line_chart(curve.set_index("video_timestamp_sec")["retention_ratio"])

# --- Zones d'ennui ---
st.subheader("🔻 Zones d'ennui détectées")
boring = process_data.detect_boring_zones(curve)
if boring.empty:
    st.info("Aucune zone de décrochage marquante détectée pour cette vidéo.")
else:
    boring_display = boring.rename(
        columns={"video_timestamp_sec": "Timestamp (s)", "drop": "Chute de rétention"}
    )
    st.dataframe(boring_display, use_container_width=True)
    st.caption("Ce sont les moments où une part importante des spectateurs quitte ou met en pause.")

# --- Prédiction du score de rétention ---
st.subheader("🤖 Prédiction du score de rétention global")

try:
    features_df = pd.read_csv("video_features.csv")
    model = joblib.load("retention_model.pkl")
except FileNotFoundError:
    st.warning("Lance d'abord `python 02_process_data.py` puis `python 03_train_model.py`.")
else:
    row = features_df[features_df["video_id"] == selected_id]
    FEATURES = ["duration_sec", "n_pauses", "n_abandons", "n_seeks", "pause_rate", "abandon_rate"]
    predicted = model.predict(row[FEATURES])[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Score de rétention prédit", f"{predicted*100:.1f}%")
    col2.metric("Spectateurs total", int(row["n_users"].values[0]))
    col3.metric("Taux d'abandon", f"{row['abandon_rate'].values[0]*100:.1f}%")

    st.caption(
        "⚠️ Modèle entraîné sur un petit échantillon de vidéos simulées à des fins de démonstration "
        "du pipeline ; sur un vrai déploiement, l'entraînement se ferait sur un historique de vidéos plus large."
    )

st.markdown("---")
st.subheader("📄 Données brutes (extrait)")
st.dataframe(df[df["video_id"] == selected_id].head(20), use_container_width=True)
