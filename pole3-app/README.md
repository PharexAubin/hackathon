# Pôle 3 — Sujet B : Analyse d'Audience & Prédiction de Rétention

Hackathon 42c × ESTIAM 2026 — V-Secure & Collaborate

## Objectif

À partir de logs de visionnage vidéo (play, pause, seek, abandon), ce module :
1. Identifie les zones d'ennui (moments où les spectateurs décrochent)
2. Prédit un score de rétention global par vidéo
3. Affiche tout ça dans un dashboard interactif

## Installation

```bash
pip install pandas numpy scikit-learn streamlit joblib
```

## Utilisation — dans l'ordre

```bash
# 1. Génère un dataset simulé de logs de visionnage
python 01_generate_data.py

# 2. Calcule les courbes de rétention et détecte les zones d'ennui
python 02_process_data.py

# 3. Entraîne le modèle prédictif
python 03_train_model.py

# 4. Lance le dashboard
streamlit run 04_dashboard.py
```

Le dashboard s'ouvre automatiquement dans le navigateur (généralement http://localhost:8501).

## Format de données (à partager avec le Pôle 1)

Le pipeline attend un CSV avec ces colonnes exactes :

| Colonne | Description |
|---|---|
| `video_id` | identifiant de la vidéo |
| `user_id` | identifiant du spectateur |
| `event_type` | `play`, `pause`, `seek`, `abandon`, ou `ended` |
| `video_timestamp_sec` | seconde de la vidéo où l'événement a eu lieu |
| `event_time` | horodatage réel de l'événement |

**Important : si le Pôle 1 arrive à exporter de vrais logs dans ce format**, il suffit de
remplacer le fichier `viewing_logs.csv` généré à l'étape 1 par le vrai fichier, sans
toucher au reste du code (étapes 2, 3, 4 fonctionnent à l'identique).

## Pour la soutenance

Points à mentionner :
- Données simulées de façon réaliste (zones d'ennui injectées volontairement pour démontrer la détection)
- Pipeline conçu pour être branché directement sur les vraies données du Pôle 1 (même format)
- Modèle simple par choix (peu de données disponibles en hackathon) — mais pipeline généralisable à plus de vidéos/plus de features (device, géographie, heure de visionnage...)
