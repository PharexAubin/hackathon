"""
Traite les logs de visionnage pour :
1. Calculer la courbe de rétention (% de spectateurs encore présents à chaque seconde)
2. Détecter les zones d'ennui (forte baisse de rétention)
3. Construire un dataset de features par vidéo pour le modèle prédictif
"""

import pandas as pd
import numpy as np


def load_logs(path="viewing_logs.csv"):
    return pd.read_csv(path, parse_dates=["event_time"])


def compute_retention_curve(df, video_id, duration_sec, bucket_size=10):
    """
    Pour une vidéo donnée, calcule le % de spectateurs encore "actifs"
    à chaque tranche de temps (bucket_size secondes).
    """
    video_df = df[df["video_id"] == video_id]
    users = video_df["user_id"].unique()
    n_users = len(users)

    # Pour chaque utilisateur, on détermine jusqu'à quel timestamp il a regardé
    last_seen = video_df.groupby("user_id")["video_timestamp_sec"].max()

    buckets = np.arange(0, duration_sec + bucket_size, bucket_size)
    retention = []
    for t in buckets:
        still_watching = (last_seen >= t).sum()
        retention.append(still_watching / n_users if n_users > 0 else 0)

    curve = pd.DataFrame({"video_timestamp_sec": buckets, "retention_ratio": retention})
    return curve


def detect_boring_zones(curve, drop_threshold=0.08):
    """
    Détecte les zones où la rétention chute fortement d'un bucket à l'autre
    (= zone d'ennui : beaucoup de monde part à ce moment-là).
    """
    curve = curve.copy()
    curve["drop"] = curve["retention_ratio"].diff().fillna(0) * -1  # positif = chute
    boring = curve[curve["drop"] > drop_threshold]
    return boring[["video_timestamp_sec", "drop"]]


def build_video_features(df, videos):
    """
    Construit un dataset agrégé : 1 ligne par vidéo, avec des features
    et un score de rétention cible (à prédire par le modèle).
    """
    rows = []
    for video in videos:
        vid = video["video_id"]
        duration = video["duration_sec"]
        vdf = df[df["video_id"] == vid]

        n_users = vdf["user_id"].nunique()
        n_pauses = (vdf["event_type"] == "pause").sum()
        n_abandons = (vdf["event_type"] == "abandon").sum()
        n_seeks = (vdf["event_type"] == "seek").sum()

        # rétention finale = % d'utilisateurs ayant atteint "ended" (fini la vidéo)
        n_completed = vdf[vdf["event_type"] == "ended"]["user_id"].nunique()
        retention_score = n_completed / n_users if n_users > 0 else 0

        rows.append({
            "video_id": vid,
            "duration_sec": duration,
            "n_users": n_users,
            "n_pauses": n_pauses,
            "n_abandons": n_abandons,
            "n_seeks": n_seeks,
            "pause_rate": n_pauses / n_users if n_users else 0,
            "abandon_rate": n_abandons / n_users if n_users else 0,
            "retention_score": retention_score,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    VIDEOS = [
        {"video_id": "video_001", "duration_sec": 300},
        {"video_id": "video_002", "duration_sec": 600},
        {"video_id": "video_003", "duration_sec": 180},
    ]

    df = load_logs()

    for video in VIDEOS:
        curve = compute_retention_curve(df, video["video_id"], video["duration_sec"])
        boring = detect_boring_zones(curve)
        print(f"\n=== {video['video_id']} ===")
        print("Zones d'ennui détectées (timestamp_sec, chute de rétention):")
        print(boring.to_string(index=False) if not boring.empty else "  Aucune zone marquante")

    features = build_video_features(df, VIDEOS)
    features.to_csv("video_features.csv", index=False)
    print("\nFeatures par vidéo -> video_features.csv")
    print(features)
