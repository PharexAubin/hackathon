"""
Entraîne un modèle simple qui prédit le score de rétention d'une vidéo
à partir de quelques features (durée, pauses, abandons, seeks).

Avec seulement 3 vidéos on ne peut pas faire un vrai split train/test,
donc ce script sert surtout de démonstrateur de pipeline ML pour la démo:
en production / avec plus de vidéos, on séparerait train/test normalement.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib

FEATURES = ["duration_sec", "n_pauses", "n_abandons", "n_seeks", "pause_rate", "abandon_rate"]
TARGET = "retention_score"


def train_model(path="video_features.csv"):
    df = pd.read_csv(path)
    X = df[FEATURES]
    y = df[TARGET]

    model = LinearRegression()
    model.fit(X, y)

    df["predicted_retention"] = model.predict(X)
    print(df[["video_id", TARGET, "predicted_retention"]])

    joblib.dump(model, "retention_model.pkl")
    print("\nModèle sauvegardé -> retention_model.pkl")

    return model, df


if __name__ == "__main__":
    train_model()
