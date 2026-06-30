"""
Génère un dataset simulé de logs de visionnage vidéo.
Format aligné avec ce qui a été défini avec le Pôle 1 :
video_id, user_id, event_type, video_timestamp_sec, event_time
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

VIDEOS = [
    {"video_id": "video_001", "duration_sec": 300},  # 5 min
    {"video_id": "video_002", "duration_sec": 600},  # 10 min
    {"video_id": "video_003", "duration_sec": 180},  # 3 min
]

N_USERS = 40  # nombre de spectateurs simulés par vidéo

# Zones "ennuyeuses" qu'on va simuler volontairement pour chaque vidéo
# (intervalles en % de la durée où les gens décrochent plus souvent)
BORING_ZONES = {
    "video_001": [(0.4, 0.6)],
    "video_002": [(0.2, 0.35), (0.7, 0.85)],
    "video_003": [(0.5, 0.7)],
}


def is_in_boring_zone(video_id, progress_ratio):
    for start, end in BORING_ZONES.get(video_id, []):
        if start <= progress_ratio <= end:
            return True
    return False


def simulate_user_session(video, user_id, base_time):
    """Simule la session de visionnage d'un utilisateur sur une vidéo."""
    events = []
    duration = video["duration_sec"]
    video_id = video["video_id"]

    t = 0
    current_time = base_time
    events.append((video_id, user_id, "play", t, current_time))

    # Probabilité de base d'abandon par "tick" de 10 secondes
    while t < duration:
        step = 10
        t += step
        progress_ratio = t / duration
        current_time += timedelta(seconds=step)

        # Probabilité d'événement augmentée si on est dans une zone ennuyeuse
        boring = is_in_boring_zone(video_id, progress_ratio)
        pause_proba = 0.15 if boring else 0.05
        abandon_proba = 0.08 if boring else 0.015

        if random.random() < pause_proba:
            events.append((video_id, user_id, "pause", t, current_time))
            # reprise possible après une pause
            if random.random() < 0.7:
                current_time += timedelta(seconds=random.randint(2, 15))
                events.append((video_id, user_id, "play", t, current_time))

        if random.random() < random.uniform(0.0, 0.02):
            events.append((video_id, user_id, "seek", t, current_time))

        if random.random() < abandon_proba:
            events.append((video_id, user_id, "abandon", t, current_time))
            return events  # l'utilisateur quitte, on arrête sa session

    events.append((video_id, user_id, "ended", duration, current_time))
    return events


def main():
    all_events = []
    base_time = datetime(2026, 7, 1, 10, 0, 0)

    for video in VIDEOS:
        for u in range(N_USERS):
            user_id = f"user_{u+1:03d}"
            session_start = base_time + timedelta(minutes=random.randint(0, 500))
            events = simulate_user_session(video, user_id, session_start)
            all_events.extend(events)

    df = pd.DataFrame(
        all_events,
        columns=["video_id", "user_id", "event_type", "video_timestamp_sec", "event_time"],
    )
    df = df.sort_values(["video_id", "user_id", "video_timestamp_sec"])
    df.to_csv("viewing_logs.csv", index=False)
    print(f"{len(df)} événements générés -> viewing_logs.csv")
    print(df.head(10))


if __name__ == "__main__":
    main()
