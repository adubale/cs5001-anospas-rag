import pandas as pd
import itertools
import json
import os

from src.data import load_data

# --- Load data ---
qb_stats = load_data()

# --- Helper functions ---
def get_last_name(player):
    return player.split('.')[-1].lower()

def label_pair(p1, p2, season):
    d1 = qb_stats[(qb_stats.player == p1) & (qb_stats.season == season)].iloc[0]
    d2 = qb_stats[(qb_stats.player == p2) & (qb_stats.season == season)].iloc[0]

    if d1["epa_per_play"] > d2["epa_per_play"]:
        return get_last_name(p1)
    else:
        return get_last_name(p2)

# --- Choose season ---
season = 2023

# --- Select top QBs ---
top_qbs = qb_stats[qb_stats["season"] == season] \
    .sort_values("epa_per_play", ascending=False) \
    .head(10)

# --- Generate comparison pairs ---
pairs = list(itertools.combinations(top_qbs["player"], 2))

ground_truth = []

# --- Add comparison queries (20) ---
for p1, p2 in pairs[:20]:
    ground_truth.append({
        "query": f"Who was better, {p1} or {p2} in {season}?",
        "players": [get_last_name(p1), get_last_name(p2)],
        "season": season,
        "correct_answer": label_pair(p1, p2, season)
    })

# --- Add single-player queries (5) ---
for p in top_qbs["player"].head(5):
    ground_truth.append({
        "query": f"Evaluate {p} in {season}.",
        "players": [get_last_name(p)],
        "season": season,
        "correct_answer": get_last_name(p)
    })

# --- Save to file ---
os.makedirs("data", exist_ok=True)

with open("data/ground_truth.json", "w") as f:
    json.dump(ground_truth, f, indent=2)

print(f"Saved {len(ground_truth)} ground truth samples to data/ground_truth.json")