# gen_gtd.py

import os
import json
import itertools
import random

from src.data import load_data


def build_ground_truth(test_df, season=2025, n_pairs=100):
    def get_last_name(player):
        return player.split('.')[-1].lower()

    templates = [
        "Based on 2022–2024 performance, who had the better 2025 season: {p1} or {p2}?",
        "Using past seasons (2022–2024), who performed better in 2025: {p1} vs {p2}?",
        "From historical data, who was more likely to have the better 2025 season: {p1} or {p2}?"
    ]

    # increase pool so you can actually reach 100 pairs
    top_qbs = test_df.sort_values("epa_per_play", ascending=False).head(20)

    pairs = list(itertools.combinations(top_qbs["player"], 2))

    def label_pair(p1, p2):
        d1 = test_df[test_df.player == p1].iloc[0]
        d2 = test_df[test_df.player == p2].iloc[0]

        return get_last_name(p1) if d1["epa_per_play"] > d2["epa_per_play"] else get_last_name(p2)

    ground_truth = []

    for p1, p2 in pairs[:n_pairs]:
        query = random.choice(templates).format(p1=p1, p2=p2)

        ground_truth.append({
            "query": query,
            "players": [get_last_name(p1), get_last_name(p2)],
            "season": season,
            "correct_answer": label_pair(p1, p2)
        })

    return ground_truth


def main():
    train_df, test_df = load_data()

    ground_truth = build_ground_truth(test_df, n_pairs=100)

    os.makedirs("data", exist_ok=True)

    path = "data/ground_truth.json"
    with open(path, "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Saved {len(ground_truth)} samples to {path}")


if __name__ == "__main__":
    main()