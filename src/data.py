import pandas as pd

def load_data():
    # --- URLs ---
    url_2022 = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2022.parquet"
    url_2023 = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2023.parquet"
    url_2024 = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2024.parquet"
    url_2025 = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2025.parquet"

    # --- load ---
    pbp_2022 = pd.read_parquet(url_2022)
    pbp_2023 = pd.read_parquet(url_2023)
    pbp_2024 = pd.read_parquet(url_2024)
    pbp_2025 = pd.read_parquet(url_2025)

    pbp = pd.concat([pbp_2022, pbp_2023, pbp_2024, pbp_2025], ignore_index=True)

    # --- filter QBs ---
    pbp_qb = pbp[pbp["passer_player_name"].notna()].copy()

    # --- aggregate ---
    qb_stats = pbp_qb.groupby(
        ["passer_player_name", "season"]
    ).agg({
        "pass_attempt": "sum",
        "passing_yards": "sum",
        "rushing_yards": "sum",
        "interception": "sum",
        "touchdown": "sum",
        "epa": ["mean", "sum"]
    }).reset_index()

    qb_stats.columns = [
        "player",
        "season",
        "pass_attempts",
        "pass_yards",
        "rush_yards",
        "ints",
        "tds",
        "epa_per_play",
        "total_epa"
    ]

    # --- derived stats ---
    qb_stats = qb_stats[qb_stats["pass_attempts"] > 100]
    qb_stats["yards_per_attempt"] = (
        qb_stats["pass_yards"] / qb_stats["pass_attempts"]
    )

    # --- partition data ---
    train_df = qb_stats[qb_stats["season"].isin([2022, 2023, 2024])].copy()
    test_df = qb_stats[qb_stats["season"] == 2025].copy()

    return train_df, test_df


def build_document(row):
    return {
        "id": f"{row['player']}_{row['season']}",
        "player": row["player"],
        "last_name": row["player"].split('.')[-1].lower(),
        "season": int(row["season"]),
        "text": f"""Player: {row['player']}
Season: {row['season']}

Stats:
EPA per play: {row['epa_per_play']:.3f}
Passing Yards: {row['pass_yards']}
Passing Attempts: {row['pass_attempts']}
Yards per Attempt: {row['yards_per_attempt']:.2f}
Rushing Yards: {row['rush_yards']}
Touchdowns: {row['tds']}
Interceptions: {row['ints']}"""
    }


def build_documents(qb_stats):
    return [build_document(row) for _, row in qb_stats.iterrows()]