from src.llm import OllamaLLM
from src.models import AnswerResult

import re
from collections import defaultdict
import numpy as np


class AnswerAgent:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    # --- extract stat helper ---
    def _extract_stat(self, text, key):
        match = re.search(rf"{key}: ([0-9.]+)", text)
        return float(match.group(1)) if match else 0.0

    def _summarize_players(self, docs):
        player_data = defaultdict(list)

        for doc in docs:
            player = doc["last_name"]
            season = doc["season"]
            text = doc["text"]

            stats = {
                "season": season,
                "epa": self._extract_stat(text, "EPA per play"),
                "yards": self._extract_stat(text, "Passing Yards"),
                "tds": self._extract_stat(text, "Touchdowns"),
                "ints": self._extract_stat(text, "Interceptions"),
            }

            player_data[player].append(stats)

        summary_lines = []

        for player, seasons in player_data.items():
            seasons = sorted(seasons, key=lambda x: x["season"])

            epas = [s["epa"] for s in seasons]
            yards = [s["yards"] for s in seasons]
            tds = [s["tds"] for s in seasons]
            ints = [s["ints"] for s in seasons]

            n = len(seasons)

            avg_epa = np.mean(epas)
            last_epa = epas[-1]
            trend = epas[-1] - epas[0] if n >= 2 else 0.0

            std_epa = np.std(epas)
            consistency = "consistent" if std_epa < 0.03 else "volatile"

            total_tds = sum(tds)
            total_ints = sum(ints)
            td_int_ratio = total_tds / max(1, total_ints)

            summary_lines.append(f"""
    Player: {player}
    - Last Season EPA (MOST IMPORTANT): {last_epa:.3f}
    - EPA Trend (change over time): {trend:+.3f}
    - Avg EPA: {avg_epa:.3f}
    - TD/INT Ratio: {td_int_ratio:.2f}
    - Consistency: {consistency}
    - Seasons of data: {n}
    """.strip())

        return "\n\n".join(summary_lines)

    # --- structured summary for confidence ---
    def _summarize_to_dict(self, docs):
        player_data = defaultdict(list)

        for doc in docs:
            player = doc["last_name"]
            text = doc["text"]

            player_data[player].append({
                "season": doc["season"],
                "epa": self._extract_stat(text, "EPA per play"),
                "yards": self._extract_stat(text, "Passing Yards"),
            })

        out = {}

        for player, seasons in player_data.items():
            seasons = sorted(seasons, key=lambda x: x["season"])

            epas = [s["epa"] for s in seasons]
            yards = [s["yards"] for s in seasons]

            n = len(seasons)

            out[player] = {
                "n": n,
                "avg_epa": float(np.mean(epas)),
                "avg_yards": float(np.mean(yards)),
                "last_epa": epas[-1],
                "trend": epas[-1] - epas[0] if n >= 2 else 0.0,
                "std_epa": float(np.std(epas)),
            }

        return out

    # --- confidence computation ---
    def _compute_confidence(self, winner, stats):
        players = list(stats.keys())
        if len(players) != 2 or winner not in stats:
            return 0.5

        p1, p2 = players
        w = stats[winner]
        o = stats[p2] if winner == p1 else stats[p1]

        d_epa = w["avg_epa"] - o["avg_epa"]
        d_last = w["last_epa"] - o["last_epa"]
        d_trend = w["trend"] - o["trend"]

        score = 0.0
        score += max(0, min(1, (d_epa + 0.10) / 0.20)) * 0.5
        score += max(0, min(1, (d_last + 0.10) / 0.20)) * 0.2
        score += max(0, min(1, (d_trend + 0.05) / 0.10)) * 0.2

        penalty = 0.0
        penalty += min(0.3, w["std_epa"] * 3)

        if w["n"] < 3:
            penalty += 0.15

        confidence = max(0.0, min(1.0, score - penalty))
        return float(confidence)

    # --- prompt ---
    def _build_prompt(self, query: str, docs: list) -> str:
        summary = self._summarize_players(docs)

        return f"""
    You are an NFL analyst.

    You are given QB performance summaries from 2022–2024.

    Your task is to PREDICT which player had the better 2025 season.

    IMPORTANT:
    - Last-season EPA is the MOST important metric
    - EPA trend is second
    - TD/INT ratio and consistency help break close decisions

    Rules:
    - You do NOT have access to 2025 data
    - You MUST choose one of the players in the query
    - Do NOT introduce new players

    Before choosing a winner:

    1. Identify the TWO players in the query
    2. Compare them using:
       - Last-season EPA (primary)
       - EPA trend (numeric)
       - TD/INT ratio
       - Consistency
    3. Decide which player is stronger overall
    4. If close, choose the player with higher last-season EPA

    Return JSON ONLY:

    {{
        "winner": "allen",
        "reason": "..."
    }}

    Player Summaries:
    {summary}

    Question:
    {query}
    """.strip()

    # --- validation ---
    def _validate(self, data: dict, docs: list) -> AnswerResult:
        winner = str(data.get("winner", "")).strip().lower()
        reason = str(data.get("reason", "")).strip()

        valid_players = {d["last_name"] for d in docs}

        # --- auto-fix invalid winner ---
        if winner not in valid_players:
            # fallback: choose best valid player using stats
            stats = self._summarize_to_dict(docs)

            # pick player with highest last EPA
            winner = max(stats.items(), key=lambda x: x[1]["last_epa"])[0]

            reason = f"Corrected invalid prediction. Selected {winner} based on highest last-season EPA."

        if not reason:
            reason = "No reason provided"

        return AnswerResult(winner=winner, reason=reason, confidence=0.0)

    # --- main ---
    def answer(self, query: str, docs: list) -> AnswerResult:
        prompt = self._build_prompt(query, docs)
        parsed = self.llm.generate_json(prompt)

        validated = self._validate(parsed, docs)

        stats = self._summarize_to_dict(docs)
        confidence = self._compute_confidence(validated.winner, stats)

        return AnswerResult(
            winner=validated.winner,
            reason=validated.reason,
            confidence=confidence
        )

    def revise(self, query, docs, failed_answer, review_reason):
        summary = self._summarize_players(docs)

        prompt = f"""
    You are revising an NFL prediction.

    The previous prediction was rejected.

    Your job is to produce a better prediction.

    Rules:
    - Use the player summaries carefully
    - Correct mistakes identified in the review
    - Focus on recent performance and trends
    - Choose EXACTLY ONE winner (last name, lowercase)
    - You MUST choose one of the players mentioned in the query
    - Do NOT introduce new players
    - If you output a player not in the query, the answer is invalid

    Return JSON ONLY:

    {{
      "winner": "allen",
      "reason": "..."
    }}

    Original Query:
    {query}

    Previous Answer:
    Winner: {failed_answer.winner}
    Reason: {failed_answer.reason}

    Reviewer Feedback:
    {review_reason}

    Player Summaries:
    {summary}
    """.strip()

        parsed = self.llm.generate_json(prompt)
        return self._validate(parsed, docs)