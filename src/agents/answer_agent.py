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

    # --- structured summary for prompt ---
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
                "rush": self._extract_stat(text, "Rushing Yards"),
            }

            player_data[player].append(stats)

        summary_lines = []

        for player, seasons in player_data.items():
            seasons = sorted(seasons, key=lambda x: x["season"])

            epas = [s["epa"] for s in seasons]
            yards = [s["yards"] for s in seasons]

            n = len(seasons)

            avg_epa = np.mean(epas)
            avg_yards = np.mean(yards)

            last_epa = epas[-1]
            first_epa = epas[0]

            # trend
            if n >= 3:
                trend_epa = last_epa - first_epa
                if trend_epa > 0.02:
                    trend_label = "improving"
                elif trend_epa < -0.02:
                    trend_label = "declining"
                else:
                    trend_label = "stable"
            else:
                trend_label = "insufficient data"

            # consistency
            std_epa = np.std(epas)
            consistency = "consistent" if std_epa < 0.03 else "volatile"

            # experience
            if n == 1:
                experience = "rookie / very limited data"
            elif n == 2:
                experience = "limited experience"
            else:
                experience = "established"

            summary_lines.append(f"""
Player: {player}
- Seasons of data: {n} ({experience})
- Avg EPA: {avg_epa:.3f}
- Avg Passing Yards: {avg_yards:.0f}
- Last Season EPA: {last_epa:.3f}
- First Season EPA: {first_epa:.3f}
- EPA Trend: {trend_label}
- Consistency: {consistency}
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

Rules:
- You do NOT have access to 2025 data
- Use trends, consistency, and overall performance
- Consider:
    - EPA per play (efficiency)
    - Passing production
    - Touchdowns vs interceptions
    - Rushing contribution
- Players with limited history are less predictable; weigh consistency and sample size
- Do NOT rely on a single metric
- Choose EXACTLY ONE winner (last name, lowercase)

Return JSON ONLY:

{{
    "winner": "allen",
    "reason": "Allen showed consistent high efficiency and improving EPA across seasons..."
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

        if not winner:
            raise ValueError("Missing winner")

        if not reason:
            raise ValueError("Missing reason")

        valid_players = {d["last_name"] for d in docs}
        if winner not in valid_players:
            raise ValueError(f"Invalid winner: {winner}")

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