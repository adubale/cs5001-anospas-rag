from src.llm import OllamaLLM
from src.models import ReviewResult


class ReviewerAgent:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    def _build_prompt(self, query, answer, confidence, summary):
        return f"""
    You are a strict QA reviewer for an NFL prediction system.

    A model predicted which player will have the better 2025 season.

    Your job is to verify that the prediction is the BEST choice given the data.

    IMPORTANT:
    - Last-season EPA is the MOST important metric
    - EPA trend is second
    - TD/INT ratio and consistency help break close decisions

    Rules:

    1. Compare all players in the summary.

    2. Identify the strongest player using:
       - Last-season EPA (primary)
       - EPA trend
       - TD/INT ratio
       - Consistency

    3. Reject ONLY if another player is clearly stronger.

    4. Reject if reasoning does not justify why the chosen player beats others.

    5. Do NOT assume breakout improvement unless supported by trend.

    Before deciding:

    - Identify the strongest player
    - Compare it to the predicted player

    If they are different AND clearly stronger → reject

    Return JSON ONLY:

    {{
      "verdict": "accept",
      "reason": "Predicted player is the strongest based on EPA and trend."
    }}

    or

    {{
      "verdict": "reject",
      "reason": "Another player is clearly stronger based on EPA and trend."
    }}

    Query:
    {query}

    Prediction:
    Winner: {answer.winner}
    Confidence: {confidence}

    Player Summary:
    {summary}
    """.strip()

    def _validate(self, data: dict) -> ReviewResult:
        verdict = str(data.get("verdict", "")).strip().lower()
        reason = str(data.get("reason", "")).strip()

        if verdict not in {"accept", "reject"}:
            verdict = "reject"

        if not reason:
            reason = "No reason provided"

        return ReviewResult(verdict=verdict, reason=reason)

    def review(self, query, answer, confidence, summary):
        prompt = self._build_prompt(query, answer, confidence, summary)

        try:
            parsed = self.llm.generate_json(prompt)
            return self._validate(parsed)

        except Exception as e:
            print("ReviewerAgent failed, defaulting to reject:", e)
            return ReviewResult(
                verdict="reject",
                reason="Fallback due to parsing failure"
            )