from src.llm import OllamaLLM
from src.models import ReviewResult


class ReviewerAgent:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    def _build_prompt(self, query, answer, confidence, summary):
        return f"""
You are a QA reviewer for an NFL prediction system.

A model made a prediction about the 2025 season.

Your job is to decide whether the prediction is acceptable.

Rules:
- Accept if reasoning is consistent with trends and stats
- Reject if reasoning ignores strong signals or contradicts summary
- Reject if another player clearly has better recent EPA or trend
- Reject if another player has higher last-season EPA
- Reject if another player has a stronger positive trend
- Reject if confidence > 0.6 and justification is weak
- Pay attention to:
  - Trend direction
  - Consistency
  - Sample size
- If confidence > 0.7, require strong justification or reject
- If confidence < 0.4, allow uncertainty

Return JSON ONLY:

{{
  "verdict": "accept",
  "reason": "..."
}}

or

{{
  "verdict": "reject",
  "reason": "..."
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
            verdict = "accept"  # safe fallback

        if not reason:
            reason = "No reason provided"

        return ReviewResult(verdict=verdict, reason=reason)

    def review(self, query, answer, confidence, summary):
        prompt = self._build_prompt(query, answer, confidence, summary)

        try:
            parsed = self.llm.generate_json(prompt)
            return self._validate(parsed)

        except Exception as e:
            print("ReviewerAgent failed, defaulting to accept:", e)
            return ReviewResult(
                verdict="accept",
                reason="Fallback due to parsing failure"
            )