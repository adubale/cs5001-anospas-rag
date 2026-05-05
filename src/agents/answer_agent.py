from src.llm import OllamaLLM
from src.models import AnswerResult


class AnswerAgent:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    def _build_context(self, docs: list) -> str:
        parts = []
        for i, d in enumerate(docs):
            parts.append(f"Document {i+1}:\n{d['text']}")
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, docs: list) -> str:
        context = self._build_context(docs)

        return f"""
You are an NFL analyst.

Answer the question using ONLY the provided context.

Rules:
- Choose EXACTLY ONE winner
- Use ONLY the context (no outside knowledge)
- The winner MUST be one of the players in the context (use last name, lowercase)
- Prioritize EPA per play as the primary metric
- Use other stats only as supporting evidence
- Be concise

Return JSON ONLY:

{{
  "winner": "allen",
  "reason": "Allen had a higher EPA per play ..."
}}

Context:
{context}

Question:
{query}
""".strip()

    def _validate(self, data: dict, docs: list) -> AnswerResult:
        winner = str(data.get("winner", "")).strip().lower()
        reason = str(data.get("reason", "")).strip()

        if not winner:
            raise ValueError("Missing winner")

        if not reason:
            raise ValueError("Missing reason")

        # enforce winner is in retrieved players
        valid_players = {d["last_name"] for d in docs}
        if winner not in valid_players:
            raise ValueError(f"Invalid winner: {winner}")

        return AnswerResult(winner=winner, reason=reason)

    def answer(self, query: str, docs: list) -> AnswerResult:
        prompt = self._build_prompt(query, docs)
        parsed = self.llm.generate_json(prompt)
        return self._validate(parsed, docs)