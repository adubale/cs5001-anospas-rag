from src.llm import OllamaLLM
from src.models import QueryPlanResult

class QueryAgent:
    def __init__(self, llm: OllamaLLM):
        self.llm = llm

    def _build_prompt(self, query: str) -> str:
        return f"""
You are a query planning agent for an NFL QB analysis system.

Extract structured information.

Rules:
- Use only the query
- Use LAST NAMES only (lowercase)
- If no year is given, use 2025
- type must be "comparison" or "single"
- k must be an integer between 3 and 10

Return JSON ONLY:

{{
  "players": ["allen", "mahomes"],
  "years": [2023],
  "type": "comparison",
  "k": 5
}}

Query:
{query}
""".strip()

    def _validate(self, data: dict) -> QueryPlanResult:
        players = data.get("players", [])
        years = data.get("years", [2023])
        qtype = data.get("type", "single")
        k = data.get("k", 5)

        if not isinstance(players, list):
            raise ValueError("players must be a list")

        if not isinstance(years, list):
            raise ValueError("years must be a list")

        if qtype not in {"comparison", "single"}:
            raise ValueError("invalid type")

        if not isinstance(k, int) or not (3 <= k <= 10):
            raise ValueError("invalid k")

        return QueryPlanResult(
            players=players,
            years=years,
            type=qtype,
            k=k,
        )

    def plan(self, query: str) -> QueryPlanResult:
        prompt = self._build_prompt(query)
        parsed = self.llm.generate_json(prompt)
        return self._validate(parsed)