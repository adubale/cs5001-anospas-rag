from dataclasses import dataclass, field
from typing import List

@dataclass
class QueryPlanResult:
    players: List[str] = field(default_factory=list)
    years: List[int] = field(default_factory=list)
    type: str = "single"   # "comparison" or "single"
    k: int = 5

@dataclass
class AnswerResult:
    winner: str
    reason: str
    confidence: float

@dataclass
class ReviewResult:
    verdict: str
    reason: str