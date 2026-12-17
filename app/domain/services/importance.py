import math

from app.domain.entities import MemoryType

TYPE_PRIOR: dict[MemoryType, float] = {
    MemoryType.decision: 0.8,
    MemoryType.preference: 0.7,
    MemoryType.open_question: 0.6,
    MemoryType.episode: 0.6,
    MemoryType.fact: 0.5,
    MemoryType.entity: 0.3,
}

CUE_WEIGHTS: dict[str, float] = {
    "explicit": 1.0,
    "correction": 0.8,
    "user_stated": 0.5,
    "assistant_suggested": -0.5,
}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score(rating: int, type: MemoryType, mention_count: int, cues: list[str]) -> float:
    rating = max(1, min(10, rating))
    prior = TYPE_PRIOR.get(type, 0.5)
    rep = min(1.0, math.log2(1 + max(0, mention_count)) / 3)
    cue = _clamp01(sum(CUE_WEIGHTS.get(c, 0.0) for c in cues))
    return _clamp01(0.4 * (rating - 1) / 9 + 0.2 * prior + 0.2 * rep + 0.2 * cue)
