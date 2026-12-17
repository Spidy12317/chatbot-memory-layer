from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.domain.entities import Candidate, ItemStatus, MemoryItem, MemoryType, ScoredItem


def _default_half_lives() -> dict[MemoryType, float]:
    return {
        MemoryType.preference: float("inf"),
        MemoryType.decision: 20,
        MemoryType.fact: 10,
        MemoryType.entity: 15,
        MemoryType.episode: 5,
        MemoryType.open_question: 3,
    }


@dataclass
class RankingWeights:
    rrf_k: int = 60
    w_recency: float = 0.5
    w_importance: float = 0.7
    relevance_floor: float = 0.2
    fallback_threshold: float = 0.35
    half_life_sessions: dict[MemoryType, float] = field(default_factory=_default_half_lives)
    done_episode_half_life: float = 10
    half_life_days: float = 90


@dataclass
class RankResult:
    items: list[ScoredItem]
    needs_fallback: bool


def recency(item: MemoryItem, current_ordinal: int, now: datetime, w: RankingWeights) -> float:
    if item.type == MemoryType.preference:
        return 1.0
    if item.type == MemoryType.episode and item.status == ItemStatus.done:
        hs = w.done_episode_half_life
    else:
        hs = w.half_life_sessions.get(item.type, 10)
    d_sessions = max(0, current_ordinal - item.last_seen_ordinal)
    d_days = max(0.0, (now - item.updated_at).total_seconds() / 86400)
    return 0.5 ** (d_sessions / hs) * 0.5 ** (d_days / w.half_life_days)


class Ranker:
    LISTS = 3

    def __init__(self, weights: RankingWeights | None = None):
        self.w = weights or RankingWeights()

    def rank(self, candidates: list[Candidate], current_ordinal: int, now: datetime) -> RankResult:
        w = self.w
        max_total = self.LISTS / (w.rrf_k + 1)
        out: list[ScoredItem] = []
        for c in candidates:
            rel = sum(1.0 / (w.rrf_k + r) for r in c.ranks.values()) / max_total
            rel = min(1.0, rel)
            if rel < w.relevance_floor:
                continue
            rec = recency(c.item, current_ordinal, now, w)
            imp = c.item.importance
            final = rel * (1 + w.w_recency * rec + w.w_importance * imp)
            out.append(ScoredItem(c.item, rel, rec, imp, final))
        out.sort(key=lambda s: s.final, reverse=True)
        needs = not out or out[0].final < w.fallback_threshold
        return RankResult(out, needs)
