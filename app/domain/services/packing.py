from __future__ import annotations

import math
import re
from uuid import UUID

from app.domain.entities import ContextPack, ScoredItem, Turn


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _words(t: str) -> set[str]:
    return set(re.findall(r"\w+", t.lower()))


def _sim(a: ScoredItem, b: ScoredItem) -> float:
    if a.item.embedding and b.item.embedding:
        return _cos(a.item.embedding, b.item.embedding)
    wa, wb = _words(a.item.text), _words(b.item.text)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def mmr_select(items: list[ScoredItem], k: int, lam: float = 0.7) -> list[ScoredItem]:
    remaining = list(items)
    chosen: list[ScoredItem] = []
    top = max((s.final for s in remaining), default=1.0) or 1.0
    while remaining and len(chosen) < k:
        best, best_v = None, -math.inf
        for s in remaining:
            red = max((_sim(s, c) for c in chosen), default=0.0)
            v = lam * (s.final / top) - (1 - lam) * red
            if v > best_v:
                best, best_v = s, v
        chosen.append(best)
        remaining.remove(best)
    return chosen


class ContextPacker:
    def pack(
        self,
        retrieval_id: UUID,
        budget: int,
        digest_text: str | None,
        episodes: list[ScoredItem],
        recent_turns: list[Turn],
        items: list[ScoredItem],
        fallback: bool,
        degraded: list[str],
    ) -> ContextPack:
        used = 0
        digest_out: str | None = None
        if digest_text:
            cap = int(budget * 0.3)
            text = digest_text[: cap * 4]
            while text and estimate_tokens(text) > cap:
                text = text[:-1]
            if text:
                digest_out = text
                used += estimate_tokens(text)

        ep_out: list[ScoredItem] = []
        for s in episodes:
            t = estimate_tokens(s.item.text)
            if used + t <= budget:
                ep_out.append(s)
                used += t

        turns_picked: list[Turn] = []
        for t in reversed(recent_turns):
            c = estimate_tokens(t.content)
            if used + c <= budget:
                turns_picked.append(t)
                used += c
        turns_picked.reverse()

        it_out: list[ScoredItem] = []
        for s in items:
            t = estimate_tokens(s.item.text)
            if used + t <= budget:
                it_out.append(s)
                used += t

        return ContextPack(
            retrieval_id=retrieval_id, digest=digest_out, episodes=ep_out, items=it_out,
            recent_turns=turns_picked, fallback=fallback, tokens_used=used, degraded=list(degraded),
        )
