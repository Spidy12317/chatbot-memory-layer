from __future__ import annotations

import re
from dataclasses import dataclass, field
from uuid import UUID

from app.domain.entities import Entity, MemoryItem, Turn, normalize_name


@dataclass
class ExpandedQuery:
    text: str
    entity_ids: list[UUID] = field(default_factory=list)
    episode_hits: list[UUID] = field(default_factory=list)


def _has_word(haystack: str, needle: str) -> bool:
    return bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def _variants(word: str) -> set[str]:
    w = word.lower()
    v = {w}
    if w.endswith("ies") and len(w) > 4:
        v.add(w[:-3] + "y")
    if w.endswith("s") and len(w) > 3:
        v.add(w[:-1])
    else:
        v.add(w + "s")
    if w.endswith("y"):
        v.add(w[:-1] + "ies")
    return v


class QueryExpander:
    def __init__(self, max_names: int = 5):
        self.max_names = max_names

    def expand(
        self,
        message: str,
        recent_turns: list[Turn],
        entities: list[Entity],
        active_episodes: list[MemoryItem],
    ) -> ExpandedQuery:
        nmsg = normalize_name(message)
        nrecent = normalize_name(" ".join(t.content for t in recent_turns))

        def names(e: Entity) -> list[str]:
            return [n for n in [e.normalized, *(normalize_name(a) for a in e.aliases)] if n]

        in_msg: list[Entity] = []
        in_recent: list[Entity] = []
        for e in entities:
            ns = names(e)
            if any(_has_word(nmsg, n) for n in ns):
                in_msg.append(e)
            elif any(_has_word(nrecent, n) for n in ns):
                in_recent.append(e)
        ordered = in_msg + in_recent
        entity_ids = [e.id for e in ordered]

        extra: list[str] = []
        for e in ordered:
            if len(extra) >= self.max_names:
                break
            if e.normalized and not _has_word(nmsg, e.normalized):
                extra.append(e.name)
        text = message if not extra else f"{message} {' '.join(extra)}"

        hits: list[UUID] = []
        for ep in active_episodes:
            words: set[str] = set()
            for k in (ep.slots or {}):
                words.add(normalize_name(k))
            for aw in normalize_name(ep.activity or "").split():
                if len(aw) > 2:
                    words.add(aw)
            if any(any(_has_word(nmsg, v) for v in _variants(w)) for w in words if w):
                hits.append(ep.id)
        return ExpandedQuery(text=text, entity_ids=entity_ids, episode_hits=hits)
