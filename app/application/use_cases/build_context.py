from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.application.ports import (
    Cache, Clock, DigestRepository, Embedder, MemoryRepository, RetrievalLog, TopicRepository,
    TurnRepository,
)
from app.application.use_cases.caller import Caller
from app.domain.entities import (
    Candidate, ContextPack, MemoryType, RetrievalRecord, ScoredItem, SearchQuery, new_id,
)
from app.domain.errors import EmbedderUnavailable, NotFound
from app.domain.services import ContextPacker, QueryExpander, Ranker

SHORT_TTL = 10.0


@dataclass
class ContextResult:
    pack: ContextPack
    candidates: list[dict[str, Any]] = field(default_factory=list)
    expanded_query: str = ""


class BuildContext:
    def __init__(self, topics: TopicRepository, turns: TurnRepository, memory: MemoryRepository,
                 digests: DigestRepository, embedder: Embedder, retrieval_log: RetrievalLog,
                 cache: Cache, clock: Clock, ranker: Ranker, expander: QueryExpander,
                 packer: ContextPacker):
        self.topics = topics
        self.turns = turns
        self.memory = memory
        self.digests = digests
        self.embedder = embedder
        self.retrieval_log = retrieval_log
        self.cache = cache
        self.clock = clock
        self.ranker = ranker
        self.expander = expander
        self.packer = packer
        self._bg: set[asyncio.Task] = set()

    async def _cached(self, key: str, loader, ttl: float | None = None):
        v = self.cache.get(key)
        if v is None:
            v = await loader()
            if v is not None:
                self.cache.set(key, v, ttl)
        return v

    async def execute(self, caller: Caller, topic_id: UUID, session_id: UUID, query: str,
                      recent_turns: int = 6, token_budget: int = 1500, scope: str = "topic",
                      types: list[MemoryType] | None = None, explain: bool = False) -> ContextResult:
        started = time.perf_counter()
        topic = await self.topics.get_topic(caller.user_id, topic_id)
        if topic is None:
            raise NotFound("topic not found")
        found = await self.topics.get_session(caller.user_id, session_id)
        if found is None or found[0].topic_id != topic_id:
            raise NotFound("session not found")
        session = found[0]
        now = self.clock.now()

        digest, recent, episodes, entities = await asyncio.gather(
            self._cached(f"digest:{topic_id}", lambda: self.digests.get(topic_id)),
            self._cached(f"recent:{session_id}:{recent_turns}",
                         lambda: self.turns.recent(session_id, recent_turns)) if recent_turns
            else _empty(),
            self._cached(f"episodes:{topic_id}", lambda: self.memory.active_episodes(topic_id), SHORT_TTL),
            self._cached(f"entities:{topic_id}", lambda: self.memory.entities(topic_id), SHORT_TTL),
        )
        recent = recent or []
        episodes = episodes or []
        entities = entities or []

        expanded = self.expander.expand(query, recent, entities, episodes)
        degraded: list[str] = []
        vector = None
        try:
            vecs = await self.embedder.embed([expanded.text])
            vector = vecs[0] if vecs else None
        except EmbedderUnavailable:
            degraded.append("embedder")

        sq = SearchQuery(user_id=caller.user_id, topic_id=None if scope == "user" else topic_id,
                         text=expanded.text, vector=vector, entity_ids=expanded.entity_ids,
                         types=types)
        candidates = await self.memory.search(sq)
        ranked = self.ranker.rank(candidates, session.ordinal, now)
        ranks_by_id = {c.item.id: c.ranks for c in candidates}

        hit_ids = set(expanded.episode_hits)
        ep_items: list[ScoredItem] = []
        ep_ids: set[UUID] = set()
        for e in episodes:
            if e.id in hit_ids:
                ep_items.append(ScoredItem(e, 1.0, 1.0, e.importance, 1.0 + e.importance, "episode"))
                ep_ids.add(e.id)
        items: list[ScoredItem] = []
        for s in ranked.items:
            if s.item.id in ep_ids:
                continue
            if s.item.id in hit_ids:
                s.match = "episode"
            items.append(s)

        fallback = False
        if ranked.needs_fallback:
            fallback = True
            have = {s.item.id for s in items} | ep_ids
            for it in await self.memory.active_context(topic_id):
                if it.id not in have:
                    items.append(ScoredItem(it, 0.0, 0.0, it.importance, it.importance, "fallback"))

        pack = self.packer.pack(new_id(), token_budget, digest.text if digest else None,
                                ep_items, recent, items, fallback, degraded)

        signals = []
        seen = set()
        for s in [*ep_items, *items]:
            if s.item.id in seen:
                continue
            seen.add(s.item.id)
            signals.append({
                "memory_id": str(s.item.id), "ranks": ranks_by_id.get(s.item.id, {}),
                "relevance": s.relevance, "recency": s.recency, "importance": s.importance,
                "final": s.final, "match": s.match,
            })
        latency = int((time.perf_counter() - started) * 1000)
        record = RetrievalRecord(id=pack.retrieval_id, topic_id=topic_id, session_id=session_id,
                                 query=query, expanded_query=expanded.text, candidates=signals,
                                 latency_ms=latency, degraded=list(degraded), created_at=now)
        task = asyncio.create_task(self._log(record))
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)
        return ContextResult(pack, signals if explain else [], expanded.text)

    async def _log(self, record: RetrievalRecord) -> None:
        try:
            await self.retrieval_log.write(record)
        except Exception:
            pass

    async def drain(self) -> None:
        if self._bg:
            await asyncio.gather(*list(self._bg), return_exceptions=True)


async def _empty():
    return []
