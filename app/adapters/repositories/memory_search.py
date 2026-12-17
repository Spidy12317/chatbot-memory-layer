from __future__ import annotations

from datetime import datetime
from uuid import UUID

import numpy as np

from app.domain.entities import (
    Candidate, ChangeSet, Entity, ItemStatus, MemoryItem, MemoryType, SearchQuery,
)

from .memory_db import InMemoryDatabase, copy_entity, copy_item, tokenize

_PRIORITY = (MemoryType.episode, MemoryType.open_question)


class InMemoryMemoryRepository:
    def __init__(self, db: InMemoryDatabase, min_cosine: float = 0.5) -> None:
        self._db = db
        self._min_cosine = min_cosine

    def _visible(self, item: MemoryItem) -> bool:
        db = self._db
        if item.session_id in db.deleted_session_ids:
            return False
        t = db.topics.get(item.topic_id)
        return t is not None and t.deleted_at is None

    def _active_items(self, topic_id: UUID) -> list[MemoryItem]:
        db = self._db
        t = db.topics.get(topic_id)
        if t is None or t.deleted_at is not None:
            return []
        out = []
        for iid in db.topic_items.get(topic_id, ()):
            it = db.items[iid]
            if it.status == ItemStatus.active and it.session_id not in db.deleted_session_ids:
                out.append(it)
        return out

    async def search(self, q: SearchQuery) -> list[Candidate]:
        db = self._db
        if q.topic_id is not None:
            cand = [q.topic_id]
        else:
            cand = [t.id for t in db.topics.values()]
        topic_ids = []
        for tid in cand:
            t = db.topics.get(tid)
            if t is not None and t.user_id == q.user_id and t.deleted_at is None:
                topic_ids.append(tid)

        def ok(it: MemoryItem | None) -> bool:
            return (it is not None and it.user_id == q.user_id and it.status == ItemStatus.active
                    and self._visible(it) and (not q.types or it.type in q.types))

        terms = tokenize(q.text)
        kw: dict[UUID, float] = {}
        sem: dict[UUID, float] = {}
        qv = None
        if q.vector is not None:
            qv = np.asarray(q.vector, dtype=np.float32)
            n = float(np.linalg.norm(qv))
            qv = qv / n if n > 0 else None
        for tid in topic_ids:
            idx = db.indexes.get(tid)
            if idx is None:
                continue
            for iid, s in idx.bm25(terms).items():
                if s > 0 and ok(db.items.get(iid)):
                    kw[iid] = s
            if qv is not None:
                ids, m = idx.matrix(db.items, db.topic_items.get(tid, set()))
                if m is not None and m.shape[1] == qv.shape[0]:
                    for iid, s in zip(ids, (m @ qv).tolist()):
                        if s >= self._min_cosine and ok(db.items.get(iid)):
                            sem[iid] = s
        lists: dict[str, list[UUID]] = {"keyword": sorted(kw, key=lambda i: -kw[i])[: q.limit_per_list]}
        if q.vector is not None:
            lists["semantic"] = sorted(sem, key=lambda i: -sem[i])[: q.limit_per_list]
        topic_set = set(topic_ids)
        ent: set[UUID] = set()
        for eid in q.entity_ids:
            for iid in db.entity_items.get(eid, ()):
                it = db.items.get(iid)
                if it is not None and it.topic_id in topic_set and ok(it):
                    ent.add(iid)
        lists["entity"] = sorted(ent, key=lambda i: -db.items[i].importance)[: q.limit_per_list]

        ranks: dict[UUID, dict[str, int]] = {}
        for name, ids in lists.items():
            for r, iid in enumerate(ids, start=1):
                ranks.setdefault(iid, {})[name] = r
        return [Candidate(item=copy_item(db.items[iid]), ranks=rk) for iid, rk in ranks.items()]

    async def active_context(self, topic_id: UUID, limit: int = 20) -> list[MemoryItem]:
        items = self._active_items(topic_id)
        key = lambda i: (-i.importance, i.created_at)  # noqa: E731
        first = sorted([i for i in items if i.type in _PRIORITY], key=key)
        rest = sorted([i for i in items if i.type not in _PRIORITY], key=key)
        return [copy_item(i) for i in (first + rest)[:limit]]

    async def active_items(self, topic_id: UUID) -> list[MemoryItem]:
        return [copy_item(i) for i in sorted(self._active_items(topic_id), key=lambda i: i.created_at)]

    async def active_episodes(self, topic_id: UUID) -> list[MemoryItem]:
        return [i for i in await self.active_items(topic_id) if i.type == MemoryType.episode]

    async def entities(self, topic_id: UUID) -> list[Entity]:
        return [copy_entity(e) for e in self._db.entities.values() if e.topic_id == topic_id]

    async def changed_since(self, topic_id: UUID, since: datetime | None) -> list[MemoryItem]:
        db = self._db
        out = [db.items[i] for i in db.topic_items.get(topic_id, ())
               if since is None or db.items[i].updated_at > since]
        return [copy_item(i) for i in sorted(out, key=lambda i: i.updated_at)]

    async def list_items(self, topic_id: UUID, type: MemoryType | None = None, status: ItemStatus | None = None,
                         include_superseded: bool = False, limit: int = 50,
                         cursor: str | None = None) -> tuple[list[MemoryItem], str | None]:
        db = self._db
        items = [db.items[i] for i in db.topic_items.get(topic_id, ())]
        if type is not None:
            items = [i for i in items if i.type == type]
        if status is not None:
            items = [i for i in items if i.status == status]
        if not include_superseded:
            items = [i for i in items if i.status != ItemStatus.superseded]
        items.sort(key=lambda i: i.created_at, reverse=True)
        try:
            off = max(int(cursor), 0) if cursor else 0
        except ValueError:
            off = 0
        page = items[off: off + limit]
        nxt = str(off + limit) if off + limit < len(items) else None
        return [copy_item(i) for i in page], nxt

    async def apply(self, change: ChangeSet) -> None:
        db = self._db
        for item in [*change.new_items, *change.updated_items]:
            new = copy_item(item)
            db.items[new.id] = new
            db.topic_items[new.topic_id].add(new.id)
            idx = db.indexes[new.topic_id]
            if new.status == ItemStatus.active:
                idx.add(new)
            else:
                idx.remove(new.id)
            idx.dirty = True
        for e in [*change.new_entities, *change.updated_entities]:
            db.entities[e.id] = copy_entity(e)
        for iid, eid in change.item_entity_links:
            db.item_entities[iid].add(eid)
            db.entity_items[eid].add(iid)
        for iid, tid in change.item_sources:
            db.item_sources[iid].add(tid)
        for sid, seq in change.session_markers.items():
            s = db.sessions.get(sid)
            if s is not None:
                s.extracted_until_seq = max(s.extracted_until_seq, seq)

    async def missing_embeddings(self, topic_id: UUID, limit: int = 100) -> list[MemoryItem]:
        out = sorted((i for i in self._active_items(topic_id) if i.embedding is None), key=lambda i: i.created_at)
        return [copy_item(i) for i in out[:limit]]

    async def set_embeddings(self, pairs: list[tuple[UUID, list[float]]]) -> None:
        db = self._db
        for iid, vec in pairs:
            it = db.items.get(iid)
            if it is not None:
                it.embedding = list(vec)
                db.indexes[it.topic_id].dirty = True
