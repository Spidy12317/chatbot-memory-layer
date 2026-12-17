from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from datetime import datetime
from uuid import UUID

from app.domain.entities import (
    Digest, NewTurn, RetrievalRecord, Session, SessionStatus, Topic, Turn, new_id,
)

from .memory_db import InMemoryDatabase


class InMemoryTopicRepository:
    def __init__(self, db: InMemoryDatabase, clock) -> None:
        self._db = db
        self._clock = clock

    def _live_topic(self, topic_id: UUID) -> Topic | None:
        t = self._db.topics.get(topic_id)
        return t if t is not None and t.deleted_at is None else None

    async def create_topic(self, tenant_id: str, user_id: str, title: str, description: str | None) -> Topic:
        t = Topic(id=new_id(), tenant_id=tenant_id, user_id=user_id, title=title,
                  description=description, session_count=0, created_at=self._clock.now())
        self._db.topics[t.id] = t
        return replace(t)

    async def get_topic(self, user_id: str, topic_id: UUID) -> Topic | None:
        t = self._live_topic(topic_id)
        return replace(t) if t is not None and t.user_id == user_id else None

    async def get_topic_by_id(self, topic_id: UUID) -> Topic | None:
        t = self._live_topic(topic_id)
        return replace(t) if t is not None else None

    async def list_sessions(self, topic_id: UUID) -> list[Session]:
        db = self._db
        out = [s for s in db.sessions.values() if s.topic_id == topic_id and s.id not in db.deleted_session_ids]
        return [replace(s) for s in sorted(out, key=lambda s: s.ordinal)]

    async def start_session(self, user_id: str, topic_id: UUID, now: datetime) -> Session | None:
        t = self._live_topic(topic_id)
        if t is None or t.user_id != user_id:
            return None
        t.session_count += 1
        s = Session(id=new_id(), topic_id=topic_id, ordinal=t.session_count, status=SessionStatus.active,
                    started_at=now, last_turn_at=None, ended_at=None)
        self._db.sessions[s.id] = s
        self._db.turns[s.id] = []
        return replace(s)

    async def get_session(self, user_id: str, session_id: UUID) -> tuple[Session, Topic] | None:
        s = self._db.sessions.get(session_id)
        if s is None or s.id in self._db.deleted_session_ids:
            return None
        t = self._live_topic(s.topic_id)
        if t is None or t.user_id != user_id:
            return None
        return replace(s), replace(t)

    async def touch_session(self, session_id: UUID, now: datetime) -> None:
        s = self._db.sessions.get(session_id)
        if s is not None:
            s.last_turn_at = now

    async def end_session(self, session_id: UUID, now: datetime) -> Session:
        s = self._db.sessions[session_id]
        s.status = SessionStatus.ended
        s.ended_at = now
        return replace(s)

    async def close_idle_sessions(self, idle_before: datetime) -> list[Session]:
        now = self._clock.now()
        closed: list[Session] = []
        for s in self._db.sessions.values():
            if s.status != SessionStatus.active or s.id in self._db.deleted_session_ids:
                continue
            if (s.last_turn_at or s.started_at) < idle_before:
                s.status = SessionStatus.ended
                s.ended_at = now
                closed.append(replace(s))
        return closed

    async def mark_session_deleted(self, session_id: UUID) -> None:
        self._db.deleted_session_ids.add(session_id)

    async def mark_topic_deleted(self, topic_id: UUID) -> None:
        t = self._db.topics.get(topic_id)
        if t is not None and t.deleted_at is None:
            t.deleted_at = self._clock.now()


class InMemoryTurnRepository:
    def __init__(self, db: InMemoryDatabase, clock) -> None:
        self._db = db
        self._clock = clock

    async def add_many(self, session: Session, turns: list[NewTurn]) -> list[Turn]:
        db = self._db
        stored = db.sessions[session.id]
        lst = db.turns.setdefault(session.id, [])
        by_client = {t.client_turn_id: t for t in lst if t.client_turn_id is not None}
        seq = max((t.seq for t in lst), default=0)
        out: list[Turn] = []
        for nt in turns:
            if nt.client_turn_id is not None and nt.client_turn_id in by_client:
                out.append(replace(by_client[nt.client_turn_id]))
                continue
            seq += 1
            t = Turn(id=new_id(), session_id=session.id, topic_id=stored.topic_id, seq=seq, role=nt.role,
                     content=nt.content, client_turn_id=nt.client_turn_id,
                     created_at=nt.ts or self._clock.now())
            lst.append(t)
            if t.client_turn_id is not None:
                by_client[t.client_turn_id] = t
            stored.last_turn_at = t.created_at
            out.append(replace(t))
        return out

    async def recent(self, session_id: UUID, n: int) -> list[Turn]:
        if n <= 0:
            return []
        return [replace(t) for t in self._db.turns.get(session_id, [])[-n:]]

    async def after_seq(self, session_id: UUID, seq: int) -> list[Turn]:
        return [replace(t) for t in self._db.turns.get(session_id, []) if t.seq > seq]

    async def count_after_seq(self, session_id: UUID, seq: int) -> int:
        return sum(1 for t in self._db.turns.get(session_id, []) if t.seq > seq)

    async def sessions_pending_extraction(self, topic_id: UUID) -> list[Session]:
        db = self._db
        out = []
        for s in db.sessions.values():
            if s.topic_id != topic_id or s.id in db.deleted_session_ids:
                continue
            lst = db.turns.get(s.id, [])
            if lst and max(t.seq for t in lst) > s.extracted_until_seq:
                out.append(replace(s))
        return sorted(out, key=lambda s: s.ordinal)


class InMemoryDigestRepository:
    def __init__(self, db: InMemoryDatabase, clock) -> None:
        self._db = db
        self._clock = clock

    async def get(self, topic_id: UUID) -> Digest | None:
        d = self._db.digests.get(topic_id)
        return replace(d) if d is not None else None

    async def save_if_version(self, topic_id: UUID, text: str, token_count: int,
                              covers_until_ordinal: int, expected_version: int) -> bool:
        cur = self._db.digests.get(topic_id)
        if (cur.version if cur is not None else 0) != expected_version:
            return False
        self._db.digests[topic_id] = Digest(topic_id=topic_id, version=expected_version + 1, text=text,
                                            token_count=token_count, covers_until_ordinal=covers_until_ordinal,
                                            updated_at=self._clock.now())
        return True

    async def reset(self, topic_id: UUID) -> None:
        self._db.digests.pop(topic_id, None)


class InMemoryRetrievalLog:
    def __init__(self, db: InMemoryDatabase, max_records: int = 10000) -> None:
        self._db = db
        self._max = max_records

    async def write(self, record: RetrievalRecord) -> None:
        logs = self._db.retrieval_logs
        logs.pop(record.id, None)
        logs[record.id] = record
        while len(logs) > self._max:
            logs.popitem(last=False)

    async def get(self, retrieval_id: UUID) -> RetrievalRecord | None:
        return self._db.retrieval_logs.get(retrieval_id)


class InMemoryPurger:
    def __init__(self, db: InMemoryDatabase) -> None:
        self._db = db

    def _drop_logs(self, pred) -> None:
        logs = self._db.retrieval_logs
        for k in [k for k, r in logs.items() if pred(r)]:
            del logs[k]

    async def purge_session(self, session_id: UUID) -> None:
        db = self._db
        for iid in [i for i, it in db.items.items() if it.session_id == session_id]:
            db.remove_item(iid)
        db.turns.pop(session_id, None)
        self._drop_logs(lambda r: r.session_id == session_id)
        db.sessions.pop(session_id, None)
        db.deleted_session_ids.discard(session_id)

    async def purge_topic(self, topic_id: UUID) -> None:
        db = self._db
        for iid in list(db.topic_items.get(topic_id, ())):
            db.remove_item(iid)
        db.topic_items.pop(topic_id, None)
        for eid in [e for e, ent in db.entities.items() if ent.topic_id == topic_id]:
            del db.entities[eid]
            db.entity_items.pop(eid, None)
        db.digests.pop(topic_id, None)
        for sid in [s for s, se in db.sessions.items() if se.topic_id == topic_id]:
            db.turns.pop(sid, None)
            del db.sessions[sid]
            db.deleted_session_ids.discard(sid)
        self._drop_logs(lambda r: r.topic_id == topic_id)
        db.indexes.pop(topic_id, None)
        db.topics.pop(topic_id, None)
