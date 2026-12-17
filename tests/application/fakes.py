from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from app.domain.entities import *  # noqa
from app.domain.entities import new_id
from app.domain.errors import EmbedderUnavailable


class FakeClock:
    def __init__(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def now(self):
        return self.t

    def advance(self, **kw):
        self.t += timedelta(**kw)


class FakeCache:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v, ttl=None):
        self.d[k] = v

    def drop_prefix(self, p):
        for k in [k for k in self.d if k.startswith(p)]:
            del self.d[k]


class FakeTopics:
    def __init__(self, clock):
        self.clock = clock
        self.topics: dict[UUID, Topic] = {}
        self.sessions: dict[UUID, Session] = {}

    async def create_topic(self, tenant_id, user_id, title, description):
        t = Topic(new_id(), tenant_id, user_id, title, description, 0, self.clock.now())
        self.topics[t.id] = t
        return t

    async def get_topic(self, user_id, topic_id):
        t = self.topics.get(topic_id)
        return t if t and t.user_id == user_id and not t.deleted_at else None

    async def get_topic_by_id(self, topic_id):
        t = self.topics.get(topic_id)
        return t if t and not t.deleted_at else None

    async def list_sessions(self, topic_id):
        return sorted((s for s in self.sessions.values() if s.topic_id == topic_id), key=lambda s: s.ordinal)

    async def start_session(self, user_id, topic_id, now):
        t = await self.get_topic(user_id, topic_id)
        if not t:
            return None
        t.session_count += 1
        s = Session(new_id(), topic_id, t.session_count, SessionStatus.active, now, None, None)
        self.sessions[s.id] = s
        return s

    async def get_session(self, user_id, session_id):
        s = self.sessions.get(session_id)
        if not s:
            return None
        t = await self.get_topic(user_id, s.topic_id)
        return (s, t) if t else None

    async def touch_session(self, session_id, now):
        self.sessions[session_id].last_turn_at = now

    async def end_session(self, session_id, now):
        s = self.sessions[session_id]
        s.status, s.ended_at = SessionStatus.ended, now
        return s

    async def close_idle_sessions(self, idle_before):
        out = []
        for s in self.sessions.values():
            if s.status == SessionStatus.active and (s.last_turn_at or s.started_at) < idle_before:
                s.status = SessionStatus.ended
                out.append(s)
        return out

    async def mark_session_deleted(self, session_id):
        self.sessions.pop(session_id, None)

    async def mark_topic_deleted(self, topic_id):
        self.topics[topic_id].deleted_at = self.clock.now()


class FakeTurns:
    def __init__(self, clock, topics):
        self.clock = clock
        self.topics = topics
        self.turns: list[Turn] = []

    async def add_many(self, session, turns):
        out = []
        for nt in turns:
            if nt.client_turn_id:
                ex = [t for t in self.turns if t.session_id == session.id and t.client_turn_id == nt.client_turn_id]
                if ex:
                    out.append(ex[0])
                    continue
            seq = 1 + max([t.seq for t in self.turns if t.session_id == session.id], default=0)
            t = Turn(new_id(), session.id, session.topic_id, seq, nt.role, nt.content, nt.client_turn_id, self.clock.now())
            self.turns.append(t)
            out.append(t)
        return out

    async def recent(self, session_id, n):
        return [t for t in self.turns if t.session_id == session_id][-n:]

    async def after_seq(self, session_id, seq):
        return [t for t in self.turns if t.session_id == session_id and t.seq > seq]

    async def count_after_seq(self, session_id, seq):
        return len(await self.after_seq(session_id, seq))

    async def sessions_pending_extraction(self, topic_id):
        return [s for s in self.topics.sessions.values() if s.topic_id == topic_id
                and await self.count_after_seq(s.id, s.extracted_until_seq)]


class FakeMemory:
    def __init__(self):
        self.items: list[MemoryItem] = []
        self.candidates: list[Candidate] = []
        self.entity_list: list[Entity] = []
        self.applied: list[ChangeSet] = []
        self.last_query: SearchQuery | None = None

    async def search(self, q):
        self.last_query = q
        return list(self.candidates)

    async def active_context(self, topic_id, limit=20):
        return [i for i in self.items if i.topic_id == topic_id][:limit]

    async def active_items(self, topic_id):
        return [i for i in self.items if i.topic_id == topic_id and i.type != MemoryType.episode]

    async def active_episodes(self, topic_id):
        return [i for i in self.items if i.topic_id == topic_id and i.type == MemoryType.episode]

    async def entities(self, topic_id):
        return list(self.entity_list)

    async def changed_since(self, topic_id, since):
        return [i for i in self.items if i.topic_id == topic_id and (since is None or i.updated_at > since)]

    async def list_items(self, topic_id, type=None, status=None, include_superseded=False, limit=50, cursor=None):
        its = [i for i in self.items if i.topic_id == topic_id and (type is None or i.type == type)]
        return its[:limit], None

    async def apply(self, change):
        self.applied.append(change)
        self.items.extend(change.new_items)

    async def missing_embeddings(self, topic_id, limit=100):
        return [i for i in self.items if i.embedding is None][:limit]

    async def set_embeddings(self, pairs):
        m = dict(pairs)
        for i in self.items:
            if i.id in m:
                i.embedding = m[i.id]


class FakeDigests:
    def __init__(self, clock):
        self.clock = clock
        self.d: dict[UUID, Digest] = {}
        self.force_conflict = False

    async def get(self, topic_id):
        return self.d.get(topic_id)

    async def save_if_version(self, topic_id, text, token_count, covers, expected):
        cur = self.d.get(topic_id)
        if self.force_conflict or (cur.version if cur else 0) != expected:
            return False
        self.d[topic_id] = Digest(topic_id, expected + 1, text, token_count, covers, self.clock.now())
        return True

    async def reset(self, topic_id):
        self.d.pop(topic_id, None)


class FakeJobs:
    def __init__(self, clock):
        self.clock = clock
        self.jobs: list[Job] = []

    async def enqueue(self, kind, topic_id, session_id=None):
        j = Job(new_id(), kind, topic_id, session_id, JobStatus.pending, 0, self.clock.now(), None, None, self.clock.now())
        self.jobs.append(j)
        return j

    async def claim(self, lock_seconds=300):
        for j in self.jobs:
            if j.status == JobStatus.pending:
                j.status = JobStatus.running
                return j
        return None

    async def complete(self, job_id):
        for j in self.jobs:
            if j.id == job_id:
                j.status = JobStatus.done

    async def fail(self, job_id, error):
        for j in self.jobs:
            if j.id == job_id:
                j.status, j.last_error = JobStatus.pending, error

    async def depth(self):
        return len([j for j in self.jobs if j.status == JobStatus.pending])

    def kinds(self):
        return [j.kind for j in self.jobs]


class FakeLog:
    def __init__(self):
        self.d = {}

    async def write(self, record):
        self.d[record.id] = record

    async def get(self, rid):
        return self.d.get(rid)


class FakePurger:
    def __init__(self):
        self.sessions, self.topics = [], []

    async def purge_session(self, sid):
        self.sessions.append(sid)

    async def purge_topic(self, tid):
        self.topics.append(tid)


class FakeEmbedder:
    def __init__(self, down=False):
        self.down = down

    async def embed(self, texts):
        if self.down:
            raise EmbedderUnavailable()
        return [[1.0, 0.0] for _ in texts]

    def healthy(self):
        return not self.down


def make_item(topic_id, text="x", type=MemoryType.fact, importance=0.5, ordinal=1, now=None, user_id="u1"):
    now = now or datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MemoryItem(new_id(), topic_id, user_id, new_id(), ordinal, type, text, None, ItemStatus.active,
                      None, importance, 1, ordinal, None, "t", now, now)
