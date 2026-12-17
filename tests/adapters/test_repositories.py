import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.adapters.repositories import (
    InMemoryDatabase, InMemoryDigestRepository, InMemoryJobQueue, InMemoryMemoryRepository,
    InMemoryPurger, InMemoryRetrievalLog, InMemoryTopicRepository, InMemoryTurnRepository,
)
from app.domain.entities import (
    ChangeSet, Entity, ItemStatus, JobKind, JobStatus, MemoryItem, MemoryType, NewTurn,
    RetrievalRecord, Role, SearchQuery,
)


class FakeClock:
    def __init__(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def now(self):
        return self.t

    def advance(self, **kw):
        self.t += timedelta(**kw)


@pytest.fixture
def env():
    clock = FakeClock()
    db = InMemoryDatabase()
    return dict(clock=clock, db=db, topics=InMemoryTopicRepository(db, clock),
                turns=InMemoryTurnRepository(db, clock), mem=InMemoryMemoryRepository(db),
                digests=InMemoryDigestRepository(db, clock), logs=InMemoryRetrievalLog(db, max_records=3),
                purger=InMemoryPurger(db), jobs=InMemoryJobQueue(clock))


def mk_item(env, topic, session, text, *, type=MemoryType.fact, importance=0.5, emb=None, status=ItemStatus.active,
            user="u1"):
    now = env["clock"].now()
    return MemoryItem(id=uuid4(), topic_id=topic.id, user_id=user, session_id=session.id, session_ordinal=session.ordinal,
                      type=type, text=text, slots=None, status=status, superseded_by=None, importance=importance,
                      mention_count=1, last_seen_ordinal=1, embedding=emb, extractor_version="v1",
                      created_at=now, updated_at=now)


async def setup(env, user="u1"):
    topic = await env["topics"].create_topic("t", user, "Trip", None)
    s = await env["topics"].start_session(user, topic.id, env["clock"].now())
    return topic, s


async def test_ownership_and_get_by_id(env):
    topic, s = await setup(env)
    r = env["topics"]
    assert await r.get_topic("u2", topic.id) is None
    assert await r.get_topic("u1", topic.id) is not None
    assert await r.start_session("u2", topic.id, env["clock"].now()) is None
    assert await r.get_session("u2", s.id) is None
    assert (await r.get_session("u1", s.id))[0].id == s.id
    assert (await r.get_topic_by_id(topic.id)).id == topic.id
    assert await r.get_topic_by_id(uuid4()) is None
    await r.mark_topic_deleted(topic.id)
    assert await r.get_topic_by_id(topic.id) is None
    assert await r.get_topic("u1", topic.id) is None
    assert await r.get_session("u1", s.id) is None


async def test_copies_not_stored(env):
    topic, _ = await setup(env)
    t = await env["topics"].get_topic("u1", topic.id)
    t.title = "changed"
    assert (await env["topics"].get_topic("u1", topic.id)).title == "Trip"


async def test_idempotent_turns(env):
    topic, s = await setup(env)
    tr = env["turns"]
    a = await tr.add_many(s, [NewTurn(Role.user, "hi", client_turn_id="c1"), NewTurn(Role.assistant, "yo")])
    assert [t.seq for t in a] == [1, 2] and a[0].topic_id == topic.id
    b = await tr.add_many(s, [NewTurn(Role.user, "hi again", client_turn_id="c1"), NewTurn(Role.user, "x")])
    assert b[0].id == a[0].id and b[0].content == "hi"
    assert b[1].seq == 3
    assert [t.seq for t in await tr.recent(s.id, 2)] == [2, 3]
    assert await tr.count_after_seq(s.id, 1) == 2
    assert [t.seq for t in await tr.after_seq(s.id, 2)] == [3]
    assert (await env["topics"].get_session("u1", s.id))[0].last_turn_at is not None
    assert [x.id for x in await tr.sessions_pending_extraction(topic.id)] == [s.id]
    await env["mem"].apply(ChangeSet(session_markers={s.id: 3}))
    assert await tr.sessions_pending_extraction(topic.id) == []
    await env["mem"].apply(ChangeSet(session_markers={s.id: 1}))
    assert (await env["topics"].get_session("u1", s.id))[0].extracted_until_seq == 3


async def test_atomic_ordinals(env):
    topic = await env["topics"].create_topic("t", "u1", "x", None)
    res = await asyncio.gather(*[env["topics"].start_session("u1", topic.id, env["clock"].now()) for _ in range(20)])
    assert sorted(s.ordinal for s in res) == list(range(1, 21))
    assert (await env["topics"].get_topic("u1", topic.id)).session_count == 20


async def test_close_idle(env):
    topic, s = await setup(env)
    env["clock"].advance(hours=2)
    closed = await env["topics"].close_idle_sessions(env["clock"].now() - timedelta(hours=1))
    assert [c.id for c in closed] == [s.id] and closed[0].ended_at == env["clock"].now()
    assert await env["topics"].close_idle_sessions(env["clock"].now()) == []


async def test_search_ranks_and_scope(env):
    t1, s1 = await setup(env)
    t2, s2 = await setup(env)
    other_t, other_s = await setup(env, user="u2")
    a = mk_item(env, t1, s1, "Flights to Paris are booked", emb=[1, 0], importance=0.9)
    b = mk_item(env, t1, s1, "Hotel near the Louvre", emb=[0.8, 0.6], importance=0.3)
    c = mk_item(env, t2, s2, "Paris flight prices", emb=[0, 1])
    d = mk_item(env, other_t, other_s, "Paris flights secret", emb=[1, 0], user="u2")
    ent = Entity(uuid4(), t1.id, "Louvre", "louvre", "place", [], 1)
    await env["mem"].apply(ChangeSet(new_items=[a, b, c, d], new_entities=[ent],
                                     item_entity_links=[(b.id, ent.id)]))
    q = SearchQuery("u1", t1.id, "paris flight", [1.0, 0.0], [ent.id])
    res = {x.item.id: x.ranks for x in await env["mem"].search(q)}
    assert set(res) == {a.id, b.id}
    assert res[a.id]["keyword"] == 1 and res[a.id]["semantic"] == 1 and "entity" not in res[a.id]
    assert res[b.id] == {"semantic": 2, "entity": 1}
    # no vector -> no semantic list; user scope across topics
    res = {x.item.id: x.ranks for x in await env["mem"].search(SearchQuery("u1", None, "paris flights", None, []))}
    assert set(res) == {a.id, c.id} and all(set(r) == {"keyword"} for r in res.values())
    # types filter
    assert await env["mem"].search(SearchQuery("u1", t1.id, "paris", None, [], types=[MemoryType.decision])) == []
    # another user's topic is not visible
    assert await env["mem"].search(SearchQuery("u1", other_t.id, "paris", None, [])) == []
    # returned items are copies
    got = (await env["mem"].search(q))[0].item
    got.text = "mutated"
    assert env["db"].items[got.id].text != "mutated"


async def test_superseded_and_deleted_never_returned(env):
    t, s = await setup(env)
    s2 = await env["topics"].start_session("u1", t.id, env["clock"].now())
    a = mk_item(env, t, s, "alpha bravo", emb=[1, 0])
    b = mk_item(env, t, s2, "alpha charlie", emb=[1, 0])
    await env["mem"].apply(ChangeSet(new_items=[a, b]))
    q = SearchQuery("u1", t.id, "alpha", [1, 0], [])
    assert len(await env["mem"].search(q)) == 2
    a.status = ItemStatus.superseded
    await env["mem"].apply(ChangeSet(updated_items=[a]))
    assert [x.item.id for x in await env["mem"].search(q)] == [b.id]
    assert [i.id for i in await env["mem"].active_items(t.id)] == [b.id]
    await env["topics"].mark_session_deleted(s2.id)
    assert await env["mem"].search(q) == []
    assert await env["mem"].active_items(t.id) == []
    items, _ = await env["mem"].list_items(t.id)
    assert [i.id for i in items] == [b.id]  # superseded hidden by default
    items, _ = await env["mem"].list_items(t.id, include_superseded=True)
    assert len(items) == 2


async def test_context_embeddings_changed_pagination(env):
    t, s = await setup(env)
    ep = mk_item(env, t, s, "trip", type=MemoryType.episode, importance=0.1)
    oq = mk_item(env, t, s, "where?", type=MemoryType.open_question, importance=0.1)
    hi = mk_item(env, t, s, "hi fact", importance=0.9)
    lo = mk_item(env, t, s, "lo fact", importance=0.2)
    await env["mem"].apply(ChangeSet(new_items=[lo, hi, oq, ep]))
    ctx = await env["mem"].active_context(t.id, 3)
    assert {i.id for i in ctx[:2]} == {ep.id, oq.id} and ctx[2].id == hi.id
    assert [i.id for i in await env["mem"].active_episodes(t.id)] == [ep.id]
    assert len(await env["mem"].missing_embeddings(t.id)) == 4
    await env["mem"].set_embeddings([(hi.id, [1.0, 0.0])])
    assert len(await env["mem"].missing_embeddings(t.id)) == 3
    res = await env["mem"].search(SearchQuery("u1", t.id, "zzz", [1, 0], []))
    assert [r.item.id for r in res] == [hi.id]
    assert len(await env["mem"].changed_since(t.id, None)) == 4
    assert await env["mem"].changed_since(t.id, env["clock"].now()) == []
    page, cur = await env["mem"].list_items(t.id, limit=3)
    assert len(page) == 3 and cur == "3"
    page, cur = await env["mem"].list_items(t.id, limit=3, cursor=cur)
    assert len(page) == 1 and cur is None


async def test_digest_version_conflict(env):
    d = env["digests"]
    tid = uuid4()
    assert await d.get(tid) is None
    assert await d.save_if_version(tid, "v1", 5, 1, 0)
    assert not await d.save_if_version(tid, "x", 5, 1, 0)
    assert await d.save_if_version(tid, "v2", 5, 2, 1)
    cur = await d.get(tid)
    assert cur.version == 2 and cur.text == "v2"
    await d.reset(tid)
    assert await d.get(tid) is None


async def test_retrieval_log_cap(env):
    ids = []
    for _ in range(5):
        r = RetrievalRecord(uuid4(), None, None, "q", "q", [], 1, [], env["clock"].now())
        ids.append(r.id)
        await env["logs"].write(r)
    assert await env["logs"].get(ids[0]) is None and await env["logs"].get(ids[4]) is not None
    assert len(env["db"].retrieval_logs) == 3


async def test_job_coalescing_backoff_dead(env):
    q, clock = env["jobs"], env["clock"]
    tid = uuid4()
    j1 = await q.enqueue(JobKind.extract, tid)
    j2 = await q.enqueue(JobKind.extract, tid)
    assert j1.id == j2.id and await q.depth() == 1
    assert (await q.enqueue(JobKind.digest, tid)).id != j1.id
    c = await q.claim()
    assert c.id == j1.id and c.status == JobStatus.running and c.attempts == 1
    # running jobs don't coalesce
    assert (await q.enqueue(JobKind.extract, tid)).id != j1.id
    await q.fail(j1.id, "boom")
    assert await q.claim() is not None  # digest job (oldest due) or new extract; backoff job not yet due
    for _ in range(2):
        await q.claim()
    job = q._jobs[j1.id]
    assert job.status == JobStatus.pending and job.last_error == "boom"
    assert job.run_after == clock.now() + timedelta(seconds=2)
    clock.advance(seconds=2)
    for attempt in range(2, 6):
        got = None
        while True:
            got = await q.claim()
            if got.id == j1.id:
                break
        assert got.attempts == attempt
        await q.fail(j1.id, "boom")
        clock.advance(seconds=100)
    assert q._jobs[j1.id].status == JobStatus.dead
    other = await q.enqueue(JobKind.forget_topic, tid)
    got = None
    while got is None or got.id != other.id:
        got = await q.claim()
    await q.complete(other.id)
    assert other.id not in q._jobs


async def test_purge(env):
    t, s = await setup(env)
    s2 = await env["topics"].start_session("u1", t.id, env["clock"].now())
    a = mk_item(env, t, s, "alpha", emb=[1, 0])
    b = mk_item(env, t, s2, "alpha beta", emb=[1, 0])
    ent = Entity(uuid4(), t.id, "X", "x", "k", [], 1)
    turn = (await env["turns"].add_many(s, [NewTurn(Role.user, "hi")]))[0]
    await env["mem"].apply(ChangeSet(new_items=[a, b], new_entities=[ent], item_entity_links=[(a.id, ent.id)],
                                     item_sources=[(a.id, turn.id), (a.id, turn.id)]))
    await env["digests"].save_if_version(t.id, "d", 1, 1, 0)
    rec = RetrievalRecord(uuid4(), t.id, s.id, "q", "q", [], 1, [], env["clock"].now())
    await env["logs"].write(rec)
    db = env["db"]
    assert len(db.item_sources[a.id]) == 1
    await env["purger"].purge_session(s.id)
    assert s.id not in db.sessions and s.id not in db.turns and a.id not in db.items
    assert not db.item_entities.get(a.id) and not db.entity_items.get(ent.id) and a.id not in db.item_sources
    assert await env["logs"].get(rec.id) is None and b.id in db.items
    assert [x.id for x in await env["mem"].active_items(t.id)] == [b.id]
    await env["purger"].purge_topic(t.id)
    assert not db.topics and not db.sessions and not db.items and not db.entities and not db.digests
    assert not db.turns and not any(db.topic_items.values()) and t.id not in db.indexes


async def test_semantic_min_cosine_excludes_weak_matches(env):
    topic, s = await setup(env)
    weak = mk_item(env, topic, s, "unrelated thing", emb=[0.4, (1 - 0.16) ** 0.5])
    strong = mk_item(env, topic, s, "close thing", emb=[1.0, 0.0])
    await env["mem"].apply(ChangeSet(new_items=[weak, strong]))
    res = {x.item.id: x.ranks for x in await env["mem"].search(SearchQuery("u1", topic.id, "zzz", [1.0, 0.0], []))}
    assert "semantic" in res[strong.id]
    assert weak.id not in res


async def test_possessive_s_does_not_keyword_match(env):
    topic, s = await setup(env)
    it = mk_item(env, topic, s, "User's helmet")
    await env["mem"].apply(ChangeSet(new_items=[it]))
    assert await env["mem"].search(SearchQuery("u1", topic.id, "what's x", None, [])) == []
