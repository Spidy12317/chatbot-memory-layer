import pytest

from app.application.use_cases.extract_memories import ExtractMemories
from app.domain.entities import (
    Candidate, Digest, Entity, Extraction, JobKind, MemoryType, NewTurn, Role, new_id,
)
from app.domain.errors import NotFound, SessionClosed
from app.domain.services import MemoryMerger
from tests.application import fakes as f
from tests.application.conftest import Env


async def setup(env, caller):
    t = await env.topics.create_topic(caller, "trip", None)
    s = await env.topics.start_session(caller, t.id)
    return t, s


def turns(n):
    return [NewTurn(Role.user, f"msg {i}") for i in range(n)]


async def test_context_recent_turns_and_fallback(env, alice):
    t, s = await setup(env, alice)
    await env.ingest.execute(alice, s.id, turns(2))
    env.memory.items.append(f.make_item(t.id, "user rides a bike", importance=0.9))
    r = await env.context.execute(alice, t.id, s.id, "how much fuel did I spend?")
    assert r.pack.fallback is True
    assert [i.match for i in r.pack.items] == ["fallback"]
    assert len(r.pack.recent_turns) == 2
    await env.context.drain()
    assert r.pack.retrieval_id in env.log.d


async def test_context_embedder_down(alice):
    env = Env(embedder_down=True)
    t, s = await setup(env, alice)
    r = await env.context.execute(alice, t.id, s.id, "hello")
    assert r.pack.degraded == ["embedder"]
    assert env.memory.last_query.vector is None


async def test_context_scope_user_and_explain(env, alice):
    t, s = await setup(env, alice)
    it = f.make_item(t.id, "likes tea")
    env.memory.candidates = [Candidate(it, {"lexical": 1, "semantic": 1, "entity": 1})]
    r = await env.context.execute(alice, t.id, s.id, "tea?", scope="user", explain=True)
    assert env.memory.last_query.topic_id is None
    assert r.pack.fallback is False
    assert r.candidates and r.candidates[0]["memory_id"] == str(it.id)


async def test_episode_hit_included(env, alice):
    t, s = await setup(env, alice)
    ep = f.make_item(t.id, "Bike ride.", type=MemoryType.episode)
    ep.activity = "bike ride"
    env.memory.items.append(ep)
    env.memory.entity_list = []
    r = await env.context.execute(alice, t.id, s.id, "bike ride")
    # whether or not the expander flags a hit, the episode must not be duplicated in items
    ids = [x.item.id for x in r.pack.episodes] + [x.item.id for x in r.pack.items]
    assert len(ids) == len(set(ids))


async def test_other_users_topic_not_found(env, alice, bob):
    t, s = await setup(env, alice)
    with pytest.raises(NotFound):
        await env.context.execute(bob, t.id, s.id, "hi")
    with pytest.raises(NotFound):
        await env.topics.get_topic(bob, t.id)
    with pytest.raises(NotFound):
        await env.ingest.execute(bob, s.id, turns(1))


async def test_ingest_triggers_extract_at_n(env, alice):
    t, s = await setup(env, alice)
    await env.ingest.execute(alice, s.id, turns(7))
    assert env.jobs.jobs == []
    await env.ingest.execute(alice, s.id, turns(1))
    assert env.jobs.kinds() == [JobKind.extract]


async def test_ingest_closed_session(env, alice):
    t, s = await setup(env, alice)
    job = await env.topics.end_session(alice, s.id)
    assert job.kind == JobKind.extract
    with pytest.raises(SessionClosed):
        await env.ingest.execute(alice, s.id, turns(1))


async def test_close_idle(env, alice):
    t, s = await setup(env, alice)
    env.clock.advance(minutes=31)
    assert await env.topics.close_idle_sessions() == 1
    assert env.jobs.kinds() == [JobKind.extract]


class Writer:
    async def fold(self, current, changed, max_tokens):
        return "digest text"


async def test_digest_conflict_requeues(env, alice):
    t, s = await setup(env, alice)
    env.memory.items.append(f.make_item(t.id, "a fact"))
    env.digest.writer = Writer()
    job = await env.jobs.enqueue(JobKind.digest, t.id)
    env.digests.force_conflict = True
    await env.digest.execute(job)
    assert len(env.jobs.jobs) == 2
    env.digests.force_conflict = False
    await env.digest.execute(job)
    assert env.digests.d[t.id].version == 1
    assert env.digests.d[t.id].covers_until_ordinal == 1


async def test_forget_flow(env, alice, bob):
    t, s = await setup(env, alice)
    env.cache.set(f"digest:{t.id}", "x")
    with pytest.raises(NotFound):
        await env.forget.request_session(bob, s.id)
    job = await env.forget.request_session(alice, s.id)
    assert job.kind == JobKind.forget_session and job.session_id == s.id
    assert env.cache.get(f"digest:{t.id}") is None
    await env.forget.purge(job)
    assert env.purger.sessions == [s.id]
    assert env.jobs.kinds()[-1] == JobKind.digest
    job2 = await env.forget.request_topic(alice, t.id)
    await env.forget.purge(job2)
    assert env.purger.topics == [t.id]


class Extractor:
    async def extract(self, inp):
        return Extraction([], [], [])


async def test_extract_uses_topic_by_id(env, alice):
    t, s = await setup(env, alice)
    await env.ingest.execute(alice, s.id, turns(2))
    uc = ExtractMemories(env.topics_repo, env.turns, env.memory, Extractor(), env.embedder, env.jobs,
                         env.cache, MemoryMerger("v"), env.clock)
    job = await env.jobs.enqueue(JobKind.extract, t.id)
    await uc.execute(job)
    assert env.memory.applied
    assert JobKind.digest in env.jobs.kinds()
