"""Notebook helpers. Call init(container) once, then use the async functions."""
from __future__ import annotations

import time
import traceback
from uuid import UUID

from app.application.use_cases.caller import Caller
from app.domain.entities import JobKind, NewTurn, Role

CALLER = Caller(tenant_id="local", user_id="me")
_c = None
_seq = 0


def init(container) -> None:
    global _c
    _c = container


def _short(s, n=90):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def _table(headers, rows):
    rows = [[str(x) for x in r] for r in rows]
    w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(x.ljust(w[i]) for i, x in enumerate(r))
    print(line(headers)); print("  ".join("-" * x for x in w))
    for r in rows:
        print(line(r))


async def new_topic(title: str):
    t = await _c.topics.create_topic(CALLER, title, None)
    print(f"topic '{title}' -> {t.id}")
    return t


async def new_session(topic):
    s = await _c.topics.start_session(CALLER, topic.id)
    print(f"session #{s.ordinal} -> {s.id}")
    return s


async def say(session, role: str, text: str):
    global _seq
    _seq += 1
    await _c.ingest.execute(CALLER, session.id,
                            [NewTurn(role=Role(role), content=text, client_turn_id=f"nb{_seq}")])
    print(f"[{role}] {text}")


async def say_many(session, turns):
    for role, text in turns:
        await say(session, role, text)


async def end_session(session):
    job = await _c.topics.end_session(CALLER, session.id)
    print(f"session ended; queued {job.kind.value} job")


async def run_worker(max_jobs: int = 50):
    """Drain the job queue. Failed jobs are re-queued by the queue (with backoff) and show their error."""
    n = 0
    while n < max_jobs:
        job = await _c.jobs.claim()
        if job is None:
            break
        n += 1
        try:
            if job.kind == JobKind.extract:
                await _c.extract.execute(job)
            elif job.kind == JobKind.digest:
                await _c.digest.execute(job)
            elif job.kind in (JobKind.forget_session, JobKind.forget_topic):
                await _c.forget.purge(job)
            await _c.jobs.complete(job.id)
            print(f"job {job.kind.value:8} OK (attempt {job.attempts})")
        except Exception as e:
            await _c.jobs.fail(job.id, type(e).__name__)
            print(f"job {job.kind.value:8} FAILED (attempt {job.attempts}): {type(e).__name__}: {e}")
            print(traceback.format_exc(limit=3))
    if n == 0:
        print("no jobs ready")
    left = await _c.jobs.depth()
    if left:
        print(f"{left} job(s) still pending (failed ones retry after a backoff; run again later)")


async def show_memories(topic, include_superseded: bool = True):
    items, _ = await _c.inspect.memories(CALLER, topic.id, include_superseded=include_superseded, limit=100)
    _table(["type", "status", "imp", "text", "slots"],
           [(i.type.value, i.status.value, f"{i.importance:.2f}", _short(i.text, 70), i.slots or "") for i in items])


async def show_digest(topic):
    try:
        d = await _c.inspect.digest(CALLER, topic.id)
        print(f"digest v{d.version} ({d.token_count} tokens):\n{d.text}")
    except Exception as e:
        print(f"(no digest: {e})")


async def ask(topic, session, query: str, budget: int = 1500, scope: str = "topic", explain: bool = False):
    t0 = time.perf_counter()
    r = await _c.context.execute(CALLER, topic.id, session.id, query, token_budget=budget,
                                 scope=scope, explain=explain)
    ms = (time.perf_counter() - t0) * 1000
    p = r.pack
    print(f"\nQ: {query}\n   fallback={p.fallback}  degraded={p.degraded}  latency={ms:.1f} ms  tokens={p.tokens_used}")
    if p.digest:
        print(f"   digest: {_short(p.digest, 100)}")
    for s in [*p.episodes, *p.items]:
        print(f"   {s.match:8} {s.item.type.value:13} {s.final:5.2f}  {_short(s.item.text, 80)}")
    if not (p.episodes or p.items):
        print("   (no memories returned)")
    for t in p.recent_turns:
        print(f"   recent [{t.role.value}] {_short(t.content, 80)}")
    return r


async def explain(topic, session, query: str):
    r = await _c.context.execute(CALLER, topic.id, session.id, query, explain=True)
    print(f"\nexpanded query: {r.expanded_query}")
    names = {}
    for s in [*r.pack.episodes, *r.pack.items]:
        names[str(s.item.id)] = s.item.text
    _table(["relevance", "recency", "importance", "final", "match", "text"],
           [(f"{c['relevance']:.3f}", f"{c['recency']:.3f}", f"{c['importance']:.3f}", f"{c['final']:.3f}",
             c["match"], _short(names.get(c["memory_id"], c["memory_id"]), 60)) for c in r.candidates])
    return r
