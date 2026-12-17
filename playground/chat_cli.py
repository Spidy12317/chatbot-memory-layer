"""Interactive terminal chat on the in-process memory layer. Run: .venv/bin/python -m playground.chat_cli"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time

from app.application.use_cases.caller import Caller
from app.domain.entities import JobKind, NewTurn, Role
from app.infrastructure.container import build_container
from app.infrastructure.settings import Settings
from playground.responder import pick_responder

DIM, RED, GRN, CYA, BLD, RST = "\033[2m", "\033[31m", "\033[32m", "\033[36m", "\033[1m", "\033[0m"
CALLER = Caller(tenant_id="local", user_id="me")
HELP = """commands: /help /topics /topic <name> /new /end /memories /digest /explain <query> /jobs /quit
anything else is sent as a message."""


def short(s, n=90):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


async def worker(c, stop: asyncio.Event):
    while not stop.is_set():
        job = await c.jobs.claim()
        if job is None:
            await asyncio.sleep(0.5)
            continue
        kind = job.kind.value
        try:
            if job.kind == JobKind.extract:
                await c.extract.execute(job)
            elif job.kind == JobKind.digest:
                await c.digest.execute(job)
            elif job.kind in (JobKind.forget_session, JobKind.forget_topic):
                await c.forget.purge(job)
            await c.jobs.complete(job.id)
            print(f"{DIM}[worker] {kind} ok{RST}", flush=True)
        except Exception as e:
            await c.jobs.fail(job.id, type(e).__name__)
            print(f"{DIM}[worker] {kind} FAILED: {type(e).__name__}: {short(e, 150)}{RST}", flush=True)


class Chat:
    def __init__(self, c, responder, budget):
        self.c, self.responder, self.budget = c, responder, budget
        self.topics: dict[str, object] = {}
        self.topic = self.session = None
        self.seq = 0

    async def use_topic(self, name):
        if name not in self.topics:
            self.topics[name] = await self.c.topics.create_topic(CALLER, name, None)
        self.topic = self.topics[name]
        await self.new_session()

    async def new_session(self):
        self.session = await self.c.topics.start_session(CALLER, self.topic.id)
        print(f"{DIM}topic '{self.topic.title}', session #{self.session.ordinal}{RST}")

    async def wait_drained(self, limit=30):
        t0 = time.monotonic()
        while (d := await self.c.jobs.depth()) and time.monotonic() - t0 < limit:
            print(f"{DIM}waiting for {d} job(s)...{RST}", flush=True)
            await asyncio.sleep(1)
        if await self.c.jobs.depth():
            print(f"{RED}jobs still pending after {limit}s{RST}")

    async def end(self):
        await self.c.topics.end_session(CALLER, self.session.id)
        print(f"{DIM}session ended; extraction queued{RST}")

    async def message(self, text):
        t0 = time.perf_counter()
        r = await self.c.context.execute(CALLER, self.topic.id, self.session.id, text,
                                         token_budget=self.budget, explain=True)
        ret_ms = (time.perf_counter() - t0) * 1000
        p = r.pack
        t0 = time.perf_counter()
        try:
            answer = await self.responder.reply(p, text)
        except Exception as e:
            print(f"{RED}error: {type(e).__name__}: {short(e, 200)}{RST}")
            return
        ans_ms = (time.perf_counter() - t0) * 1000
        for role, content in ((Role.user, text), (Role.assistant, answer)):
            self.seq += 1
            await self.c.ingest.execute(CALLER, self.session.id,
                                        [NewTurn(role=role, content=content, client_turn_id=f"cli{self.seq}")])
        print(f"\n{GRN}{answer}{RST}\n")
        print(f"{DIM}--- retrieved ---")
        print(f"fallback: {'yes' if p.fallback else 'no'}  degraded: {p.degraded or 'none'}  "
              f"retrieval {ret_ms:.0f} ms  answer {ans_ms:.0f} ms")
        print(f"digest: {short(p.digest, 200) if p.digest else '(none)'}")
        for s in p.episodes:
            print(f"episode: {short(s.item.text, 100)}  {s.item.slots or ''}")
        for s in p.items[:8]:
            print(f"{s.match:9} {s.item.type.value:13} {s.final:5.2f}  {short(s.item.text, 90)}")
        print(f"recent turns included: {len(p.recent_turns)}{RST}")

    async def memories(self):
        items, _ = await self.c.inspect.memories(CALLER, self.topic.id, include_superseded=True, limit=100)
        for i in items:
            print(f"{i.type.value:13} {i.status.value:10} {i.importance:.2f}  {short(i.text, 70)}  {i.slots or ''}")
        if not items:
            print("(no memories yet)")

    async def explain(self, q):
        r = await self.c.context.execute(CALLER, self.topic.id, self.session.id, q, explain=True)
        names = {str(s.item.id): s.item.text for s in [*r.pack.episodes, *r.pack.items]}
        print(f"expanded: {r.expanded_query}")
        for x in r.candidates:
            print(f"rel {x['relevance']:.3f} rec {x['recency']:.3f} imp {x['importance']:.3f} "
                  f"final {x['final']:.3f} {x['match']:8} {short(names.get(x['memory_id'], ''), 60)}")

    async def command(self, line) -> bool:
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        if cmd == "/help":
            print(HELP)
        elif cmd == "/topics":
            for n in self.topics:
                print(("* " if self.topics[n] is self.topic else "  ") + n)
        elif cmd == "/topic" and arg:
            await self.use_topic(arg)
        elif cmd == "/new":
            await self.end(); await self.wait_drained(); await self.new_session()
        elif cmd == "/end":
            await self.end()
        elif cmd == "/memories":
            await self.memories()
        elif cmd == "/digest":
            try:
                d = await self.c.inspect.digest(CALLER, self.topic.id)
                print(f"digest v{d.version}: {d.text}")
            except Exception as e:
                print(f"(no digest: {e})")
        elif cmd == "/explain" and arg:
            await self.explain(arg)
        elif cmd == "/jobs":
            print(f"queue depth: {await self.c.jobs.depth()}")
        elif cmd == "/quit":
            print(f"{DIM}memory is in-memory only and is lost on exit.{RST}")
            return False
        else:
            print(f"{RED}unknown or incomplete command; /help{RST}")
        return True


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responder", default="auto", choices=["auto", "gemini", "claude", "echo"])
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--budget", type=int, default=1500)
    a = ap.parse_args()
    settings = Settings(worker_enabled=False)
    kw = {}
    if a.scripted:
        from notebooks.stand_ins import EchoDigest, ScriptedExtractor
        kw = dict(extractor=ScriptedExtractor(), digest_writer=EchoDigest())
    c = build_container(settings, **kw)
    responder, note = pick_responder(settings, a.responder)
    if note:
        print(f"{RED}{note}{RST}")
    print(f"{BLD}Memory chat{RST} (responder: {responder.name}, memory: {'scripted' if a.scripted else settings.llm_provider})")
    print(HELP)
    chat = Chat(c, responder, a.budget)
    await chat.use_topic("default")
    stop = asyncio.Event()
    task = asyncio.create_task(worker(c, stop))
    try:
        while True:
            try:
                line = (await asyncio.to_thread(input, f"{CYA}you> {RST}")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            try:
                if line.startswith("/"):
                    if not await chat.command(line):
                        break
                else:
                    await chat.message(line)
            except Exception as e:
                print(f"{RED}error: {type(e).__name__}: {short(e, 200)}{RST}")
    finally:
        stop.set()
        await task


if __name__ == "__main__":
    asyncio.run(main())
