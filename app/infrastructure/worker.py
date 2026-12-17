from __future__ import annotations

import asyncio
import logging
import time

from app.domain.entities import JobKind

log = logging.getLogger("worker")


class Worker:
    def __init__(self, container, poll_seconds: float = 0.5):
        self.c = container
        self.poll = poll_seconds
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    async def run_once(self) -> bool:
        job = await self.c.jobs.claim()
        if job is None:
            return False
        try:
            if job.kind == JobKind.extract:
                await self.c.extract.execute(job)
            elif job.kind == JobKind.digest:
                await self.c.digest.execute(job)
            elif job.kind in (JobKind.forget_session, JobKind.forget_topic):
                await self.c.forget.purge(job)
            await self.c.jobs.complete(job.id)
        except Exception as e:  # no conversation text in logs
            log.warning("job %s (%s) failed: %s", job.id, job.kind.value, type(e).__name__)
            await self.c.jobs.fail(job.id, type(e).__name__)
        return True

    async def run(self) -> None:
        last_idle = 0.0
        while not self._stop:
            try:
                if time.monotonic() - last_idle >= 60:
                    last_idle = time.monotonic()
                    await self.c.topics.close_idle_sessions()
                if not await self.run_once():
                    await asyncio.sleep(self.poll)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("worker loop error: %s", type(e).__name__)
                await asyncio.sleep(self.poll)
