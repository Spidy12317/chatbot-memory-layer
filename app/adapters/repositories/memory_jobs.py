from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from uuid import UUID

from app.domain.entities import Job, JobKind, JobStatus, new_id

MAX_ATTEMPTS = 5


class InMemoryJobQueue:
    def __init__(self, clock) -> None:
        self._clock = clock
        self._jobs: dict[UUID, Job] = {}

    async def enqueue(self, kind: JobKind, topic_id: UUID, session_id: UUID | None = None) -> Job:
        for j in self._jobs.values():
            if j.status == JobStatus.pending and (j.kind, j.topic_id, j.session_id) == (kind, topic_id, session_id):
                return replace(j)
        now = self._clock.now()
        j = Job(id=new_id(), kind=kind, topic_id=topic_id, session_id=session_id, status=JobStatus.pending,
                attempts=0, run_after=now, locked_until=None, last_error=None, created_at=now)
        self._jobs[j.id] = j
        return replace(j)

    async def claim(self, lock_seconds: int = 300) -> Job | None:
        now = self._clock.now()
        for j in self._jobs.values():  # insertion order == oldest first
            if j.status == JobStatus.pending and j.run_after <= now:
                j.status = JobStatus.running
                j.attempts += 1
                j.locked_until = now + timedelta(seconds=lock_seconds)
                return replace(j)
        return None

    async def complete(self, job_id: UUID) -> None:
        self._jobs.pop(job_id, None)

    async def fail(self, job_id: UUID, error: str) -> None:
        j = self._jobs.get(job_id)
        if j is None:
            return
        j.last_error = error
        j.locked_until = None
        if j.attempts < MAX_ATTEMPTS:
            j.status = JobStatus.pending
            j.run_after = self._clock.now() + timedelta(seconds=2 ** j.attempts)
        else:
            j.status = JobStatus.dead

    async def depth(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in (JobStatus.pending, JobStatus.running))
