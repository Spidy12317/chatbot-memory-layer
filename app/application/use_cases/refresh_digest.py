from __future__ import annotations

from app.application.ports import Cache, DigestRepository, DigestWriter, JobQueue, MemoryRepository
from app.domain.entities import Job, JobKind
from app.domain.services import estimate_tokens


class RefreshDigest:
    def __init__(self, memory: MemoryRepository, digests: DigestRepository, writer: DigestWriter,
                 jobs: JobQueue, cache: Cache, max_tokens: int = 500):
        self.memory = memory
        self.digests = digests
        self.writer = writer
        self.jobs = jobs
        self.cache = cache
        self.max_tokens = max_tokens

    async def execute(self, job: Job) -> None:
        topic_id = job.topic_id
        current = await self.digests.get(topic_id)
        changed = await self.memory.changed_since(topic_id, current.updated_at if current else None)
        if not changed:
            return
        text = await self.writer.fold(current.text if current else "", changed, self.max_tokens)
        expected = current.version if current else 0
        covers = max(i.session_ordinal for i in changed)
        if current:
            covers = max(covers, current.covers_until_ordinal)
        ok = await self.digests.save_if_version(topic_id, text, estimate_tokens(text), covers, expected)
        if ok:
            self.cache.drop_prefix(f"digest:{topic_id}")
        else:
            await self.jobs.enqueue(JobKind.digest, topic_id)
