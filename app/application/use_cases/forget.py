from __future__ import annotations

from uuid import UUID

from app.application.ports import Cache, DigestRepository, JobQueue, Purger, TopicRepository
from app.application.use_cases.caller import Caller
from app.domain.entities import Job, JobKind
from app.domain.errors import NotFound


class ForgetData:
    def __init__(self, topics: TopicRepository, purger: Purger, digests: DigestRepository,
                 jobs: JobQueue, cache: Cache):
        self.topics = topics
        self.purger = purger
        self.digests = digests
        self.jobs = jobs
        self.cache = cache

    def _drop_cache(self, topic_id: UUID, session_id: UUID | None = None) -> None:
        if session_id:
            self.cache.drop_prefix(f"recent:{session_id}")
        for p in ("digest:", "episodes:", "entities:"):
            self.cache.drop_prefix(f"{p}{topic_id}")

    async def request_session(self, caller: Caller, session_id: UUID) -> Job:
        found = await self.topics.get_session(caller.user_id, session_id)
        if found is None:
            raise NotFound("session not found")
        _, topic = found
        await self.topics.mark_session_deleted(session_id)
        self._drop_cache(topic.id, session_id)
        return await self.jobs.enqueue(JobKind.forget_session, topic.id, session_id)

    async def request_topic(self, caller: Caller, topic_id: UUID) -> Job:
        topic = await self.topics.get_topic(caller.user_id, topic_id)
        if topic is None:
            raise NotFound("topic not found")
        await self.topics.mark_topic_deleted(topic_id)
        self._drop_cache(topic_id)
        for s in await self.topics.list_sessions(topic_id):
            self.cache.drop_prefix(f"recent:{s.id}")
        return await self.jobs.enqueue(JobKind.forget_topic, topic_id)

    async def purge(self, job: Job) -> None:
        if job.kind == JobKind.forget_session and job.session_id:
            await self.purger.purge_session(job.session_id)
            await self.digests.reset(job.topic_id)
            await self.jobs.enqueue(JobKind.digest, job.topic_id)
        elif job.kind == JobKind.forget_topic:
            await self.purger.purge_topic(job.topic_id)
