from __future__ import annotations

from datetime import timedelta
from uuid import UUID

from app.application.ports import Cache, Clock, DigestRepository, JobQueue, TopicRepository
from app.application.use_cases.caller import Caller
from app.domain.entities import Job, JobKind, Session, Topic
from app.domain.errors import NotFound


class TopicService:
    def __init__(self, topics: TopicRepository, jobs: JobQueue, digests: DigestRepository,
                 cache: Cache, clock: Clock, idle_minutes: int = 30):
        self.topics = topics
        self.jobs = jobs
        self.digests = digests
        self.cache = cache
        self.clock = clock
        self.idle_minutes = idle_minutes

    async def create_topic(self, caller: Caller, title: str, description: str | None) -> Topic:
        return await self.topics.create_topic(caller.tenant_id, caller.user_id, title, description)

    async def get_topic(self, caller: Caller, topic_id: UUID) -> tuple[Topic, list[Session]]:
        topic = await self.topics.get_topic(caller.user_id, topic_id)
        if topic is None:
            raise NotFound("topic not found")
        return topic, await self.topics.list_sessions(topic_id)

    async def start_session(self, caller: Caller, topic_id: UUID) -> Session:
        session = await self.topics.start_session(caller.user_id, topic_id, self.clock.now())
        if session is None:
            raise NotFound("topic not found")
        digest = await self.digests.get(topic_id)
        if digest is not None:
            self.cache.set(f"digest:{topic_id}", digest)
        return session

    async def end_session(self, caller: Caller, session_id: UUID) -> Job:
        found = await self.topics.get_session(caller.user_id, session_id)
        if found is None:
            raise NotFound("session not found")
        session, topic = found
        await self.topics.end_session(session_id, self.clock.now())
        return await self.jobs.enqueue(JobKind.extract, topic.id, session_id)

    async def close_idle_sessions(self) -> int:
        before = self.clock.now() - timedelta(minutes=self.idle_minutes)
        closed = await self.topics.close_idle_sessions(before)
        for s in closed:
            await self.jobs.enqueue(JobKind.extract, s.topic_id, s.id)
        return len(closed)
