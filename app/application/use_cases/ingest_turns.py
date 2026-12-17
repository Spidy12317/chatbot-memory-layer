from __future__ import annotations

from uuid import UUID

from app.application.ports import Cache, Clock, JobQueue, TopicRepository, TurnRepository
from app.application.use_cases.caller import Caller
from app.domain.entities import JobKind, NewTurn, SessionStatus, Turn
from app.domain.errors import NotFound, SessionClosed


class IngestTurns:
    def __init__(self, topics: TopicRepository, turns: TurnRepository, jobs: JobQueue,
                 cache: Cache, clock: Clock, extract_every: int = 8):
        self.topics = topics
        self.turns = turns
        self.jobs = jobs
        self.cache = cache
        self.clock = clock
        self.extract_every = extract_every

    async def execute(self, caller: Caller, session_id: UUID, new_turns: list[NewTurn]) -> list[Turn]:
        found = await self.topics.get_session(caller.user_id, session_id)
        if found is None:
            raise NotFound("session not found")
        session, topic = found
        if session.status == SessionStatus.ended:
            raise SessionClosed("session is closed")
        saved = await self.turns.add_many(session, new_turns)
        await self.topics.touch_session(session_id, self.clock.now())
        self.cache.drop_prefix(f"recent:{session_id}")
        pending = await self.turns.count_after_seq(session_id, session.extracted_until_seq)
        if pending >= self.extract_every:
            await self.jobs.enqueue(JobKind.extract, topic.id, session_id)
        return saved
