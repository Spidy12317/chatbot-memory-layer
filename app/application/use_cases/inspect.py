from __future__ import annotations

from uuid import UUID

from app.application.ports import DigestRepository, MemoryRepository, RetrievalLog, TopicRepository
from app.application.use_cases.caller import Caller
from app.domain.entities import Digest, ItemStatus, MemoryItem, MemoryType, RetrievalRecord
from app.domain.errors import NotFound


class InspectMemory:
    def __init__(self, topics: TopicRepository, memory: MemoryRepository,
                 digests: DigestRepository, retrieval_log: RetrievalLog):
        self.topics = topics
        self.memory = memory
        self.digests = digests
        self.retrieval_log = retrieval_log

    async def _own(self, caller: Caller, topic_id: UUID) -> None:
        if await self.topics.get_topic(caller.user_id, topic_id) is None:
            raise NotFound("topic not found")

    async def digest(self, caller: Caller, topic_id: UUID) -> Digest:
        await self._own(caller, topic_id)
        d = await self.digests.get(topic_id)
        if d is None:
            raise NotFound("no digest yet")
        return d

    async def memories(self, caller: Caller, topic_id: UUID, type: MemoryType | None = None,
                       status: ItemStatus | None = None, include_superseded: bool = False,
                       limit: int = 50, cursor: str | None = None) -> tuple[list[MemoryItem], str | None]:
        await self._own(caller, topic_id)
        return await self.memory.list_items(topic_id, type, status, include_superseded, limit, cursor)

    async def retrieval(self, retrieval_id: UUID) -> RetrievalRecord:
        r = await self.retrieval_log.get(retrieval_id)
        if r is None:
            raise NotFound("retrieval not found")
        return r
