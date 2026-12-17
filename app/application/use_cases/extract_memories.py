from __future__ import annotations

from app.application.ports import (
    Cache, Embedder, JobQueue, MemoryExtractor, MemoryRepository, TopicRepository, TurnRepository,
)
from app.domain.entities import ExtractionInput, Job, JobKind
from app.domain.errors import EmbedderUnavailable
from app.domain.services import MemoryMerger
from app.domain.services.clock import SystemClock


class ExtractMemories:
    def __init__(self, topics_repo: TopicRepository, turns: TurnRepository, memory: MemoryRepository,
                 extractor: MemoryExtractor, embedder: Embedder, jobs: JobQueue, cache: Cache,
                 merger: MemoryMerger, clock=None):
        self.topics = topics_repo
        self.turns = turns
        self.memory = memory
        self.extractor = extractor
        self.embedder = embedder
        self.jobs = jobs
        self.cache = cache
        self.merger = merger
        self.clock = clock or SystemClock()

    async def execute(self, job: Job) -> None:
        topic = await self.topics.get_topic_by_id(job.topic_id)
        if topic is None:
            return
        topic_id = topic.id
        did_work = False
        for session in await self.turns.sessions_pending_extraction(topic_id):
            new_turns = await self.turns.after_seq(session.id, session.extracted_until_seq)
            if not new_turns:
                continue
            items = await self.memory.active_items(topic_id)
            episodes = await self.memory.active_episodes(topic_id)
            entities = await self.memory.entities(topic_id)
            extraction = await self.extractor.extract(ExtractionInput(new_turns, items, episodes, entities))
            change = self.merger.merge(extraction, session, topic.user_id, new_turns, items,
                                       episodes, entities, self.clock.now())
            changed = change.new_items + change.updated_items
            if changed and self.embedder.healthy():
                try:
                    vecs = await self.embedder.embed([i.text for i in changed])
                    for i, v in zip(changed, vecs):
                        i.embedding = v
                except EmbedderUnavailable:
                    pass
            await self.memory.apply(change)
            did_work = True
        if did_work:
            self.cache.drop_prefix(f"episodes:{topic_id}")
            self.cache.drop_prefix(f"entities:{topic_id}")
            await self.jobs.enqueue(JobKind.digest, topic_id)
        if self.embedder.healthy():
            try:
                missing = await self.memory.missing_embeddings(topic_id, 100)
                if missing:
                    vecs = await self.embedder.embed([i.text for i in missing])
                    await self.memory.set_embeddings([(i.id, v) for i, v in zip(missing, vecs)])
            except EmbedderUnavailable:
                pass
