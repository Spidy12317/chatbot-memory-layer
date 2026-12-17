from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.application.use_cases.build_context import BuildContext
from app.application.use_cases.extract_memories import ExtractMemories
from app.application.use_cases.forget import ForgetData
from app.application.use_cases.ingest_turns import IngestTurns
from app.application.use_cases.inspect import InspectMemory
from app.application.use_cases.refresh_digest import RefreshDigest
from app.application.use_cases.topics import TopicService
from app.domain.services import (
    ContextPacker, MemoryMerger, QueryExpander, Ranker, RankingWeights, SystemClock,
)
from app.infrastructure.settings import Settings


@dataclass
class Container:
    settings: Settings
    topics_repo: Any
    turns_repo: Any
    memory_repo: Any
    digests_repo: Any
    jobs: Any
    embedder: Any
    topics: TopicService
    ingest: IngestTurns
    context: BuildContext
    extract: ExtractMemories
    digest: RefreshDigest
    forget: ForgetData
    inspect: InspectMemory


def build_container(settings: Settings, *, extractor=None, digest_writer=None, embedder=None,
                    clock=None) -> Container:
    from app.adapters.gateways.cache import TtlLruCache
    from app.adapters.gateways.claude_llm import EXTRACTOR_VERSION, ClaudeDigestWriter, ClaudeMemoryExtractor
    from app.adapters.gateways.embedder import FastEmbedEmbedder, NullEmbedder
    from app.adapters.repositories.memory_db import InMemoryDatabase
    from app.adapters.repositories.memory_jobs import InMemoryJobQueue
    from app.adapters.repositories.memory_search import InMemoryMemoryRepository
    from app.adapters.repositories.memory_store import (
        InMemoryDigestRepository, InMemoryPurger, InMemoryRetrievalLog, InMemoryTopicRepository,
        InMemoryTurnRepository,
    )

    clock = clock or SystemClock()
    db = InMemoryDatabase()
    topics_repo = InMemoryTopicRepository(db, clock)
    turns_repo = InMemoryTurnRepository(db, clock)
    digests_repo = InMemoryDigestRepository(db, clock)
    retrieval_log = InMemoryRetrievalLog(db)
    purger = InMemoryPurger(db)
    memory_repo = InMemoryMemoryRepository(db, settings.semantic_min_cosine)
    jobs = InMemoryJobQueue(clock)
    cache = TtlLruCache(settings.cache_max_entries, settings.cache_ttl_seconds)
    if embedder is None:
        embedder = FastEmbedEmbedder(settings.embed_model) if settings.embed_enabled else NullEmbedder()
    if settings.llm_provider == "gemini":
        from app.adapters.gateways.gemini_llm import (
            GEMINI_EXTRACTOR_VERSION, GeminiDigestWriter, GeminiMemoryExtractor,
        )
        extractor = extractor or GeminiMemoryExtractor(settings.gemini_api_key, settings.gemini_model)
        digest_writer = digest_writer or GeminiDigestWriter(settings.gemini_api_key, settings.gemini_model)
        extractor_version = GEMINI_EXTRACTOR_VERSION
    else:
        extractor = extractor or ClaudeMemoryExtractor(settings.extraction_model)
        digest_writer = digest_writer or ClaudeDigestWriter(settings.digest_model)
        extractor_version = EXTRACTOR_VERSION

    return Container(
        settings=settings, topics_repo=topics_repo, turns_repo=turns_repo, memory_repo=memory_repo,
        digests_repo=digests_repo, jobs=jobs, embedder=embedder,
        topics=TopicService(topics_repo, jobs, digests_repo, cache, clock, settings.session_idle_minutes),
        ingest=IngestTurns(topics_repo, turns_repo, jobs, cache, clock, settings.extract_every_n_turns),
        context=BuildContext(topics_repo, turns_repo, memory_repo, digests_repo, embedder, retrieval_log,
                             cache, clock, Ranker(RankingWeights()), QueryExpander(), ContextPacker()),
        extract=ExtractMemories(topics_repo, turns_repo, memory_repo, extractor, embedder, jobs, cache,
                                MemoryMerger(extractor_version), clock),
        digest=RefreshDigest(memory_repo, digests_repo, digest_writer, jobs, cache, settings.digest_max_tokens),
        forget=ForgetData(topics_repo, purger, digests_repo, jobs, cache),
        inspect=InspectMemory(topics_repo, memory_repo, digests_repo, retrieval_log),
    )
