from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID


def new_id() -> UUID:
    return uuid.uuid4()


class MemoryType(str, Enum):
    fact = "fact"
    decision = "decision"
    preference = "preference"
    open_question = "open_question"
    entity = "entity"
    episode = "episode"


class ItemStatus(str, Enum):
    active = "active"
    superseded = "superseded"
    done = "done"
    resolved = "resolved"


class SessionStatus(str, Enum):
    active = "active"
    ended = "ended"


class Role(str, Enum):
    user = "user"
    assistant = "assistant"


class JobKind(str, Enum):
    extract = "extract"
    digest = "digest"
    forget_session = "forget_session"
    forget_topic = "forget_topic"


class JobStatus(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    dead = "dead"


@dataclass
class Topic:
    id: UUID
    tenant_id: str
    user_id: str
    title: str
    description: str | None
    session_count: int
    created_at: datetime
    deleted_at: datetime | None = None


@dataclass
class Session:
    id: UUID
    topic_id: UUID
    ordinal: int
    status: SessionStatus
    started_at: datetime
    last_turn_at: datetime | None
    ended_at: datetime | None
    extracted_until_seq: int = 0


@dataclass
class NewTurn:
    role: Role
    content: str
    ts: datetime | None = None
    client_turn_id: str | None = None


@dataclass
class Turn:
    id: UUID
    session_id: UUID
    topic_id: UUID
    seq: int
    role: Role
    content: str
    client_turn_id: str | None
    created_at: datetime


def normalize_name(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", s.lower().strip())
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class MemoryItem:
    id: UUID
    topic_id: UUID
    user_id: str
    session_id: UUID
    session_ordinal: int
    type: MemoryType
    text: str
    slots: dict | None
    status: ItemStatus
    superseded_by: UUID | None
    importance: float
    mention_count: int
    last_seen_ordinal: int
    embedding: list[float] | None
    extractor_version: str
    created_at: datetime
    updated_at: datetime
    activity: str | None = None

    @staticmethod
    def new_id() -> UUID:
        return new_id()

    def render_episode_text(self) -> str:
        activity = (self.activity or "").strip()
        head = (activity[:1].upper() + activity[1:]) if activity else "Episode"
        slots = self.slots or {}
        known = [f"{k} {v}" for k, v in slots.items() if v is not None]
        unknown = [k for k, v in slots.items() if v is None]
        parts = [head + "."]
        if known:
            parts.append("Known: " + ", ".join(known) + ".")
        if unknown:
            parts.append("Not yet known: " + ", ".join(unknown) + ".")
        return " ".join(parts)


@dataclass
class Entity:
    id: UUID
    topic_id: UUID
    name: str
    normalized: str
    kind: str
    aliases: list[str]
    last_seen_ordinal: int


@dataclass
class Digest:
    topic_id: UUID
    version: int
    text: str
    token_count: int
    covers_until_ordinal: int
    updated_at: datetime


@dataclass
class Job:
    id: UUID
    kind: JobKind
    topic_id: UUID
    session_id: UUID | None
    status: JobStatus
    attempts: int
    run_after: datetime
    locked_until: datetime | None
    last_error: str | None
    created_at: datetime


@dataclass
class Candidate:
    item: MemoryItem
    ranks: dict[str, int]


@dataclass
class ScoredItem:
    item: MemoryItem
    relevance: float
    recency: float
    importance: float
    final: float
    match: str = "direct"


@dataclass
class ExtractedItem:
    type: MemoryType
    text: str
    rating: int
    cues: list[str]
    entity_names: list[str]
    source_turn_seqs: list[int]
    same_as: str | None = None
    updates: str | None = None


@dataclass
class EpisodeUpdate:
    activity: str
    slots: dict[str, str | None]
    existing_id: str | None = None
    done: bool = False
    source_turn_seqs: list[int] = field(default_factory=list)


@dataclass
class ExtractedEntity:
    name: str
    kind: str
    aliases: list[str]


@dataclass
class Extraction:
    items: list[ExtractedItem]
    episodes: list[EpisodeUpdate]
    entities: list[ExtractedEntity]


@dataclass
class ExtractionInput:
    turns: list[Turn]
    active_items: list[MemoryItem]
    episodes: list[MemoryItem]
    entities: list[Entity]


@dataclass
class ChangeSet:
    new_items: list[MemoryItem] = field(default_factory=list)
    updated_items: list[MemoryItem] = field(default_factory=list)
    new_entities: list[Entity] = field(default_factory=list)
    updated_entities: list[Entity] = field(default_factory=list)
    item_entity_links: list[tuple[UUID, UUID]] = field(default_factory=list)
    item_sources: list[tuple[UUID, UUID]] = field(default_factory=list)
    session_markers: dict[UUID, int] = field(default_factory=dict)


@dataclass
class SearchQuery:
    user_id: str
    topic_id: UUID | None
    text: str
    vector: list[float] | None
    entity_ids: list[UUID]
    types: list[MemoryType] | None = None
    limit_per_list: int = 50


@dataclass
class ContextPack:
    retrieval_id: UUID
    digest: str | None
    episodes: list[ScoredItem]
    items: list[ScoredItem]
    recent_turns: list[Turn]
    fallback: bool
    tokens_used: int
    degraded: list[str]


@dataclass
class RetrievalRecord:
    id: UUID
    topic_id: UUID | None
    session_id: UUID | None
    query: str
    expanded_query: str
    candidates: list[dict[str, Any]]
    latency_ms: int
    degraded: list[str]
    created_at: datetime
