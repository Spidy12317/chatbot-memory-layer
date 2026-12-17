from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.domain.entities import MemoryType, Role


class TopicCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    description: str | None = None


class TopicCreated(BaseModel):
    topic_id: UUID
    created_at: datetime


class SessionOut(BaseModel):
    session_id: UUID
    started_at: datetime
    ended_at: datetime | None = None
    turns: int = 0


class TopicOut(BaseModel):
    topic_id: UUID
    title: str
    sessions: list[SessionOut]


class SessionStarted(BaseModel):
    session_id: UUID
    started_at: datetime


class SessionEnded(BaseModel):
    session_id: UUID
    ended_at: datetime
    job_id: UUID


class TurnIn(BaseModel):
    role: Role
    content: str = Field(min_length=1)
    ts: datetime | None = None
    client_turn_id: str | None = None


class TurnsIn(BaseModel):
    turns: list[TurnIn] = Field(min_length=1, max_length=50)


class TurnSaved(BaseModel):
    turn_id: UUID
    seq: int


class TurnsSaved(BaseModel):
    turns: list[TurnSaved]


class ContextRequest(BaseModel):
    session_id: UUID
    query: str = Field(min_length=1, max_length=4000)
    recent_turns: int = Field(default=6, ge=0, le=50)
    token_budget: int = Field(default=1500, ge=200, le=8000)
    scope: Literal["topic", "user"] = "topic"
    types: list[MemoryType] | None = None
    explain: bool = False


class ContextItem(BaseModel):
    memory_id: UUID
    type: MemoryType
    text: str
    slots: dict | None = None
    score: float
    match: str
    session_id: UUID
    source_turn_ids: list[UUID] = []
    created_at: datetime


class RecentTurn(BaseModel):
    turn_id: UUID
    seq: int
    role: Role
    content: str
    created_at: datetime


class ContextResponse(BaseModel):
    retrieval_id: UUID
    digest: str | None
    items: list[ContextItem]
    recent_turns: list[RecentTurn]
    fallback: bool
    tokens_used: int
    degraded: list[str]
    explain: dict[str, Any] | None = None


class DigestOut(BaseModel):
    text: str
    version: int
    covers_until_session: int
    updated_at: datetime


class MemoryOut(BaseModel):
    memory_id: UUID
    type: MemoryType
    text: str
    slots: dict | None = None
    status: str
    importance: float
    superseded_by: UUID | None = None
    session_id: UUID


class MemoriesOut(BaseModel):
    items: list[MemoryOut]
    next_cursor: str | None = None


class RetrievalOut(BaseModel):
    query: str
    expanded_query: str
    candidates: list[dict[str, Any]]
    latency_ms: int
    degraded: list[str]


class DeletedOut(BaseModel):
    deleted: bool = True
    job_id: UUID | None = None
