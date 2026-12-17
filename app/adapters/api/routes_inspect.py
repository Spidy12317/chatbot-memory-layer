from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query

from app.adapters.api import schemas as s
from app.adapters.api.deps import get_container, require_caller, require_operator
from app.application.use_cases.caller import Caller
from app.domain.entities import ItemStatus, MemoryType

router = APIRouter()


@router.get("/v1/topics/{topic_id}/digest", response_model=s.DigestOut)
async def digest(topic_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    d = await c.inspect.digest(caller, topic_id)
    return s.DigestOut(text=d.text, version=d.version, covers_until_session=d.covers_until_ordinal,
                       updated_at=d.updated_at)


@router.get("/v1/topics/{topic_id}/memories", response_model=s.MemoriesOut)
async def memories(topic_id: UUID, type: MemoryType | None = None, status: ItemStatus | None = None,
                   include_superseded: bool = False, limit: int = Query(50, ge=1, le=200),
                   cursor: str | None = None, caller: Caller = Depends(require_caller),
                   c=Depends(get_container)):
    items, nxt = await c.inspect.memories(caller, topic_id, type, status, include_superseded, limit, cursor)
    return s.MemoriesOut(items=[
        s.MemoryOut(memory_id=i.id, type=i.type, text=i.text, slots=i.slots, status=i.status.value,
                    importance=i.importance, superseded_by=i.superseded_by, session_id=i.session_id)
        for i in items], next_cursor=nxt)


@router.get("/v1/retrievals/{retrieval_id}", response_model=s.RetrievalOut,
            dependencies=[Depends(require_operator)])
async def retrieval(retrieval_id: UUID, c=Depends(get_container)):
    r = await c.inspect.retrieval(retrieval_id)
    return s.RetrievalOut(query=r.query, expanded_query=r.expanded_query, candidates=r.candidates,
                          latency_ms=r.latency_ms, degraded=r.degraded)


@router.delete("/v1/sessions/{session_id}", status_code=202, response_model=s.DeletedOut)
async def delete_session(session_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    job = await c.forget.request_session(caller, session_id)
    return s.DeletedOut(deleted=True, job_id=job.id)


@router.delete("/v1/topics/{topic_id}", status_code=202, response_model=s.DeletedOut)
async def delete_topic(topic_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    job = await c.forget.request_topic(caller, topic_id)
    return s.DeletedOut(deleted=True, job_id=job.id)


@router.get("/healthz")
async def healthz(c=Depends(get_container)):
    return {"status": "ok", "db": "memory", "embedder": bool(c.embedder.healthy()),
            "queue_depth": await c.jobs.depth()}
