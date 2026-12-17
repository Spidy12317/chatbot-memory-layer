from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from app.adapters.api import schemas as s
from app.adapters.api.deps import get_container, require_caller
from app.application.use_cases.caller import Caller

router = APIRouter(prefix="/v1")


@router.post("/topics", status_code=201, response_model=s.TopicCreated)
async def create_topic(body: s.TopicCreate, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    t = await c.topics.create_topic(caller, body.title, body.description)
    return s.TopicCreated(topic_id=t.id, created_at=t.created_at)


@router.get("/topics/{topic_id}", response_model=s.TopicOut)
async def get_topic(topic_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    topic, sessions = await c.topics.get_topic(caller, topic_id)
    out = []
    for x in sessions:
        n = await c.turns_repo.count_after_seq(x.id, 0)
        out.append(s.SessionOut(session_id=x.id, started_at=x.started_at, ended_at=x.ended_at, turns=n))
    return s.TopicOut(topic_id=topic.id, title=topic.title, sessions=out)


@router.post("/topics/{topic_id}/sessions", status_code=201, response_model=s.SessionStarted)
async def start_session(topic_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    x = await c.topics.start_session(caller, topic_id)
    return s.SessionStarted(session_id=x.id, started_at=x.started_at)


@router.post("/sessions/{session_id}/end", status_code=202, response_model=s.SessionEnded)
async def end_session(session_id: UUID, caller: Caller = Depends(require_caller), c=Depends(get_container)):
    job = await c.topics.end_session(caller, session_id)
    return s.SessionEnded(session_id=session_id, ended_at=c.topics.clock.now(), job_id=job.id)
