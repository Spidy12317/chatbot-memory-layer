from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from app.adapters.api import schemas as s
from app.adapters.api.deps import get_container, require_caller
from app.application.use_cases.caller import Caller
from app.domain.entities import NewTurn

router = APIRouter(prefix="/v1")


@router.post("/sessions/{session_id}/turns", status_code=201, response_model=s.TurnsSaved)
async def add_turns(session_id: UUID, body: s.TurnsIn, caller: Caller = Depends(require_caller),
                    c=Depends(get_container)):
    new = [NewTurn(t.role, t.content, t.ts, t.client_turn_id) for t in body.turns]
    saved = await c.ingest.execute(caller, session_id, new)
    return s.TurnsSaved(turns=[s.TurnSaved(turn_id=t.id, seq=t.seq) for t in saved])
