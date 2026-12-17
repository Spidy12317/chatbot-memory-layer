from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from app.adapters.api import schemas as s
from app.adapters.api.deps import get_container, require_caller
from app.application.use_cases.caller import Caller

router = APIRouter(prefix="/v1")


@router.post("/topics/{topic_id}/context", response_model=s.ContextResponse)
async def context(topic_id: UUID, body: s.ContextRequest, caller: Caller = Depends(require_caller),
                  c=Depends(get_container)):
    r = await c.context.execute(caller, topic_id, body.session_id, body.query, body.recent_turns,
                                body.token_budget, body.scope, body.types, body.explain)
    p = r.pack
    items = [
        s.ContextItem(memory_id=x.item.id, type=x.item.type, text=x.item.text, slots=x.item.slots,
                      score=x.final, match=x.match, session_id=x.item.session_id,
                      created_at=x.item.created_at)
        for x in [*p.episodes, *p.items]
    ]
    turns = [s.RecentTurn(turn_id=t.id, seq=t.seq, role=t.role, content=t.content, created_at=t.created_at)
             for t in p.recent_turns]
    return s.ContextResponse(
        retrieval_id=p.retrieval_id, digest=p.digest, items=items, recent_turns=turns,
        fallback=p.fallback, tokens_used=p.tokens_used, degraded=p.degraded,
        explain={"expanded_query": r.expanded_query, "candidates": r.candidates} if body.explain else None)
