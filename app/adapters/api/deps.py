from __future__ import annotations

from fastapi import Header, HTTPException, Request

from app.application.use_cases.caller import Caller


def get_container(request: Request):
    return request.app.state.container


async def require_caller(request: Request, x_api_key: str | None = Header(default=None),
                         x_user_id: str | None = Header(default=None)) -> Caller:
    settings = get_container(request).settings
    tenant = settings.api_key_map.get(x_api_key or "")
    if tenant is None:
        raise HTTPException(401, "invalid or missing API key")
    if not x_user_id:
        raise HTTPException(400, "X-User-Id header required")
    return Caller(tenant, x_user_id)


async def require_operator(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    settings = get_container(request).settings
    if not x_api_key or x_api_key not in settings.operator_key_set:
        raise HTTPException(403, "operator key required")
