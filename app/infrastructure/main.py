from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.adapters.api import routes_context, routes_inspect, routes_topics, routes_turns
from app.domain.errors import NotFound, SessionClosed
from app.infrastructure.settings import Settings
from app.infrastructure.worker import Worker


def create_app(settings: Settings | None = None, container=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        c = getattr(app.state, "container", None)
        if c is None:
            from app.infrastructure.container import build_container
            c = build_container(settings or Settings())
            app.state.container = c
        task = None
        worker = None
        if c.settings.worker_enabled:
            worker = Worker(c, c.settings.worker_poll_seconds)
            task = asyncio.create_task(worker.run())
        try:
            yield
        finally:
            if worker:
                worker.stop()
            if task:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

    app = FastAPI(title="Memory Layer", lifespan=lifespan)
    if container is not None:
        app.state.container = container

    @app.exception_handler(NotFound)
    async def _nf(request: Request, exc: NotFound):
        return JSONResponse({"detail": str(exc) or "not found"}, status_code=404)

    @app.exception_handler(SessionClosed)
    async def _sc(request: Request, exc: SessionClosed):
        return JSONResponse({"detail": str(exc) or "session closed"}, status_code=409)

    for r in (routes_topics, routes_turns, routes_context, routes_inspect):
        app.include_router(r.router)
    return app


app = create_app()
