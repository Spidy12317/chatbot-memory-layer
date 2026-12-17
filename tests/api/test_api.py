import pytest
from httpx import ASGITransport, AsyncClient

from app.application.use_cases.build_context import BuildContext
from app.application.use_cases.forget import ForgetData
from app.application.use_cases.ingest_turns import IngestTurns
from app.application.use_cases.inspect import InspectMemory
from app.application.use_cases.refresh_digest import RefreshDigest
from app.application.use_cases.topics import TopicService
from app.domain.services import ContextPacker, QueryExpander, Ranker
from app.infrastructure.container import Container
from app.infrastructure.main import create_app
from app.infrastructure.settings import Settings
from tests.application.conftest import Env


def make_client():
    e = Env()
    settings = Settings(api_keys="k1=t1", operator_keys="op", worker_enabled=False)
    c = Container(settings, e.topics_repo, e.turns, e.memory, e.digests, e.jobs, e.embedder, e.topics,
                  e.ingest, e.context, None, e.digest, e.forget,
                  InspectMemory(e.topics_repo, e.memory, e.digests, e.log))
    return AsyncClient(transport=ASGITransport(app=create_app(settings, c)), base_url="http://t"), e


def H(user="u1", key="k1"):
    return {"X-API-Key": key, "X-User-Id": user}


async def test_auth():
    cl, _ = make_client()
    async with cl:
        assert (await cl.post("/v1/topics", json={"title": "x"})).status_code == 401
        assert (await cl.post("/v1/topics", json={"title": "x"}, headers=H(key="bad"))).status_code == 401
        assert (await cl.post("/v1/topics", json={"title": "x"}, headers={"X-API-Key": "k1"})).status_code == 400
        assert (await cl.get("/healthz")).json()["status"] == "ok"


async def test_flow_and_isolation():
    cl, e = make_client()
    async with cl:
        r = await cl.post("/v1/topics", json={"title": "trip"}, headers=H())
        assert r.status_code == 201
        tid = r.json()["topic_id"]
        r = await cl.post(f"/v1/topics/{tid}/sessions", headers=H())
        assert r.status_code == 201
        sid = r.json()["session_id"]
        r = await cl.post(f"/v1/sessions/{sid}/turns", headers=H(),
                          json={"turns": [{"role": "user", "content": "I take a bike"}]})
        assert r.status_code == 201 and r.json()["turns"][0]["seq"] == 1
        r = await cl.post(f"/v1/topics/{tid}/context", headers=H(),
                          json={"session_id": sid, "query": "how far did I go?", "explain": True})
        assert r.status_code == 200
        body = r.json()
        assert body["recent_turns"][0]["content"] == "I take a bike"
        assert body["fallback"] is True and "explain" in body
        topic = (await cl.get(f"/v1/topics/{tid}", headers=H())).json()
        assert topic["sessions"][0]["turns"] == 1
        # other user
        assert (await cl.get(f"/v1/topics/{tid}", headers=H("u2"))).status_code == 404
        assert (await cl.post(f"/v1/topics/{tid}/context", headers=H("u2"),
                              json={"session_id": sid, "query": "x"})).status_code == 404
        # retrieval needs operator
        rid = body["retrieval_id"]
        assert (await cl.get(f"/v1/retrievals/{rid}", headers=H())).status_code == 403
        # end, then ingest -> 409
        assert (await cl.post(f"/v1/sessions/{sid}/end", headers=H())).status_code == 202
        assert (await cl.post(f"/v1/sessions/{sid}/turns", headers=H(),
                              json={"turns": [{"role": "user", "content": "x"}]})).status_code == 409
        assert (await cl.delete(f"/v1/topics/{tid}", headers=H())).status_code == 202
        assert (await cl.get(f"/v1/topics/{tid}", headers=H())).status_code == 404
