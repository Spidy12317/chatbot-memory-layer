from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import anthropic
import httpx
import pytest

from app.adapters.gateways import claude_llm
from app.adapters.gateways.cache import TtlLruCache
from app.adapters.gateways.embedder import FastEmbedEmbedder, NullEmbedder
from app.domain.entities import (
    ExtractionInput, ItemStatus, MemoryItem, MemoryType, Role, Turn,
)
from app.domain.errors import DigestFailed, EmbedderUnavailable, ExtractionFailed

NOW = datetime.now(timezone.utc)


def mk_item(text, type=MemoryType.fact):
    return MemoryItem(
        id=uuid4(), topic_id=uuid4(), user_id="u", session_id=uuid4(), session_ordinal=1, type=type,
        text=text, slots=None, status=ItemStatus.active, superseded_by=None, importance=0.5,
        mention_count=1, last_seen_ordinal=1, embedding=None, extractor_version="v", created_at=NOW,
        updated_at=NOW,
    )


def mk_turn(seq, content):
    return Turn(id=uuid4(), session_id=uuid4(), topic_id=uuid4(), seq=seq, role=Role.user,
                content=content, client_turn_id=None, created_at=NOW)


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.kwargs = response, exc, None

    async def parse(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        return self.response

    create = parse


def client_with(**kw):
    return SimpleNamespace(messages=FakeMessages(**kw))


def parsed(out, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, parsed_output=out)


async def test_extract_maps_ids_and_drops_unknown():
    m, e = mk_item("likes tea"), mk_item("Bike trip", MemoryType.episode)
    inp = ExtractionInput(turns=[mk_turn(1, "hi")], active_items=[m], episodes=[e], entities=[])
    out = claude_llm._Output(
        items=[
            claude_llm._Item(type="fact", text="a", rating=99, cues=["explicit"], entity_names=[],
                             source_turn_seqs=[1], same_as="m1", updates="m9"),
        ],
        episodes=[claude_llm._Episode(activity="trip", slots=[claude_llm._Slot(name="fuel", value=None),
                                                              claude_llm._Slot(name="from", value="A")],
                                      existing_id="e1", done=False, source_turn_seqs=[1])],
        entities=[claude_llm._Entity(name="A", kind="place", aliases=[])],
    )
    c = client_with(response=parsed(out))
    res = await claude_llm.ClaudeMemoryExtractor(client=c).extract(inp)
    assert res.items[0].same_as == str(m.id)
    assert res.items[0].updates is None
    assert res.items[0].rating == 10
    assert res.episodes[0].existing_id == str(e.id)
    assert res.episodes[0].slots == {"fuel": None, "from": "A"}
    assert res.entities[0].name == "A"
    kw = c.messages.kwargs
    assert kw["output_config"] == {"effort": "low"} and kw["output_format"] is claude_llm._Output
    assert "temperature" not in kw
    assert "m1 [fact] likes tea" in kw["messages"][0]["content"]
    assert "[1] user: hi" in kw["messages"][0]["content"]


async def test_extract_refusal():
    inp = ExtractionInput(turns=[], active_items=[], episodes=[], entities=[])
    with pytest.raises(ExtractionFailed):
        await claude_llm.ClaudeMemoryExtractor(client=client_with(response=parsed(None, "refusal"))).extract(inp)


async def test_extract_connection_error():
    inp = ExtractionInput(turns=[], active_items=[], episodes=[], entities=[])
    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))
    with pytest.raises(ExtractionFailed):
        await claude_llm.ClaudeMemoryExtractor(client=client_with(exc=exc)).extract(inp)


async def test_digest_text_and_errors():
    blocks = [SimpleNamespace(type="text", text=" Hello "), SimpleNamespace(type="text", text="world \n")]
    c = client_with(response=SimpleNamespace(stop_reason="end_turn", content=blocks))
    w = claude_llm.ClaudeDigestWriter(client=c)
    assert await w.fold("old", [mk_item("x")], 500) == "Hello world"
    assert c.messages.kwargs["max_tokens"] == 1024
    bad = claude_llm.ClaudeDigestWriter(client=client_with(response=SimpleNamespace(stop_reason="max_tokens", content=[])))
    with pytest.raises(DigestFailed):
        await bad.fold("", [], 500)


def test_construct_without_credentials():
    claude_llm.ClaudeMemoryExtractor()
    claude_llm.ClaudeDigestWriter()


def test_cache_lru_ttl_prefix():
    t = [0.0]
    c = TtlLruCache(max_entries=2, default_ttl=10, clock=lambda: t[0])
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1
    c.set("c", 3)  # evicts b
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    t[0] = 11
    assert c.get("a") is None
    c.set("x:1", 1, ttl=5)
    c.set("x:2", 2)
    c.set("y", 3)
    c.drop_prefix("x:")
    assert c.get("x:1") is None and c.get("x:2") is None and c.get("y") == 3


async def test_null_embedder():
    n = NullEmbedder()
    assert not n.healthy()
    with pytest.raises(EmbedderUnavailable):
        await n.embed(["a"])


async def test_fastembed_unavailable_raises(monkeypatch):
    e = FastEmbedEmbedder(model_name="definitely/not-a-model")
    assert not e.healthy() and e.error
    with pytest.raises(EmbedderUnavailable):
        await e.embed(["a"])


async def test_fastembed_real():
    e = FastEmbedEmbedder()
    if not e.healthy():
        pytest.skip(f"model not loadable: {e.error}")
    v = await e.embed(["hello", "world"])
    assert len(v) == 2 and len(v[0]) == 384 and isinstance(v[0][0], float)
    assert await e.embed(["hello"]) == await e.embed(["hello"])
