from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors

from app.adapters.gateways import gemini_llm as g
from app.adapters.gateways import llm_common as lc
from app.domain.entities import ExtractionInput
from app.domain.errors import DigestFailed, ExtractionFailed
from app.infrastructure.container import build_container
from app.infrastructure.settings import Settings
from tests.adapters.test_gateways import mk_item, mk_turn


class FakeModels:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.kwargs = response, exc, None

    async def generate_content(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        return self.response


def client_with(**kw):
    return SimpleNamespace(aio=SimpleNamespace(models=FakeModels(**kw)))


def resp(parsed=None, text=None, finish="STOP"):
    return SimpleNamespace(parsed=parsed, text=text, candidates=[SimpleNamespace(finish_reason=finish)])


def inp_with(m, e):
    return ExtractionInput(turns=[mk_turn(1, "hi")], active_items=[m], episodes=[e], entities=[])


def output():
    return lc._Output(
        items=[lc._Item(type="fact", text="a", rating=99, cues=["explicit"], entity_names=[],
                        source_turn_seqs=[1], same_as="m1", updates="m9")],
        episodes=[lc._Episode(activity="trip", slots=[lc._Slot(name="fuel", value=None)],
                              existing_id="e1", done=False, source_turn_seqs=[1])],
        entities=[],
    )


async def test_extract_maps_ids_and_drops_unknown():
    from app.domain.entities import MemoryType
    m, e = mk_item("likes tea"), mk_item("Bike trip", MemoryType.episode)
    c = client_with(response=resp(parsed=output()))
    res = await g.GeminiMemoryExtractor("k", client=c).extract(inp_with(m, e))
    assert res.items[0].same_as == str(m.id) and res.items[0].updates is None
    assert res.items[0].rating == 10
    assert res.episodes[0].existing_id == str(e.id) and res.episodes[0].slots == {"fuel": None}
    cfg = c.aio.models.kwargs["config"]
    assert cfg.response_mime_type == "application/json" and cfg.response_schema is lc._Output


async def test_extract_falls_back_to_text():
    m, e = mk_item("x"), mk_item("y")
    c = client_with(response=resp(parsed=None, text=output().model_dump_json()))
    res = await g.GeminiMemoryExtractor("k", client=c).extract(inp_with(m, e))
    assert res.items[0].same_as == str(m.id)


@pytest.mark.parametrize("finish", ["SAFETY", "MAX_TOKENS", "RECITATION", "PROHIBITED_CONTENT"])
async def test_extract_bad_finish(finish):
    c = client_with(response=resp(parsed=output(), finish=finish))
    with pytest.raises(ExtractionFailed):
        await g.GeminiMemoryExtractor("k", client=c).extract(inp_with(mk_item("x"), mk_item("y")))


async def test_extract_empty_and_invalid():
    for r in (resp(), resp(text="not json")):
        with pytest.raises(ExtractionFailed):
            await g.GeminiMemoryExtractor("k", client=client_with(response=r)).extract(
                inp_with(mk_item("x"), mk_item("y")))


async def test_missing_key():
    inp = inp_with(mk_item("x"), mk_item("y"))
    with pytest.raises(ExtractionFailed, match="GEMINI_API_KEY is not set"):
        await g.GeminiMemoryExtractor(None).extract(inp)
    with pytest.raises(DigestFailed, match="GEMINI_API_KEY is not set"):
        await g.GeminiDigestWriter(None).fold("", [], 100)


async def test_api_and_connection_errors():
    inp = inp_with(mk_item("x"), mk_item("y"))
    api = genai_errors.APIError(429, {"error": {"message": "slow down", "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(ExtractionFailed):
        await g.GeminiMemoryExtractor("k", client=client_with(exc=api)).extract(inp)
    with pytest.raises(DigestFailed):
        await g.GeminiDigestWriter("k", client=client_with(exc=api)).fold("", [], 100)
    with pytest.raises(ExtractionFailed):
        await g.GeminiMemoryExtractor("k", client=client_with(exc=httpx.ConnectError("x"))).extract(inp)


async def test_digest_text_stripped():
    c = client_with(response=resp(text="  summary \n"))
    assert await g.GeminiDigestWriter("k", client=c).fold("old", [mk_item("a")], 100) == "summary"
    assert c.aio.models.kwargs["config"].response_mime_type is None
    with pytest.raises(DigestFailed):
        await g.GeminiDigestWriter("k", client=client_with(response=resp(text=""))).fold("", [], 100)


def test_construct_without_key():
    g.GeminiMemoryExtractor(None)
    g.GeminiDigestWriter(None)


def test_container_picks_gemini():
    s = Settings(api_keys="k=t", llm_provider="gemini", gemini_api_key="x", embed_enabled=False)
    c = build_container(s)
    assert isinstance(c.extract.extractor, g.GeminiMemoryExtractor)
