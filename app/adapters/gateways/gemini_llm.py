from __future__ import annotations

from typing import Any

import httpx
import pydantic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.adapters.gateways.llm_common import (
    DIGEST_SYSTEM_TMPL, EXTRACT_SYSTEM, _Output, build_digest_message, build_user_message, convert_output,
)
from app.domain.entities import Extraction, ExtractionInput, MemoryItem
from app.domain.errors import DigestFailed, ExtractionFailed

GEMINI_EXTRACTOR_VERSION = "gemini-extract-v1"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_BAD_FINISH = {"SAFETY", "RECITATION", "MAX_TOKENS", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
_NO_KEY = "GEMINI_API_KEY is not set"


class _LazyClient:
    def __init__(self, api_key: str | None, client: Any = None) -> None:
        self._api_key = api_key
        self._client = client

    def get(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise _MissingKey(_NO_KEY)
            self._client = genai.Client(api_key=self._api_key)
        return self._client


class _MissingKey(Exception):
    pass


def _finish_problem(resp: Any) -> str | None:
    for cand in getattr(resp, "candidates", None) or []:
        fr = getattr(cand, "finish_reason", None)
        name = getattr(fr, "name", fr)
        if name is not None and str(name) in _BAD_FINISH:
            return str(name)
    return None


_TRANSPORT_ERRORS = (httpx.TransportError, ConnectionError, TimeoutError)


class GeminiMemoryExtractor:
    def __init__(self, api_key: str | None, model: str = DEFAULT_GEMINI_MODEL, client: Any = None) -> None:
        self.model = model
        self._lazy = _LazyClient(api_key, client)

    async def extract(self, inp: ExtractionInput) -> Extraction:
        content, ids = build_user_message(inp)
        try:
            client = self._lazy.get()
            resp = await client.aio.models.generate_content(
                model=self.model,
                contents=content,
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACT_SYSTEM,
                    response_mime_type="application/json",
                    response_schema=_Output,
                ),
            )
            bad = _finish_problem(resp)
            if bad:
                raise ExtractionFailed(f"extraction stopped: {bad}")
            out = getattr(resp, "parsed", None)
            if not isinstance(out, _Output):
                text = (getattr(resp, "text", None) or "").strip()
                if not text:
                    raise ExtractionFailed("empty response")
                out = _Output.model_validate_json(text)
            return convert_output(out, ids)
        except ExtractionFailed:
            raise
        except _MissingKey as e:
            raise ExtractionFailed(str(e)) from e
        except genai_errors.APIError as e:
            raise ExtractionFailed(f"API error {getattr(e, 'code', '?')}: {e}") from e
        except _TRANSPORT_ERRORS as e:
            raise ExtractionFailed(f"connection error: {e}") from e
        except pydantic.ValidationError as e:
            raise ExtractionFailed(f"invalid output: {e}") from e


class GeminiDigestWriter:
    def __init__(self, api_key: str | None, model: str = DEFAULT_GEMINI_MODEL, client: Any = None) -> None:
        self.model = model
        self._lazy = _LazyClient(api_key, client)

    async def fold(self, current: str, changed: list[MemoryItem], max_tokens: int) -> str:
        try:
            client = self._lazy.get()
            resp = await client.aio.models.generate_content(
                model=self.model,
                contents=build_digest_message(current, changed),
                config=types.GenerateContentConfig(
                    system_instruction=DIGEST_SYSTEM_TMPL.format(max_tokens=max_tokens),
                ),
            )
        except _MissingKey as e:
            raise DigestFailed(str(e)) from e
        except genai_errors.APIError as e:
            raise DigestFailed(f"API error {getattr(e, 'code', '?')}: {e}") from e
        except _TRANSPORT_ERRORS as e:
            raise DigestFailed(f"connection error: {e}") from e
        bad = _finish_problem(resp)
        if bad:
            raise DigestFailed(f"digest stopped: {bad}")
        text = (getattr(resp, "text", None) or "").strip()
        if not text:
            raise DigestFailed("empty digest")
        return text
