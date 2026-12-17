from __future__ import annotations

from typing import Any

import anthropic
import pydantic

from app.adapters.gateways.llm_common import (  # noqa: F401
    DIGEST_SYSTEM_TMPL, EXTRACT_SYSTEM, _Entity, _Episode, _Item, _Output, _Slot, build_digest_message,
    build_user_message, convert_output,
)
from app.domain.entities import Extraction, ExtractionInput, MemoryItem
from app.domain.errors import DigestFailed, ExtractionFailed

EXTRACTOR_VERSION = "claude-extract-v1"


class _LazyClient:
    def __init__(self, client: Any = None) -> None:
        self._client = client

    def get(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic()
        return self._client


class ClaudeMemoryExtractor:
    def __init__(self, model: str = "claude-opus-5-5", client: Any = None) -> None:
        self.model = model
        self._lazy = _LazyClient(client)

    async def extract(self, inp: ExtractionInput) -> Extraction:
        content, ids = build_user_message(inp)
        try:
            resp = await self._lazy.get().messages.parse(
                model=self.model,
                max_tokens=16000,
                system=EXTRACT_SYSTEM,
                messages=[{"role": "user", "content": content}],
                output_format=_Output,
                output_config={"effort": "low"},
            )
            if resp.stop_reason in ("refusal", "max_tokens"):
                raise ExtractionFailed(f"extraction stopped: {resp.stop_reason}")
            out = resp.parsed_output
            if out is None:
                raise ExtractionFailed("no parsed output")
            return convert_output(out, ids)
        except ExtractionFailed:
            raise
        except anthropic.RateLimitError as e:
            raise ExtractionFailed(f"rate limited: {e}") from e
        except anthropic.APIStatusError as e:
            raise ExtractionFailed(f"API error {e.status_code}: {e}") from e
        except anthropic.APIConnectionError as e:
            raise ExtractionFailed(f"connection error: {e}") from e
        except pydantic.ValidationError as e:
            raise ExtractionFailed(f"invalid output: {e}") from e


class ClaudeDigestWriter:
    def __init__(self, model: str = "claude-opus-5-5", client: Any = None) -> None:
        self.model = model
        self._lazy = _LazyClient(client)

    async def fold(self, current: str, changed: list[MemoryItem], max_tokens: int) -> str:
        try:
            resp = await self._lazy.get().messages.create(
                model=self.model,
                max_tokens=max(1024, max_tokens * 2),
                system=DIGEST_SYSTEM_TMPL.format(max_tokens=max_tokens),
                messages=[{"role": "user", "content": build_digest_message(current, changed)}],
            )
        except anthropic.RateLimitError as e:
            raise DigestFailed(f"rate limited: {e}") from e
        except anthropic.APIStatusError as e:
            raise DigestFailed(f"API error {e.status_code}: {e}") from e
        except anthropic.APIConnectionError as e:
            raise DigestFailed(f"connection error: {e}") from e
        if resp.stop_reason in ("refusal", "max_tokens"):
            raise DigestFailed(f"digest stopped: {resp.stop_reason}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        if not text:
            raise DigestFailed("empty digest")
        return text
