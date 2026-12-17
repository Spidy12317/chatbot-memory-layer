from __future__ import annotations

import asyncio
import logging

from app.adapters.gateways.cache import TtlLruCache
from app.domain.errors import EmbedderUnavailable

log = logging.getLogger(__name__)


class NullEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbedderUnavailable("embedding is disabled")

    def healthy(self) -> bool:
        return False


class FastEmbedEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_cache_size: int = 1000,
        query_cache_ttl: float = 600,
    ) -> None:
        self.model_name = model_name
        self.error: str | None = None
        self._model = None
        self._cache = TtlLruCache(max_entries=query_cache_size, default_ttl=query_cache_ttl)
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=model_name)
        except Exception as e:  # any failure -> unavailable
            self.error = f"{type(e).__name__}: {e}"
            self._model = None
            log.warning("embedder unavailable: %s", self.error)

    def healthy(self) -> bool:
        return self._model is not None

    def _run(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._model.embed(texts)]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            raise EmbedderUnavailable(self.error or "embedder not loaded")
        if not texts:
            return []
        single = len(texts) == 1
        if single:
            hit = self._cache.get(texts[0])
            if hit is not None:
                return [list(hit)]
        try:
            out = await asyncio.to_thread(self._run, texts)
        except Exception as e:
            raise EmbedderUnavailable(f"embedding failed: {e}") from e
        if single:
            self._cache.set(texts[0], out[0])
        return out
