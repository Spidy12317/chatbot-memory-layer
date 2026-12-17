"""Shared in-memory "database": plain dictionaries plus per-topic search indexes."""
from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from uuid import UUID

import numpy as np

from app.domain.entities import (
    Digest, Entity, MemoryItem, RetrievalRecord, Session, Topic, Turn,
)

_STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being "
    "it its this that these those i you he she we they me my your our their him her them "
    "do does did have has had will would can could should may might am not no so than then "
    "there here what which who whom how when where why about into over under up down out".split()
)
_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for w in _TOKEN_RE.findall((text or "").lower()):
        if len(w) < 2 or w in _STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


def copy_item(item: MemoryItem) -> MemoryItem:
    return replace(item, slots=dict(item.slots) if item.slots is not None else None)


def copy_entity(e: Entity) -> Entity:
    return replace(e, aliases=list(e.aliases))


class TopicIndex:
    """Inverted index (BM25) plus a lazily rebuilt embedding matrix for one topic."""

    K1 = 1.2
    B = 0.75

    def __init__(self) -> None:
        self.postings: dict[str, dict[UUID, int]] = defaultdict(dict)
        self.doc_len: dict[UUID, int] = {}
        self.dirty = True
        self._ids: list[UUID] = []
        self._matrix: np.ndarray | None = None

    def remove(self, item_id: UUID) -> None:
        if item_id not in self.doc_len:
            return
        del self.doc_len[item_id]
        for term in [t for t, p in self.postings.items() if item_id in p]:
            del self.postings[term][item_id]
            if not self.postings[term]:
                del self.postings[term]

    def add(self, item: MemoryItem) -> None:
        self.remove(item.id)
        toks = tokenize(item.text)
        self.doc_len[item.id] = len(toks)
        for t in toks:
            self.postings[t][item.id] = self.postings[t].get(item.id, 0) + 1

    def bm25(self, terms: list[str]) -> dict[UUID, float]:
        n = len(self.doc_len)
        if n == 0:
            return {}
        avg = (sum(self.doc_len.values()) / n) or 1.0
        scores: dict[UUID, float] = defaultdict(float)
        for term in set(terms):
            post = self.postings.get(term)
            if not post:
                continue
            idf = math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for iid, tf in post.items():
                dl = self.doc_len[iid]
                scores[iid] += idf * tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * dl / avg))
        return scores

    def matrix(self, items: dict[UUID, MemoryItem], topic_item_ids: set[UUID]) -> tuple[list[UUID], np.ndarray | None]:
        if self.dirty:
            ids: list[UUID] = []
            rows: list[list[float]] = []
            dim = None
            for iid in topic_item_ids:
                it = items.get(iid)
                if it is None or it.embedding is None or it.status.value != "active":
                    continue
                if dim is None:
                    dim = len(it.embedding)
                if len(it.embedding) != dim:
                    continue
                ids.append(iid)
                rows.append(it.embedding)
            if rows:
                m = np.asarray(rows, dtype=np.float32)
                norms = np.linalg.norm(m, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._matrix = m / norms
            else:
                self._matrix = None
            self._ids = ids
            self.dirty = False
        return self._ids, self._matrix


@dataclass
class InMemoryDatabase:
    topics: dict[UUID, Topic] = field(default_factory=dict)
    sessions: dict[UUID, Session] = field(default_factory=dict)
    turns: dict[UUID, list[Turn]] = field(default_factory=dict)  # per session
    items: dict[UUID, MemoryItem] = field(default_factory=dict)
    topic_items: dict[UUID, set[UUID]] = field(default_factory=lambda: defaultdict(set))
    entities: dict[UUID, Entity] = field(default_factory=dict)
    entity_items: dict[UUID, set[UUID]] = field(default_factory=lambda: defaultdict(set))
    item_entities: dict[UUID, set[UUID]] = field(default_factory=lambda: defaultdict(set))
    item_sources: dict[UUID, set[UUID]] = field(default_factory=lambda: defaultdict(set))
    digests: dict[UUID, Digest] = field(default_factory=dict)
    retrieval_logs: "OrderedDict[UUID, RetrievalRecord]" = field(default_factory=OrderedDict)
    deleted_session_ids: set[UUID] = field(default_factory=set)
    indexes: dict[UUID, TopicIndex] = field(default_factory=lambda: defaultdict(TopicIndex))

    def remove_item(self, item_id: UUID) -> None:
        item = self.items.pop(item_id, None)
        if item is None:
            return
        self.topic_items[item.topic_id].discard(item_id)
        self.indexes[item.topic_id].remove(item_id)
        self.indexes[item.topic_id].dirty = True
        for eid in self.item_entities.pop(item_id, set()):
            self.entity_items[eid].discard(item_id)
        self.item_sources.pop(item_id, None)
