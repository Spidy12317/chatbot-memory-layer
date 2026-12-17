from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.domain.entities import (
    EpisodeUpdate, ExtractedEntity, ExtractedItem, Extraction, ExtractionInput, MemoryItem, MemoryType,
)

_ITEM_TYPES = tuple(t.value for t in MemoryType if t is not MemoryType.episode)


class _Item(BaseModel):
    type: Literal["fact", "decision", "preference", "open_question", "entity"]
    text: str
    rating: int
    cues: list[Literal["explicit", "correction", "user_stated", "assistant_suggested"]]
    entity_names: list[str]
    source_turn_seqs: list[int]
    same_as: str | None
    updates: str | None


class _Slot(BaseModel):
    name: str
    value: str | None


class _Episode(BaseModel):
    activity: str
    slots: list[_Slot]
    existing_id: str | None
    done: bool
    source_turn_seqs: list[int]


class _Entity(BaseModel):
    name: str
    kind: str
    aliases: list[str]


class _Output(BaseModel):
    items: list[_Item]
    episodes: list[_Episode]
    entities: list[_Entity]


EXTRACT_SYSTEM = """You extract durable memory from a conversation between a user and an assistant, for one topic.

Memory types for `items`:
- fact: a stable statement about the user, their situation or the world that was established.
- decision: something the user decided or committed to.
- preference: something the user likes, dislikes or wants done a certain way.
- open_question: an unresolved question or pending to-do that matters later.
- entity: a notable person, place, product or thing worth remembering on its own.
Entities (`entities`) are named things (people, places, organisations, products) with a kind and aliases.

Episodes (`episodes`) are ongoing activities, for example a bike trip from A to B. List what is known as slots with a value, and ALWAYS list the details the user is likely to ask about later as slots with a null value (for a bike trip: fuel used, distance covered, duration, cost). Fill a null slot when the conversation supplies it. Set done=true when the activity is finished.

Rating (1-10): 1-3 trivia, 4-6 useful context, 7-8 important, 9-10 critical or something the user stressed.
Cues, per item, from: explicit (the user asked to remember it), correction (the user corrected earlier information), user_stated (said by the user), assistant_suggested (only the assistant proposed it).

Rules:
- Extract only what the new turns support; do not repeat existing memory unchanged.
- `same_as` marks an item that restates an existing item; `updates` marks an item that replaces or corrects an existing item; `existing_id` marks an episode update to an existing episode. Each must be exactly one of the short ids given (m1, e1, ...) or null. Never invent ids.
- source_turn_seqs lists the [seq] numbers of the supporting turns.
- Return empty lists when there is nothing worth keeping."""

DIGEST_SYSTEM_TMPL = """You maintain a concise running summary of a topic. Keep decisions, preferences, active episodes (with their missing details) and open questions; drop superseded facts. Stay under about {max_tokens} tokens. Return only the summary text."""


def _short_map(prefix: str, items: list[MemoryItem]) -> dict[str, MemoryItem]:
    return {f"{prefix}{i}": it for i, it in enumerate(items, 1)}


def build_user_message(inp: ExtractionInput) -> tuple[str, dict[str, str]]:
    ids: dict[str, str] = {}
    lines: list[str] = ["Existing active items:"]
    items = _short_map("m", inp.active_items)
    for sid, it in items.items():
        ids[sid] = str(it.id)
        lines.append(f"{sid} [{it.type.value}] {it.text}")
    if not items:
        lines.append("(none)")
    lines.append("")
    lines.append("Existing episodes:")
    eps = _short_map("e", inp.episodes)
    for sid, it in eps.items():
        ids[sid] = str(it.id)
        lines.append(f"{sid} {it.render_episode_text()}")
    if not eps:
        lines.append("(none)")
    lines.append("")
    lines.append("Existing entities:")
    if inp.entities:
        for e in inp.entities:
            lines.append(f"- {e.name} ({e.kind})")
    else:
        lines.append("(none)")
    lines.append("")
    lines.append("New turns:")
    for t in inp.turns:
        lines.append(f"[{t.seq}] {t.role.value}: {t.content}")
    return "\n".join(lines), ids


def convert_output(out: _Output, ids: dict[str, str]) -> Extraction:
    items = [
        ExtractedItem(
            type=MemoryType(i.type),
            text=i.text,
            rating=max(1, min(10, i.rating)),
            cues=list(i.cues),
            entity_names=list(i.entity_names),
            source_turn_seqs=list(i.source_turn_seqs),
            same_as=ids.get(i.same_as) if i.same_as else None,
            updates=ids.get(i.updates) if i.updates else None,
        )
        for i in out.items
    ]
    episodes = [
        EpisodeUpdate(
            activity=e.activity,
            slots={s.name: s.value for s in e.slots},
            existing_id=ids.get(e.existing_id) if e.existing_id else None,
            done=e.done,
            source_turn_seqs=list(e.source_turn_seqs),
        )
        for e in out.episodes
    ]
    entities = [ExtractedEntity(name=e.name, kind=e.kind, aliases=list(e.aliases)) for e in out.entities]
    return Extraction(items=items, episodes=episodes, entities=entities)


def build_digest_message(current: str, changed: list[MemoryItem]) -> str:
    lines = ["Current digest:", current.strip() or "(empty)", "", "Changed items:"]
    for it in changed:
        text = it.render_episode_text() if it.type is MemoryType.episode else it.text
        lines.append(f"- [{it.type.value}/{it.status.value}] {text}")
    return "\n".join(lines)
