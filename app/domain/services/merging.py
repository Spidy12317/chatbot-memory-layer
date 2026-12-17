from __future__ import annotations

from datetime import datetime
from uuid import UUID

from app.domain.entities import (
    ChangeSet, Entity, Extraction, ItemStatus, MemoryItem, MemoryType, Session, Turn,
    new_id, normalize_name,
)
from app.domain.services import importance


def _uuid(s: str | None) -> UUID | None:
    if not s:
        return None
    try:
        return UUID(str(s))
    except ValueError:
        return None


class MemoryMerger:
    def __init__(self, extractor_version: str):
        self.extractor_version = extractor_version

    def merge(
        self,
        extraction: Extraction,
        session: Session,
        user_id: str,
        turns: list[Turn],
        existing_items: list[MemoryItem],
        episodes: list[MemoryItem],
        entities: list[Entity],
        now: datetime,
    ) -> ChangeSet:
        cs = ChangeSet()
        seq_to_id = {t.seq: t.id for t in turns}
        items_by_id = {i.id: i for i in existing_items}
        eps_by_id = {e.id: e for e in episodes}
        topic_id = session.topic_id
        updated: dict[UUID, MemoryItem] = {}

        # entities
        by_norm: dict[str, Entity] = {}
        for e in entities:
            by_norm[e.normalized] = e
            for a in e.aliases:
                by_norm.setdefault(normalize_name(a), e)
        touched_ents: dict[UUID, Entity] = {}
        new_ents: dict[UUID, Entity] = {}

        def resolve_entity(name: str, kind: str = "thing", aliases: list[str] | None = None) -> Entity:
            norm = normalize_name(name)
            ent = by_norm.get(norm)
            aliases = aliases or []
            if ent is None:
                ent = Entity(new_id(), topic_id, name, norm, kind, [], session.ordinal)
                new_ents[ent.id] = ent
                by_norm[norm] = ent
            else:
                ent.last_seen_ordinal = session.ordinal
                if ent.id not in new_ents:
                    touched_ents[ent.id] = ent
            for a in aliases:
                na = normalize_name(a)
                if na and na != ent.normalized and a not in ent.aliases:
                    ent.aliases.append(a)
                    by_norm.setdefault(na, ent)
            return ent

        for xe in extraction.entities:
            resolve_entity(xe.name, xe.kind, xe.aliases)

        def sources(item_id: UUID, seqs: list[int]) -> None:
            for s in seqs:
                tid = seq_to_id.get(s)
                if tid is not None and (item_id, tid) not in cs.item_sources:
                    cs.item_sources.append((item_id, tid))

        def make_item(type_: MemoryType, text: str, imp: float, mentions: int = 1, **kw) -> MemoryItem:
            return MemoryItem(
                id=new_id(), topic_id=topic_id, user_id=user_id, session_id=session.id,
                session_ordinal=session.ordinal, type=type_, text=text, slots=kw.get("slots"),
                status=ItemStatus.active, superseded_by=None, importance=imp,
                mention_count=mentions, last_seen_ordinal=session.ordinal, embedding=None,
                extractor_version=self.extractor_version, created_at=now, updated_at=now,
                activity=kw.get("activity"),
            )

        for xi in extraction.items:
            same = items_by_id.get(_uuid(xi.same_as)) if xi.same_as else None
            upd = items_by_id.get(_uuid(xi.updates)) if xi.updates else None
            if same is not None:
                same.mention_count += 1
                same.last_seen_ordinal = session.ordinal
                same.updated_at = now
                same.importance = max(
                    same.importance,
                    importance.score(xi.rating, same.type, same.mention_count, xi.cues),
                )
                updated[same.id] = same
                sources(same.id, xi.source_turn_seqs)
                target = same
            else:
                imp = importance.score(xi.rating, xi.type, 1, xi.cues)
                target = make_item(xi.type, xi.text, imp)
                cs.new_items.append(target)
                sources(target.id, xi.source_turn_seqs)
                if upd is not None:
                    upd.status = ItemStatus.superseded
                    upd.superseded_by = target.id
                    upd.updated_at = now
                    updated[upd.id] = upd
            for name in xi.entity_names:
                ent = resolve_entity(name)
                link = (target.id, ent.id)
                if link not in cs.item_entity_links:
                    cs.item_entity_links.append(link)

        for ep in extraction.episodes:
            existing = eps_by_id.get(_uuid(ep.existing_id)) if ep.existing_id else None
            if existing is not None:
                slots = dict(existing.slots or {})
                for k, v in ep.slots.items():
                    if v is not None or k not in slots:
                        slots[k] = v
                existing.slots = slots
                if ep.activity and not existing.activity:
                    existing.activity = ep.activity
                if ep.done:
                    existing.status = ItemStatus.done
                existing.last_seen_ordinal = session.ordinal
                existing.updated_at = now
                existing.text = existing.render_episode_text()
                updated[existing.id] = existing
                sources(existing.id, ep.source_turn_seqs)
            else:
                item = make_item(
                    MemoryType.episode, "", importance.score(5, MemoryType.episode, 1, []),
                    slots=dict(ep.slots), activity=ep.activity,
                )
                if ep.done:
                    item.status = ItemStatus.done
                item.text = item.render_episode_text()
                cs.new_items.append(item)
                sources(item.id, ep.source_turn_seqs)

        cs.updated_items = list(updated.values())
        cs.new_entities = list(new_ents.values())
        cs.updated_entities = list(touched_ents.values())
        if turns:
            cs.session_markers[session.id] = max(t.seq for t in turns)
        return cs
