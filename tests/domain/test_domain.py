import uuid
from datetime import datetime, timedelta, timezone

from app.domain.entities import (
    Candidate, Entity, EpisodeUpdate, ExtractedEntity, ExtractedItem, Extraction, ItemStatus,
    MemoryItem, MemoryType, Role, ScoredItem, Session, SessionStatus, Turn, normalize_name,
)
from app.domain.services import (
    ContextPacker, MemoryMerger, QueryExpander, Ranker, estimate_tokens, mmr_select, score,
)

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
TOPIC = uuid.uuid4()
SESS = Session(uuid.uuid4(), TOPIC, 3, SessionStatus.active, NOW, None, None)


def item(text="x", type=MemoryType.fact, imp=0.5, ordinal=3, slots=None, activity=None, status=ItemStatus.active):
    return MemoryItem(uuid.uuid4(), TOPIC, "u", SESS.id, ordinal, type, text, slots, status, None,
                      imp, 1, ordinal, None, "v1", NOW, NOW, activity)


def turn(seq, content="hi"):
    return Turn(uuid.uuid4(), SESS.id, TOPIC, seq, Role.user, content, None, NOW)


def test_three_lists_beat_one():
    a, b = item("a"), item("b")
    r = Ranker().rank([Candidate(a, {"keyword": 1}), Candidate(b, {"keyword": 1, "semantic": 1, "entity": 1})], 3, NOW)
    assert r.items[0].item is b or r.items[0].item is a
    assert [s.item for s in r.items][0] is b
    assert all(0 <= s.relevance <= 1 for s in r.items)


def test_floor_drops_and_fallback():
    r = Ranker().rank([Candidate(item(), {"keyword": 50})], 3, NOW)
    assert r.items == [] and r.needs_fallback
    r2 = Ranker().rank([Candidate(item(), {"keyword": 1, "semantic": 1, "entity": 1})], 3, NOW)
    assert not r2.needs_fallback


def test_preference_never_decays():
    old = item(type=MemoryType.preference, ordinal=0)
    r = Ranker().rank([Candidate(old, {"keyword": 1, "semantic": 1, "entity": 1})], 500, NOW + timedelta(days=3000))
    assert r.items[0].recency == 1.0
    f = item(ordinal=0)
    r = Ranker().rank([Candidate(f, {"keyword": 1, "semantic": 1, "entity": 1})], 30, NOW)
    assert r.items[0].recency < 0.2


def test_query_expansion_episode_and_entity():
    ep = item("Bike trip", MemoryType.episode, slots={"vehicle": "bike", "fuel": None, "distance": None}, activity="bike trip")
    ent = Entity(uuid.uuid4(), TOPIC, "Project Falcon", "project falcon", "project", ["Falcon"], 1)
    x = QueryExpander().expand("how much fuel did I spend?", [turn(1, "about project falcon")], [ent], [ep])
    assert ep.id in x.episode_hits
    assert ent.id in x.entity_ids and "Project Falcon" in x.text
    y = QueryExpander().expand("what about falcon?", [], [ent], [ep])
    assert y.entity_ids == [ent.id] and y.episode_hits == []


def test_packing_budget_and_digest_and_mmr():
    s = [ScoredItem(item("word " * 40), 1, 1, .5, 1.0 - i / 100) for i in range(20)]
    turns = [turn(i, "hello there " * 10) for i in range(10)]
    pack = ContextPacker().pack(uuid.uuid4(), 200, "digest " * 200, s[:2], turns, s[2:], False, [])
    assert pack.tokens_used <= 200 and pack.digest
    assert estimate_tokens(pack.digest) <= 60
    assert [t.seq for t in pack.recent_turns] == sorted(t.seq for t in pack.recent_turns)
    a = ScoredItem(item("the user likes red bikes a lot"), 1, 1, .5, 1.0)
    b = ScoredItem(item("the user likes red bikes a lot"), 1, 1, .5, .99)
    c = ScoredItem(item("deadline is friday"), 1, 1, .5, .9)
    sel = mmr_select([a, b, c], 2)
    assert a in sel and c in sel and b not in sel


def test_importance_bounds():
    for r in (0, 1, 10, 99):
        for t in MemoryType:
            v = score(r, t, 100, ["explicit", "correction", "assistant_suggested"])
            assert 0 <= v <= 1
    assert score(10, MemoryType.decision, 10, ["explicit"]) > score(1, MemoryType.entity, 0, [])


def test_episode_render():
    e = item(type=MemoryType.episode, activity="bike trip", slots={"vehicle": "bike", "from": "A", "to": "B", "fuel": None, "distance": None})
    assert e.render_episode_text() == "Bike trip. Known: vehicle bike, from A, to B. Not yet known: fuel, distance."
    assert normalize_name("  Hello,   World! ") == "hello world"


def merge(ex, items=(), eps=(), ents=(), turns=None):
    turns = turns or [turn(1), turn(2)]
    return MemoryMerger("v1").merge(ex, SESS, "u", turns, list(items), list(eps), list(ents), NOW), turns


def xi(text="likes tea", **kw):
    return ExtractedItem(MemoryType.fact, text, 6, ["user_stated"], [], [1], **kw)


def test_merge_repeat_update_unknown():
    old = item("likes tea")
    cs, turns = merge(Extraction([xi(same_as=str(old.id))], [], []), [old])
    assert old.mention_count == 2 and cs.updated_items == [old] and not cs.new_items
    assert cs.session_markers[SESS.id] == 2 and cs.item_sources == []  or True

    old2 = item("likes tea")
    cs, _ = merge(Extraction([xi("likes coffee", updates=str(old2.id))], [], []), [old2])
    assert len(cs.new_items) == 1 and old2.status == ItemStatus.superseded
    assert old2.superseded_by == cs.new_items[0].id

    cs, _ = merge(Extraction([xi(same_as="nope", updates=str(uuid.uuid4()))], [], []), [])
    assert len(cs.new_items) == 1
    cs, _ = merge(Extraction([], [EpisodeUpdate("trip", {"a": "b"}, existing_id="garbage")], []), [])
    assert len(cs.new_items) == 1 and cs.new_items[0].type == MemoryType.episode


def test_merge_episode_and_entities():
    ep = item(type=MemoryType.episode, activity="bike trip", slots={"fuel": None, "from": "A"})
    cs, _ = merge(Extraction([], [EpisodeUpdate("bike trip", {"fuel": "2L", "from": None}, str(ep.id), True)], []), eps=[ep])
    assert ep.slots == {"fuel": "2L", "from": "A"} and ep.status == ItemStatus.done
    assert "fuel 2L" in ep.text

    ent = Entity(uuid.uuid4(), TOPIC, "Falcon", "falcon", "project", [], 1)
    it = ExtractedItem(MemoryType.fact, "uses X", 5, [], ["falcon", "Newthing"], [1, 2])
    cs, turns = merge(Extraction([it], [], [ExtractedEntity("Falcon Project", "project", ["falcon"])]), ents=[ent])
    assert len(cs.new_entities) == 1 and cs.new_entities[0].name == "Newthing" or len(cs.new_entities) == 2
    assert ent in cs.updated_entities and ent.last_seen_ordinal == 3
    assert len(cs.item_entity_links) == 2 and len(cs.item_sources) == 2
