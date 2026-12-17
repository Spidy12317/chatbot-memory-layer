"""Offline stand-ins for the LLM extractor and digest writer (no API key needed)."""
from app.domain.entities import (EpisodeUpdate, ExtractedEntity, ExtractedItem, Extraction, MemoryType)


class ScriptedExtractor:
    """Pattern-based fake extractor: understands the bike-trip demo only."""

    async def extract(self, inp):
        text = " ".join(t.content for t in inp.turns).lower()
        if "bike" in text and not inp.episodes:
            return Extraction(
                items=[
                    ExtractedItem(MemoryType.decision, "User decided to ride the Royal Enfield for the trip", 8,
                                  ["user_stated"], ["Royal Enfield"], [1]),
                    ExtractedItem(MemoryType.preference, "User prefers riding early in the morning", 6,
                                  ["user_stated"], [], [3]),
                    ExtractedItem(MemoryType.fact, "User's helmet is a full-face Studds", 4, [], ["Studds"], [3]),
                ],
                episodes=[EpisodeUpdate("Bike trip", {"vehicle": "Royal Enfield", "from": "Bangalore",
                                                      "to": "Mysore", "fuel": None, "distance": None},
                                        source_turn_seqs=[1])],
                entities=[ExtractedEntity("Royal Enfield", "product", ["RE", "enfield"]),
                          ExtractedEntity("Studds", "product", [])],
            )
        if "honda" in text:
            old = next((i for i in inp.active_items if "royal enfield" in i.text.lower()), None)
            ep = inp.episodes[0] if inp.episodes else None
            return Extraction(
                items=[ExtractedItem(MemoryType.decision, "User switched to a Honda for the trip", 8,
                                     ["user_stated"], ["Honda"], [1],
                                     updates=str(old.id) if old else None)],
                episodes=[EpisodeUpdate("Bike trip", {"vehicle": "Honda"},
                                        existing_id=str(ep.id) if ep else None, source_turn_seqs=[1])],
                entities=[ExtractedEntity("Honda", "product", [])],
            )
        return Extraction([], [], [])


class EchoDigest:
    """Fake digest writer: appends changed memory texts."""

    async def fold(self, current, changed, max_tokens):
        return (current + " " + " ".join(i.text for i in changed)).strip()[: max_tokens * 4]
