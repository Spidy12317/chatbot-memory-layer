"""Answer generation for the terminal chat. Separate from the memory layer (which is retrieval-only)."""
from __future__ import annotations


def render_context(pack) -> str:
    parts = []
    if pack.digest:
        parts.append(f"Topic summary:\n{pack.digest}")
    if pack.episodes:
        lines = []
        for s in pack.episodes:
            slots = s.item.slots or {}
            known = {k: v for k, v in slots.items() if v not in (None, "")}
            unknown = [k for k, v in slots.items() if v in (None, "")]
            lines.append(f"- {s.item.text}\n    known: {known or 'nothing'}\n    not yet known: {unknown or 'none'}")
        parts.append("Active episodes:\n" + "\n".join(lines))
    if pack.items:
        head = "Memories" + (" (background, may not be relevant)" if pack.fallback else "")
        parts.append(head + ":\n" + "\n".join(f"- [{s.item.type.value}] {s.item.text}" for s in pack.items))
    return "\n\n".join(parts) or "(nothing remembered yet)"


def system_prompt(pack) -> str:
    return ("You are a helpful assistant. Here is what you remember from earlier sessions of this topic.\n\n"
            + render_context(pack)
            + "\n\nUse this when relevant. Do not invent details marked 'not yet known'; ask the user for them instead.")


def history(pack, message: str) -> list[dict]:
    msgs = [{"role": t.role.value, "content": t.content} for t in pack.recent_turns]
    msgs.append({"role": "user", "content": message})
    return msgs


class EchoResponder:
    name = "echo"

    async def reply(self, pack, message: str) -> str:
        n = len(pack.episodes) + len(pack.items)
        return f"(echo) I retrieved {n} memories ({len(pack.episodes)} episodes) for your message."


class GeminiResponder:
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def reply(self, pack, message: str) -> str:
        from google.genai import types
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in history(pack, message)]
        resp = await self.client.aio.models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt(pack)))
        return resp.text or "(empty response)"


class ClaudeResponder:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic
        self.client = anthropic.AsyncAnthropic()
        self.model = model

    async def reply(self, pack, message: str) -> str:
        resp = await self.client.messages.create(
            model=self.model, max_tokens=16000, system=system_prompt(pack),
            messages=history(pack, message), output_config={"effort": "low"})
        if resp.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"response stopped: {resp.stop_reason}")
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def pick_responder(settings, choice: str = "auto"):
    """Returns (responder, note)."""
    if choice == "auto":
        choice = settings.llm_provider
    if choice == "gemini":
        if not settings.gemini_api_key:
            return EchoResponder(), "GEMINI_API_KEY missing, using echo responder"
        return GeminiResponder(settings.gemini_api_key, settings.gemini_model), ""
    if choice == "claude":
        import os
        try:
            return ClaudeResponder(), ""
        except Exception as e:
            return EchoResponder(), f"claude unavailable ({e}), using echo responder"
    return EchoResponder(), ""
