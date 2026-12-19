"""An OpenAI text model for a voice made of parts (``voice.ChatModel``).

Install with ``pip install "voice-addon[openai]"``; the key is passed in or read from
``OPENAI_API_KEY``. Chat Completions, streamed: text as it comes, tool calls once each
is whole.
"""

from __future__ import annotations

import json
import os
from typing import Any

from voice_addon.openai_realtime import OpenAI, _openai
from voice_addon.voice import ToolCall, ToolSpec

DEFAULT_CHAT_MODEL = "gpt-5.4-mini"


class OpenAIChat:
    """- ``api_key``: without it, ``OPENAI_API_KEY``.
    - ``model``: a fast text model (default ``gpt-5.4-mini``).
    - ``reasoning``: the reasoning effort, such as ``"none"`` (default) or ``"low"``;
      ``None`` for the model's own.
    - ``base_url``: another server that speaks the same API.
    """

    name = "openai"
    key_variables = OpenAI.key_variables

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        reasoning: str | None = "none",
        base_url: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("No OpenAI API key: pass api_key, or set OPENAI_API_KEY.")
        self.model = model or DEFAULT_CHAT_MODEL
        self.reasoning = reasoning
        self.base_url = base_url
        self._client = None

    available = staticmethod(OpenAI.available)

    def _get_client(self):
        if self._client is None:
            self._client = _openai().AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def reply(self, instructions: str, messages: list[dict[str, Any]], tools: list[ToolSpec]):
        options: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages(instructions, messages),
            "stream": True,
        }
        if tools:
            options["tools"] = chat_tools(tools)
        if self.reasoning:
            options["reasoning_effort"] = self.reasoning
        stream = await self._get_client().chat.completions.create(**options)
        calls = _Calls()
        async for chunk in stream:
            for choice in chunk.choices or []:
                delta = choice.delta
                if delta is None:
                    continue
                if delta.content:
                    yield {"type": "text", "text": delta.content}
                calls.add(delta)
        for call in calls.done():
            yield {"type": "tool_call", "call": call}


def chat_messages(instructions: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our messages in Chat Completions form."""
    out: list[dict[str, Any]] = [{"role": "system", "content": instructions}]
    for message in messages:
        role = message["role"]
        if role == "user":
            out.append({"role": "user", "content": message["text"]})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.get("text") or None}
            if message.get("calls"):
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.args)},
                    }
                    for call in message["calls"]
                ]
            out.append(entry)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": message["call"].id,
                    "content": json.dumps(message["result"]),
                }
            )
    return out


def chat_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


class _Calls:
    """Tool calls put together from their streamed pieces."""

    def __init__(self) -> None:
        self.parts: dict[int, dict[str, str]] = {}

    def add(self, delta: Any) -> None:
        for piece in getattr(delta, "tool_calls", None) or []:
            part = self.parts.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
            if piece.id:
                part["id"] = piece.id
            function = getattr(piece, "function", None)
            if function is not None:
                part["name"] += function.name or ""
                part["arguments"] += function.arguments or ""

    def done(self) -> list[ToolCall]:
        calls = []
        for index in sorted(self.parts):
            part = self.parts[index]
            try:
                args = json.loads(part["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=part["id"] or f"call-{index}", name=part["name"], args=args))
        return calls
