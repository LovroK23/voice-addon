"""A tiny ACP agent for tests. Run as a subprocess over stdio.

What it does with a prompt:
- "ask ..."  asks the client for permission, then reports what was chosen
- "slow ..." starts a tool call and waits until cancelled
- "boom"     raises an error
- "login?"   says which login method the client chose ("none" if it did not)
- anything else: replies "done: <prompt>"
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from acp import PROTOCOL_VERSION, Agent, InitializeResponse, NewSessionResponse, run_agent
from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    AuthenticateResponse,
    AuthMethodAgent,
    Implementation,
    PermissionOption,
    PromptResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)


class FakeAgent(Agent):
    _conn: Client

    def __init__(self) -> None:
        self._cancelled: dict[str, asyncio.Event] = {}
        self._login = "none"

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            auth_methods=[AuthMethodAgent(id="api-key", name="API key")],
            agent_info=Implementation(name="fake-agent", title="Fake Agent", version="1"),
        )

    async def authenticate(self, method_id: str, **kwargs: Any) -> AuthenticateResponse:
        self._login = method_id
        return AuthenticateResponse()

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        return NewSessionResponse(session_id=uuid4().hex)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        self._cancelled.setdefault(session_id, asyncio.Event()).set()

    async def _say(self, session_id: str, text: str) -> None:
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text=text),
            ),
        )

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        words = " ".join(getattr(b, "text", "") for b in prompt).strip()
        cancelled = self._cancelled[session_id] = asyncio.Event()

        if words.startswith("boom"):
            raise RuntimeError("boom")

        if words == "login?":
            await self._say(session_id, f"login: {self._login}")
            return PromptResponse(stop_reason="end_turn")

        if "slow" in words.lower():
            await self._conn.session_update(
                session_id=session_id,
                update=ToolCallStart(
                    session_update="tool_call", tool_call_id="t1", title="Working slowly"
                ),
            )
            # The step gets its real name once the agent knows it, as Claude Code does.
            await self._conn.session_update(
                session_id=session_id,
                update=ToolCallProgress(
                    session_update="tool_call_update", tool_call_id="t1", title="grep -rn TODO"
                ),
            )
            await self._conn.session_update(  # an update without a title is no new step
                session_id=session_id,
                update=ToolCallProgress(
                    session_update="tool_call_update", tool_call_id="t1", status="in_progress"
                ),
            )
            await cancelled.wait()
            return PromptResponse(stop_reason="cancelled")

        if words.startswith("ask"):
            response = await self._conn.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(tool_call_id="t2", title="Delete the old branch?"),
                options=[
                    PermissionOption(option_id="yes", name="Allow", kind="allow_once"),
                    PermissionOption(option_id="no", name="Reject", kind="reject_once"),
                ],
            )
            outcome = response.outcome
            chosen = getattr(outcome, "option_id", None) or outcome.outcome
            await self._say(session_id, f"chose: {chosen}")
            return PromptResponse(stop_reason="end_turn")

        await self._say(session_id, "done: ")
        await self._say(session_id, words)
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(run_agent(FakeAgent()))
