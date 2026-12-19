"""Harness connector over ACP (Agent Client Protocol).

voice-addon starts any ACP agent as a subprocess, or talks to one that lives in the
same process (an ``acp.Agent`` object, over an in-memory connection), and gives each
task its own session.

    harness = AcpHarness(["gemini", "--acp"], on_event=print)
    harness = AcpHarness(agent=MyAgent(), on_event=print)  # in-process
    await harness.start()
    task_id = await harness.submit("summarise the open pull requests")
    ...
    await harness.close()

Events passed to ``on_event``, each a dict with ``type`` and ``task``:

- ``progress``: the agent started a step (``text``). The voice layer keeps these
  quiet for now.
- ``question``: the agent needs the user (``text``, ``options``). Call ``answer()``.
- ``result``: the task finished (``text``, ``stop_reason``).
- ``failed``: the task broke (``error``).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import os
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from acp import PROTOCOL_VERSION, Client, RequestError, connect_to_agent
from acp.agent.connection import AgentSideConnection
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

from voice_addon import __version__

Event = dict[str, Any]
Status = Literal["running", "needs_you", "done", "failed", "called_off"]


@dataclass
class Task:
    id: str
    name: str
    status: Status = "running"
    text: str = ""
    stop_reason: str | None = None
    _runner: asyncio.Task | None = field(default=None, repr=False)


@dataclass
class Question:
    """One permission request from the agent, waiting for the user."""

    id: str
    task: str
    text: str
    options: list[PermissionOption]
    _answer: asyncio.Future = field(repr=False)


# Whole replies that clearly mean yes. Anything longer or vaguer is not a yes.
_YES_REPLIES = frozenset(
    {
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "allow", "allow it",
        "go ahead", "do it", "yes please", "yes go ahead", "yeah go ahead", "sure go ahead",
        "ok go ahead", "okay go ahead", "yes do it", "yeah do it",
    }
)  # fmt: skip
_NO = re.compile(
    r"\b(no|nope|not|never|don't|dont|do not|deny|reject|stop|cancel|wait|hold on"
    r"|unsure|not sure|maybe|later)\b|n't\b",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _first(options: Sequence[PermissionOption], kind: str) -> str | None:
    return next((o.option_id for o in options if o.kind == kind), None)


def pick_option(reply: str, options: Sequence[PermissionOption]) -> str | None:
    """Match a spoken reply to one of the agent's permission options.

    Fails closed: a grant needs a clear yes or the exact name of an allow option.
    Any sign of no, doubt or delay rejects, and a reply that fits nothing returns
    None so the user is asked again. A plain yes never picks "always allow".
    """
    text = _clean(reply)
    if not text:
        return None
    if _NO.search(text):
        return _first(options, "reject_once") or _first(options, "reject_always")
    for option in options:
        if text in (_clean(option.name), option.option_id.lower()):
            return option.option_id
    if text in _YES_REPLIES:
        return _first(options, "allow_once")
    return None


class AcpHarness:
    def __init__(
        self,
        command: Sequence[str] | None = None,
        on_event: Callable[[Event], Any] = lambda event: None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stderr: Any = None,
        auth_method: str | None = None,
        *,
        agent: Any = None,
    ) -> None:
        if (command is None) == (agent is None):
            raise ValueError("give either the command that starts the agent, or the agent")
        if command is not None and not command:
            raise ValueError("command must name the agent program")
        self.command = list(command) if command is not None else None
        self.agent = agent  # an ACP agent object in this process, instead of a command
        self.cwd = cwd or os.getcwd()
        self.env = env  # the agent's environment; None: the same as ours
        self.stderr = stderr  # where the agent's own messages go; None: our stderr
        self.auth_method = auth_method  # the login the agent should use, by its id
        self.auth_methods: list[str] = []  # the logins the agent offers
        self.on_event = on_event
        self._tasks: dict[str, Task] = {}
        self._questions: dict[str, Question] = {}
        self._question_ids = itertools.count(1)
        self._proc: asyncio.subprocess.Process | None = None
        self._conn = None
        self._agent_side: AgentSideConnection | None = None
        self.agent_info: Implementation | None = None  # the agent's name, as it gives it
        # A session made ahead, so a task starts without waiting for one: some agents
        # take seconds to open a session (Claude Code about 2 s).
        self._spare: asyncio.Future | None = None

    # ---------- lifecycle ----------

    async def start(self) -> None:
        if self.agent is not None:
            ours, theirs = memory_transport_pair()
            self._agent_side = AgentSideConnection(self.agent, theirs)
            self._conn = connect_to_agent(_Client(self), ours)
        else:
            self._proc = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                cwd=self.cwd,
                env=self.env,
                stderr=self.stderr,
            )
            self._conn = connect_to_agent(_Client(self), self._proc.stdin, self._proc.stdout)
        init = await self._conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(
                name="voice-addon", title="voice-addon", version=__version__
            ),
        )
        self.agent_info = init.agent_info
        self.auth_methods = [m.id for m in (init.auth_methods or [])]
        if self.auth_method:
            # Without this an agent logs in however its own settings say, which may be
            # a login that no longer works (Gemini CLI with a personal Google login).
            if self.auth_methods and self.auth_method not in self.auth_methods:
                raise ValueError(
                    f"The agent has no login {self.auth_method!r}. "
                    f"It offers: {', '.join(self.auth_methods)}."
                )
            await self._conn.authenticate(method_id=self.auth_method)
        self._make_spare()

    def _make_spare(self) -> None:
        self._spare = asyncio.ensure_future(self._conn.new_session(cwd=self.cwd, mcp_servers=[]))

    async def _session(self) -> Any:
        """A new session: the one made ahead if it worked, and the next one is begun."""
        spare, self._spare = self._spare, None
        session = None
        if spare is not None:
            with contextlib.suppress(Exception):
                session = await spare
        if session is None:
            session = await self._conn.new_session(cwd=self.cwd, mcp_servers=[])
        self._make_spare()
        return session

    async def close(self) -> None:
        if self._spare is not None:
            self._spare.cancel()
        for task in self._tasks.values():
            if task._runner and not task._runner.done():
                task._runner.cancel()
        if self._conn is not None:
            with contextlib.suppress(Exception):
                await self._conn.close()
        if self._agent_side is not None:
            with contextlib.suppress(Exception):
                await self._agent_side.close()
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            with contextlib.suppress(ProcessLookupError):
                await self._proc.wait()

    # ---------- the connector ----------

    async def submit(self, task: str, name: str | None = None) -> str:
        """Start a task in a new session. Returns the task id."""
        session = await self._session()
        item = Task(id=session.session_id, name=name or _short_name(task))
        self._tasks[item.id] = item
        item._runner = asyncio.create_task(self._run(item, task))
        return item.id

    async def steer(self, task_id: str, words: str) -> None:
        """Add to or correct a running task: cancel the turn, then prompt again."""
        item = self._task(task_id)
        if item._runner and not item._runner.done():
            await self._conn.cancel(session_id=task_id)
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await item._runner
        item.status = "running"
        item.text = ""
        item._runner = asyncio.create_task(self._run(item, words))

    async def cancel(self, task_id: str) -> None:
        item = self._task(task_id)
        item.status = "called_off"
        for question in self.questions(task_id):
            question._answer.set_result(None)
        await self._conn.cancel(session_id=task_id)

    async def answer(self, question_id: str, reply: str) -> bool:
        """Answer one open question by its id. False if the reply matched no option.

        Raises ValueError when that question is no longer open, so an answer meant
        for one question can never land on another.
        """
        question = self._questions.get(question_id)
        if question is None or question._answer.done():
            raise ValueError(f"question {question_id} is not open")
        option_id = pick_option(reply, question.options)
        if option_id is None:
            return False
        question._answer.set_result(option_id)
        return True

    def questions(self, task_id: str | None = None) -> list[Question]:
        """Open questions, oldest first, for one task or for all."""
        return [
            q
            for q in self._questions.values()
            if not q._answer.done() and (task_id is None or q.task == task_id)
        ]

    def tasks(self) -> list[Task]:
        return list(self._tasks.values())

    async def wait(self, task_id: str) -> Task:
        item = self._task(task_id)
        if item._runner:
            with contextlib.suppress(asyncio.CancelledError):
                await item._runner
        return item

    # ---------- internals ----------

    def _task(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise KeyError(f"no task {task_id}") from None

    async def _run(self, item: Task, words: str) -> None:
        try:
            response = await self._conn.prompt(
                session_id=item.id, prompt=[TextContentBlock(type="text", text=words)]
            )
        except Exception as exc:  # noqa: BLE001 - the agent broke or the pipe closed
            if item.status != "called_off":
                item.status = "failed"
                self._emit({"type": "failed", "task": item.id, "error": str(exc)})
            return
        item.stop_reason = response.stop_reason
        if item.status == "called_off" or response.stop_reason == "cancelled":
            return
        item.status = "done"
        self._emit(
            {
                "type": "result",
                "task": item.id,
                "text": item.text.strip(),
                "stop_reason": response.stop_reason,
            }
        )

    async def _on_update(self, session_id: str, update: Any) -> None:
        item = self._tasks.get(session_id)
        if item is None:
            return
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            item.text += update.content.text
        elif isinstance(update, ToolCallStart) or (
            # Some agents name the step only once they know it: Claude Code starts
            # every shell step as "Terminal" and sends the command as a new title.
            isinstance(update, ToolCallProgress) and update.title
        ):
            self._emit({"type": "progress", "task": item.id, "text": update.title})

    async def _on_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption]
    ) -> RequestPermissionResponse:
        item = self._tasks.get(session_id)
        if item is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        question = Question(
            id=f"q{next(self._question_ids)}",
            task=item.id,
            text=tool_call.title or "The agent needs your permission.",
            options=list(options),
            _answer=asyncio.get_running_loop().create_future(),
        )
        self._questions[question.id] = question
        item.status = "needs_you"
        self._emit(
            {
                "type": "question",
                "task": item.id,
                "question": question.id,
                "text": question.text,
                "options": [o.name for o in options],
            }
        )
        try:
            option_id = await question._answer
        finally:
            del self._questions[question.id]
        if item.status == "needs_you" and not self.questions(item.id):
            item.status = "running"
        if option_id is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=option_id)
        )

    def _emit(self, event: Event) -> None:
        result = self.on_event(event)
        if asyncio.iscoroutine(result):
            asyncio.ensure_future(result)


class _Pipe:
    """One end of an in-memory ACP connection: decoded JSON-RPC messages both ways.

    It has the shape of the SDK's message transport (``send``, ``receive``, ``close``;
    ``None`` from ``receive`` is the end), so an agent object in this process needs no
    subprocess and no byte framing.
    """

    def __init__(self, outbox: asyncio.Queue, inbox: asyncio.Queue) -> None:
        self._outbox, self._inbox = outbox, inbox
        self._closed = False

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise ConnectionError("the connection to the agent is closed")
        await self._outbox.put(dict(message))

    async def receive(self) -> dict[str, Any] | None:
        return await self._inbox.get()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._outbox.put_nowait(None)


def memory_transport_pair() -> tuple[_Pipe, _Pipe]:
    """Two joined ends: what one sends, the other receives."""
    there: asyncio.Queue = asyncio.Queue()
    back: asyncio.Queue = asyncio.Queue()
    return _Pipe(there, back), _Pipe(back, there)


def _short_name(task: str, words: int = 6) -> str:
    parts = task.split()
    name = " ".join(parts[:words])
    return name + ("…" if len(parts) > words else "")


class _QuietUnknownNotifications(logging.Filter):
    """Agents send their own notifications (e.g. quota updates). We ignore them quietly."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        unknown = isinstance(exc, RequestError) and "not found" in str(exc).lower()
        return not (unknown and record.getMessage().startswith("Unhandled error while handling"))


logging.getLogger("acp.connection").addFilter(_QuietUnknownNotifications())
# Agents also send notifications from the unstable protocol, which we do not use.
warnings.filterwarnings("ignore", message=r"The method .* is part of the unstable protocol")


class _Client(Client):
    """The ACP client side: what the agent may call on us."""

    def __init__(self, harness: AcpHarness) -> None:
        self._harness = harness

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        await self._harness._on_update(session_id, update)

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        return await self._harness._on_permission(session_id, tool_call, options)

    # We advertise no file system or terminal capability, so agents use their own.
    async def write_text_file(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("fs/write_text_file")

    async def read_text_file(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("fs/read_text_file")

    async def create_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("terminal/create")

    async def terminal_output(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("terminal/output")

    async def release_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("terminal/release")

    async def wait_for_terminal_exit(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(self, *args: Any, **kwargs: Any) -> Any:
        raise RequestError.method_not_found("terminal/kill")

    async def ext_method(self, method: str, params: dict) -> dict:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict) -> None:
        return None
