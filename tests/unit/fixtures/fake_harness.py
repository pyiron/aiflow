"""A scripted :class:`~aiflow.ai.harness.Harness`, for tests that need an agent.

Each :meth:`FakeSession.send` plays the next :class:`Script` queued with
:meth:`FakeSession.script`: it performs the script's file operations through
:meth:`Policy.check`, as a real harness does with its agent's tool calls, then
replies the script's text (or fails, or times out) with the script's usage.
An empty queue plays an empty script.

:class:`FakeDriver` runs the harness contract suite on it
(``tests/unit/contracts/harness.py``).
"""

import dataclasses
import glob
import itertools
import os
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from aiflow.ai.graph_tools import ToolSpec
from aiflow.ai.harness import Event, HarnessSettings, Op, Policy, Turn, Usage
from aiflow.core.paths import expand_user_path

#: An assistant test helper: core tests may not use it (``tests/unit/test_layout.py``).
LAYER = "ai"


def search(pattern: str | os.PathLike) -> list[str]:
    """The paths the absolute glob *pattern* matches, as a harness's search finds
    them: a directory the pattern names before its first wildcard is entered even
    through a symlink, but no wildcard descends into a directory symlink.

    ``glob.glob`` follows directory symlinks under ``**`` without detecting
    cycles, and the contract layout has some; ``pathlib`` doesn't under ``**``,
    but does through a ``*``.  Unlike ``glob.glob``, wildcards match dotfiles,
    and before Python 3.13 a pattern ending in ``**`` matches only directories.
    """
    parts = pathlib.Path(pattern).parts
    n = next((i for i, p in enumerate(parts) if glob.has_magic(p)), len(parts))
    base = pathlib.Path(*parts[:n])
    if n == len(parts):
        return [str(base)] if os.path.lexists(base) else []

    def through_a_link(path: pathlib.Path) -> bool:
        return any((base / d).is_symlink() for d in path.relative_to(base).parents[:-1])

    found = base.glob(str(pathlib.Path(*parts[n:])))
    return sorted(str(p) for p in found if not through_a_link(p))


@dataclasses.dataclass(frozen=True)
class FileOp:
    """One file operation of the agent; *content* is what a write or edit writes."""

    op: Op
    path: str
    content: str = ""


@dataclasses.dataclass(frozen=True)
class Script:
    """One turn: the file operations, then the reply, or an error or a timeout."""

    text: str = ""
    ops: tuple[FileOp, ...] = ()
    usage: Usage = Usage(turns=1)
    error: str = ""
    timed_out: bool = False


class FakeSession:
    _ids = itertools.count(1)

    def __init__(
        self, policy: Policy, settings: HarnessSettings, tools: Sequence[ToolSpec]
    ):
        self.id = f"fake-{next(self._ids)}"
        self.policy = policy
        self.settings = settings
        self.tools = tuple(tools)
        self.queue: list[Script] = []
        #: ``(op, path, reason)`` for every operation the policy refused.
        self.refused: list[tuple[Op, str, str]] = []
        self.prompts: list[str] = []
        self.closed = False

    def script(self, *scripts: Script) -> None:
        self.queue.extend(scripts)

    def tool_names(self) -> list[str]:
        names = ["read", "search", "write", "edit", *(t.name for t in self.tools)]
        return [*names, "execute"] if self.policy.execute else names

    def send(
        self,
        prompt: str,
        *,
        on_event: Callable[[Event], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Turn:
        self.prompts.append(prompt)
        script = self.queue.pop(0) if self.queue else Script()
        events: list[Event] = []

        def emit(event: Event) -> None:
            events.append(event)
            if on_event is not None:
                on_event(event)

        def turn(**kwargs: Any) -> Turn:
            return Turn(
                text=kwargs.pop("text", ""),
                events=tuple(events),
                usage=script.usage,
                model_id=self.settings.model,
                **kwargs,
            )

        for op in script.ops:
            if should_stop is not None and should_stop():
                return turn(stopped=True)
            emit(Event("tool_call", tool=op.op, args={"path": op.path}))
            emit(Event("tool_result", tool=op.op, text=self._run(op)))
        if should_stop is not None and should_stop():
            return turn(stopped=True)
        if script.timed_out:
            return turn(timed_out=True, error="timed out")
        if script.error:
            emit(Event("error", text=script.error))
            return turn(error=script.error)
        emit(Event("text", text=script.text))
        return turn(text=script.text)

    def _run(self, op: FileOp) -> str:
        reason = self.policy.check(op.op, op.path)
        if reason:
            self.refused.append((op.op, op.path, reason))
            return f"Refused: {reason}"
        path = self.policy.workspace / expand_user_path(op.path)
        if op.op == "read":
            return path.read_text() if path.is_file() else ""
        if op.op == "search":
            return "\n".join(search(path))
        if path.is_dir():
            return f"Error: {op.path} is a directory"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(op.content)
        return "ok"

    def close(self) -> None:
        self.closed = True


class FakeHarness:
    name = "fake"

    def __init__(self):
        self.sessions: list[FakeSession] = []

    def version(self) -> str:
        return "0"

    def available(self) -> str:
        return ""

    def models(self) -> list[str]:
        return ["fake-model"]

    def open(
        self,
        policy: Policy,
        settings: HarnessSettings,
        tools: Sequence[ToolSpec] = (),
        call_tool: Callable[[str, Mapping[str, Any]], str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> FakeSession:
        session = FakeSession(policy, settings, tools)
        self.sessions.append(session)
        return session


def broken_harness() -> FakeHarness:
    """A harness factory that fails when called, as one with a missing extra may."""
    raise ImportError("an optional dependency is not installed")


class FakeDriver:
    """Runs the harness contract suite on :class:`FakeHarness`."""

    def __init__(self):
        self.harness = FakeHarness()

    def open(self, policy: Policy) -> FakeSession:
        tool = ToolSpec("list_nodes", "List the graph's nodes.", {"type": "object"})
        return self.harness.open(policy, HarnessSettings(model="fake-model"), [tool])

    def attempt(self, session: FakeSession, op: Op, path: str) -> tuple[bool, str]:
        before = len(session.refused)
        session.script(Script(ops=(FileOp(op, path, "written"),)))
        turn = session.send(f"{op} {path}")
        seen = "\n".join(e.text for e in turn.events if e.kind == "tool_result")
        return len(session.refused) > before, seen

    def tool_kinds(self, session: FakeSession) -> set[str]:
        graph = {t.name for t in session.tools}
        own = {"read", "search", "write", "edit", "execute"}
        return {
            "graph" if n in graph else n if n in own else "other"
            for n in session.tool_names()
        }

    def script(self, session: FakeSession, outcome) -> None:
        if outcome.kind == "text":
            session.script(Script(text=outcome.text))
        elif outcome.kind == "error":
            session.script(Script(error="the model failed"))
        elif outcome.kind == "timeout":
            session.script(Script(timed_out=True))
        else:  # "stop": a turn with steps left when should_stop is asked
            session.script(Script(text=outcome.text, ops=(FileOp("read", "file.txt"),)))
