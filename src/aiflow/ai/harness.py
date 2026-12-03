"""The session-level interface between the workflow assistant and an agent.

A :class:`Harness` is an agent that works in a workspace: Claude Code through
the Claude Agent SDK, LangChain Deep Agents, or a test double.  It opens a
:class:`Session` for a :class:`Policy` (which files the agent may read and
write), :class:`HarnessSettings` (model, effort, limits) and the graph tools;
each :meth:`Session.send` runs one turn and returns a :class:`Turn` of neutral
:class:`Event`\\ s and :class:`Usage`, whatever the harness.

:meth:`Policy.check` is the only place that decides file access: every harness
routes every file operation of its agent through it, and offers no tool that
executes code unless :attr:`Policy.execute` is set.  The rules every harness
keeps are stated once, in the contract suite ``tests/unit/contracts/harness.py``.

Harnesses are found through the ``aiflow.harnesses`` entry point group
(:data:`ENTRY_POINT_GROUP`); see :func:`available_harnesses`.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from aiflow.ai.graph_tools import ToolSpec
from aiflow.core.paths import expand_user_path

logger = logging.getLogger(__name__)

#: The entry point group harnesses register under.
ENTRY_POINT_GROUP = "aiflow.harnesses"

#: A file operation an agent asks for.
Op = Literal["read", "search", "write", "edit"]

#: The characters that start the pattern part of a search path.
_GLOB_MAGIC = frozenset("*?[{")


@dataclass(frozen=True)
class Policy:
    """What a session's agent may touch.

    Attributes
    ----------
    workspace :
        The only root the agent may write to; relative paths are relative to it.
    readable :
        Further roots the agent may read and search, but not write.
    execute :
        Whether the harness may offer a tool that executes code.
    network :
        Whether the agent may reach the network.
    isolated :
        Whether the session must load no operator configuration (the user's
        agent settings, instructions, memory or hooks).
    """

    workspace: Path
    readable: tuple[Path, ...] = ()
    execute: bool = False
    network: bool = False
    isolated: bool = False

    def check(self, op: Op, path: str | os.PathLike) -> str:
        """``""`` when the agent may do *op* on *path*, else the reason it may not.

        ``~`` is expanded, a relative path is taken relative to the workspace,
        and ``..`` and symlinks are resolved before deciding, on the roots as
        well, so a path is judged by the file it reaches.  ``read`` and
        ``search`` are allowed inside the workspace and the readable roots,
        ``write`` and ``edit`` inside the workspace only.  For ``search``,
        *path* may be a glob pattern; what is judged is the directory it
        searches from, the part before the first pattern character, and a
        pattern that climbs out with ``..`` after that is refused.  A path that
        cannot be resolved is refused.
        """
        if op in ("write", "edit"):
            roots = (self.workspace,)
        elif op in ("read", "search"):
            roots = (self.workspace, *self.readable)
        else:
            return f"unknown file operation {op!r}"
        try:
            target = expand_user_path(path)
            if op == "search":
                parts = target.parts
                n = next(
                    (i for i, p in enumerate(parts) if _GLOB_MAGIC.intersection(p)),
                    len(parts),
                )
                if ".." in parts[n:]:
                    return f"{op} of {str(path)!r} refused: the pattern climbs out with '..'"
                target = Path(*parts[:n])
            resolved = [expand_user_path(r).resolve() for r in roots]
            target = (resolved[0] / target).resolve()
        except (OSError, ValueError, RuntimeError) as exc:
            return f"{op} of {str(path)!r} refused: cannot resolve the path ({exc})"
        if any(target.is_relative_to(root) for root in resolved):
            return ""
        where = "the workspace" if op in ("write", "edit") else "the readable roots"
        return f"{op} of {str(path)!r} refused: {target} is outside {where}"


@dataclass(frozen=True)
class HarnessSettings:
    """How a session runs: the model and its limits.

    ``options`` holds harness-specific settings by name, such as the
    ``base_url`` of an OpenAI-compatible endpoint.
    """

    model: str
    effort: str | None = None
    timeout_s: int = 900
    budget_usd: float | None = None
    options: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Usage:
    """What one or more turns cost.

    ``None`` means unknown (a harness that cannot report cache tokens or price
    a model); adding a number to an unknown gives the number.
    """

    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cache_read: int | None = None
    tokens_cache_write: int | None = None
    cost_usd: float | None = None
    turns: int = 0
    seconds: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        summed = {}
        for f in dataclasses.fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            summed[f.name] = b if a is None else a if b is None else a + b
        return Usage(**summed)


@dataclass(frozen=True)
class Event:
    """One thing that happened in a turn, in the same shape for every harness."""

    kind: Literal["text", "thinking", "tool_call", "tool_result", "error"]
    text: str = ""
    tool: str = ""
    args: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Turn:
    """The outcome of one :meth:`Session.send`.

    ``text`` is the agent's final reply; ``model_id`` the model as the provider
    resolved it.  A turn that failed sets ``error``, one cut off by the timeout
    sets ``timed_out``, and one ended by ``should_stop`` sets ``stopped``.
    """

    text: str
    events: tuple[Event, ...]
    usage: Usage
    model_id: str = ""
    error: str = ""
    timed_out: bool = False
    stopped: bool = False


class Session(Protocol):
    """A conversation with an agent; each :meth:`send` is one turn."""

    id: str

    def send(
        self,
        prompt: str,
        *,
        on_event: Callable[[Event], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Turn:
        """Run one turn; report each event to *on_event* as it happens, and
        end the turn early once *should_stop* returns true.  Never raises for
        a failed, timed-out or stopped turn: the :class:`Turn` says so."""
        ...

    def close(self) -> None: ...


class Harness(Protocol):
    """An agent that can open sessions."""

    name: str

    def version(self) -> str: ...

    def available(self) -> str:
        """``""`` when the harness can be used here, else why not."""
        ...

    def models(self) -> list[str]:
        """Model names to suggest; a harness accepts others as well."""
        ...

    def open(
        self,
        policy: Policy,
        settings: HarnessSettings,
        tools: Sequence[ToolSpec] = (),
        call_tool: Callable[[str, Mapping[str, Any]], str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Session:
        """Open a session whose agent works under *policy*.

        *tools* are the graph tools to offer, and *call_tool* (such as
        ``GraphToolContext.call``) runs one by name and returns the text the
        agent sees.  *env* adds environment variables for the agent.
        """
        ...


def available_harnesses() -> dict[str, Harness]:
    """The installed harnesses, by entry point name.

    Each entry point in :data:`ENTRY_POINT_GROUP` names a zero-argument
    callable (usually the harness class) that returns the :class:`Harness`;
    every lookup calls it, so it must be cheap: the work belongs in
    :meth:`Harness.open`.
    One that fails to load, for instance because its optional extra is not
    installed, is left out and logged at debug level.
    """
    harnesses: dict[str, Harness] = {}
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            harnesses[ep.name] = ep.load()()
        except Exception:
            logger.debug("harness %r could not be loaded", ep.name, exc_info=True)
    return harnesses


def get_harness(name: str) -> Harness:
    """The installed harness *name*; :class:`KeyError` if there is none."""
    harnesses = available_harnesses()
    try:
        return harnesses[name]
    except KeyError:
        raise KeyError(
            f"no harness {name!r}; available: {', '.join(sorted(harnesses)) or 'none'}"
        ) from None
