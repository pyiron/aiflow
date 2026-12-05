"""The agent's file access, decided by :meth:`Policy.check`.

The agent names files by their real paths: absolute, relative to the
workspace, with ``~`` or ``..``.  Deep Agents' file tools take only
normalized absolute paths, so :class:`PolicyPaths` turns each path argument
into the absolute path it resolves to, and refuses, with the policy's reason,
what :meth:`Policy.check` refuses.  :class:`PolicyBackend`, the backend
behind the tools, checks every operation again, so nothing reaches the files
unchecked, and serves each root through its own
``FilesystemBackend(virtual_mode=True)``, routed by the root's real path; in
that mode a listing or search leaves out symlinks that lead out of the root.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    EditResult,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.middleware.filesystem import GlobSchema
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from pydantic import Field

from aiflow.ai.harness import Op, Policy
from aiflow.core.paths import expand_user_path

#: Deep Agents' file tools: the operation each is, and its path argument.
FILE_TOOLS: dict[str, tuple[Op, str]] = {
    "ls": ("search", "path"),
    "read_file": ("read", "file_path"),
    "write_file": ("write", "file_path"),
    "edit_file": ("edit", "file_path"),
    "glob": ("search", "path"),
    "grep": ("search", "path"),
}

_GLOB_MAGIC = frozenset("*?[{")


class Checker:
    """:meth:`Policy.check`, remembering what it refused."""

    def __init__(self, policy: Policy):
        self.policy = policy
        #: ``(op, path, reason)`` for every operation refused.
        self.refused: list[tuple[Op, str, str]] = []
        self._lock = threading.Lock()

    def __call__(self, op: Op, path: str | os.PathLike) -> str:
        reason = self.policy.check(op, path)
        if reason:
            with self._lock:
                self.refused.append((op, str(path), reason))
        return reason

    def absolute(self, path: str | os.PathLike) -> Path:
        """*path* as the policy reads it: ``~`` expanded, relative to the
        workspace, symlinks and ``..`` resolved."""
        return (
            expand_user_path(self.policy.workspace) / expand_user_path(path)
        ).resolve()


def _search_target(path: str | None, pattern: str | None) -> str:
    """What a search with *pattern* (a glob) under *path* reaches, as the agent
    means it: a pattern that starts with ``/`` or ``~`` names a place itself."""
    if pattern and pattern.startswith("~"):
        pattern = str(expand_user_path(pattern))
    return os.path.join(path or ".", pattern or "")


def _targets(tool: str, args: dict[str, Any]) -> list[str]:
    """The paths a file tool call reaches, each of which the policy must allow."""
    if tool == "glob":
        return [_search_target(args.get("path"), args.get("pattern"))]
    if tool == "grep":
        path = args.get("path") or "."
        return [path, _search_target(path, args.get("glob"))]
    return [args.get(FILE_TOOLS[tool][1]) or "."]


def _is_filesystem_pattern(pattern: str) -> bool:
    """Whether a glob pattern names a place itself, rather than lying under ``path``."""
    return pattern.startswith(("/", "~")) or ".." in Path(pattern).parts


#: The ``glob`` tool's description: the agent's paths are real paths.
GLOB_DESCRIPTION = """Find files matching a glob pattern, returning absolute paths.

Supports `*`, `**` (any directories), `?`, `[abc]` and `{a,b}`, e.g. `*.py`, `src/**/*.py`.

The pattern is searched under `path` (default: the workspace).  A pattern without `/` matches the file name at any depth (`*.py` matches `src/app/main.py`); one with `/` matches the path relative to `path` (`src/**/*.py`).  A pattern that starts with `/` or `~`, or contains `..`, is a filesystem path: it is searched from the directory before its first wildcard."""


class GlobArgs(GlobSchema):
    """The ``glob`` tool's arguments, with the pattern described as :data:`GLOB_DESCRIPTION` has it."""

    pattern: str = Field(
        description=(
            "Glob pattern, e.g. '*.py', 'src/**/*.py'.  A relative pattern without '/'"
            " matches the file name at any depth under `path`; one with '/' matches the"
            " path relative to `path`.  A pattern that starts with '/' or '~', or"
            " contains '..', is a filesystem path, searched from the directory before"
            " its first wildcard."
        )
    )


class PolicyPaths(AgentMiddleware):
    """Turns the path arguments of the file tools into absolute paths, and
    refuses a call :meth:`Policy.check` refuses before the tool runs."""

    def __init__(self, check: Checker):
        super().__init__()
        self.check = check

    def _rewrite(self, request: Any) -> tuple[Any, str]:
        call = request.tool_call
        tool = call["name"]
        if tool not in FILE_TOOLS:
            return request, ""
        op, key = FILE_TOOLS[tool]
        args = dict(call["args"])
        targets = _targets(tool, args)
        reason = next((r for t in targets if (r := self.check(op, t))), "")
        if reason:
            return request, reason
        if tool == "glob" and _is_filesystem_pattern(args.get("pattern") or ""):
            # Search from the directory before the first pattern part.
            parts = expand_user_path(targets[0]).parts
            n = next(
                (i for i, p in enumerate(parts) if _GLOB_MAGIC.intersection(p)),
                len(parts) - 1,  # no pattern part: the name in its directory
            )
            args["path"] = str(self.check.absolute(Path(*parts[:n])))
            # A leading "/" anchors the rest to the search path.
            args["pattern"] = "/" + str(Path(*parts[n:]))
        else:
            args[key] = str(self.check.absolute(args.get(key) or "."))
        return request.override(tool_call={**call, "args": args}), ""

    @staticmethod
    def _refusal(request: Any, reason: str) -> ToolMessage:
        call = request.tool_call
        return ToolMessage(
            content=f"Refused: {reason}",
            name=call["name"],
            tool_call_id=call["id"],
            status="error",
        )

    def wrap_tool_call(self, request: Any, handler: Callable) -> Any:
        request, reason = self._rewrite(request)
        return self._refusal(request, reason) if reason else handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable) -> Any:
        request, reason = self._rewrite(request)
        return self._refusal(request, reason) if reason else await handler(request)


class PolicyBackend(BackendProtocol):
    """The file backend of a session: each operation through :meth:`Policy.check`,
    then to the root that holds the path."""

    def __init__(self, check: Checker):
        self.check = check
        policy = check.policy
        workspace, *readable = (
            check.absolute(r) for r in (policy.workspace, *policy.readable)
        )
        routes = {
            f"{root.as_posix().rstrip('/')}/": FilesystemBackend(
                root_dir=root, virtual_mode=True
            )
            for root in (*readable, workspace)  # the workspace wins a tie
        }
        # Only a path the policy refuses matches no route, and it never gets here.
        self._files = CompositeBackend(
            default=routes[f"{workspace.as_posix().rstrip('/')}/"], routes=routes
        )

    def ls(self, path: str) -> LsResult:
        if reason := self.check("search", path):
            return LsResult(error=reason)
        return self._files.ls(path)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        if reason := self.check("read", file_path):
            return ReadResult(error=reason)
        return self._files.read(file_path, offset, limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        if reason := self.check("write", file_path):
            return WriteResult(error=reason)
        return self._files.write(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        if reason := self.check("edit", file_path):
            return EditResult(error=reason)
        return self._files.edit(file_path, old_string, new_string, replace_all)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        # Here a leading "/" anchors the pattern to the search path, as Deep
        # Agents defines it; PolicyPaths has turned the agent's paths into that.
        if reason := self.check(
            "search", os.path.join(path or ".", pattern.lstrip("/"))
        ):
            return GlobResult(error=reason)
        return self._files.glob(pattern, path)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        targets = _targets("grep", {"path": path, "glob": glob})
        if reason := next((r for t in targets if (r := self.check("search", t))), ""):
            return GrepResult(error=reason)
        return self._files.grep(pattern, path, glob, max_count=max_count)
