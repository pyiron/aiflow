"""The ``claude`` harness: Claude Code, driven through the Claude Agent SDK.

The agent has Claude Code's file tools (``Read``, ``Grep``, ``Glob``,
``Write``, ``Edit``) and the graph tools, served in-process as the MCP server
``aiflow``; nothing that runs code.  Every tool call passes a ``PreToolUse``
hook (:class:`PolicyHook`) first, which sends each file operation through
:meth:`Policy.check` and refuses every other tool.  An isolated session
(``Policy.isolated``) loads none of the user's settings, ``CLAUDE.md``,
auto-memory or hooks (:func:`build_options`).

Each :meth:`~ClaudeSession.send` is one ``query`` that resumes the session's
conversation.  It runs on its own thread and event loop, so ``send`` works
inside a running event loop (Jupyter) too; ``on_event`` is called on the
caller's thread, and the timeout and ``should_stop`` end the turn and its
Claude Code process at once.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from typing import Any

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool,
)

from aiflow.ai.graph_tools import ToolSpec
from aiflow.ai.harness import Event, HarnessSettings, Op, Policy, Turn, Usage
from aiflow.ai.harnesses.claude import auth

#: Claude Code's built-in tools the agent gets, and the file operation of each.
FILE_TOOLS: Mapping[str, Op] = {
    "Read": "read",
    "Grep": "search",
    "Glob": "search",
    "Write": "write",
    "Edit": "edit",
}

#: The in-process MCP server that serves the graph tools, and its tools' prefix.
MCP_SERVER = "aiflow"
MCP_PREFIX = f"mcp__{MCP_SERVER}__"

#: Model aliases to suggest; Claude Code resolves them, and takes full ids too.
MODELS = ("sonnet", "opus", "haiku", "fable")

#: What isolates a session from the operator's configuration, beside
#: ``setting_sources=[]``: that alone still loads auto-memory.  Turning hooks
#: off leaves the SDK's own (:class:`PolicyHook`) in place.
ISOLATION_SETTINGS = {"autoMemoryEnabled": False, "disableAllHooks": True}

Query = Callable[..., AsyncIterator[Any]]


def tool_path(name: str, args: Mapping[str, Any]) -> str:
    """The path a file tool call works on; for a search, its file pattern
    (``Glob``'s ``pattern``, ``Grep``'s ``glob``) under its directory, which
    :meth:`Policy.check` judges by that directory and the pattern's ``..``."""
    if name in ("Glob", "Grep"):
        pattern = args.get("pattern" if name == "Glob" else "glob") or ""
        return os.path.join(args.get("path") or ".", pattern)
    return args.get("file_path") or ""


class PolicyHook:
    """The ``PreToolUse`` hook: file tools through :meth:`Policy.check`, graph
    tools allowed, every other tool refused.

    :attr:`refused` collects ``(tool, path, reason)`` for every refusal.
    """

    def __init__(self, policy: Policy, graph_tools: Sequence[str]):
        self.policy = policy
        self.graph_tools = frozenset(MCP_PREFIX + name for name in graph_tools)
        self.refused: list[tuple[str, str, str]] = []

    def reason(self, name: str, args: Mapping[str, Any]) -> str:
        """``""`` when the agent may call tool *name* with *args*, else why not."""
        if name in self.graph_tools:
            return ""
        if name not in FILE_TOOLS:
            return f"the tool {name} is not available"
        return self.policy.check(FILE_TOOLS[name], tool_path(name, args))

    async def __call__(
        self, data: Mapping[str, Any], tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        name, args = data.get("tool_name", ""), data.get("tool_input") or {}
        reason = self.reason(name, args)
        if not reason:
            return {}
        self.refused.append((name, tool_path(name, args), reason))
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }


def mcp_server(
    tools: Sequence[ToolSpec], call_tool: Callable[[str, Mapping[str, Any]], str]
) -> Any:
    """The graph tools as an in-process MCP server; each runs ``call_tool``."""

    def serve(spec: ToolSpec):
        async def run(args: dict[str, Any]) -> dict[str, Any]:
            text = await asyncio.to_thread(call_tool, spec.name, args)
            return {"content": [{"type": "text", "text": text}]}

        return tool(spec.name, spec.description, spec.parameters)(run)

    return create_sdk_mcp_server(MCP_SERVER, tools=[serve(spec) for spec in tools])


def build_options(
    policy: Policy,
    settings: HarnessSettings,
    hook: PolicyHook,
    server: Any = None,
    env: Mapping[str, str] | None = None,
) -> ClaudeAgentOptions:
    """The options every turn of a session runs with.

    The built-in tools are the file tools only, ``Bash`` is disallowed as
    well, and *hook* sees every tool call.  Only aiflow's MCP server is
    loaded, never the user's.  An isolated *policy* loads no setting sources
    and runs with :data:`ISOLATION_SETTINGS`.
    """
    if policy.execute:
        raise ValueError("the claude harness has no execution tool")
    return ClaudeAgentOptions(
        model=settings.model,
        effort=settings.effort,
        system_prompt={"type": "preset", "preset": "claude_code"},
        tools=list(FILE_TOOLS),
        disallowed_tools=["Bash"],
        allowed_tools=sorted(hook.graph_tools),
        mcp_servers={MCP_SERVER: server} if server is not None else {},
        strict_mcp_config=True,
        permission_mode="acceptEdits",
        # The prompt as written: no `@path` expansion, a file read without a
        # tool call, which the hook would not see.
        verbatim_prompts=True,
        cwd=str(policy.workspace),
        add_dirs=[str(r) for r in policy.readable],
        setting_sources=[] if policy.isolated else None,
        settings=json.dumps(ISOLATION_SETTINGS) if policy.isolated else None,
        max_budget_usd=settings.budget_usd,
        env={**auth.agent_env(), **(env or {})},
        hooks={"PreToolUse": [HookMatcher(hooks=[hook], on_failure="block")]},
    )


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return "" if content is None else str(content)


def _events(message: Any, tool_names: dict[str, str]) -> Iterator[Event]:
    """The events of one SDK message; *tool_names* maps tool use ids to names."""
    if isinstance(message, AssistantMessage) and message.parent_tool_use_id is None:
        for block in message.content:
            if isinstance(block, TextBlock) and block.text:
                yield Event("text", text=block.text)
            elif isinstance(block, ThinkingBlock) and block.thinking:
                yield Event("thinking", text=block.thinking)
            elif isinstance(block, ToolUseBlock):
                name = block.name.removeprefix(MCP_PREFIX)
                tool_names[block.id] = name
                yield Event("tool_call", tool=name, args=block.input)
    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                name = tool_names.get(block.tool_use_id, "")
                yield Event("tool_result", tool=name, text=_text(block.content))


def _error(result: ResultMessage | None) -> str:
    if result is None:
        return "the agent ended without a result"
    if not result.is_error and result.subtype == "success":
        return ""
    # A CLI-level failure ("Not logged in") has no API status; its message is
    # the result text.
    message = result.result or "; ".join(result.errors or ()) or result.subtype
    if result.api_error_status:
        return f"API error {result.api_error_status}: {message}"
    return message


def _usage(result: ResultMessage | None, seconds: float) -> Usage:
    if result is None:
        return Usage(turns=1, seconds=seconds)
    usage = result.usage or {}
    return Usage(
        tokens_in=usage.get("input_tokens") or 0,
        tokens_out=usage.get("output_tokens") or 0,
        tokens_cache_read=usage.get("cache_read_input_tokens"),
        tokens_cache_write=usage.get("cache_creation_input_tokens"),
        cost_usd=result.total_cost_usd,
        turns=result.num_turns or 1,
        seconds=result.duration_ms / 1000 if result.duration_ms else seconds,
    )


_DONE = object()
_TIMEOUT = object()


class _Run(threading.Thread):
    """One ``query`` on its own event loop, its messages put on a queue."""

    def __init__(self, query: Query, prompt: str, options: Any, timeout_s: float):
        super().__init__(daemon=True, name="claude-turn")
        self.query, self.prompt, self.options = query, prompt, options
        self.timeout_s = timeout_s
        self.out: queue.Queue = queue.Queue()
        self._started = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None

    def run(self) -> None:
        asyncio.run(self._main())

    async def _consume(self) -> None:
        stream = self.query(prompt=self.prompt, options=self.options)
        try:
            async for message in stream:
                self.out.put(message)
        finally:
            await stream.aclose()  # ends the Claude Code process

    async def _main(self) -> None:
        self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
        self._started.set()
        try:
            await asyncio.wait_for(self._consume(), self.timeout_s)
        except TimeoutError:
            self.out.put(_TIMEOUT)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001  (a failed turn is reported, not raised)
            self.out.put(exc)
        finally:
            self.out.put(_DONE)

    def cancel(self) -> None:
        self._started.wait()
        try:
            self._loop.call_soon_threadsafe(self._task.cancel)
        except RuntimeError:  # the loop has already finished
            pass


class ClaudeSession:
    """A conversation with Claude Code; see :class:`~aiflow.ai.harness.Session`.

    :attr:`options` are the options of its turns, :attr:`refused` the
    ``(tool, path, reason)`` of every tool call the policy refused.

    A turn resumes the conversation once a turn of it has succeeded; until
    then, each turn starts a new one under a new :attr:`id`, since one that
    was cut off may or may not have left a conversation behind.
    """

    def __init__(
        self,
        options: ClaudeAgentOptions,
        hook: PolicyHook,
        settings: HarnessSettings,
        query: Query,
    ):
        self.id = str(uuid.uuid4())
        self.options = options
        self.refused = hook.refused
        self._settings = settings
        self._query = query
        self._completed = False
        self._last: _Run | None = None

    def send(
        self,
        prompt: str,
        *,
        on_event: Callable[[Event], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Turn:
        start = time.monotonic()
        events: list[Event] = []
        tool_names: dict[str, str] = {}
        result: ResultMessage | None = None
        model_id, error, ending = "", "", ""

        def emit(event: Event) -> None:
            events.append(event)
            if on_event is not None:
                on_event(event)

        if self._last is not None and self._last.is_alive():
            # A stopped turn whose Claude Code process is still ending.
            self._last.join(timeout=self._settings.timeout_s)
            if self._last.is_alive():
                error = "the previous turn is still running"
                emit(Event("error", text=error))
                return Turn("", tuple(events), Usage(turns=1), error=error)
        if self._completed:
            options = dataclasses.replace(self.options, resume=self.id)
        else:
            self.id = str(uuid.uuid4())
            options = dataclasses.replace(self.options, session_id=self.id)
        if should_stop is not None and should_stop():
            ending = "stopped"
        else:
            run = self._last = _Run(
                self._query, prompt, options, self._settings.timeout_s
            )
            run.start()
            while True:
                try:
                    item = run.out.get(timeout=0.05)
                except queue.Empty:
                    item = None
                if item is _DONE:
                    break
                if item is _TIMEOUT:
                    ending = "timed_out"
                elif isinstance(item, Exception):
                    error = f"{type(item).__name__}: {item}"
                elif isinstance(item, ResultMessage):
                    result = item
                    self._completed = self._completed or not _error(item)
                elif item is not None:
                    if isinstance(item, AssistantMessage) and item.model:
                        model_id = model_id or item.model
                    for event in _events(item, tool_names):
                        emit(event)
                if should_stop is not None and should_stop():
                    ending = "stopped"
                    run.cancel()
                    run.join(timeout=5)
                    break
        if ending == "timed_out":
            error = f"the turn ran past its {self._settings.timeout_s} s timeout"
        elif not ending:
            error = error or _error(result)
            if error:
                emit(Event("error", text=error))
        if not model_id and result is not None and result.model_usage:
            # Only when no reply named its model: Claude Code also calls a
            # small model of its own, which model_usage lists as well.
            model_id = next(iter(result.model_usage))
        return Turn(
            text=(result.result or "") if result is not None and not error else "",
            events=tuple(events),
            usage=_usage(result, time.monotonic() - start),
            model_id=model_id,
            error=error,
            timed_out=ending == "timed_out",
            stopped=ending == "stopped",
        )

    def close(self) -> None:
        """Nothing to release: each turn's Claude Code process ends with it."""


class ClaudeHarness:
    """The ``claude`` harness; see :class:`~aiflow.ai.harness.Harness`.

    *query* runs one turn, as :func:`claude_agent_sdk.query` (the default)
    does.  Sessions refuse ``Policy(execute=True)``: there is no execution
    tool.  ``network`` is not enforced: Claude Code's file tools reach no
    network, and its web tools are not offered.
    """

    name = "claude"

    def __init__(self, query: Query | None = None):
        self._query = query or claude_agent_sdk.query

    def version(self) -> str:
        return f"claude-agent-sdk {claude_agent_sdk.__version__}"

    def available(self) -> str:
        if auth.credentials_found():
            return ""
        return (
            "no Claude credentials: set an Anthropic API key, a provider such as"
            " CLAUDE_CODE_USE_BEDROCK, or log in with `claude`"
        )

    def models(self) -> list[str]:
        return list(MODELS)

    def open(
        self,
        policy: Policy,
        settings: HarnessSettings,
        tools: Sequence[ToolSpec] = (),
        call_tool: Callable[[str, Mapping[str, Any]], str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ClaudeSession:
        if tools and call_tool is None:
            raise ValueError("graph tools need call_tool to run them")
        hook = PolicyHook(policy, [t.name for t in tools])
        server = mcp_server(tools, call_tool) if tools else None
        options = build_options(policy, settings, hook, server, env)
        return ClaudeSession(options, hook, settings, self._query)
