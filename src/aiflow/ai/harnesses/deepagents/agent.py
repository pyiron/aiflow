"""The ``deepagents`` harness: a LangChain agent with Deep Agents' file tools.

The agent is LangChain's ``create_agent`` with Deep Agents'
``FilesystemMiddleware`` (``ls``, ``read_file``, ``write_file``,
``edit_file``, ``glob``, ``grep``) over the policy's roots (see
:mod:`.files`), plus the graph tools.  It has no ``execute`` tool, no
subagents (``task``) and no todo list, which ``create_deep_agent`` would add.

A session keeps its conversation in a LangGraph checkpointer under its
:attr:`~DeepAgentsSession.id`, so each :meth:`~DeepAgentsSession.send` sees
the turns before it.  A turn runs on its own thread and event loop, so
``send`` works inside a running event loop (Jupyter) too; ``on_event`` is
called on the caller's thread, and the timeout and ``should_stop`` cancel the
turn at once, also during a model call.  A tool call already running finishes
in the background; the next ``send`` waits for it.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from aiflow.ai import settings as ai_settings
from aiflow.ai.graph_tools import ToolSpec
from aiflow.ai.harness import Event, HarnessSettings, Policy, Turn, Usage
from aiflow.ai.harnesses.deepagents.files import (
    FILE_TOOLS,
    GLOB_DESCRIPTION,
    Checker,
    GlobArgs,
    PolicyBackend,
    PolicyPaths,
)

#: Anthropic models to suggest.
ANTHROPIC_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")

#: The agent graph's nodes whose messages make up a turn.
_TURN_NODES = ("model", "tools")

logger = logging.getLogger(__name__)

#: LangGraph's step limit; the session's timeout is what bounds a turn.
_RECURSION_LIMIT = 10_000


def chat_model(settings: HarnessSettings) -> BaseChatModel:
    """The chat model *settings* name, as ``"provider:model"``.

    ``openai:`` models talk to an OpenAI-compatible endpoint:
    ``options["base_url"]``, else the configured one
    (:func:`aiflow.ai.settings.get_api_base`), with the ``OPENAI_API_KEY``
    secret; ``effort`` is their reasoning effort.  ``anthropic:`` models use
    the ``ANTHROPIC_API_KEY`` secret.  Other providers are configured as
    LangChain's ``init_chat_model`` configures them.
    """
    provider, sep, name = settings.model.partition(":")
    if not (sep and provider and name):
        raise ValueError(
            f"model must be 'provider:model', such as 'anthropic:{ANTHROPIC_MODELS[1]}'"
            f", not {settings.model!r}"
        )
    kwargs: dict[str, Any] = {}
    if provider == "openai":
        kwargs["base_url"] = (
            settings.options.get("base_url") or ai_settings.get_api_base()
        )
        kwargs["api_key"] = ai_settings.get_api_key()
        kwargs["reasoning_effort"] = settings.effort
    elif provider == "anthropic":
        kwargs["api_key"] = ai_settings.get_anthropic_api_key()
    return init_chat_model(
        settings.model, **{k: v for k, v in kwargs.items() if v is not None}
    )


def _endpoint_models() -> list[str]:
    """The model ids the OpenAI-compatible endpoint lists, its default first.

    Empty when there is no ``OPENAI_API_KEY`` secret to ask with, or when the
    endpoint cannot be reached or does not list its models; the caller then
    suggests what it knows.  The question is short (5 s, no retries) because
    the GUI asks it whenever its settings change.
    """
    api_key = ai_settings.get_api_key()
    if not api_key:
        return []
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=ai_settings.get_api_base(),
            api_key=api_key,
            timeout=5,
            max_retries=0,
        )
        ids = sorted(m.id for m in client.models.list().data)
    except Exception:
        logger.debug("could not list the endpoint's models", exc_info=True)
        return []
    default = ai_settings.DEFAULT_OPENAI_MODEL
    return ([default] if default in ids else []) + [m for m in ids if m != default]


def _graph_tool(
    spec: ToolSpec, call_tool: Callable[[str, Mapping[str, Any]], str]
) -> StructuredTool:
    def run(**args: Any) -> str:
        return call_tool(spec.name, args)

    return StructuredTool.from_function(
        func=run,
        name=spec.name,
        description=spec.description,
        args_schema=spec.parameters,
        infer_schema=False,
    )


def _system_prompt(policy: Policy) -> str:
    readable = "".join(f"\n- {r}" for r in policy.readable) or " nothing else."
    return (
        f"Your workspace is {policy.workspace}: relative paths are relative to it,"
        " and it is the only place you may write files.  You may also read and"
        f" search:{readable}\nAccess anywhere else is refused."
    )


def _events(message: BaseMessage) -> Iterator[Event]:
    if isinstance(message, ToolMessage):
        yield Event("tool_result", text=message.text, tool=message.name or "")
        return
    for block in message.content_blocks:
        if block["type"] == "reasoning" and block.get("reasoning"):
            yield Event("thinking", text=block["reasoning"])
        elif block["type"] == "text" and block.get("text"):
            yield Event("text", text=block["text"])
    for call in getattr(message, "tool_calls", ()):
        yield Event("tool_call", tool=call["name"], args=call["args"])


def _usage(messages: Sequence[AIMessage], seconds: float) -> Usage:
    usage = Usage(turns=1, seconds=seconds)
    for m in messages:
        meta = m.usage_metadata or {}
        details = meta.get("input_token_details") or {}
        usage += Usage(
            tokens_in=meta.get("input_tokens", 0),
            tokens_out=meta.get("output_tokens", 0),
            tokens_cache_read=details.get("cache_read"),
            tokens_cache_write=details.get("cache_creation"),
        )
    return usage


_DONE = object()


class _Run(threading.Thread):
    """One turn of the agent on its own event loop, its messages put on a queue."""

    def __init__(self, agent: Any, prompt: str, config: dict[str, Any]):
        super().__init__(daemon=True, name="deepagents-turn")
        self.agent, self.prompt, self.config = agent, prompt, config
        self.out: queue.Queue = queue.Queue()
        self._started = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None

    def run(self) -> None:
        asyncio.run(self._main())

    async def _main(self) -> None:
        self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
        self._started.set()
        try:
            async for update in self.agent.astream(
                {"messages": [HumanMessage(self.prompt)]},
                config=self.config,
                stream_mode="updates",
            ):
                for node, change in update.items():
                    if node in _TURN_NODES and isinstance(change, dict):
                        for message in change.get("messages", ()):
                            self.out.put(message)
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


class DeepAgentsSession:
    """A conversation with the agent; see :class:`~aiflow.ai.harness.Session`."""

    def __init__(self, agent: Any, check: Checker, settings: HarnessSettings):
        self.id = uuid.uuid4().hex
        self._agent = agent
        self._settings = settings
        #: ``(op, path, reason)`` for every file operation the policy refused.
        self.refused = check.refused
        self._last: _Run | None = None

    def send(
        self,
        prompt: str,
        *,
        on_event: Callable[[Event], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Turn:
        start = time.monotonic()
        deadline = start + self._settings.timeout_s
        events: list[Event] = []
        replies: list[AIMessage] = []
        error, ending = "", ""

        def emit(event: Event) -> None:
            events.append(event)
            if on_event is not None:
                on_event(event)

        run = _Run(
            self._agent,
            prompt,
            {
                "configurable": {"thread_id": self.id},
                "recursion_limit": _RECURSION_LIMIT,
            },
        )
        if self._last is not None and self._last.is_alive():
            # A stopped or timed-out turn whose tool call is still running.
            self._last.join(timeout=self._settings.timeout_s)
            if self._last.is_alive():
                error = "the previous turn is still running"
                emit(Event("error", text=error))
                return Turn("", tuple(events), Usage(turns=1), error=error)
        if should_stop is None or not should_stop():
            self._last = run
            run.start()
            while True:
                try:
                    item = run.out.get(timeout=0.05)
                except queue.Empty:
                    item = None
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    error = f"{type(item).__name__}: {item}"
                    emit(Event("error", text=error))
                elif isinstance(item, BaseMessage):
                    if isinstance(item, AIMessage):
                        replies.append(item)
                    for event in _events(item):
                        emit(event)
                if should_stop is not None and should_stop():
                    ending = "stopped"
                elif time.monotonic() > deadline:
                    ending = "timed_out"
                if ending:
                    run.cancel()
                    run.join(timeout=5)
                    break
        else:
            ending = "stopped"
        last = replies[-1] if replies else None
        if ending == "timed_out":
            error = f"the turn ran past its {self._settings.timeout_s} s timeout"
        return Turn(
            text=last.text if last is not None and not ending and not error else "",
            events=tuple(events),
            usage=_usage(replies, time.monotonic() - start),
            model_id=(last.response_metadata.get("model_name", "") if last else "")
            or self._settings.model,
            error=error,
            timed_out=ending == "timed_out",
            stopped=ending == "stopped",
        )

    def close(self) -> None:
        """Nothing to release: the conversation lives in memory."""


class DeepAgentsHarness:
    """The ``deepagents`` harness; see :class:`~aiflow.ai.harness.Harness`.

    *make_model* builds the chat model for a session's settings
    (:func:`chat_model` by default).  Sessions refuse
    ``Policy(execute=True)``: there is no execution tool.  ``budget_usd`` is
    not enforced (there is no price table) and ``env`` is not used (the agent
    starts no processes).
    """

    name = "deepagents"

    def __init__(
        self, make_model: Callable[[HarnessSettings], BaseChatModel] = chat_model
    ):
        self._make_model = make_model

    def version(self) -> str:
        return importlib.metadata.version("deepagents")

    def available(self) -> str:
        return ""

    def models(self) -> list[str]:
        models = [f"anthropic:{m}" for m in ANTHROPIC_MODELS]
        listed = _endpoint_models()
        if listed:
            models = [f"openai:{m}" for m in listed] + models
        elif ai_settings.get_api_base() == ai_settings.DEFAULT_API_BASE:
            models.insert(0, f"openai:{ai_settings.DEFAULT_OPENAI_MODEL}")
        return models

    def open(
        self,
        policy: Policy,
        settings: HarnessSettings,
        tools: Sequence[ToolSpec] = (),
        call_tool: Callable[[str, Mapping[str, Any]], str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> DeepAgentsSession:
        if policy.execute:
            raise ValueError("the deepagents harness has no execution tool")
        if tools and call_tool is None:
            raise ValueError("graph tools need call_tool to run them")
        check = Checker(policy)
        files = FilesystemMiddleware(
            backend=PolicyBackend(check),
            tools=list(FILE_TOOLS),
            system_prompt=_system_prompt(policy),
            custom_tool_descriptions={"glob": GLOB_DESCRIPTION},
            # Large results would be offloaded to files outside the policy.
            tool_token_limit_before_evict=None,
            human_message_token_limit_before_evict=None,
        )
        for tool in files.tools:
            if tool.name == "glob":
                tool.args_schema = GlobArgs
        agent = create_agent(
            self._make_model(settings),
            tools=[_graph_tool(spec, call_tool) for spec in tools],
            middleware=[PolicyPaths(check), files, PatchToolCallsMiddleware()],
            checkpointer=InMemorySaver(),
        )
        return DeepAgentsSession(agent, check, settings)
