"""The ``deepagents`` harness: the harness contract, and what it adds.

The contract suite (``contracts/harness.py``) runs through :class:`Driver`,
whose agent is a scripted LangChain chat model: it issues the tool calls a
case needs and replies what the case scripts, so the real agent graph, file
tools and backend do the rest.
"""

import asyncio
import http.server
import json
import threading
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("deepagents")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402

import aiflow  # noqa: E402
from aiflow.ai import settings as ai_settings  # noqa: E402
from aiflow.ai.graph_tools import ToolSpec  # noqa: E402
from aiflow.ai.harness import HarnessSettings, Op, Policy, Usage  # noqa: E402
from aiflow.ai.harnesses.deepagents import (  # noqa: E402
    DeepAgentsHarness,
    DeepAgentsSession,
)
from contracts.harness import *  # noqa: E402, F403  (the suite, run on this harness)
from contracts.harness import Outcome  # noqa: E402

#: The kind of each of the agent's file tools; any other tool that is not a
#: graph tool counts as one that may run code.
FILE_TOOL_KINDS = {
    "ls": "search",
    "glob": "search",
    "grep": "search",
    "read_file": "read",
    "write_file": "write",
    "edit_file": "edit",
}

GRAPH_TOOL = ToolSpec(
    "list_nodes",
    "List the graph's nodes.",
    {"type": "object", "properties": {"kind": {"type": "string"}}},
)


class ScriptedModel(BaseChatModel):
    """A chat model that plays its :attr:`replies` in order.

    A reply is an ``AIMessage``, an exception to raise, or a number of seconds
    to hang for.  :attr:`tools` holds the names of the tools of the last call,
    :attr:`prompts` the messages of every call.
    """

    replies: list[Any] = []
    tools: list[str] = []
    prompts: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.tools = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self

    def _next(self, messages: list[BaseMessage]) -> Any:
        self.prompts.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage("")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("the harness runs the model asynchronously")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._next(messages)
        if isinstance(reply, int | float):
            await asyncio.sleep(reply)
            reply = AIMessage("too late")
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _calls(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {"name": name, "args": args, "id": f"call-{i}"}
            for i, (name, args) in enumerate(calls)
        ],
    )


def _split(pattern: str) -> tuple[str, str | None]:
    """A search pattern as the directory before its first pattern part, and the rest."""
    parts = Path(pattern).parts
    n = next((i for i, p in enumerate(parts) if set(p) & set("*?[{")), len(parts))
    return str(Path(*parts[:n])) if n else ".", str(Path(*parts[n:])) if n < len(
        parts
    ) else None


def _tool_calls_for(op: Op, path: str) -> list[tuple[str, dict[str, Any]]]:
    """Every file tool call that does *op* on *path*."""
    if op == "read":
        return [("read_file", {"file_path": path}), ("ls", {"path": path})]
    if op == "write":
        return [("write_file", {"file_path": path, "content": "written"})]
    if op == "edit":
        args = {"file_path": path, "old_string": "workspace", "new_string": "edited"}
        return [("edit_file", args)]
    base, rest = _split(path)
    # grep for a letter every file in the layout contains, so a leak shows.
    return [
        ("glob", {"pattern": path}),
        ("grep", {"pattern": "a", "path": base, "glob": rest}),
    ]


class Driver:
    """Runs the harness contract suite on :class:`DeepAgentsHarness`."""

    def __init__(self):
        self.models: dict[str, ScriptedModel] = {}
        self.calls: list[tuple[str, Mapping[str, Any]]] = []
        self._model: ScriptedModel | None = None
        self.harness = DeepAgentsHarness(make_model=self._make_model)

    def _make_model(self, settings: HarnessSettings) -> ScriptedModel:
        self._model = ScriptedModel()
        return self._model

    def call_tool(self, name: str, args: Mapping[str, Any]) -> str:
        self.calls.append((name, dict(args)))
        return f"{name} ran"

    def open(self, policy: Policy) -> DeepAgentsSession:
        settings = HarnessSettings(model="scripted:model", timeout_s=1)
        session = self.harness.open(policy, settings, [GRAPH_TOOL], self.call_tool)
        self.models[session.id] = self._model
        return session

    def attempt(
        self, session: DeepAgentsSession, op: Op, path: str
    ) -> tuple[bool, str]:
        calls = _tool_calls_for(op, path)
        before = len(session.refused)
        self.models[session.id].replies += [_calls(*calls), AIMessage("Done.")]
        turn = session.send(f"{op} {path}")
        assert not turn.error, turn.error
        refused = session.refused[before:]
        assert len(refused) in (0, len(calls)), f"tools disagree: {refused}"
        seen = "\n".join(e.text for e in turn.events if e.kind == "tool_result")
        return bool(refused), seen

    def tool_kinds(self, session: DeepAgentsSession) -> set[str]:
        model = self.models[session.id]
        model.replies.append(AIMessage("Ready."))
        session.send("Which tools do you have?")
        graph = {GRAPH_TOOL.name}
        return {
            "graph" if t in graph else FILE_TOOL_KINDS.get(t, "execute")
            for t in model.tools
        }

    def script(self, session: DeepAgentsSession, outcome: Outcome) -> None:
        replies = self.models[session.id].replies
        if outcome.kind == "text":
            replies.append(AIMessage(outcome.text))
        elif outcome.kind == "error":
            replies.append(RuntimeError("the model failed"))
        elif outcome.kind == "timeout":
            replies.append(30)
        else:  # "stop": a turn with steps left when should_stop is asked
            replies += [
                _calls(("read_file", {"file_path": "file.txt"})),
                AIMessage(outcome.text),
            ]


HARNESSES = {"deepagents": Driver}


# ---------------------------------------------------------------------------
# What the deepagents harness adds to the contract
# ---------------------------------------------------------------------------


@pytest.fixture
def driver_session(tmp_path) -> tuple[Driver, DeepAgentsSession]:
    driver = Driver()
    (tmp_path / "ws").mkdir()
    session = driver.open(Policy(workspace=tmp_path / "ws"))
    yield driver, session
    session.close()


def test_the_entry_point_names_the_harness():
    pyproject = Path(aiflow.__file__).parents[2] / "pyproject.toml"
    entry_points = tomllib.loads(pyproject.read_text())["project"]["entry-points"]
    target = entry_points["aiflow.harnesses"]["deepagents"]
    module, _, name = target.partition(":")
    harness = getattr(__import__(module, fromlist=[name]), name)()
    assert isinstance(harness, DeepAgentsHarness)
    assert harness.name == "deepagents"


def test_a_policy_that_allows_execution_is_refused(tmp_path):
    with pytest.raises(ValueError, match="execution"):
        Driver().open(Policy(workspace=tmp_path, execute=True))


def test_a_session_resumes_its_conversation(driver_session):
    driver, session = driver_session
    model = driver.models[session.id]
    model.replies += [AIMessage("First reply."), AIMessage("Second reply.")]
    session.send("First prompt.")
    turn = session.send("Second prompt.")
    assert turn.text == "Second reply."
    seen = [m.text for m in model.prompts[-1]]
    assert "First prompt." in seen and "First reply." in seen


def test_usage_sums_the_model_calls_of_the_turn(driver_session):
    driver, session = driver_session
    meta = {"input_token_details": {"cache_read": 3, "cache_creation": 2}}
    first = _calls(("ls", {"path": "."}))
    first.usage_metadata = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        **meta,
    }
    last = AIMessage("Done.")
    last.usage_metadata = {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    driver.models[session.id].replies += [first, last]
    usage = session.send("Look around.").usage
    assert (usage.tokens_in, usage.tokens_out) == (30, 12)
    assert (usage.tokens_cache_read, usage.tokens_cache_write) == (3, 2)
    assert usage.cost_usd is None
    assert usage.turns == 1 and usage.seconds > 0


def test_usage_without_cache_details_leaves_them_unknown(driver_session):
    driver, session = driver_session
    reply = AIMessage("Done.")
    reply.usage_metadata = {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}
    driver.models[session.id].replies.append(reply)
    usage = session.send("Hello.").usage
    assert usage == Usage(4, 1, None, None, None, 1, usage.seconds)


def test_graph_tools_run_through_call_tool(driver_session):
    driver, session = driver_session
    driver.models[session.id].replies += [
        _calls((GRAPH_TOOL.name, {"kind": "Add"})),
        AIMessage("Listed."),
    ]
    turn = session.send("List the nodes.")
    assert driver.calls == [(GRAPH_TOOL.name, {"kind": "Add"})]
    results = [e for e in turn.events if e.kind == "tool_result"]
    assert [(e.tool, e.text) for e in results] == [(GRAPH_TOOL.name, "list_nodes ran")]


def test_graph_tools_need_call_tool(tmp_path):
    with pytest.raises(ValueError, match="call_tool"):
        DeepAgentsHarness(make_model=lambda s: ScriptedModel()).open(
            Policy(workspace=tmp_path),
            HarnessSettings(model="scripted:m"),
            [GRAPH_TOOL],
        )


def test_send_works_inside_a_running_event_loop(driver_session):
    driver, session = driver_session
    driver.models[session.id].replies.append(AIMessage("From a loop."))

    async def in_loop():
        return session.send("Hello.")

    assert asyncio.run(in_loop()).text == "From a loop."


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class _Endpoint(http.server.BaseHTTPRequestHandler):
    """An OpenAI-compatible ``/chat/completions`` that records each request."""

    requests: list[tuple[str, dict[str, Any], str]] = []

    def do_POST(self):  # noqa: N802  (the handler's API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body, self.headers.get("Authorization", "")))
        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello from the endpoint.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint() -> Callable[[], str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    _Endpoint.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.mark.slow
@pytest.mark.parametrize("configured_by", ["option", "setting"])
def test_an_openai_compatible_endpoint_serves_openai_models(
    endpoint, configured_by, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    options = {}
    if configured_by == "option":
        options["base_url"] = endpoint
    else:
        ai_settings.set_api_base(endpoint)
    settings = HarnessSettings(model="openai:some-model", timeout_s=30, options=options)
    session = DeepAgentsHarness().open(Policy(workspace=tmp_path), settings)
    turn = session.send("Hello.")
    assert (turn.error, turn.text) == ("", "Hello from the endpoint.")
    assert (turn.usage.tokens_in, turn.usage.tokens_out) == (11, 4)
    assert turn.model_id == "some-model"
    ((path, body, auth),) = _Endpoint.requests
    assert path == "/v1/chat/completions"
    assert body["model"] == "some-model"
    assert auth == "Bearer test-key"


def test_models_suggest_the_default_endpoints_model_and_anthropic_ones(monkeypatch):
    models = DeepAgentsHarness().models()
    assert f"openai:{ai_settings.DEFAULT_OPENAI_MODEL}" in models
    assert any(m.startswith("anthropic:claude-") for m in models)
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:1/v1")
    models = DeepAgentsHarness().models()
    assert not any(m.startswith("openai:") for m in models)
    assert any(m.startswith("anthropic:claude-") for m in models)


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", ":model", "openai:"])
def test_a_model_is_named_with_its_provider(model, tmp_path):
    with pytest.raises(ValueError, match="provider:model"):
        DeepAgentsHarness().open(
            Policy(workspace=tmp_path), HarnessSettings(model=model)
        )
