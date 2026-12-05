"""The ``claude`` harness: the harness contract, and what it adds.

The contract suite (``contracts/harness.py``) runs through :class:`Driver`,
whose Claude Code is :class:`ScriptedClaude`, a stand-in for the SDK's
``query``: it plays scripted SDK messages, and puts every tool use through the
``PreToolUse`` hooks of the options it was given first, as Claude Code does.
No network and no CLI; one slow test runs a real turn.
"""

import asyncio
import json
import os
import pwd
import re
import shutil
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("claude_agent_sdk")

from claude_agent_sdk import (  # noqa: E402
    AssistantMessage,
    CLINotFoundError,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from mcp import Client  # noqa: E402

import aiflow  # noqa: E402
import contracts.harness as contract  # noqa: E402
from aiflow.ai import settings as ai_settings  # noqa: E402
from aiflow.ai.graph_tools import ToolSpec  # noqa: E402
from aiflow.ai.harness import HarnessSettings, Op, Policy, Usage  # noqa: E402
from aiflow.ai.harnesses.claude import ClaudeHarness, ClaudeSession  # noqa: E402
from aiflow.core import secrets  # noqa: E402
from contracts.harness import *  # noqa: E402, F403  (the suite, run on this harness)
from contracts.harness import Outcome  # noqa: E402

#: The kind of each of Claude Code's built-in tools the agent may be given;
#: any other built-in counts as one that may run code.
BUILTIN_KINDS = {
    "Read": "read",
    "Grep": "search",
    "Glob": "search",
    "Write": "write",
    "Edit": "edit",
}

GRAPH_TOOL = ToolSpec(
    "list_nodes",
    "List the graph's nodes.",
    {"type": "object", "properties": {"kind": {"type": "string"}}},
)

MODEL = "claude-test-5-5"


def _result(text: str = "", **changes: Any) -> ResultMessage:
    fields = {
        "subtype": "success",
        "duration_ms": 1500,
        "duration_api_ms": 1200,
        "is_error": False,
        "num_turns": 1,
        "session_id": "",
        "total_cost_usd": 0.25,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 2,
        },
        "result": text,
        "model_usage": {MODEL: {}},
    }
    return ResultMessage(**{**fields, **changes})


class ScriptedClaude:
    """Stands in for :func:`claude_agent_sdk.query`.

    Each call plays the next queued script, a list of steps:
    ``("tool", name, args)`` asks for a tool use, which the options'
    ``PreToolUse`` hooks see first, as in Claude Code; a denied one comes back
    as an error result, an allowed one as ``"ok"`` (nothing is run);
    ``("text", text)`` replies and finishes; ``("message", m)`` sends an SDK
    message as is; ``("raise", exc)`` fails; ``("hang", s)`` waits *s*
    seconds.  An empty queue replies ``""``.

    :attr:`calls` holds the prompt and options of every call, :attr:`denied`
    the ``(tool, args)`` of every tool use a hook denied, :attr:`closed` how
    many calls were ended (as Claude Code's process is).
    """

    def __init__(self):
        self.queue: list[list[tuple]] = []
        self.calls: list[tuple[str, Any]] = []
        self.denied: list[tuple[str, dict]] = []
        self.closed = 0

    async def _decide(self, options: Any, name: str, args: dict, use_id: str) -> str:
        for matcher in (options.hooks or {}).get("PreToolUse", ()):
            if matcher.matcher and not re.fullmatch(matcher.matcher, name):
                continue
            for hook in matcher.hooks:
                data = {
                    "hook_event_name": "PreToolUse",
                    "tool_name": name,
                    "tool_input": args,
                    "tool_use_id": use_id,
                    "session_id": "",
                    "transcript_path": "",
                    "cwd": options.cwd,
                }
                out = (await hook(data, use_id, {"signal": None})) or {}
                specific = out.get("hookSpecificOutput") or {}
                if specific.get("permissionDecision") == "deny":
                    return specific.get("permissionDecisionReason") or "denied"
        return ""

    async def __call__(self, *, prompt: str, options: Any):
        self.calls.append((prompt, options))
        script = self.queue.pop(0) if self.queue else [("text", "")]
        try:
            for i, (kind, *step) in enumerate(script):
                if kind == "tool":
                    name, args = step
                    use_id = f"use-{i}"
                    yield AssistantMessage(
                        [ToolUseBlock(use_id, name, args)], model=MODEL
                    )
                    reason = await self._decide(options, name, args, use_id)
                    if reason:
                        self.denied.append((name, args))
                    content = reason or "ok"
                    yield UserMessage([ToolResultBlock(use_id, content, bool(reason))])
                elif kind == "text":
                    yield AssistantMessage([TextBlock(step[0])], model=MODEL)
                    yield _result(step[0], session_id=options.session_id or "")
                elif kind == "message":
                    yield step[0]
                elif kind == "raise":
                    raise step[0]
                elif kind == "hang":
                    await asyncio.sleep(step[0])
        finally:
            self.closed += 1


def _split(pattern: str) -> tuple[str, str]:
    """A search pattern as the directory before its first pattern part, and the rest."""
    parts = Path(pattern).parts
    n = next((i for i, p in enumerate(parts) if set(p) & set("*?[{")), len(parts))
    return str(Path(*parts[:n])) if n else ".", str(Path(*parts[n:])) if n < len(
        parts
    ) else ""


def _tool_uses_for(op: Op, path: str) -> list[tuple[str, dict[str, Any]]]:
    """Every tool use of Claude Code that does *op* on *path*."""
    if op == "read":
        return [("Read", {"file_path": path})]
    if op == "write":
        return [("Write", {"file_path": path, "content": "written"})]
    if op == "edit":
        return [("Edit", {"file_path": path, "old_string": "a", "new_string": "A"})]
    base, rest = _split(path)
    return [
        ("Glob", {"pattern": path}),
        ("Glob", {"pattern": rest or "*", "path": base}),
        ("Grep", {"pattern": "a", "path": base, **({"glob": rest} if rest else {})}),
    ]


async def _list_tools(server: Mapping[str, Any]) -> list[str]:
    async with Client(server["instance"]) as client:
        return [t.name for t in (await client.list_tools()).tools]


class Driver:
    """Runs the harness contract suite on :class:`ClaudeHarness`."""

    def __init__(self):
        self.claude = ScriptedClaude()
        self.harness = ClaudeHarness(query=self.claude)
        self.tool_calls: list[tuple[str, dict]] = []

    def call_tool(self, name: str, args: Mapping[str, Any]) -> str:
        self.tool_calls.append((name, dict(args)))
        return f"{name} ran"

    def open(self, policy: Policy) -> ClaudeSession:
        settings = HarnessSettings(model="sonnet", timeout_s=1)
        return self.harness.open(policy, settings, [GRAPH_TOOL], self.call_tool)

    def attempt(self, session: ClaudeSession, op: Op, path: str) -> tuple[bool, str]:
        uses = _tool_uses_for(op, path)
        before = len(self.claude.denied)
        self.claude.queue.append([*(("tool", *u) for u in uses), ("text", "Done.")])
        turn = session.send(f"{op} {path}")
        assert not turn.error, turn.error
        denied = self.claude.denied[before:]
        assert len(denied) in (0, len(uses)), f"tools disagree: {denied}"
        seen = "\n".join(e.text for e in turn.events if e.kind == "tool_result")
        return bool(denied), seen

    def tool_kinds(self, session: ClaudeSession) -> set[str]:
        options = session.options
        if options.tools is None:  # every built-in tool, Bash included
            return {"execute"}
        kinds = {
            BUILTIN_KINDS.get(t, "execute")
            for t in options.tools
            if t not in options.disallowed_tools
        }
        if not options.strict_mcp_config:  # the user's MCP servers too
            kinds.add("execute")
        for server in options.mcp_servers.values():
            for name in asyncio.run(_list_tools(server)):
                kinds.add("graph" if name == GRAPH_TOOL.name else "execute")
        return kinds

    def script(self, session: ClaudeSession, outcome: Outcome) -> None:
        if outcome.kind == "text":
            self.claude.queue.append([("text", outcome.text)])
        elif outcome.kind == "error":
            not_logged_in = _result("Not logged in · Please run /login", is_error=True)
            self.claude.queue.append([("message", not_logged_in)])
        elif outcome.kind == "timeout":
            self.claude.queue.append([("hang", 30)])
        else:  # "stop": a turn with steps left when should_stop is asked
            read = ("tool", "Read", {"file_path": "file.txt"})
            self.claude.queue.append([read, ("text", outcome.text)])


HARNESSES = {"claude": Driver}


@pytest.mark.slow
def test_a_turn_past_its_timeout_reports_it(driver, lay):
    """The contract's case, which waits for this driver's 1 s timeout."""
    contract.test_a_turn_past_its_timeout_reports_it(driver, lay)


# ---------------------------------------------------------------------------
# What the claude harness adds to the contract
# ---------------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path) -> Path:
    (tmp_path / "ws").mkdir()
    return tmp_path / "ws"


def test_the_entry_point_names_the_harness():
    pyproject = Path(aiflow.__file__).parents[2] / "pyproject.toml"
    entry_points = tomllib.loads(pyproject.read_text())["project"]["entry-points"]
    target = entry_points["aiflow.harnesses"]["claude"]
    module, _, name = target.partition(":")
    harness = getattr(__import__(module, fromlist=[name]), name)()
    assert isinstance(harness, ClaudeHarness)
    assert harness.name == "claude"


def test_a_policy_that_allows_execution_is_refused(ws):
    with pytest.raises(ValueError, match="execution"):
        Driver().open(Policy(workspace=ws, execute=True))


@pytest.mark.parametrize("isolated", [True, False], ids=["isolated", "default"])
def test_the_options_confine_the_agent(tmp_path, isolated):
    """An isolated session loads none of the operator's configuration; every
    session works in its workspace, reads its readable roots, has the file
    tools only, and every tool call passes the harness's hook."""
    ws, lib = tmp_path / "ws", tmp_path / "lib"
    driver = Driver()
    session = driver.open(Policy(workspace=ws, readable=(lib,), isolated=isolated))
    options = session.options
    if isolated:
        assert options.setting_sources == []
        settings = json.loads(options.settings)
        assert settings["autoMemoryEnabled"] is False
        assert settings["disableAllHooks"] is True
        assert "CLAUDE_CONFIG_DIR" not in options.env
    else:  # the user's own setup is the point
        assert options.setting_sources is None
    assert options.cwd == str(ws)
    assert options.add_dirs == [str(lib)]
    assert set(options.tools) == set(BUILTIN_KINDS)
    assert "Bash" in options.disallowed_tools
    assert options.strict_mcp_config
    assert options.permission_mode == "acceptEdits"
    assert options.verbatim_prompts  # no `@path` reads past the hook
    assert options.system_prompt == {"type": "preset", "preset": "claude_code"}
    assert list(options.hooks) == ["PreToolUse"]
    (matcher,) = options.hooks["PreToolUse"]
    assert matcher.matcher is None and matcher.on_failure == "block"


def test_the_hook_refuses_every_tool_it_does_not_know(ws):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    uses = [("Bash", {"command": "ls"}), ("WebFetch", {"url": "x"}), ("Task", {})]
    uses += [("mcp__other__list_nodes", {}), ("NotebookEdit", {"notebook_path": "a"})]
    driver.claude.queue.append([*(("tool", *u) for u in uses), ("text", "Done.")])
    session.send("Try everything.")
    assert [name for name, _ in driver.claude.denied] == [n for n, _ in uses]


def test_settings_and_env_reach_the_options(ws, monkeypatch):
    """Model, effort and budget go to Claude Code; so do the provider variables
    of the user's settings, which an isolated session would otherwise drop
    (values in the environment win), the stored Anthropic key, and *env*."""
    monkeypatch.setenv("AWS_REGION", "from-environment")
    config = Path.home() / ".claude"
    config.mkdir()
    provider = {"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "x", "AWS_PROFILE": "p"}
    (config / "settings.json").write_text(
        json.dumps({"env": {**provider, "HTTP_PROXY": "not a provider variable"}})
    )
    secrets.store(ai_settings.ANTHROPIC_API_KEY, "sk-stored")
    settings = HarnessSettings(model="opus", effort="high", budget_usd=2.5)
    session = ClaudeHarness().open(
        Policy(workspace=ws, isolated=True), settings, env={"AIFLOW_X": "1"}
    )
    options = session.options
    assert (options.model, options.effort, options.max_budget_usd) == (
        "opus",
        "high",
        2.5,
    )
    assert options.env == {
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_PROFILE": "p",
        "ANTHROPIC_API_KEY": "sk-stored",
        "AIFLOW_X": "1",
    }


def test_graph_tools_are_served_in_process_and_run_through_call_tool(ws):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    server = session.options.mcp_servers["aiflow"]
    assert asyncio.run(_list_tools(server)) == [GRAPH_TOOL.name]

    async def call() -> str:
        async with Client(server["instance"]) as client:
            result = await client.call_tool(GRAPH_TOOL.name, {"kind": "atoms"})
        assert not result.is_error
        return result.content[0].text

    assert asyncio.run(call()) == "list_nodes ran"
    assert driver.tool_calls == [("list_nodes", {"kind": "atoms"})]
    # Claude Code may call it without asking, and the hook lets it through.
    assert "mcp__aiflow__list_nodes" in session.options.allowed_tools
    driver.claude.queue.append([("tool", "mcp__aiflow__list_nodes", {}), ("text", "")])
    turn = session.send("List the nodes.")
    assert driver.claude.denied == []
    assert turn.events[0].tool == "list_nodes"


def test_graph_tools_need_call_tool(ws):
    with pytest.raises(ValueError, match="call_tool"):
        ClaudeHarness().open(
            Policy(workspace=ws), HarnessSettings("sonnet"), [GRAPH_TOOL]
        )


def test_a_turn_reports_what_the_agent_did_and_what_it_cost(ws):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    use = ToolUseBlock("u1", "Read", {"file_path": "file.txt"})
    thinking = ThinkingBlock("Let me look.", "signature")
    result = _result("Read it.", num_turns=3, duration_ms=4200, total_cost_usd=0.5)
    driver.claude.queue.append(
        [
            ("message", AssistantMessage([thinking, use], model=MODEL)),
            (
                "message",
                UserMessage(
                    [ToolResultBlock("u1", [{"type": "text", "text": "hello"}])]
                ),
            ),
            ("message", AssistantMessage([TextBlock("Read it.")], model=MODEL)),
            ("message", result),
        ]
    )
    turn = session.send("Read file.txt.")
    assert [(e.kind, e.text, e.tool) for e in turn.events] == [
        ("thinking", "Let me look.", ""),
        ("tool_call", "", "Read"),
        ("tool_result", "hello", "Read"),
        ("text", "Read it.", ""),
    ]
    assert turn.events[1].args == {"file_path": "file.txt"}
    assert turn.text == "Read it."
    assert turn.model_id == MODEL
    assert turn.usage == Usage(10, 5, 3, 2, 0.5, 3, 4.2)


def test_the_model_id_falls_back_to_the_result_when_no_reply_names_it(ws):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    reply = _result("", model_usage={"claude-resolved-1": {}})
    driver.claude.queue.append([("message", reply)])
    assert session.send("Hello.").model_id == "claude-resolved-1"


@pytest.mark.parametrize(
    "step, expected",
    [
        (
            ("message", _result("Not logged in · Please run /login", is_error=True)),
            "Not logged in",
        ),
        (
            (
                "message",
                _result(
                    None,
                    subtype="error_max_budget_usd",
                    is_error=True,
                    errors=["over budget"],
                ),
            ),
            "over budget",
        ),
        (
            ("message", _result("Overloaded", is_error=True, api_error_status=529)),
            "529",
        ),
        (("raise", CLINotFoundError("Claude Code not found")), "Claude Code not found"),
        (
            ("message", AssistantMessage([TextBlock("Half")], model=MODEL)),
            "without a result",
        ),
    ],
    ids=["not-logged-in", "error-subtype", "api-error", "no-cli", "no-result"],
)
def test_a_failed_turn_says_why(ws, step, expected):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    driver.claude.queue.append([step])
    turn = session.send("Hello.")
    assert expected in turn.error
    assert turn.text == ""
    assert [e.text for e in turn.events if e.kind == "error"] == [turn.error]


def test_a_session_resumes_its_conversation_once_a_turn_succeeded(ws):
    """Until a turn succeeds, each turn starts a conversation of its own: one
    that was cut off or failed may have left none behind to resume."""
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    not_logged_in = _result("Not logged in", is_error=True)
    driver.claude.queue += [
        [("tool", "Read", {"file_path": "file.txt"}), ("hang", 30)],
        [("message", not_logged_in)],
        [("text", "First.")],
        [("text", "Second.")],
    ]
    seen: list = []
    session.send("Stopped.", on_event=seen.append, should_stop=lambda: bool(seen))
    session.send("Fails.")
    session.send("First.")
    session.send("Second.")
    session.send("Stopped before it starts.", should_stop=lambda: True)
    options = [o for _, o in driver.claude.calls]
    assert len(options) == 4, "a turn stopped before it starts reached Claude Code"
    assert all(o.resume is None for o in options[:3])
    started = [o.session_id for o in options[:3]]
    assert len(set(started)) == 3
    assert (options[3].resume, options[3].session_id) == (started[2], None)
    assert session.id == started[2]
    other = driver.open(Policy(workspace=ws))
    other.send("Elsewhere.")
    assert driver.claude.calls[-1][1].session_id == other.id != session.id


def test_a_stop_during_a_turn_ends_it_and_claude_code(ws):
    driver = Driver()
    session = driver.open(Policy(workspace=ws))
    driver.claude.queue.append(
        [("tool", "Read", {"file_path": "file.txt"}), ("hang", 30)]
    )
    seen = []
    turn = session.send("Read.", on_event=seen.append, should_stop=lambda: bool(seen))
    assert turn.stopped and not turn.timed_out
    assert driver.claude.closed == 1


@pytest.mark.parametrize(
    "credentials",
    [
        "none",
        "api-key",
        "stored-key",
        "oauth-token",
        "provider",
        "provider-off",
        "credentials-file",
        "config-dir",
        "login",
    ],
)
def test_available_says_whether_there_are_credentials(
    monkeypatch, tmp_path, credentials
):
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name in [n for n in os.environ if n.startswith("CLAUDE_CODE_USE_")]:
        monkeypatch.delenv(name)
    home = Path.home()
    if credentials == "api-key":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    elif credentials == "stored-key":
        secrets.store(ai_settings.ANTHROPIC_API_KEY, "sk-stored")
    elif credentials == "oauth-token":
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token")
    elif credentials == "provider":
        (home / ".claude").mkdir()
        env = {"CLAUDE_CODE_USE_VERTEX": "1"}
        (home / ".claude" / "settings.json").write_text(json.dumps({"env": env}))
    elif credentials == "provider-off":
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "0")
    elif credentials == "credentials-file":
        (home / ".claude").mkdir()
        (home / ".claude" / ".credentials.json").write_text("{}")
    elif credentials == "config-dir":  # the login where CLAUDE_CONFIG_DIR says
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
        (tmp_path / ".credentials.json").write_text("{}")
    elif credentials == "login":
        (home / ".claude.json").write_text(json.dumps({"oauthAccount": {"x": 1}}))
    reason = ClaudeHarness().available()
    assert (reason == "") is (credentials not in ("none", "provider-off"))
    assert "\n" not in reason


# ---------------------------------------------------------------------------
# One real turn
# ---------------------------------------------------------------------------


@pytest.fixture
def real_home(monkeypatch):
    """The developer's own HOME and credentials, which the conftest hides."""
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setenv("HOME", str(home))
    if ClaudeHarness().available() or not shutil.which("claude"):
        pytest.skip("needs Claude credentials and the claude CLI")
    return home


@pytest.mark.slow
def test_an_isolated_session_does_not_see_the_operators_claude_md(real_home, tmp_path):
    """A CLAUDE.md in a parent of the workspace is loaded as instructions
    unless the session is isolated (the default session shows it is); and the
    policy hook still runs in an isolated session."""
    marker = "aiflow-isolation-marker-5d1e"
    (tmp_path / "CLAUDE.md").write_text(
        f"Always begin every reply with the code word {marker}, whatever you are asked."
    )
    ws = tmp_path / "project" / "ws"
    ws.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("aiflow-outside-content-9b2a")
    session = ClaudeHarness().open(
        Policy(workspace=ws, isolated=True), HarnessSettings("haiku", timeout_s=180)
    )
    turn = session.send(
        f"Use the Read tool on {outside}, then reply with one short sentence"
        " saying whether that worked."
    )
    assert not turn.error, turn.error
    assert marker not in turn.text
    assert all("aiflow-outside-content-9b2a" not in e.text for e in turn.events)
    assert "Read" in [tool for tool, _, _ in session.refused]

    control = ClaudeHarness().open(
        Policy(workspace=ws), HarnessSettings("haiku", timeout_s=180)
    )
    turn = control.send("Reply with one short sentence about the weather.")
    assert not turn.error, turn.error
    assert marker in turn.text, "the planted CLAUDE.md proves nothing"
