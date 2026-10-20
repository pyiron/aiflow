"""Driving a headless Claude Code session.

No LLM is called: the CLI is replaced by a canned ``subprocess.run`` or, where
streaming and killing are what is checked, by a real stand-in process.
"""

import json
import subprocess
import sys
import time

import pytest

from aiflow.ai import claude_cli as cc


# --------------------------------------------------------------------------- #
#  Claude Code driver                                                          #
# --------------------------------------------------------------------------- #


CLAUDE_JSON = {
    "type": "result",
    "is_error": False,
    "result": "wrote workflow.py",
    "session_id": "sess-123",
    "total_cost_usd": 0.42,
    "num_turns": 7,
}


def _fake_claude(monkeypatch, payload=None, record=None):
    """Replace ``subprocess.run`` inside claude_cli with a canned reply."""

    def fake_run(cmd, **kwargs):
        if record is not None:
            record.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(payload if payload is not None else CLAUDE_JSON),
            stderr="",
        )

    monkeypatch.setattr(cc.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(cc.subprocess, "run", fake_run)


def test_run_claude_code_parses_the_json_result(monkeypatch, tmp_path):
    _fake_claude(monkeypatch)

    run = cc.run_claude_code("do the thing", workdir=tmp_path, model="sonnet")

    assert run.text == "wrote workflow.py"
    assert run.session_id == "sess-123"
    assert run.cost_usd == 0.42
    assert run.num_turns == 7
    assert not run.is_error


def test_run_claude_code_withholds_bash_and_passes_the_prompt_on_stdin(
    monkeypatch, tmp_path
):
    calls = []
    _fake_claude(monkeypatch, record=calls)

    cc.run_claude_code("prompt text", workdir=tmp_path, model="opus", resume="sess-abc")

    cmd, kwargs = calls[0]
    tools = cmd[cmd.index("--tools") + 1]
    assert "Bash" not in tools, "the agent must not be able to run the workflow itself"
    assert {"Read", "Write"} <= set(tools.split(","))
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[cmd.index("--resume") + 1] == "sess-abc"
    assert kwargs["input"] == "prompt text"
    assert kwargs["cwd"] == str(tmp_path)


def test_run_claude_code_reports_a_missing_cli(monkeypatch, tmp_path):
    monkeypatch.delenv(cc.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(cc.shutil, "which", lambda _: None)
    monkeypatch.setattr(cc, "discover_claude_bin", lambda: None)

    run = cc.run_claude_code("x", workdir=tmp_path)

    assert run.is_error and "not found" in run.error
    # The message has to name the way out: this failure mode costs a whole run.
    assert cc.CLAUDE_BIN_ENV in run.error


def test_claude_bin_discovers_an_ide_binary_that_is_not_on_the_path(
    monkeypatch, tmp_path
):
    """The IDE extension's binary is the only `claude` on some machines."""
    installed = tmp_path / "extensions" / "anthropic.claude-code-2.1.9" / "claude"
    installed.parent.mkdir(parents=True)
    installed.write_text("#!/bin/sh\n")
    installed.chmod(0o755)
    monkeypatch.delenv(cc.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(cc.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        cc, "CLAUDE_BIN_GLOBS", (str(tmp_path / "extensions" / "*" / "claude"),)
    )

    assert cc.claude_bin() == str(installed)


def test_discover_claude_bin_prefers_the_newest_version(monkeypatch, tmp_path):
    """Several extension versions coexist, and 2.1.10 is newer than 2.1.9."""
    for version in ("2.1.9", "2.1.10"):
        binary = tmp_path / f"anthropic.claude-code-{version}" / "claude"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
    monkeypatch.setattr(cc, "CLAUDE_BIN_GLOBS", (str(tmp_path / "*" / "claude"),))

    assert "2.1.10" in cc.discover_claude_bin()


def test_discover_claude_bin_ignores_a_non_executable_match(monkeypatch, tmp_path):
    dud = tmp_path / "claude"
    dud.write_text("not executable")
    monkeypatch.setattr(cc, "CLAUDE_BIN_GLOBS", (str(dud),))

    assert cc.discover_claude_bin() is None


def test_discover_claude_bin_returns_none_when_nothing_is_installed(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cc, "CLAUDE_BIN_GLOBS", (str(tmp_path / "nowhere" / "*"),))

    assert cc.discover_claude_bin() is None


# --------------------------------------------------------------------------- #
#  One connection, shared by the GUI assistant and the benchmark               #
# --------------------------------------------------------------------------- #


def test_agent_env_hands_over_a_keyring_key(monkeypatch, tmp_path):
    """A key the settings panel stored is invisible to a child process."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "aiflow.ai.llm_settings.get_anthropic_api_key", lambda: "sk-from-keyring"
    )

    assert cc.agent_env() == {"ANTHROPIC_API_KEY": "sk-from-keyring"}


def test_agent_env_adds_nothing_when_the_environment_already_has_the_key(
    monkeypatch, tmp_path
):
    """The subprocess inherits os.environ, so passing it again is noise."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-already-here")

    assert cc.agent_env() is None


def test_agent_env_adds_nothing_when_there_is_no_key(monkeypatch, tmp_path):
    """The CLI's own subscription credentials need no help from us."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("aiflow.ai.llm_settings.get_anthropic_api_key", lambda: None)

    assert cc.agent_env() is None


def test_progress_listener_without_a_reporter_is_none():
    """Load-bearing: a None on_event keeps run_claude_code off the stream path."""
    assert cc.progress_listener(None) is None


def test_progress_listener_narrates_a_tool_call():
    seen = []
    listen = cc.progress_listener(seen.append)

    listen(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Read",
                        "input": {"file_path": "NODE_INDEX.md"},
                    }
                ]
            },
        }
    )

    assert seen == ["Read(NODE_INDEX.md)"]


def test_progress_listener_passes_the_extras_to_a_reporter_that_wants_them():
    """The GUI chat colours tool lines; a plain print() must not see kwargs."""
    seen = []

    def chat(line, **extra):
        seen.append((line, extra))

    cc.progress_listener(chat)(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Write", "input": {}}
                ]
            },
        }
    )

    assert seen == [("Write()", {"tool": "Write", "status": "running"})]


def test_describe_stream_event_is_still_importable_from_the_assistant():
    """It moved to claude_cli; the assistant re-exports it for its importers."""
    from aiflow.ai import workflow_assistant as wa

    assert wa.describe_stream_event is cc.describe_stream_event


def test_claude_bin_prefers_an_explicit_override_over_the_path(monkeypatch):
    """A Jupyter kernel's PATH is not the user's PATH — the override is the fix."""
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/on/the/path/claude")
    monkeypatch.setenv(cc.CLAUDE_BIN_ENV, sys.executable)

    assert cc.claude_bin() == sys.executable


def test_claude_bin_rejects_an_override_that_is_not_executable(monkeypatch, tmp_path):
    """Silently falling back to PATH would hide the user's typo."""
    dud = tmp_path / "claude"
    dud.write_text("not executable")
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/on/the/path/claude")
    monkeypatch.setenv(cc.CLAUDE_BIN_ENV, str(dud))

    assert cc.claude_bin() is None


def test_claude_bin_falls_back_to_the_path_when_unset(monkeypatch):
    monkeypatch.delenv(cc.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/on/the/path/claude")

    assert cc.claude_bin() == "/on/the/path/claude"


def test_run_claude_code_reports_unparsable_output(monkeypatch, tmp_path):
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(
        cc.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, stdout="not json", stderr="boom"
        ),
    )

    run = cc.run_claude_code("x", workdir=tmp_path)

    assert run.is_error and "unparsable" in run.error


# --------------------------------------------------------------------------- #
#  Streaming: the run reported while it happens                                #
# --------------------------------------------------------------------------- #
#
#  These drive a real subprocess standing in for the CLI, because what is being
#  checked — that events arrive before the process exits, and that a stop
#  actually kills it — is exactly what a stubbed ``subprocess.run`` cannot show.


def _fake_cli(tmp_path, body: str):
    """A stand-in `claude` executable running *body*, with `sys` imported."""
    script = tmp_path / "fake_claude.py"
    script.write_text(f"import json, sys, time\n{body}\n")
    launcher = tmp_path / "claude"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(0o755)
    return launcher


def test_streaming_hands_over_each_event_as_it_lands(monkeypatch, tmp_path):
    seen, timestamps = [], []
    launcher = _fake_cli(
        tmp_path,
        "sys.stdin.read()\n"
        "for i in range(3):\n"
        '    print(json.dumps({"type": "assistant", "n": i}), flush=True)\n'
        "    time.sleep(0.05)\n"
        'print(json.dumps({"type": "result", "is_error": False, '
        '"result": "done", "session_id": "s-9", "total_cost_usd": 0.5}), flush=True)\n',
    )
    monkeypatch.setattr(cc.shutil, "which", lambda _: str(launcher))

    def on_event(event):
        seen.append(event)
        timestamps.append(time.time())

    run = cc.run_claude_code("prompt", workdir=tmp_path, on_event=on_event)
    finished = time.time()

    assert [e.get("n") for e in seen if e["type"] == "assistant"] == [0, 1, 2]
    # The agent sleeps 0.1 s after its first event, so an arrival time that
    # close to the end would mean the whole lot was delivered at once.
    assert finished - timestamps[0] >= 0.1, "events were reported only at the end"
    # The final event is still parsed exactly as the single-blob path does.
    assert run.text == "done"
    assert run.session_id == "s-9"
    assert run.cost_usd == 0.5
    assert not run.is_error


def test_streaming_is_only_asked_for_when_someone_is_listening(monkeypatch, tmp_path):
    calls = []
    _fake_claude(monkeypatch, record=calls)

    cc.run_claude_code("p", workdir=tmp_path)

    cmd = calls[0][0]
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert "--verbose" not in cmd


def test_a_listener_that_throws_does_not_take_the_agent_down(monkeypatch, tmp_path):
    launcher = _fake_cli(
        tmp_path,
        "sys.stdin.read()\n"
        'print(json.dumps({"type": "assistant"}), flush=True)\n'
        'print(json.dumps({"type": "result", "is_error": False, '
        '"result": "finished anyway"}), flush=True)\n',
    )
    monkeypatch.setattr(cc.shutil, "which", lambda _: str(launcher))

    def explode(event):
        raise RuntimeError("the panel is gone")

    run = cc.run_claude_code("p", workdir=tmp_path, on_event=explode)

    assert run.text == "finished anyway"


def test_a_stop_ends_the_run_without_waiting_for_the_agent(monkeypatch, tmp_path):
    launcher = _fake_cli(
        tmp_path,
        "sys.stdin.read()\n"
        'print(json.dumps({"type": "assistant"}), flush=True)\n'
        "time.sleep(60)\n",
    )
    monkeypatch.setattr(cc.shutil, "which", lambda _: str(launcher))
    stop = {"now": False}

    started = time.time()
    run = cc.run_claude_code(
        "p",
        workdir=tmp_path,
        timeout_s=60,
        on_event=lambda event: stop.__setitem__("now", True),
        should_stop=lambda: stop["now"],
    )

    assert run.is_error and "stopped" in run.error
    assert time.time() - started < 20, "the sleeping agent was waited out"


@pytest.mark.slow
def test_a_streamed_run_still_honours_its_timeout(monkeypatch, tmp_path):
    launcher = _fake_cli(tmp_path, "sys.stdin.read()\ntime.sleep(60)\n")
    monkeypatch.setattr(cc.shutil, "which", lambda _: str(launcher))

    run = cc.run_claude_code(
        "p", workdir=tmp_path, timeout_s=1, on_event=lambda event: None
    )

    assert run.is_error and "timed out" in run.error
