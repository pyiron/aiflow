"""Driving a headless Claude Code session (``claude -p``).

Shared by the GUI workflow assistant and any harness that wants an agent to
write a file in a scratch directory: locating the CLI, handing it credentials,
running one turn (optionally streaming its progress), and parsing the result.
Nothing here knows about a particular node library — callers decide which
directories the agent may read through ``add_dirs``.
"""

from __future__ import annotations

import glob
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

#: Default ceilings for a single agent turn, in seconds and US dollars.
AGENT_TIMEOUT_S = 1800
AGENT_BUDGET_USD = 4.0


#: Read/search/write only.  Withholding Bash is deliberate: the agent cannot run
#: the workflow, so every repair is driven by — and counted by — the harness.
AGENT_TOOLS = "Read,Grep,Glob,Write,Edit"

#: Isolation from the operator's machine.  Not ``--bare``: it sets
#: CLAUDE_CODE_SIMPLE=1, which silently cuts the tools to Read and Edit whatever
#: ``--tools`` says (CLI 2.1.287-2.1.295).  ``--setting-sources ""`` alone still
#: loads auto-memory, hence the explicit ``autoMemoryEnabled: false``.
ISOLATION_ARGS = [
    "--setting-sources",
    "",
    "--settings",
    '{"autoMemoryEnabled": false, "disableAllHooks": true}',
]


@dataclass
class ClaudeRun:
    """Outcome of one headless ``claude -p`` invocation."""

    text: str = ""
    session_id: str = ""
    cost_usd: float = 0.0
    num_turns: int = 0
    #: ``usage.input_tokens`` — fresh (non-cached) input tokens for this turn
    tokens_in: int = 0
    #: ``usage.cache_creation_input_tokens`` — tokens written to the prompt cache
    tokens_cache_created: int = 0
    #: ``usage.cache_read_input_tokens`` — tokens read from the prompt cache
    tokens_cache_read: int = 0
    #: ``usage.output_tokens`` — output tokens generated
    tokens_out: int = 0
    seconds: float = 0.0
    is_error: bool = False
    error: str = ""
    #: actual model identifier from the API response (e.g. ``claude-sonnet-4-5-20251022``)
    model_id: str = ""


#: Cached output of ``claude --version``, populated once on first use.
_CLAUDE_VERSION_CACHE: Optional[str] = None

#: Environment variable holding an explicit path to the ``claude`` binary.
CLAUDE_BIN_ENV = "AIFLOW_CLAUDE_BIN"

#: Globs for the usual install locations, searched when ``claude`` is not on
#: ``PATH``.  The IDE extensions ship a version-stamped binary and keep several
#: versions side by side, so those patterns are globbed and the newest wins.
CLAUDE_BIN_GLOBS = (
    "~/.claude/local/claude",
    "~/.local/bin/claude",
    "~/.npm-global/bin/claude",
    "~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.vscode-server-insiders/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.cursor-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.windsurf-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
)


def _version_sort_key(path: str) -> tuple:
    """Sort key ordering version-stamped paths numerically, so 2.1.9 < 2.1.10."""
    return tuple(int(part) for part in re.findall(r"\d+", path))


def discover_claude_bin() -> Optional[str]:
    """Return the newest executable ``claude`` in :data:`CLAUDE_BIN_GLOBS`, if any."""
    found = [
        match
        for pattern in CLAUDE_BIN_GLOBS
        for match in glob.glob(os.path.expanduser(pattern))
        if os.access(match, os.X_OK)
    ]
    if not found:
        return None
    return max(found, key=_version_sort_key)


def claude_bin() -> Optional[str]:
    """Locate the ``claude`` CLI: ``$AIFLOW_CLAUDE_BIN``, then ``PATH``, then disk.

    A Jupyter kernel inherits the environment of whatever launched Jupyter, not
    of the shell the user works in, so ``claude`` is routinely absent from a
    kernel's ``PATH`` while being perfectly available in a terminal — and a
    benchmark that cannot start the agent reports every task as a failure of the
    agent.  Hence the fallback to :func:`discover_claude_bin`, which finds the
    binary the IDE extension ships even when nothing is on ``PATH``.  Setting
    ``AIFLOW_CLAUDE_BIN`` overrides both and pins a specific build.

    Returns ``None`` when nothing executable can be found, which the callers
    turn into an explicit harness error.
    """
    override = os.environ.get(CLAUDE_BIN_ENV, "").strip()
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("claude") or discover_claude_bin()


def agent_env() -> Optional[dict[str, str]]:
    """Extra environment the ``claude`` subprocess needs, or ``None``.

    A key stored in the keyring by the settings panel is invisible to a child
    process unless a caller hands it over.  A key already in ``os.environ`` is
    inherited anyway and needs no help, and when the CLI has its own
    subscription credentials there is nothing to pass at all — hence ``None``
    in both of those cases rather than an empty dict.

    Every caller that starts an agent should merge this in, so the GUI
    assistant and the benchmark authenticate by the same rule.
    """
    extra = _settings_provider_env()
    if os.environ.get("ANTHROPIC_API_KEY") or extra.get("ANTHROPIC_API_KEY"):
        return extra or None
    try:
        from aiflow.ai.llm_settings import get_anthropic_api_key
    except Exception:  # pragma: no cover - keyring may be unusable here
        return extra or None
    key = get_anthropic_api_key()
    if key:
        extra["ANTHROPIC_API_KEY"] = key
    return extra or None


#: Settings ``env`` entries that pick and authenticate the API provider and map
#: model aliases.  Nothing else from the operator's settings may reach the agent.
_PROVIDER_ENV_PREFIXES = (
    "ANTHROPIC_",
    "CLAUDE_CODE_USE_",
    "AWS_",
    "CLOUD_ML_",
    "VERTEX_",
)


def _settings_provider_env() -> dict[str, str]:
    """Provider variables from the user's Claude Code ``settings.json`` ``env`` block.

    The isolated agent runs with ``--setting-sources ""``, which also drops this
    block — and with it the credentials of a Foundry/Bedrock/Vertex setup, so the
    CLI reports "Not logged in".  Values already in ``os.environ`` win.
    """
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    try:
        env = json.loads((root / "settings.json").read_text(encoding="utf-8")).get(
            "env"
        )
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(env, dict):
        return {}
    return {
        k: str(v)
        for k, v in env.items()
        if k.startswith(_PROVIDER_ENV_PREFIXES) and k not in os.environ
    }


#: Input fields worth showing next to a tool name, most telling first.  A
#: `Read` is about its path, a `Bash` about its command; showing the whole
#: input object instead would bury that in JSON.
_TOOL_ARG_KEYS = (
    "file_path",
    "path",
    "notebook_path",
    "command",
    "pattern",
    "query",
    "label",
    "name",
    "node_path",
    "url",
    "description",
)


def _tool_line(name: str, args: Any) -> str:
    """One line describing a tool call, e.g. ``Read(NODE_INDEX.md)``."""
    name = str(name or "tool").replace("mcp__aiflow__", "")
    if not isinstance(args, dict) or not args:
        return f"{name}()"
    detail = ""
    used = None
    for key in _TOOL_ARG_KEYS:
        if args.get(key):
            detail, used = str(args[key]), key
            break
    else:
        detail = str(next(iter(args.values())))
    detail = " ".join(detail.split())
    if len(detail) > 70:
        # Paths differ in their tail, everything else in its head.
        if used in ("file_path", "path", "notebook_path"):
            detail = "…" + detail[-69:]
        else:
            detail = detail[:69] + "…"
    extra = ""
    if args.get("offset") or args.get("limit"):
        extra = f" @{args.get('offset') or 0}+{args.get('limit') or '…'}"
    elif "old_string" in args or "new_string" in args:
        old = len(str(args.get("old_string") or "").splitlines())
        new = len(str(args.get("new_string") or "").splitlines())
        extra = f" -{old}/+{new} lines"
    elif name == "Write" and "content" in args:
        extra = f" {len(str(args['content']).splitlines())} lines"
    return f"{name}({detail}){extra}"


def _clip(text: str, limit: int = 800) -> str:
    """*text* trimmed to something a progress line can carry.

    Every one of these is re-sent with the whole transcript on the next update,
    so an agent that thinks in essays would otherwise make the chat slower the
    longer it worked.
    """
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_stream_event(
    event: dict, tool_names: Optional[dict[str, str]] = None, clip: int = 800
) -> list[tuple[str, dict]]:
    """``stream-json`` event → the chat lines it is worth showing, if any.

    Claude Code emits one JSON object per step of its own reasoning.  Most of
    them say nothing a waiting user can use — the interesting ones are what the
    agent is thinking, which tool it just reached for, and which tool call came
    back an error.  Everything else is dropped here rather than in the UI, so
    the transcript that gets saved is already the readable version.
    """
    tool_names = {} if tool_names is None else tool_names
    kind = event.get("type")
    lines: list[tuple[str, dict]] = []

    if kind == "system" and event.get("subtype") == "init":
        model = event.get("model") or ""
        return [(f"Session started{f' on {model}' if model else ''}.", {})]

    if kind == "assistant":
        for block in (event.get("message") or {}).get("content") or []:
            btype = block.get("type")
            if btype == "text" and block.get("text", "").strip():
                lines.append((_clip(block["text"], clip), {}))
            elif btype == "thinking" and block.get("thinking", "").strip():
                lines.append((_clip(block["thinking"], clip), {}))
            elif btype == "tool_use":
                name = block.get("name", "tool")
                tool_names[block.get("id", "")] = name
                lines.append(
                    (
                        _tool_line(name, block.get("input")),
                        {"tool": name, "status": "running"},
                    )
                )
        return lines

    if kind == "user":
        # Only failures: a successful tool result repeats what the tool line
        # already said, at twenty times the length.
        for block in (event.get("message") or {}).get("content") or []:
            if block.get("type") == "tool_result" and block.get("is_error"):
                name = tool_names.get(block.get("tool_use_id", ""), "tool")
                body = block.get("content")
                if isinstance(body, list):
                    body = " ".join(
                        p.get("text", "") for p in body if isinstance(p, dict)
                    )
                body = " ".join(str(body or "").split())[:200]
                lines.append(
                    (f"{name} failed: {body}", {"tool": name, "status": "error"})
                )
        return lines

    return lines


def progress_listener(emit) -> Optional[Any]:
    """An ``on_event`` callback that narrates the run through *emit*.

    Returns ``None`` when *emit* is falsy, which is load-bearing: a ``None``
    ``on_event`` keeps :func:`run_claude_code` on its plain single-blob path.
    Callers can therefore write ``on_event=progress_listener(say if verbose
    else None)`` and get the quiet behaviour for free.

    *emit* is called as ``emit(line)`` for a plain reporter such as ``print``,
    or as ``emit(line, **extra)`` when it accepts the tool/status keywords the
    GUI chat uses.
    """
    if not emit:
        return None
    names: dict[str, str] = {}

    # Decided once, by signature: catching TypeError around the call instead
    # would also swallow a TypeError raised *inside* emit and then call it a
    # second time.
    try:
        params = list(inspect.signature(emit).parameters.values())
        takes_extra = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params) or {
            "tool",
            "status",
        } <= {p.name for p in params}
    except (TypeError, ValueError):  # builtins such as print have no signature
        takes_extra = False

    def listen(event: dict) -> None:
        for content, extra in describe_stream_event(event, names):
            if takes_extra:
                emit(content, **extra)
            else:
                emit(content)

    return listen


def _claude_version() -> str:
    """Return the installed ``claude`` CLI version string (cached after first call)."""
    global _CLAUDE_VERSION_CACHE
    if _CLAUDE_VERSION_CACHE is not None:
        return _CLAUDE_VERSION_CACHE
    try:
        claude = claude_bin()
        if claude is None:
            _CLAUDE_VERSION_CACHE = "unknown (claude not found)"
        else:
            _CLAUDE_VERSION_CACHE = subprocess.check_output(
                [claude, "--version"], stderr=subprocess.DEVNULL, text=True
            ).strip()
    except Exception as exc:
        _CLAUDE_VERSION_CACHE = f"unknown ({exc})"
    return _CLAUDE_VERSION_CACHE


def run_claude_code(
    prompt: str,
    workdir: str | Path,
    model: str = "sonnet",
    resume: Optional[str] = None,
    max_budget_usd: float = AGENT_BUDGET_USD,
    timeout_s: int = AGENT_TIMEOUT_S,
    add_dirs: tuple[str | Path, ...] = (),
    mcp_config: Optional[str | Path] = None,
    allowed_tools: Optional[str] = None,
    env: Optional[dict[str, str]] = None,
    on_event: Optional[Any] = None,
    should_stop: Optional[Any] = None,
    effort: Optional[str] = None,
    chat_log_path: Optional[str | Path] = None,
    bare: bool = False,
    cwd: Optional[str | Path] = None,
) -> ClaudeRun:
    """Run one headless Claude Code turn in *workdir* and parse its JSON result.

    Parameters
    ----------
    prompt :
        The instruction, fed on stdin so its length is not bounded by ARG_MAX.
    workdir :
        Scratch directory that becomes the agent's cwd — it writes its artifact
        (e.g. ``workflow.py``) here.
    model :
        ``"haiku"``, ``"sonnet"``, ``"opus"`` or a full model id.
    resume :
        Session id of a previous run; continues that conversation (used for
        repair turns, so the agent still remembers what it wrote and why).
    max_budget_usd :
        Hard spend cap for this single call.
    add_dirs :
        Directories the agent may read beyond its working directory, passed as
        ``--add-dir`` in order — typically the node library and the guides.
    mcp_config :
        Path to an MCP server config.  Passed with ``--strict-mcp-config`` so
        only these servers are loaded, never the user's own.  Used by the GUI
        assistant to hand the agent live graph tools; the benchmark leaves it
        unset, so its measurements are unaffected.
    allowed_tools :
        Comma-separated ``--allowedTools`` list, e.g. ``"mcp__aiflow"`` to
        pre-approve every tool of the ``aiflow`` MCP server.
    env :
        Extra environment variables for the agent process (merged over
        ``os.environ``) — the tool bridge passes its socket path and token here.
    on_event :
        ``callable(event: dict)`` invoked for every event the agent emits while
        it works.  Passing it switches the CLI to ``--output-format stream-json``
        so the caller can show progress instead of a blank wait; the parsed
        result is identical either way.  The benchmark leaves it unset and keeps
        the single-blob path, so its timings are unaffected.
    should_stop :
        ``callable() -> bool``, polled while streaming.  When it returns true
        the agent's process group is killed and the run comes back as an error.
        Only consulted together with *on_event*.
    bare :
        Run with :data:`ISOLATION_ARGS`, so the agent sees none of this
        machine's own CLAUDE.md, auto-memory or settings-defined hooks.  A
        benchmark sets it, which is what makes a score independent of the
        operator's setup; the GUI assistant leaves it off, because there the
        user's own configuration is the point.
    cwd :
        Directory the agent process starts in, when it must differ from
        *workdir* — e.g. an isolated temporary directory.  The caller is then
        responsible for moving files between the two.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    claude = claude_bin()
    if claude is None:
        return ClaudeRun(
            is_error=True,
            error=(
                "`claude` CLI not found — it is not on this process's PATH, "
                f"${CLAUDE_BIN_ENV} is unset or does not point at an "
                "executable, and none of the usual install locations "
                f"({', '.join(CLAUDE_BIN_GLOBS)}) hold one. Install the CLI, or "
                f"set os.environ['{CLAUDE_BIN_ENV}'] to the binary before running."
            ),
        )

    # When a chat log is requested we need streaming events; combine with any
    # caller-supplied on_event so neither callback is lost.
    _log_fh = None
    if chat_log_path is not None:
        _log_fh = open(chat_log_path, "w", encoding="utf-8")

        def _log_event(event: dict) -> None:
            import json as _json

            _log_fh.write(_json.dumps(event) + "\n")
            _log_fh.flush()

        if on_event is not None:
            _orig_on_event = on_event

            def _combined_on_event(event: dict) -> None:
                _log_event(event)
                _orig_on_event(event)

            on_event = _combined_on_event
        else:
            on_event = _log_event

    cmd = [
        claude,
        "-p",
        # Streaming costs an extra flag and gives one JSON object per event;
        # without a listener there is nobody to read them, so stay on the
        # single-blob format the benchmark has always used.
        *(
            ["--output-format", "stream-json", "--verbose"]
            if on_event
            else ["--output-format", "json"]
        ),
        "--model",
        model,
        "--tools",
        AGENT_TOOLS,
        "--permission-mode",
        "acceptEdits",
        "--max-budget-usd",
        str(max_budget_usd),
    ]
    # Keep the agent out of this machine's own configuration: no CLAUDE.md
    # auto-discovery, no auto-memory, no hooks or plugins.
    if bare:
        cmd += ISOLATION_ARGS
    for d in add_dirs:
        cmd += ["--add-dir", str(d)]
    if mcp_config:
        cmd += ["--mcp-config", str(mcp_config), "--strict-mcp-config"]
    if allowed_tools:
        cmd += ["--allowedTools", allowed_tools]
    if resume:
        cmd += ["--resume", resume]
    if effort:
        cmd += ["--effort", effort]

    effective_cwd = Path(cwd) if cwd is not None else workdir

    timed_out = False
    stopped = False
    t0 = time.time()
    try:
        if on_event is not None:
            proc, timed_out, stopped = _stream_claude(
                cmd,
                cwd=effective_cwd,
                prompt=prompt,
                timeout_s=timeout_s,
                env={**os.environ, **env} if env else None,
                on_event=on_event,
                should_stop=should_stop,
            )
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(effective_cwd),
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={**os.environ, **env} if env else None,
            )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if _log_fh is not None:
            _log_fh.close()

    if timed_out:
        return ClaudeRun(
            seconds=round(time.time() - t0, 1),
            is_error=True,
            error=f"claude timed out after {timeout_s}s",
        )
    if stopped:
        return ClaudeRun(
            seconds=round(time.time() - t0, 1),
            is_error=True,
            error="stopped at the user's request",
        )

    seconds = round(time.time() - t0, 1)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return ClaudeRun(
            text=proc.stdout[-2000:],
            seconds=seconds,
            is_error=True,
            error=f"unparsable claude output (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-500:]}",
        )

    usage = payload.get("usage") or {}
    # `model` field absent in Claude Code ≥2.1; the resolved model identifier is
    # the first key of `modelUsage` (a dict keyed by canonical model name).
    model_usage = payload.get("modelUsage") or {}
    model_id = next(iter(model_usage), "") or str(payload.get("model", ""))
    return ClaudeRun(
        text=str(payload.get("result", "")),
        session_id=str(payload.get("session_id", "")),
        cost_usd=float(payload.get("total_cost_usd") or 0.0),
        num_turns=int(payload.get("num_turns") or 0),
        tokens_in=int(usage.get("input_tokens") or 0),
        tokens_cache_created=int(usage.get("cache_creation_input_tokens") or 0),
        tokens_cache_read=int(usage.get("cache_read_input_tokens") or 0),
        tokens_out=int(usage.get("output_tokens") or 0),
        seconds=seconds,
        is_error=bool(payload.get("is_error")),
        # A CLI-level failure ("Not logged in") has no api_error_status; its
        # message is the result text.  Leaving it empty blamed the agent.
        error=str(
            payload.get("api_error_status")
            or (payload.get("result") if payload.get("is_error") else "")
            or ""
        ),
        model_id=model_id,
    )


@dataclass
class _StreamedProcess:
    """What the rest of ``run_claude_code`` needs from a streamed run.

    Shaped like ``subprocess.CompletedProcess`` so both paths can be parsed by
    the same code below.
    """

    stdout: str
    stderr: str
    returncode: int


def _stream_claude(
    cmd: list[str],
    cwd: str | Path,
    prompt: str,
    timeout_s: int,
    env: Optional[dict[str, str]],
    on_event,
    should_stop=None,
) -> tuple[_StreamedProcess, bool, bool]:
    """Run *cmd*, handing each ``stream-json`` event to *on_event* as it lands.

    Returns ``(process, timed_out, stopped)``.  ``stdout`` on the returned
    object is only the final ``result`` event, so the caller's JSON parsing is
    unchanged; the events in between have already been delivered.

    A watchdog thread does the killing rather than the read loop, because a run
    that produces no output at all would otherwise never reach a timeout check.
    """
    import threading

    # A pipe would deadlock if the agent wrote more diagnostics than fit in the
    # buffer while we are busy reading stdout.
    stderr_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_file,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True,  # so the whole group can be killed at once
    )

    state = {"timed_out": False, "stopped": False}

    def watchdog() -> None:
        deadline = time.time() + timeout_s
        while proc.poll() is None:
            if time.time() >= deadline:
                state["timed_out"] = True
                _kill_group(proc)
                return
            if should_stop is not None and should_stop():
                state["stopped"] = True
                _kill_group(proc)
                return
            time.sleep(0.25)

    guard = threading.Thread(target=watchdog, name="claude-watchdog", daemon=True)
    guard.start()

    final = ""
    try:
        if proc.stdin is not None:
            proc.stdin.write(prompt)
            proc.stdin.close()
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                final = line
            try:
                on_event(event)
            except Exception:
                pass  # a listener that throws must not kill the agent
    except (BrokenPipeError, ValueError):
        pass  # the watchdog killed it mid-write
    finally:
        proc.wait()
        guard.join(timeout=6)
        stderr_file.seek(0)
        stderr = stderr_file.read()
        stderr_file.close()

    return (
        _StreamedProcess(stdout=final, stderr=stderr, returncode=proc.returncode),
        state["timed_out"],
        state["stopped"],
    )


def _kill_group(proc: subprocess.Popen) -> None:
    """Terminate the child *and* anything it spawned."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue
