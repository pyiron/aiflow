"""The self-healing workflow assistant behind the GUI's AI panel.

:class:`AssistantSession` runs the shared generate → validate → repair loop
(:func:`aiflow.ai.loop.run_loop`) with the ``assistant`` prompt set, on the
harness named in :attr:`AssistantConfig.harness`, for one
:class:`~aiflow.ai.host.AssistantHost`: the widget, or a headless
:class:`~aiflow.ai.headless.WorkflowHost`.  What the loop judges and repairs is
``workflow.py`` in the run's scratch directory; what passes goes onto the host's
canvas, and must survive being stored and read back from there.

Two settings matter because there is a user present:

* **Mode.**  ``create`` writes a workflow from nothing; ``edit`` starts from the
  code of whatever is on the canvas and changes only what was asked for.
* **Verification depth.**  ``verify="executes"`` requires ``wf.run()`` to
  complete, ``verify="constructs"`` stops before anything is executed — for
  workflows whose cost or side effects make an automatic trial run unwelcome.

The assistant does not depend on any node library.  It composes from every
library :mod:`aiflow.discovery` finds, and writes new nodes only into the
``custom_nodes`` package; without a library it writes every node itself.
"""

from __future__ import annotations

import contextvars
import json
import re
import shutil
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from aiflow.ai.graph_tools import NOT_RUN, TOOL_SPECS, GraphToolContext
from aiflow.ai.harness import Harness, HarnessSettings, Policy, Usage, get_harness
from aiflow.ai.host import AssistantHost
from aiflow.ai.loop import (  # noqa: F401  (the guides are re-exported for aiflow_evals)
    GUIDES_DIR,
    NO_FILE,
    WORKFLOW_GUIDE,
    WORKFLOW_OPT_GUIDE,
    library_prompt_values,
    load_prompt_set,
    run_loop,
    workflow_artifact,
)
from aiflow.ai.node_index import write_node_index
from aiflow.ai.settings import AssistantConfig, load_config
from aiflow.core.settings import storage_paths
from aiflow.discovery import NodeDiscovery, get_discovery

# --------------------------------------------------------------------------- #
#  Models                                                                      #
# --------------------------------------------------------------------------- #


def available_models(harness_name: str) -> list[str]:
    """The models to suggest for harness *harness_name*, its default first.

    :class:`KeyError` if no such harness is installed.
    """
    return get_harness(harness_name).models()


def _model_for(config: AssistantConfig, harness: Harness) -> str:
    """The model to ask *harness* for: the configured one, else its first suggestion."""
    return (config.model or "").strip() or next(iter(harness.models()), "")


def check_model(config: AssistantConfig) -> dict[str, str]:
    """Whether the configured harness can use ``config.model``.

    A model the harness suggests is ``ok``; any other is ``unchecked``, since
    harnesses accept ids they do not list (``claude-haiku-4-5-20251001``) and
    there is no list that could stay current enough to say otherwise.  An
    empty model is ``replaced`` by the harness's first suggestion, and a
    harness that is not installed is ``invalid``.

    Returns the verdict as ``status``/``message``/``effective``, alongside the
    ``model`` and ``harness`` it was reached for — the panel asks one round
    trip behind the user's typing, and needs to know which answer it is
    looking at.
    """
    wanted = (config.model or "").strip()
    verdict = {"model": config.model or "", "harness": config.harness}
    try:
        harness = get_harness(config.harness)
        models = harness.models()
    except Exception as exc:
        return {
            **verdict,
            "effective": wanted,
            "status": "invalid",
            "message": f"The {config.harness} engine cannot be used here: {exc}",
        }
    effective = _model_for(config, harness)
    verdict["effective"] = effective
    if not wanted:
        return {
            **verdict,
            "status": "replaced",
            "message": f"No model set — {effective} will be used.",
        }
    if wanted in models:
        return {**verdict, "status": "ok", "message": f"{wanted} is available."}
    return {
        **verdict,
        "status": "unchecked",
        "message": f"'{wanted}' is not in the list and cannot be checked "
        "here; it will be sent as typed.",
    }


# --------------------------------------------------------------------------- #
#  Entry point for a host                                                      #
# --------------------------------------------------------------------------- #


@dataclass
class AssistantResult:
    """What one assistant run achieved, for the front end and for the tests.

    ``stage`` is the loop's last verdict (``"complete"`` when the workflow
    passed and is on the canvas); ``seconds`` the run's wall-clock time.
    """

    stage: str = NO_FILE
    error: str = ""
    code: str = ""
    repair_cycles: int = 0
    applied: bool = False
    cancelled: bool = False
    usage: Usage = Usage()
    seconds: float = 0.0


class AssistantSession:
    """One assistant run on *host*: what a front end calls.

    Construction picks the run's scratch directory and builds the tool context
    on the host, so the host can hold on to both — to answer the confirmations
    the tools ask for (:attr:`ctx`), and to file the directory with the chat
    (:attr:`session_dir`).  :meth:`run` then runs the assistant.

    Parameters
    ----------
    host :
        What the assistant edits, see :class:`~aiflow.ai.host.AssistantHost`.
    config :
        The run's settings; the stored ones when omitted.
    discovery :
        Where the run finds node libraries and writes new nodes; the process's
        :func:`~aiflow.discovery.get_discovery` when omitted.
    """

    def __init__(
        self,
        host: AssistantHost,
        config: AssistantConfig | None = None,
        discovery: NodeDiscovery | None = None,
    ):
        self.host = host
        self.config = config or load_config()
        #: The node libraries the run reads, and the package it writes nodes to.
        self.discovery = discovery if discovery is not None else get_discovery()
        #: The run's scratch directory: the agent's workspace.
        self.session_dir = _session_dir()
        #: The tools the run acts through, asking ``host.request_confirmation``.
        self.ctx = GraphToolContext(
            host,
            confirm=host.request_confirmation,
            auto_apply_code=(self.config.mode == "edit"),
            session_dir=self.session_dir,
            verify=self.config.verify,
            discovery=self.discovery,
        )

    def cancel_all(self) -> None:
        """Release every question the run is waiting on, unanswered, and ask
        nothing more (see :meth:`GraphToolContext.cancel_all`)."""
        self.ctx.cancel_all()

    def run(
        self, prompt: str, cancel: threading.Event | None = None
    ) -> AssistantResult:
        """Run the assistant on *prompt*; *cancel* stops it at the next turn.

        Called on a background thread by a front end, so anything raised here
        would otherwise vanish silently; it is caught and reported in the chat.
        """
        host, ctx, workspace = self.host, self.ctx, self.session_dir
        config = self.config
        emit = host.emit
        t0 = time.time()
        result = AssistantResult()

        edit = False
        if config.mode == "edit":
            if not getattr(ctx.graph, "nodes", None):
                emit(
                    "system",
                    "The canvas is empty — nothing to edit. Switching to 'create' mode.",
                    status="warn",
                )
                ctx.auto_apply_code = False
            else:
                current = ctx.call("get_workflow_code", {})
                if not current.startswith("Error"):
                    (workspace / "workflow.py").write_text(current, encoding="utf-8")
                    edit = True

        def deliver(code: str) -> tuple[str, str]:
            """Put *code*, which passed the ladder, onto the canvas.

            The canvas is the last rung, and it is two rungs deep.  It has its
            own importer, so source that validated as a file can still be
            turned down there; and what the canvas accepts still has to survive
            being stored and read back, which is the form the user will meet it
            in again.  Both are faults in the workflow like any other, which
            means they belong in front of a repair turn.
            """
            applied = ctx.call("apply_workflow_code", {"code": code})
            not_run = applied.startswith(NOT_RUN)
            on_canvas = not applied.startswith("Error") and not not_run
            result.applied = on_canvas
            if not (on_canvas or not_run):
                return "apply_fail", applied
            # A decline, or a Stop, is the user's answer, not something to
            # repair.  The listing rides along with the message, so the chat
            # keeps a record of what was built (its Restore button, the
            # History tab's versions).
            emit("system", applied, status="ok" if on_canvas else "warn", code=code)
            roundtrip = getattr(ctx, "roundtrip_canvas", None)
            if on_canvas and roundtrip is not None:
                failure = roundtrip()
                if failure:
                    # The canvas keeps the workflow that was applied — only the
                    # copy that came back is in doubt — so `applied` stays true.
                    return "reload_fail", failure
                emit(
                    "system",
                    "Stored and read back — the canvas holds the reloaded "
                    "workflow, description and all.",
                    status="ok",
                )
            return "complete", ""

        # A harness runs graph tools on threads of its own, which start with an
        # empty context; the kernel keeps what a widget update needs in
        # contextvars (ipykernel 7.0), so each call gets this run's back.
        run_context = list(contextvars.copy_context().items())

        def call_tool(name: str, args: Any) -> str:
            for var, value in run_context:
                var.set(value)
            return ctx.call(name, args)

        session = None
        try:
            harness = get_harness(config.harness)
            model = _model_for(config, harness)
            libraries = self.discovery.libraries()
            readable = [*(library.root for library in libraries), GUIDES_DIR]
            if libraries:
                try:
                    write_node_index(self.discovery, workspace)
                except Exception:
                    pass  # the prompt still names the library roots
            session = harness.open(
                Policy(workspace=workspace, readable=tuple(readable)),
                HarnessSettings(
                    model=model,
                    timeout_s=config.agent_timeout_s,
                    budget_usd=config.max_budget_usd,
                ),
                tools=TOOL_SPECS if config.use_tools else (),
                call_tool=call_tool if config.use_tools else None,
            )
            verb = "Editing the workflow" if edit else "Building a workflow"
            emit("system", f"{verb} with {model} …", status="running")
            outcome = run_loop(
                prompt,
                session,
                load_prompt_set("assistant"),
                workflow_artifact(config.exec_timeout_s),
                workspace=workspace,
                max_repairs=config.max_repairs,
                stop_after=config.verify,
                values={
                    **library_prompt_values(libraries),
                    "timeout": str(config.exec_timeout_s),
                },
                edit=edit,
                optimize=config.optimize,
                deliver=deliver,
                emit=emit,
                cancel=cancel,
                snapshot_dir=workspace,
            )
        except Exception as exc:
            host.log("error", f"[AI] {traceback.format_exc()[:2000]}")
            emit(
                "system",
                f"The assistant failed: {type(exc).__name__}: {exc}",
                status="error",
            )
            result.stage, result.error = "error", str(exc)
            result.seconds = round(time.time() - t0, 1)
            return result
        finally:
            if session is not None:
                session.close()

        if outcome.stage != "complete" and not outcome.cancelled:
            # Truthful about the canvas: a model with graph tools may already
            # have put a workflow there itself.
            emit(
                "system",
                "The canvas holds what the assistant put there."
                if ctx.canvas_written
                else "The canvas was left untouched.",
                status="warn",
            )
        result.stage, result.error, result.code = (
            outcome.stage,
            outcome.error,
            outcome.code,
        )
        result.repair_cycles = outcome.repair_cycles
        result.cancelled = outcome.cancelled
        result.usage = outcome.usage
        result.seconds = round(time.time() - t0, 1)
        return result


def _ai_storage() -> Path:
    """Where the assistant keeps everything it writes, as configured now."""
    return storage_paths().ai


def _session_dir() -> Path:
    """A fresh scratch directory under ``AI_STORAGE/sessions/``.

    Sortable by name, so the most recent run of a workflow that misbehaved is
    easy to find afterwards.
    """
    root = _ai_storage() / "sessions"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    directory = root / stamp
    n = 1
    while directory.exists():
        n += 1
        directory = root / f"{stamp}-{n}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# --------------------------------------------------------------------------- #
#  Saved conversations                                                         #
# --------------------------------------------------------------------------- #


def conversations_dir() -> Path:
    """Where saved chats live: ``AI_STORAGE/conversations/``."""
    directory = _ai_storage() / "conversations"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def conversation_name(name: str) -> str:
    """*name* reduced to something safe to use as a file name.

    The name comes from a text box, so it can contain anything; anything that
    would escape the conversations directory or confuse a filesystem is turned
    into an underscore rather than rejected, because a save the user has to
    retype is a save they lose.
    """
    cleaned = re.sub(r"[^\w.\- ]+", "_", (name or "").strip()).strip(". ")
    cleaned = cleaned[:80].strip()
    return cleaned or "conversation"


def auto_conversation_name(prompt: str) -> str:
    """A file name for a chat nobody has named: a stamp and the first words.

    The stamp uses the same format as :func:`_session_dir`, so a conversation
    and the scratch directory of the run that produced it sort next to each
    other when someone goes looking in ``AI_STORAGE`` by hand.  The words are
    there so the directory listing is still readable without opening anything.
    """
    words = " ".join(str(prompt or "").split()[:6])[:48].strip()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return conversation_name(f"{stamp} {words}" if words else stamp)


def list_conversations() -> list[str]:
    """Saved conversation names, most recently written first."""
    try:
        files = [p for p in conversations_dir().glob("*.json") if p.is_file()]
    except OSError:
        return []
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in files]


def conversation_versions(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The workflows a transcript produced, numbered oldest first.

    The Python twin of ``codeVersions`` in ``AIChat.tsx``, and it has to agree
    with it: a version the history panel calls v2 must be the one the chat
    panel labelled v2 for the same transcript.  Hence the same rule — the same
    listing twice in a row (the assistant re-applying what is already on the
    canvas) counts once, so re-checks do not inflate the numbering.
    """
    versions: list[dict[str, Any]] = []
    previous = ""
    for message in messages or []:
        code = (message or {}).get("code")
        if not code or code == previous:
            previous = code or previous
            continue
        previous = code
        versions.append(
            {
                "version": len(versions) + 1,
                "code": code,
                "role": message.get("role", ""),
                "timestamp": message.get("timestamp", ""),
            }
        )
    return versions


def save_conversation(
    name: str,
    messages: list[dict[str, Any]],
    config: AssistantConfig | None = None,
    session_dir: str | None = None,
    title: str = "",
) -> Path:
    """Write *messages* to ``AI_STORAGE/conversations/<name>.json``.

    The config travels with the transcript so that reloading a chat also
    restores the engine and mode it was held under — reading a conversation
    without knowing which harness produced it explains half as much.

    *session_dir* ties the chat to the scratch directory of the run that
    produced it, which is what lets deleting the one delete the other; *title*
    is what the history panel shows, so a row says what was asked rather than
    only when.
    """
    path = conversations_dir() / f"{conversation_name(name)}.json"
    # A chat is re-saved after every run.  Its age is when it started, not when
    # it was last appended to, so the first stamp is the one worth keeping.
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            created = existing.get("created") or existing.get("saved") or created
        except (OSError, json.JSONDecodeError):
            pass
    payload = {
        "created": created,
        "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "title": title,
        "session_dir": str(session_dir) if session_dir else "",
        "config": asdict(config) if config is not None else {},
        "messages": list(messages or []),
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def load_conversation(name: str) -> dict[str, Any]:
    """Read a saved conversation back.

    Raises ``FileNotFoundError`` when there is no such chat, so the caller can
    say so in the panel rather than silently showing an empty one.
    """
    path = conversations_dir() / f"{conversation_name(name)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no saved conversation named '{name}'")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"'{name}' is not a saved conversation")
    payload.setdefault("messages", [])
    payload.setdefault("config", {})
    return payload


def _session_workflow(session_dir: str) -> list[dict[str, Any]]:
    """The ``workflow.py`` a run left behind, as a single version.

    The fallback for a chat whose transcript carries no listing.  The agent
    writes the file itself rather than calling a graph tool, so for runs
    recorded before that code was echoed into the chat the session directory
    is the only copy there is.
    """
    if not session_dir:
        return []
    path = Path(session_dir) / "workflow.py"
    try:
        code = path.read_text(encoding="utf-8")
    except OSError:
        return []
    if not code.strip():
        return []
    return [
        {
            "version": 1,
            "code": code,
            "role": "system",
            "timestamp": "",
            "from_session": True,
        }
    ]


def _versions_of(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """What a saved chat produced, from the transcript or from its workdir."""
    versions = conversation_versions(payload.get("messages") or [])
    return versions or _session_workflow(payload.get("session_dir") or "")


def conversation_workflows(name: str) -> list[dict[str, Any]]:
    """The numbered workflows inside one saved chat."""
    return _versions_of(load_conversation(name))


def _first_prompt(messages: list[dict[str, Any]]) -> str:
    """What the user opened the chat with — the row's one-line summary."""
    for message in messages or []:
        if (message or {}).get("role") == "user":
            return " ".join(str(message.get("content", "")).split())[:120]
    return ""


def conversation_entries() -> list[dict[str, Any]]:
    """Every saved chat with the metadata the history panel lists it by.

    One dict per conversation, newest first: name, title, when, how many
    messages, how many workflows it produced.  Reading every file to build this
    is affordable — they are a few kB each and there are tens of them — and the
    alternative, a separate index, is one more thing to get out of step with
    what is actually on disk.

    A file that cannot be read is skipped rather than raised on: one corrupt
    chat must not take the whole history panel down with it.
    """
    entries: list[dict[str, Any]] = []
    try:
        files = [p for p in conversations_dir().glob("*.json") if p.is_file()]
    except OSError:
        return []
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
        except (OSError, json.JSONDecodeError):
            continue
        messages = payload.get("messages") or []
        entries.append(
            {
                "name": path.stem,
                "title": payload.get("title") or _first_prompt(messages),
                "created": payload.get("created") or payload.get("saved") or "",
                "saved": payload.get("saved") or "",
                "messages": len(messages),
                "workflows": len(_versions_of(payload)),
                "session_dir": payload.get("session_dir") or "",
            }
        )
    entries.sort(key=lambda e: (e["saved"], e["name"]), reverse=True)
    return entries


def delete_conversation(name: str, with_session: bool = True) -> dict[str, Any]:
    """Remove a saved chat, and by default the scratch directory behind it.

    The session directory is only removed when it really is one: the path comes
    out of a JSON file a user could have edited, so it is deleted only if it
    resolves to a direct child of ``AI_STORAGE/sessions``: not the root itself,
    which holds every other session, and not something below a session.  Without
    that check a hand-written ``session_dir`` would turn this button into
    ``rm -rf`` on an arbitrary path.

    Returns what was removed, so the caller can report it.
    """
    path = conversations_dir() / f"{conversation_name(name)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no saved conversation named '{name}'")

    session_dir = ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        session_dir = (payload or {}).get("session_dir") or ""
    except (OSError, json.JSONDecodeError):
        pass

    path.unlink()

    removed_session = ""
    if with_session and session_dir:
        candidate = Path(session_dir)
        sessions_root = _ai_storage() / "sessions"
        try:
            inside = candidate.resolve().parent == sessions_root.resolve()
        except (OSError, ValueError):
            inside = False
        if inside and candidate.is_dir():
            shutil.rmtree(candidate, ignore_errors=True)
            removed_session = str(candidate)

    return {"conversation": str(path), "session_dir": removed_session}
