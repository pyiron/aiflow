"""The self-healing workflow assistant behind the GUI's AI panel.

Generate → validate → repair until the workflow passes or the repair budget
runs out — the same loop the agentic-workflow benchmark (``pyiron_ai_nodes``)
measures, brought into the widget.  What a benchmark writes to a results table,
this writes to the chat as it happens.

Two things differ from the benchmark, both because there is a user present:

* **Mode.**  ``create`` writes a workflow from nothing; ``edit`` starts from the
  code of whatever is on the canvas and changes only what was asked for.
* **Verification depth.**  ``verify="executes"`` requires ``wf.run()`` to
  complete, ``verify="constructs"`` stops before anything is executed — for
  workflows whose cost or side effects make an automatic trial run unwelcome.

The module is GUI-agnostic: it takes a :class:`~aiflow.ai.graph_tools.GraphToolContext`
and an ``emit`` callback, so it can be driven from a test with neither a widget
nor an LLM.

The assistant does not depend on any node library.  The one it composes from,
if any, is a :class:`~aiflow.ai.node_library.NodeLibrary` resolved from the
widget's ``nodes_path`` or an installed plugin; without one it writes every node
itself.

Prompts live here rather than next to any benchmark, so that changing what the
assistant says can never move published benchmark numbers.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from aiflow.ai.claude_cli import (
    agent_env,
    # Re-exported: these used to live here, and moved down to claude_cli so
    # that a benchmark can narrate a run without importing the assistant.
    describe_stream_event,  # noqa: F401
    progress_listener,
)
from aiflow.ai.graph_tools import GraphToolContext, openai_tool_schema
from aiflow.ai.node_library import NODE_INDEX_NAME, NodeLibrary, resolve_library
from aiflow.ai.validation import (
    STAGE_HINTS,
    normalise_error,
    validate_workflow_source,
)

# --------------------------------------------------------------------------- #
#  Repository locations                                                        #
# --------------------------------------------------------------------------- #

AIFLOW_ROOT = Path(__file__).resolve().parents[3]  # …/aiflow
DOCS_DIR = AIFLOW_ROOT / "docs"
WORKFLOW_GUIDE = DOCS_DIR / "llm_workflow_guide.md"
WORKFLOW_OPT_GUIDE = DOCS_DIR / "workflow_optimization_guide.md"

# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #

BACKENDS = ("claude_code", "openai")
MODES = ("create", "edit")
VERIFY_LEVELS = ("constructs", "executes")

#: Key under which the assistant's settings live in ``~/.pyiron_aiflow_config.json``
#: — the same file, and the same load/save helpers, as the GUI's control settings.
AI_SETTINGS_KEY = "AI_SETTINGS"


@dataclass
class AssistantConfig:
    """Everything the user can change about how the assistant works."""

    backend: str = "claude_code"
    model: str = "sonnet"
    mode: str = "create"
    #: ``"executes"`` proves the workflow runs; ``"constructs"`` never runs it.
    verify: str = "executes"
    max_repairs: int = 3
    #: Let the model call graph tools instead of only writing code.
    use_tools: bool = True
    #: Seconds ``wf.run()`` gets during validation.
    exec_timeout_s: int = 300
    #: Seconds one LLM turn gets.
    agent_timeout_s: int = 900
    #: Hard spend cap per LLM turn (Claude Code only).
    max_budget_usd: float = 2.0
    #: After a successful workflow, ask the model to fix C1/C2 layout violations.
    optimize: bool = True

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.verify not in VERIFY_LEVELS:
            raise ValueError(
                f"verify must be one of {VERIFY_LEVELS}, got {self.verify!r}"
            )
        self.max_repairs = max(0, int(self.max_repairs))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AssistantConfig":
        """Build a config from stored settings, ignoring keys we no longer have.

        Settings files outlive the code that wrote them, so an unknown or
        invalid field falls back to its default instead of refusing to load.
        """
        known = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in (data or {}).items() if k in known}
        for field_name, allowed in (
            ("backend", BACKENDS),
            ("mode", MODES),
            ("verify", VERIFY_LEVELS),
        ):
            if clean.get(field_name) not in allowed:
                clean.pop(field_name, None)
        try:
            return cls(**clean)
        except (ValueError, TypeError):
            return cls()


def load_config() -> AssistantConfig:
    """The user's saved assistant settings, or the defaults."""
    try:
        from aiflow.gui.settings_manager import load_section

        return AssistantConfig.from_dict(load_section(AI_SETTINGS_KEY))
    except Exception:
        return AssistantConfig()


def save_config(config: AssistantConfig) -> None:
    """Persist *config*; a read-only home directory is not worth failing over."""
    try:
        from aiflow.gui.settings_manager import save_section

        save_section(AI_SETTINGS_KEY, config.to_dict())
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  Prompts                                                                     #
# --------------------------------------------------------------------------- #

_RULES = """\
Hard requirements for the workflow module:
1. It must end with a module-level, fully wired `wf = Workflow("...")`.
2. It must NOT call `wf.run()` or `.pull()`, show plots, or do anything else at
   import time. Anything at module scope other than imports, node definitions
   and the `wf = ...` wiring is a failure.
3. No `input()`, no network access, no downloads.
4. No `sys.path` manipulation — everything the workflow imports is installed.
5. Use descriptive node labels (`wf.energy_sweep`, not `wf.n1`).
6. Build a graph, not a script in disguise: every physically distinct step is
   its own node, wired through ports.
7. Every `@as_function_node` function body that uses a third-party library
   (numpy, pandas, matplotlib, scipy, …) must import it **inside the function
   body** (e.g., `import numpy as np`). Do not rely on module-level imports —
   each node function executes in an isolated namespace where only the
   decorators and `Node` are pre-seeded.
8. Prefer existing library nodes; only write a new `@as_function_node` once you
   have checked that nothing equivalent exists. To save a new node permanently
   to the library use the `create_node_in_library` tool — after it returns the
   node appears in `search_node_library` and can be imported in the workflow.
"""

#: Replaces rule 8 of :data:`_RULES` when there is no library to reuse.
_NO_LIBRARY_RULE = """\
8. No node library is configured: write every node the workflow needs yourself
   as an `@as_function_node` in the workflow module.
"""

ASSISTANT_GEN_PROMPT = """\
You are building an **aiflow** workflow for a user working in a graphical
workflow editor. What you write appears on their canvas.

REQUEST
-------
{task}

MANDATORY FIRST STEPS
---------------------
{gen_steps}
{library}
{rules}
OUTPUT
------
Write exactly ONE file, `workflow.py`, in the current working directory.
It must run headless in under {timeout} seconds.

Reply with one or two sentences describing what you built; the file is the
deliverable.
"""

ASSISTANT_EDIT_PROMPT = """\
You are changing an **aiflow** workflow that is already open on a user's canvas.

REQUEST
-------
{task}

THE WORKFLOW AS IT IS NOW
-------------------------
This is `workflow.py` in your working directory, generated from the live canvas:

```python
{code}
```

Change only what the request asks for. Keep every existing node label, input
value and connection that the request does not touch — the user has work
invested in them, and a rewrite loses it.

MANDATORY FIRST STEPS
---------------------
{edit_steps}
{rules}
OUTPUT
------
Edit `workflow.py` in place. Do not start over and do not write a second file.
It must run headless in under {timeout} seconds.

Reply with one or two sentences describing what you changed; the file is the
deliverable.
"""

ASSISTANT_REPAIR_PROMPT = """\
The workflow failed validation at the **{stage}** stage.

{stage_hint}

Error
-----
{error}

Fix `workflow.py` in place. Every rule still applies — in particular the file
must not run anything at import time, and it must end with a fully wired
module-level `wf`. {repair_hint}Consult `{guide}` for API
questions.
{traceback_hint}
Reply with one sentence; the corrected file is the deliverable.
"""

ASSISTANT_OPT_PROMPT = """\
The workflow passed validation, but the graph layout has {violations}.

Read `{opt_guide}` for the two hard criteria (C1 / C2) and the four fix
strategies (group nodes, context bundles, passthrough ports,
``@as_out_dataclass_node``).  Then fix `workflow.py` in place so that:

- every terminal node (sink, no outgoing edges) exposes exactly ONE output
  port (C1);
- no edge connects nodes more than one topological layer apart (C2).

Do not change what the workflow computes — only its graph structure.  Every
rule from the original prompt still applies.{opt_hint}

Reply with one sentence; the corrected file is the deliverable.
"""

#: Prepended to the OpenAI backend's conversation.  Claude Code gets its rules
#: in the turn prompt instead, because it has no separate system channel here.
OPENAI_SYSTEM_PROMPT = """\
You are the workflow assistant inside aiflow, a graphical workflow editor for
scientific computing. You help the user build and change workflows on their
canvas.

You have tools for inspecting and editing the canvas directly. Use them:
- `search_node_library` before assuming any node exists — never invent one;
- `list_nodes` / `get_workflow_code` to see what is already there;
- `validate_workflow` to check code before you deliver it;
- `apply_workflow_code` to put a workflow you wrote onto the canvas;
- `create_node_in_library` to save a brand-new @as_function_node permanently
  to the node library (it becomes importable immediately after).

When you write a workflow module:
{rules}
Answer the user in one or two sentences. Long explanations are not useful in a
chat panel beside a canvas.
"""


def _steps(*steps: str) -> str:
    """Number the non-empty *steps*, one per line."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(filter(None, steps), 1)) + "\n"


def _library_parts(library: Optional[NodeLibrary]) -> dict[str, str]:
    """The prompt fragments that depend on which node library is configured.

    Without a library the prompts drop every step that would send the agent
    looking for one — an index that is not there, a source tree that does not
    exist — and tell it to write its own nodes instead.
    """
    guide_step = (
        f"Read `{WORKFLOW_GUIDE}` in full. It is the authoritative reference "
        "for aiflow's API;\n   do not guess from general Python knowledge."
    )
    if library is None:
        return {
            "gen_steps": _steps(guide_step),
            "edit_steps": _steps(
                f"Read `{WORKFLOW_GUIDE}` in full for any API question."
            ),
            "library": (
                "No node library is configured, so there is nothing to import "
                "nodes from.\n"
            ),
            "rules": _RULES.split("8. ", 1)[0] + _NO_LIBRARY_RULE,
            "repair_hint": "",
            "traceback_hint": "",
            "opt_hint": "",
        }

    index_step = (
        f"Read `./{NODE_INDEX_NAME}` — the complete catalogue of the node "
        "library, one line per\n   node with its input and output ports."
    )
    library_guide = (
        f"Read `{library.guide}` — how this node library is laid out and how "
        "to reuse its nodes."
        if library.guide is not None
        else ""
    )
    about = f", covering {library.description}" if library.description else ""
    return {
        "gen_steps": _steps(
            index_step + " Pick your nodes from it.", guide_step, library_guide
        ),
        "edit_steps": _steps(
            f"Read `./{NODE_INDEX_NAME}` — required before adding or changing "
            "ANY node, even if\n   you think you know its ports from the code "
            "above. Port names change.",
            f"Read `{WORKFLOW_GUIDE}` in full for any API question. The node "
            f"library is at\n   `{library.root}`. Read a node's source once you "
            "intend to use it.",
            library_guide,
        ),
        "library": (
            f"The node library lives at `{library.root}` (importable as "
            f"`{library.name}`{about}).\nRead a node's source once the index "
            "tells you it exists and you intend to use it — do\nnot grep the "
            "tree blind.\n"
        ),
        "rules": _RULES,
        "repair_hint": (
            "If the error points at a wrong port name or a missing node,\n"
            f"re-check `./{NODE_INDEX_NAME}` and then that node's source under "
            f"`{library.root}`. "
        ),
        "traceback_hint": (
            f"\nIf the deepest frame of the traceback is inside `{library.name}` "
            "rather than\ninside `workflow.py`, the library node itself is "
            "broken: use a different node\nthat achieves the same thing rather "
            "than reimplementing its job by hand.\n"
        ),
        "opt_hint": (
            f"  Re-check `./{NODE_INDEX_NAME}` for port\nnames if you add, "
            "rename, or rewire nodes."
        ),
    }


def _fmt(template: str, library: Optional[NodeLibrary] = None, **kwargs: Any) -> str:
    """Fill *template* with the guide paths and the library-dependent parts."""
    return template.format(
        guide=WORKFLOW_GUIDE,
        opt_guide=WORKFLOW_OPT_GUIDE,
        **_library_parts(library),
        **kwargs,
    )


def _violations_summary(c1: int, c2: int) -> str:
    """Human-readable summary of C1/C2 violation counts."""
    parts = []
    if c1 > 0:
        parts.append(f"{c1} C1 {'violation' if c1 == 1 else 'violations'}")
    if c2 > 0:
        parts.append(f"{c2} C2 {'violation' if c2 == 1 else 'violations'}")
    return ", ".join(parts) or "no violations"


# --------------------------------------------------------------------------- #
#  Backends                                                                    #
# --------------------------------------------------------------------------- #


@dataclass
class Reply:
    """One turn's answer: prose for the chat, code for the ladder."""

    text: str = ""
    code: str = ""
    error: str = ""
    reasoning: str = ""
    cost_usd: float = 0.0
    seconds: float = 0.0


class Backend(Protocol):
    """What the loop needs from an LLM, whichever one it is.

    Both implementations keep their own continuation state, so ``repair`` and
    ``optimize`` are follow-up turns in the same conversation rather than fresh
    asks — the model still remembers what it wrote and why.
    """

    def generate(self, task: str) -> Reply: ...

    def repair(self, stage: str, error: str) -> Reply: ...

    def optimize(self, c1: int, c2: int) -> Reply: ...


def _extract_code(text: str) -> str:
    """The workflow module inside a chat reply, or ``""``.

    Only fenced blocks count: prose that merely mentions ``wf = Workflow(...)``
    is not a deliverable, and treating it as one produces a confusing syntax
    error two steps later.
    """
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.DOTALL)
    for block in blocks:
        if re.search(r"^\s*wf\s*(?::[^=]+)?=", block, re.MULTILINE):
            return block.strip()
    return blocks[0].strip() if blocks else ""


#: Model names Claude Code understands as aliases.  One settings file serves
#: both engines, so switching Engine in the panel leaves the other engine's
#: model behind; each backend maps a name it cannot use back to its default
#: rather than sending it and getting a 404 from the provider.
CLAUDE_MODELS = ("sonnet", "opus", "haiku", "fable")

#: Models the OpenAI-compatible endpoint offers, once somebody has asked it.
#: Empty until :func:`available_models` is called with ``refresh=True`` — the
#: list is a network call away, and the panel has to open without one.
_openai_models: tuple[str, ...] = ()


def available_models(backend: str, *, refresh: bool = False) -> list[str]:
    """The models *backend* can be asked for, best guess first.

    Claude Code's aliases are fixed and known, so that list costs nothing.  The
    OpenAI-compatible endpoint has to be asked, which is why *refresh* is opt-in:
    the panel opens on whatever is already cached (the default model, at worst)
    and the user fetches the real list when they want it.
    """
    if backend == "claude_code":
        return list(CLAUDE_MODELS)

    from aiflow.ai.llm_settings import MODEL

    global _openai_models
    if refresh:
        from aiflow.ai.llm_settings import _list_available_models

        # Deliberately unguarded: a failure here is the answer to a question the
        # user asked out loud, so the caller reports it rather than silently
        # handing back the same list again.  The key and endpoint are resolved
        # inside the call, so a credential just saved in the settings panel is
        # used by this refresh.
        _openai_models = tuple(sorted(_list_available_models()))
    return list(_openai_models) or [MODEL]


def _model_for(config: AssistantConfig) -> str:
    """The model to ask for, given the backend that is about to be used."""
    model = (config.model or "").strip()
    is_claude = model.lower().startswith("claude") or model.lower() in CLAUDE_MODELS
    if config.backend == "openai":
        if not model or is_claude:
            from aiflow.ai.llm_settings import MODEL

            return MODEL
        return model
    return model if model and is_claude else "sonnet"


def check_model(config: AssistantConfig) -> dict[str, str]:
    """Whether the chosen engine can actually use ``config.model``.

    Honest about how much can be known.  Only the OpenAI-compatible endpoint can
    be asked for the truth, and only once its list has been fetched — there a
    model that is not in the list is genuinely wrong.  Claude Code has no models
    endpoint, so an id that is not one of its aliases is reported as *unchecked*
    rather than as bad: ``claude-haiku-4-5-20251001`` works and no list here
    could stay current enough to say so.

    The one thing that is always certain is what will be sent, because
    :func:`_model_for` silently substitutes a model the backend cannot use.  A
    substitution the user cannot see is the failure mode worth reporting.

    Returns the verdict as ``status``/``message``/``effective``, alongside the
    ``model`` and ``backend`` it was reached for — the panel asks one round trip
    behind the user's typing, and needs to know which answer it is looking at.
    """
    wanted = (config.model or "").strip()
    effective = _model_for(config)
    verdict = {
        "model": config.model or "",
        "backend": config.backend,
        "effective": effective,
    }

    if not wanted:
        return {
            **verdict,
            "status": "replaced",
            "message": f"No model set — {effective} will be used.",
        }
    if effective != wanted:
        return {
            **verdict,
            "status": "replaced",
            "message": f"{config.backend} cannot use '{wanted}'. "
            f"{effective} will be used instead.",
        }
    if wanted in available_models(config.backend):
        return {**verdict, "status": "ok", "message": f"{wanted} is available."}
    if config.backend == "openai" and _openai_models:
        # The endpoint has listed what it serves, and this is not on it.
        return {
            **verdict,
            "status": "invalid",
            "message": f"The endpoint does not offer '{wanted}'.",
        }
    return {
        **verdict,
        "status": "unchecked",
        "message": f"'{wanted}' is not in the list and cannot be checked "
        "here; it will be sent as typed.",
    }


class ClaudeCodeBackend:
    """Headless Claude Code, driven exactly as the benchmark drives it.

    The agent works in a scratch directory on a real ``workflow.py`` and, when
    a node library is configured, gets its index seeded next to it.  In
    ``edit`` mode the current canvas is written to that file first, so the
    agent edits rather than rewrites.
    """

    def __init__(
        self,
        config: AssistantConfig,
        workdir: Path,
        current_code: str = "",
        mcp_config: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        emit: Optional[Callable[..., None]] = None,
        cancel: Optional[threading.Event] = None,
        library: Optional[NodeLibrary] = None,
    ):
        self.config = config
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.artifact = self.workdir / "workflow.py"
        self.current_code = current_code
        self.mcp_config = mcp_config
        self.env = env
        self.emit = emit
        self.cancel = cancel
        self.library = library
        self.session_id: Optional[str] = None
        if library is not None:
            try:
                library.write_index(self.workdir)
            except Exception:
                pass  # the prompt still names the library root

    def _readable_dirs(self) -> tuple[str, ...]:
        """What the agent may read besides its working directory."""
        dirs = [str(DOCS_DIR)]
        if self.library is not None:
            dirs.insert(0, str(self.library.root))
            if self.library.guide is not None:
                dirs.append(str(self.library.guide.parent))
        return tuple(dirs)

    def _listener(self) -> Optional[Callable[[dict], None]]:
        """A stream-json listener that reports into the chat, if anyone is there.

        Without ``emit`` there is nobody to report to, and returning ``None``
        keeps ``run_claude_code`` on its plain single-blob path — which is what
        the benchmark uses and what the tests without a chat expect.
        """
        if self.emit is None:
            return None

        def report(content: str, **extra) -> None:
            self.emit("thinking", content, **extra)

        return progress_listener(report)

    def _run(self, prompt: str, resume: Optional[str]) -> Reply:
        from aiflow.ai.claude_cli import run_claude_code

        t0 = time.time()
        run = run_claude_code(
            prompt,
            workdir=self.workdir,
            model=_model_for(self.config),
            resume=resume,
            max_budget_usd=self.config.max_budget_usd,
            timeout_s=self.config.agent_timeout_s,
            add_dirs=self._readable_dirs(),
            mcp_config=self.mcp_config,
            allowed_tools="mcp__aiflow" if self.mcp_config else None,
            env=self.env,
            on_event=self._listener(),
            should_stop=self.cancel.is_set if self.cancel is not None else None,
        )
        if run.session_id:
            self.session_id = run.session_id
        code = (
            self.artifact.read_text(encoding="utf-8") if self.artifact.is_file() else ""
        )
        return Reply(
            text=run.text or "",
            code=code,
            error=run.error if run.is_error else "",
            cost_usd=run.cost_usd,
            seconds=round(time.time() - t0, 1),
        )

    def generate(self, task: str) -> Reply:
        if self.config.mode == "edit" and self.current_code:
            self.artifact.write_text(self.current_code, encoding="utf-8")
            prompt = _fmt(
                ASSISTANT_EDIT_PROMPT,
                self.library,
                task=task,
                code=self.current_code,
                timeout=self.config.exec_timeout_s,
            )
        else:
            prompt = _fmt(
                ASSISTANT_GEN_PROMPT,
                self.library,
                task=task,
                timeout=self.config.exec_timeout_s,
            )
        return self._run(prompt, resume=None)

    def repair(self, stage: str, error: str) -> Reply:
        prompt = _fmt(
            ASSISTANT_REPAIR_PROMPT,
            self.library,
            stage=stage,
            stage_hint=STAGE_HINTS.get(stage, ""),
            error=normalise_error(error),
        )
        return self._run(prompt, resume=self.session_id)

    def optimize(self, c1: int, c2: int) -> Reply:
        prompt = _fmt(
            ASSISTANT_OPT_PROMPT,
            self.library,
            violations=_violations_summary(c1, c2),
        )
        return self._run(prompt, resume=self.session_id)


class OpenAIBackend:
    """An OpenAI-compatible endpoint, with the graph tools attached.

    Unlike Claude Code this has no filesystem, so the workflow comes back inside
    the reply as a fenced code block, and any tool the model wants to call goes
    through :class:`~aiflow.ai.graph_tools.GraphToolContext` in this process.
    """

    #: Cap on tool calls per turn — a model that loops on `list_nodes` should
    #: run out of rope rather than out of the user's patience.
    MAX_TOOL_STEPS = 12

    def __init__(
        self,
        config: AssistantConfig,
        ctx: Optional[GraphToolContext] = None,
        current_code: str = "",
        emit: Optional[Callable[..., None]] = None,
        library: Optional[NodeLibrary] = None,
    ):
        self.config = config
        self.ctx = ctx
        self.current_code = current_code
        self.emit = emit or (lambda *a, **k: None)
        self.library = library
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": OPENAI_SYSTEM_PROMPT.format(rules=_RULES)}
        ]
        self.reasoning = ""

    # -- prompt ------------------------------------------------------------ #

    def _task_prompt(self, task: str) -> str:
        if self.config.mode == "edit" and self.current_code:
            body = _fmt(
                ASSISTANT_EDIT_PROMPT,
                self.library,
                task=task,
                code=self.current_code,
                timeout=self.config.exec_timeout_s,
            )
        else:
            body = _fmt(
                ASSISTANT_GEN_PROMPT,
                self.library,
                task=task,
                timeout=self.config.exec_timeout_s,
            )
        # This backend cannot read files, so replace the "go and read them"
        # steps with the content itself.
        body = body.replace("MANDATORY FIRST STEPS", "CANDIDATE NODES")
        return (
            f"{body}\n{self._node_context()}\nReturn the module in one ```python block."
        )

    def _node_context(self) -> str:
        """How to find nodes, given that this backend cannot read the index."""
        if self.library is None:
            return (
                "No node library is configured; define every node the workflow "
                "needs in the module itself."
            )
        return (
            "Use the `search_node_library` tool to find nodes; do not assume a "
            "node exists without checking."
        )

    # -- turns ------------------------------------------------------------- #

    def generate(self, task: str) -> Reply:
        self.messages.append({"role": "user", "content": self._task_prompt(task)})
        return self._turn()

    def repair(self, stage: str, error: str) -> Reply:
        self.messages.append(
            {
                "role": "user",
                "content": _fmt(
                    ASSISTANT_REPAIR_PROMPT,
                    self.library,
                    stage=stage,
                    stage_hint=STAGE_HINTS.get(stage, ""),
                    error=normalise_error(error),
                ).replace("workflow.py", "the workflow")
                + "\nReturn the full corrected module in one ```python block.",
            }
        )
        return self._turn()

    def optimize(self, c1: int, c2: int) -> Reply:
        self.messages.append(
            {
                "role": "user",
                "content": _fmt(
                    ASSISTANT_OPT_PROMPT,
                    self.library,
                    violations=_violations_summary(c1, c2),
                ).replace("workflow.py", "the workflow")
                + "\nReturn the full corrected module in one ```python block.",
            }
        )
        return self._turn()

    def _turn(self) -> Reply:
        """One reply, after running whatever tools the model asks for."""
        t0 = time.time()
        text = ""
        for _ in range(self.MAX_TOOL_STEPS):
            try:
                message = self._chat()
            except Exception as exc:
                return Reply(
                    error=f"{type(exc).__name__}: {exc}",
                    seconds=round(time.time() - t0, 1),
                )
            self.messages.append(message)
            text = message.get("content") or ""
            calls = message.get("tool_calls") or []
            if not calls:
                break
            if text.strip():
                # What the model said on its way to the tool call — the same
                # running commentary the Claude Code path streams.
                self.emit("thinking", text.strip())
            for call in calls:
                name = call["function"]["name"]
                args = call["function"].get("arguments") or "{}"
                self.emit("tool", name, tool=name, toolArgs=args)
                result = (
                    self.ctx.call(name, args)
                    if self.ctx is not None
                    else "Error: no canvas is attached to this session."
                )
                self.emit("tool", name, tool=name, toolArgs=args, toolResult=result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result[:8000],
                    }
                )
        else:
            text = text or "(stopped after too many tool calls)"

        return Reply(
            text=text,
            code=_extract_code(text),
            reasoning=self.reasoning,
            seconds=round(time.time() - t0, 1),
        )

    def _chat(self) -> dict[str, Any]:
        """One chat-completions call, normalised to a plain message dict."""
        import openai

        from aiflow.ai.llm_settings import get_api_base, get_api_key

        # Resolved per call, not per import: the settings panel can change both
        # while this kernel is running.
        client = openai.OpenAI(
            api_key=get_api_key(), base_url=get_api_base().rstrip("/")
        )
        kwargs: dict[str, Any] = {
            "model": _model_for(self.config),
            "messages": self.messages,
            "temperature": 0,
            "max_tokens": 30000,
        }
        if self.config.use_tools and self.ctx is not None:
            kwargs["tools"] = openai_tool_schema()
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        reasoning = getattr(choice.message, "reasoning", None) or getattr(
            choice.message, "reasoning_content", None
        )
        if reasoning:
            self.reasoning = reasoning

        out: dict[str, Any] = {
            "role": "assistant",
            "content": choice.message.content or "",
        }
        calls = getattr(choice.message, "tool_calls", None)
        if calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.function.name,
                        "arguments": c.function.arguments,
                    },
                }
                for c in calls
            ]
        return out


def make_backend(
    config: AssistantConfig,
    ctx: Optional[GraphToolContext],
    workdir: Path,
    current_code: str = "",
    emit: Optional[Callable[..., None]] = None,
    mcp_config: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    cancel: Optional[threading.Event] = None,
    library: Optional[NodeLibrary] = None,
) -> Backend:
    """The backend named by *config*, composing from *library* if there is one."""
    if config.backend == "openai":
        return OpenAIBackend(
            config, ctx=ctx, current_code=current_code, emit=emit, library=library
        )
    return ClaudeCodeBackend(
        config,
        workdir=workdir,
        current_code=current_code,
        mcp_config=mcp_config,
        env=env,
        emit=emit,
        cancel=cancel,
        library=library,
    )


# --------------------------------------------------------------------------- #
#  The loop                                                                    #
# --------------------------------------------------------------------------- #


@dataclass
class AssistantResult:
    """What one assistant run achieved, for the chat and for the tests."""

    stage: str = "no_code"
    error: str = ""
    code: str = ""
    text: str = ""
    repair_cycles: int = 0
    applied: bool = False
    cancelled: bool = False
    cost_usd: float = 0.0
    seconds: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)


def run_assistant(
    task: str,
    config: AssistantConfig,
    backend: Backend,
    ctx: Optional[GraphToolContext] = None,
    emit: Optional[Callable[..., None]] = None,
    cancel: Optional[threading.Event] = None,
    session_dir: Optional[Path] = None,
) -> AssistantResult:
    """Generate a workflow, validate it, and repair it until it passes.

    Parameters
    ----------
    backend :
        Already constructed, so a test can pass a fake and this function never
        needs an LLM.
    ctx :
        Where a successful workflow is applied.  ``None`` validates only.
    emit :
        ``emit(role, content, **extra)`` — one call per step, so the chat shows
        progress while the run is still going.
    cancel :
        Checked between turns; setting it ends the run at the next boundary.
        A turn in flight is not interrupted — an LLM call has already been paid
        for, and a half-written ``workflow.py`` is worse than a finished one.
    session_dir :
        Where each attempt is snapshotted as ``workflow_attempt_N.py`` /
        ``error_attempt_N.txt``, mirroring the benchmark's artifacts.
    """
    emit = emit or (lambda *a, **k: None)
    cancel = cancel or threading.Event()
    result = AssistantResult()
    t0 = time.time()
    last_violations: list[tuple[int, int]] = [(-1, -1)]

    def cancelled() -> bool:
        if cancel.is_set():
            result.cancelled = True
            emit("system", "Stopped.")
            return True
        return False

    def snapshot(code: str, error: str, n: int) -> None:
        if session_dir is None:
            return
        try:
            Path(session_dir).mkdir(parents=True, exist_ok=True)
            (Path(session_dir) / f"workflow_attempt_{n}.py").write_text(
                code or "", encoding="utf-8"
            )
            (Path(session_dir) / f"error_attempt_{n}.txt").write_text(
                error or "", encoding="utf-8"
            )
        except OSError:
            pass

    # ── generate ─────────────────────────────────────────────────────────── #
    verb = "Editing the workflow" if config.mode == "edit" else "Building a workflow"
    emit("system", f"{verb} with {config.model} …", status="running")
    if ctx is not None:
        ctx.applied_code = ""
    reply = backend.generate(task)
    result.cost_usd += reply.cost_usd
    result.text = reply.text

    if reply.text:
        emit("assistant", reply.text, reasoning=reply.reasoning or None)
    if reply.error:
        emit("system", f"The model reported an error: {reply.error}", status="error")

    code = _delivered(reply, ctx)
    if not code:
        result.stage = "no_code"
        result.error = reply.error or "the assistant produced no workflow code"
        result.seconds = round(time.time() - t0, 1)
        emit("system", f"No workflow was produced. {result.error}", status="error")
        return result

    # ── validate, then repair until it passes or the budget runs out ─────── #
    def check_and_deliver(code: str, cycle: int, seconds: float) -> tuple[str, str]:
        """Put *code* through the ladder and, if it passes, onto the canvas.

        The canvas is the last rung, and it is two rungs deep.  It has its own
        importer, so source that validated as a file can still be turned down
        there; and what the canvas accepts still has to survive being stored
        and read back, which is the form the user will meet it in again.  Both
        are faults in the workflow like any other, which means they belong in
        front of a repair turn rather than at the end of the run.
        """
        emit("system", _checking(config), status="running")
        validation = validate_workflow_source(
            code, timeout_s=config.exec_timeout_s, stop_after=config.verify
        )
        stage, error = validation.stage, validation.error

        on_canvas = False
        if stage == "complete" and ctx is not None and not result.cancelled:
            applied = ctx.call("apply_workflow_code", {"code": code})
            on_canvas = not applied.startswith("Error") and "declined" not in applied
            result.applied = on_canvas
            if on_canvas or "declined" in applied:
                # A decline is the user's answer, not something to repair.
                #
                # The listing rides along with the message that announces it.
                # This is the only place the code is handed to the canvas on
                # the Claude Code path — the agent writes `workflow.py` and
                # never calls a graph tool — so without it the transcript ends
                # up with no record of what was built: no Restore button in the
                # chat, and nothing for the History tab to count or reopen.
                emit(
                    "system",
                    applied,
                    status="ok" if on_canvas else "warn",
                    code=code,
                )
            else:
                stage, error = "apply_fail", applied

        # Only ever for the code this call just put there: a canvas filled by
        # an earlier attempt has already been through this.
        roundtrip = getattr(ctx, "roundtrip_canvas", None) if on_canvas else None
        if roundtrip is not None and not result.cancelled:
            failure = roundtrip()
            if failure:
                # The canvas keeps the workflow that was applied — only the
                # copy that came back is in doubt — so `applied` stays true.
                stage, error = "reload_fail", failure
            else:
                emit(
                    "system",
                    "Stored and read back — the canvas holds the reloaded "
                    "workflow, description and all.",
                    status="ok",
                )

        snapshot(code, error, cycle)
        result.attempts.append({"cycle": cycle, "stage": stage, "seconds": seconds})
        last_violations[0] = (validation.c1_violations, validation.c2_violations)
        emit(
            "system",
            _verdict(stage, error, cycle),
            status="ok" if stage == "complete" else "warn",
        )
        return stage, error

    stage, error = check_and_deliver(code, 0, reply.seconds)

    while stage != "complete" and result.repair_cycles < config.max_repairs:
        if cancelled():
            break
        failed_tier = stage.replace("_fail", "")
        result.repair_cycles += 1
        emit(
            "system",
            f"Repair {result.repair_cycles}/{config.max_repairs} — "
            f"failed at {failed_tier}: {_one_line(error)}",
            status="running",
        )
        if ctx is not None:
            ctx.applied_code = ""
        reply = backend.repair(failed_tier, error)
        result.cost_usd += reply.cost_usd
        if reply.text:
            emit("assistant", reply.text, reasoning=reply.reasoning or None)
        repaired = _delivered(reply, ctx)
        if not repaired:
            emit("system", "The repair turn produced no code.", status="error")
            break
        code = repaired

        stage, error = check_and_deliver(code, result.repair_cycles, reply.seconds)

    result.stage = stage
    result.error = error
    result.code = code

    # ── optimize ─────────────────────────────────────────────────────────── #
    c1, c2 = last_violations[0]
    if config.optimize and stage == "complete" and not result.cancelled:
        if c1 == 0 and c2 == 0:
            emit("system", "Graph layout: no violations (C1 ✓, C2 ✓).", status="ok")
        elif c1 < 0 and c2 < 0:
            # Violations were not measured (should not happen after tier-2 counting).
            pass
        else:
            emit(
                "system",
                f"Optimizing graph layout ({_violations_summary(c1, c2)}) …",
                status="running",
            )
            if ctx is not None:
                ctx.applied_code = ""
            opt_reply = backend.optimize(c1, c2)
            result.cost_usd += opt_reply.cost_usd
            if opt_reply.text:
                emit("assistant", opt_reply.text, reasoning=opt_reply.reasoning or None)
            if opt_reply.error:
                emit(
                    "system",
                    f"Optimization turn reported an error: {opt_reply.error}",
                    status="warn",
                )
            opt_code = _delivered(opt_reply, ctx)
            if opt_code:
                opt_stage, _opt_error = check_and_deliver(
                    opt_code, result.repair_cycles + 1, opt_reply.seconds
                )
                c1_opt, c2_opt = last_violations[0]
                if opt_stage == "complete":
                    result.code = opt_code
                    remaining = _violations_summary(c1_opt, c2_opt)
                    emit(
                        "system",
                        (
                            f"Optimization done — {remaining} remaining."
                            if (c1_opt > 0 or c2_opt > 0)
                            else "Optimization done — no violations remain."
                        ),
                        status="ok",
                    )
                else:
                    emit(
                        "system",
                        "Optimization produced an invalid workflow; "
                        "the validated version is on the canvas.",
                        status="warn",
                    )
            else:
                emit("system", "Optimization turn produced no code.", status="warn")

    if stage != "complete":
        # Truthful about the canvas: a model with graph tools may already have
        # put this very workflow there itself, in which case claiming otherwise
        # would send the user looking for work that is in front of them.
        fate = (
            "the canvas holds it as the assistant left it"
            if ctx is not None and getattr(ctx, "canvas_written", False)
            else "the canvas was left untouched"
        )
        emit(
            "system",
            f"Gave up after {result.repair_cycles} repair "
            f"{'cycle' if result.repair_cycles == 1 else 'cycles'}; still failing "
            f"at {stage}. The code is below — {fate}.",
            status="error",
        )
        # As its own field rather than a fenced block: the panel renders it as
        # a listing the user can read, copy, and apply by hand once fixed.
        emit("assistant", "The last version it produced:", code=code)

    result.seconds = round(time.time() - t0, 1)
    return result


def _delivered(reply: Reply, ctx: Optional[GraphToolContext]) -> str:
    """The workflow source this turn produced, whichever way it was handed over.

    A model with graph tools has two routes: write the file the prompt asks for,
    or call ``apply_workflow_code`` and put the workflow straight on the canvas.
    Only the first goes through the ladder on its own, so a model that took the
    second one would deliver a workflow that was never built and never run — the
    repair loop would have nothing to work on.  Reading the tool's copy back
    here puts both routes on the same footing.

    The read clears it, so a turn that produces nothing is still recognised as
    having produced nothing rather than re-checking the turn before.
    """
    if reply.code:
        return reply.code
    if ctx is None:
        return ""
    code, ctx.applied_code = getattr(ctx, "applied_code", ""), ""
    return code


def _checking(config: AssistantConfig) -> str:
    return (
        "Checking that it builds (it will not be run) …"
        if config.verify == "constructs"
        else "Checking that it builds and runs …"
    )


def _verdict(stage: str, error: str, cycle: int) -> str:
    if stage == "complete":
        return f"Attempt {cycle}: passed."
    return (
        f"Attempt {cycle}: failed at {stage.replace('_fail', '')} — {_one_line(error)}"
    )


def _one_line(error: str, limit: int = 200) -> str:
    """The most informative single line of a traceback.

    The last non-empty line is the exception itself, which is what a user
    skimming the chat wants; the full text stays available in the Log panel.
    """
    lines = [line.strip() for line in (error or "").splitlines() if line.strip()]
    if not lines:
        return "no error message"
    line = lines[-1]
    return line if len(line) <= limit else line[: limit - 1] + "…"


# --------------------------------------------------------------------------- #
#  GUI entry point                                                             #
# --------------------------------------------------------------------------- #


def handle_ai_request(
    widget,
    prompt: str,
    config: Optional[AssistantConfig] = None,
    cancel: Optional[threading.Event] = None,
) -> AssistantResult:
    """Run the assistant for *widget* — the whole thing the GUI calls.

    Assembles the tool context, the session directory and the backend, then runs
    the loop.  Called on a background thread by the widget, so anything raised
    here would otherwise vanish silently; it is caught and reported in the chat.
    """
    config = config or load_config()
    emit = widget._ai_emit

    session_dir = _session_dir()
    # The widget files this with the transcript when it autosaves, which is what
    # lets deleting a chat from the history panel take its scratch directory
    # with it.  Here is the only place the path is known.
    widget._ai_session_dir = str(session_dir)
    ctx = GraphToolContext(
        widget,
        confirm=widget._ai_request_confirmation,
        auto_apply_code=(config.mode == "edit"),
        session_dir=session_dir,
        verify=config.verify,
    )
    widget._ai_ctx = ctx

    current_code = ""
    if config.mode == "edit":
        if not getattr(ctx.graph, "nodes", None):
            emit(
                "system",
                "The canvas is empty — nothing to edit. Switching to 'create' mode.",
                status="warn",
            )
            config = AssistantConfig(**{**config.to_dict(), "mode": "create"})
            ctx.auto_apply_code = False
        else:
            current_code = ctx.call("get_workflow_code", {})
            if current_code.startswith("Error"):
                current_code = ""

    mcp_config = None
    env = None
    if config.backend == "claude_code" and config.use_tools:
        try:
            from aiflow.ai.tool_bridge import start_tool_bridge

            bridge = start_tool_bridge(ctx, session_dir)
            widget._ai_bridge = bridge
            mcp_config, env = bridge.mcp_config, bridge.env
        except Exception as exc:
            emit(
                "system",
                f"Graph tools are unavailable to Claude Code this run ({exc}); "
                "it will work through generated code only.",
                status="warn",
            )

    if config.backend == "claude_code":
        # A key stored in the keyring (from the settings panel) is invisible to
        # the CLI subprocess unless it is handed over explicitly.  agent_env()
        # decides that, and the benchmark asks it the same question, so the two
        # authenticate by one rule.  It returns None when there is nothing to
        # add, including when os.environ already carries the key.
        extra = agent_env()
        if extra:
            env = {**(env or {}), **extra}

    try:
        backend = make_backend(
            config,
            ctx=ctx,
            workdir=session_dir,
            current_code=current_code,
            emit=emit,
            mcp_config=mcp_config,
            env=env,
            cancel=cancel,
            library=resolve_library(getattr(widget, "nodes_path", None)),
        )
        return run_assistant(
            prompt,
            config,
            backend,
            ctx=ctx,
            emit=emit,
            cancel=cancel,
            session_dir=session_dir,
        )
    except Exception as exc:
        widget._add_log_entry("error", f"[AI] {traceback.format_exc()[:2000]}")
        emit(
            "system",
            f"The assistant failed: {type(exc).__name__}: {exc}",
            status="error",
        )
        return AssistantResult(stage="error", error=str(exc))
    finally:
        bridge = getattr(widget, "_ai_bridge", None)
        if bridge is not None:
            bridge.stop()
            widget._ai_bridge = None


def _ai_storage() -> Path:
    """Where the assistant keeps everything it writes.

    ``aiflow.core.config.paths`` is the project's answer and is used when it imports;
    the fallback exists so the assistant still works in a bare checkout rather
    than failing at the first thing it tries to save.
    """
    try:
        from aiflow.core.config import paths

        return Path(paths.AI_STORAGE)
    except Exception:
        return Path.home() / "pyiron_core_data" / "ai_storage"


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
    config: Optional[AssistantConfig] = None,
    session_dir: Optional[str] = None,
    title: str = "",
) -> Path:
    """Write *messages* to ``AI_STORAGE/conversations/<name>.json``.

    The config travels with the transcript so that reloading a chat also
    restores the engine and mode it was held under — reading a conversation
    without knowing which backend produced it explains half as much.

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

    The fallback for a chat whose transcript carries no listing.  On the Claude
    Code path the agent writes the file itself rather than calling a graph
    tool, so for runs recorded before that code was echoed into the chat the
    session directory is the only copy there is.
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
    resolves to somewhere inside ``AI_STORAGE/sessions``.  Without that check a
    hand-written ``session_dir`` would turn this button into ``rm -rf`` on an
    arbitrary path.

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
            inside = candidate.resolve().is_relative_to(sessions_root.resolve())
        except (OSError, ValueError):
            inside = False
        if inside and candidate.is_dir():
            shutil.rmtree(candidate, ignore_errors=True)
            removed_session = str(candidate)

    return {"conversation": str(path), "session_dir": removed_session}
