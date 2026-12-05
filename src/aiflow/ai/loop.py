"""The generate → validate → repair loop, above any harness.

One loop serves the GUI's assistant and the benchmark: it drives a
:class:`~aiflow.ai.harness.Session` through a *generate* turn, judges the file
the agent wrote with the validation ladder, asks for repairs until the file
passes or the budget runs out, and then optionally optimizes the graph layout
and runs follow-up requests.

Two things parametrise it:

* an :class:`Artifact`: the file the agent must write (its name in the
  workspace) and the ladder that judges it;
* a :class:`PromptSet`: versioned templates, shipped as package data under
  ``aiflow/ai/prompts/<id>/`` and hashed, so a run can say which prompts it used.

The loop reads code only from the artifact file in the workspace, never from the
reply text, so every harness is judged on the same thing.  Every turn becomes a
:class:`TurnRecord`; a run's usage is the sum of its records.

The loop does not depend on any node library: what a library contributes to the
prompts comes in as plain text through :func:`library_prompt_values`.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from aiflow.ai.harness import Event, Session, Turn, Usage
from aiflow.ai.node_library import NODE_INDEX_NAME, NodeLibrary
from aiflow.ai.validation import (
    STAGE_HINTS,
    ValidationResult,
    normalise_error,
    validate_workflow_file,
)

#: The guides the agent reads: prompts shipped as package data.
GUIDES_DIR = Path(__file__).resolve().parent / "guides"
WORKFLOW_GUIDE = GUIDES_DIR / "llm_workflow_guide.md"
WORKFLOW_OPT_GUIDE = GUIDES_DIR / "workflow_optimization_guide.md"

#: The prompt sets shipped with aiflow, one directory each.
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

#: The templates a prompt set must hold, one ``<kind>.md`` each.
TEMPLATE_KINDS = ("generate", "edit", "repair", "optimize", "followup")

#: The stage of a run whose turn wrote no artifact file.
NO_FILE = "no_file"

# --------------------------------------------------------------------------- #
#  Prompts                                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PromptSet:
    """Versioned prompt templates: ``generate``, ``edit``, ``repair``,
    ``optimize`` and ``followup``, as :meth:`str.format` templates."""

    id: str
    templates: Mapping[str, str]

    def render(self, kind: str, **values: str) -> str:
        """Fill template *kind* with *values*; a value it needs but lacks raises
        :class:`ValueError`, and values it does not use are ignored."""
        try:
            return self.templates[kind].format(**values)
        except KeyError as exc:
            if kind not in self.templates:
                raise KeyError(f"prompt set {self.id!r} has no {kind!r} template")
            raise ValueError(
                f"the {kind!r} template of prompt set {self.id!r} needs a value "
                f"for {exc.args[0]!r}"
            ) from None

    @property
    def sha256(self) -> str:
        """A digest of every template's name and text."""
        digest = hashlib.sha256()
        for kind in sorted(self.templates):
            for part in (kind, self.templates[kind]):
                digest.update(part.encode("utf-8"))
                digest.update(b"\0")
        return digest.hexdigest()

    @classmethod
    def from_directory(cls, path: Path, id: str | None = None) -> PromptSet:
        """The set whose templates are the ``*.md`` files in *path*; *id*
        defaults to the directory's name."""
        path = Path(path)
        templates = {f.stem: f.read_text(encoding="utf-8") for f in path.glob("*.md")}
        missing = [k for k in TEMPLATE_KINDS if k not in templates]
        if missing:
            raise ValueError(f"prompt set in {path} lacks templates: {missing}")
        return cls(id or path.name, templates)


def load_prompt_set(name: str) -> PromptSet:
    """The prompt set shipped as package data under ``aiflow/ai/prompts/<name>/``."""
    return PromptSet.from_directory(PROMPTS_DIR / name, id=name)


def _steps(*steps: str) -> str:
    """Number the non-empty *steps*, one per line."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(filter(None, steps), 1)) + "\n"


_RULE_8 = """\
8. Prefer existing library nodes; only write a new `@as_function_node` once you
   have checked that nothing equivalent exists. To save a new node permanently
   to the library use the `create_node_in_library` tool — after it returns the
   node appears in `search_node_library` and can be imported in the workflow.
"""

#: Replaces rule 8 when there is no library to reuse.
_NO_LIBRARY_RULE = """\
8. No node library is configured: write every node the workflow needs yourself
   as an `@as_function_node` in the workflow module.
"""


def library_prompt_values(library: NodeLibrary | None) -> dict[str, str]:
    """The prompt fragments that depend on which node library is configured.

    Without a library the prompts drop every step that would send the agent
    looking for one (an index that is not there, a source tree that does not
    exist) and tell it to write its own nodes instead.  The guide paths come
    with them, since the guides are what the steps point at.
    """
    values = {"guide": str(WORKFLOW_GUIDE), "opt_guide": str(WORKFLOW_OPT_GUIDE)}
    guide_step = (
        f"Read `{WORKFLOW_GUIDE}` in full. It is the authoritative reference "
        "for aiflow's API;\n   do not guess from general Python knowledge."
    )
    if library is None:
        return {
            **values,
            "gen_steps": _steps(guide_step),
            "edit_steps": _steps(
                f"Read `{WORKFLOW_GUIDE}` in full for any API question."
            ),
            "library": (
                "No node library is configured, so there is nothing to import "
                "nodes from.\n"
            ),
            "rule_8": _NO_LIBRARY_RULE,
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
        **values,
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
        "rule_8": _RULE_8,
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


# --------------------------------------------------------------------------- #
#  Artifacts, records and results                                              #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Artifact:
    """What the agent must produce: a file in the workspace, and the ladder
    that judges it.  ``validate(path, stop_after)`` runs the ladder on *path*
    up to and including tier *stop_after*."""

    filename: str
    validate: Callable[[Path, str], ValidationResult]


def workflow_artifact(timeout_s: int, expect: dict | None = None) -> Artifact:
    """The assistant's artifact: ``workflow.py``, judged by the five-tier
    ladder with *timeout_s* for the tiers that run it and *expect* as the
    ranges of the ``plausible`` tier."""

    def validate(path: Path, stop_after: str) -> ValidationResult:
        return validate_workflow_file(
            path, timeout_s=timeout_s, expect=expect, stop_after=stop_after
        )

    return Artifact("workflow.py", validate)


@dataclass(frozen=True)
class Followup:
    """A request made after the first workflow passed.  Its result is judged on
    *artifact*, or on the run's main artifact when that is ``None``."""

    request: str
    artifact: Artifact | None = None


@dataclass(frozen=True)
class TurnRecord:
    """One turn of the run, and the ladder's verdict on the file it left."""

    kind: Literal["generate", "repair", "optimize", "followup"]
    cycle: int
    turn: Turn
    stage: str


@dataclass
class FollowupResult:
    """How one follow-up ended; the fields mean what they do in :class:`LoopResult`."""

    request: str
    stage: str
    error: str
    code: str
    repair_cycles: int
    measured: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopResult:
    """What a run achieved.

    ``stage`` is the ladder's last verdict on the main artifact (``"complete"``
    when it passed, :data:`NO_FILE` when a turn wrote no file), ``code`` the
    last passing version, or the last one written when none passed.
    """

    stage: str
    error: str
    code: str
    repair_cycles: int
    records: list[TurnRecord]
    cancelled: bool = False
    followup_results: list[FollowupResult] = field(default_factory=list)

    @property
    def usage(self) -> Usage:
        """The sum of every turn's usage."""
        return sum((r.turn.usage for r in self.records), Usage())


# --------------------------------------------------------------------------- #
#  The loop                                                                    #
# --------------------------------------------------------------------------- #


def violations_summary(c1: int, c2: int) -> str:
    """Human-readable summary of C1/C2 violation counts."""
    parts = []
    if c1 > 0:
        parts.append(f"{c1} C1 {'violation' if c1 == 1 else 'violations'}")
    if c2 > 0:
        parts.append(f"{c2} C2 {'violation' if c2 == 1 else 'violations'}")
    return ", ".join(parts) or "no violations"


def _one_line(error: str, limit: int = 200) -> str:
    """The most informative single line of a traceback: the last non-empty one."""
    lines = [line.strip() for line in (error or "").splitlines() if line.strip()]
    if not lines:
        return "no error message"
    line = lines[-1]
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _describe(event: Event) -> str:
    """One line for the chat, or ``""`` for an event it does not need."""
    if event.kind in ("text", "thinking"):
        return event.text
    if event.kind == "tool_call":
        detail = " ".join(str(v) for v in (event.args or {}).values())
        return f"{event.tool} {detail}".strip()[:200]
    return ""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _stamp(path: Path) -> tuple[int, str] | None:
    """What identifies the file's current write: its time and its text."""
    return (path.stat().st_mtime_ns, _read(path)) if path.is_file() else None


def run_loop(
    task: str,
    session: Session,
    prompts: PromptSet,
    artifact: Artifact,
    *,
    workspace: Path,
    max_repairs: int,
    stop_after: str,
    values: Mapping[str, str] = {},
    edit: bool = False,
    optimize: bool = False,
    followups: Sequence[Followup] = (),
    deliver: Callable[[str], tuple[str, str]] | None = None,
    emit: Callable[..., None] | None = None,
    cancel: threading.Event | None = None,
    snapshot_dir: Path | None = None,
) -> LoopResult:
    """Generate *artifact* with *session*, validate it, and repair it until it passes.

    Parameters
    ----------
    task :
        The request, filled into the ``generate`` (or ``edit``) template.
    workspace :
        The directory the session writes in; the artifact is
        ``workspace / artifact.filename``.
    max_repairs :
        Repair turns allowed, for the main artifact and again for each follow-up.
    stop_after :
        The highest ladder tier to require.
    values :
        Further template values: :func:`library_prompt_values` and ``timeout``,
        which the templates name.  The loop adds ``task``, ``request``,
        ``code``, ``stage``, ``stage_hint``, ``error`` and ``violations`` itself.
    edit :
        Start from the artifact already in the workspace (the ``edit`` template)
        instead of writing it from nothing.
    optimize :
        After a pass with C1 or C2 violations, ask for a layout optimization;
        its result is kept only if it still passes.
    followups :
        Requests to make once the main artifact has passed, in order, each with
        its own repair cycle; a follow-up that fails does not stop the next.
    deliver :
        Called with the code after every passing validation; it returns the
        verdict ``(stage, error)`` after delivery (``("complete", "")`` when it
        worked), so delivery that is turned down becomes a failure to repair.
    emit :
        ``emit(role, text, **meta)``, one call per step, for a chat.
    cancel :
        Setting it ends the run at the next turn boundary, and asks a turn in
        flight to stop.
    snapshot_dir :
        Where each main-artifact attempt is kept as ``workflow_attempt_N.py`` and
        ``error_attempt_N.txt``.
    """
    emit = emit or (lambda *a, **k: None)
    cancel = cancel or threading.Event()
    workspace = Path(workspace)
    path = workspace / artifact.filename
    result = LoopResult(NO_FILE, "", "", 0, [])
    last: list[ValidationResult] = [ValidationResult()]

    def send(
        kind: Literal["generate", "repair", "optimize", "followup"],
        cycle: int,
        template: str,
        target: Artifact,
        **own: str,
    ) -> tuple[str, str] | None:
        """Run one turn and judge its file; ``None`` if the run was cancelled.

        Returns ``(stage, error)``: the ladder's verdict (then *deliver*'s),
        or :data:`NO_FILE` when the turn left no file to judge.
        """
        target_path = workspace / target.filename
        before = _stamp(target_path)
        prompt = prompts.render(template, **{**values, **own})

        def progress(event: Event) -> None:
            if text := _describe(event):
                emit("thinking", text)

        turn = session.send(prompt, on_event=progress, should_stop=cancel.is_set)
        if turn.text:
            emit("assistant", turn.text)
        if turn.stopped:
            result.records.append(TurnRecord(kind, cycle, turn, result.stage))
            result.cancelled = True
            emit("system", "Stopped.")
            return None
        if turn.error:
            emit("system", f"The model reported an error: {turn.error}", status="error")

        after = _stamp(target_path)
        if after is None or after == before:
            error = turn.error or f"the {kind} turn wrote no {target.filename}"
            result.records.append(TurnRecord(kind, cycle, turn, NO_FILE))
            return NO_FILE, error

        emit(
            "system",
            "Checking that it builds (it will not be run) …"
            if stop_after == "constructs"
            else "Checking that it builds and runs …",
            status="running",
        )
        code = after[1]
        validation = target.validate(target_path, stop_after)
        stage, error = validation.stage, validation.error
        if stage == "complete" and deliver is not None and not cancel.is_set():
            stage, error = deliver(code)
        last[0] = validation
        result.records.append(TurnRecord(kind, cycle, turn, stage))
        if snapshot_dir is not None and kind != "followup":
            _snapshot(snapshot_dir, code, error, cycle)
        emit(
            "system",
            f"Attempt {cycle}: passed."
            if stage == "complete"
            else f"Attempt {cycle}: failed at {stage.replace('_fail', '')} — "
            f"{_one_line(error)}",
            status="ok" if stage == "complete" else "warn",
        )
        return stage, error

    def repair_until_passing(
        stage: str, error: str, target: Artifact, repairs: int
    ) -> tuple[str, str, int] | None:
        """Repair turns until *stage* is ``complete`` or the budget is spent;
        ``None`` if cancelled."""
        cycles = 0
        while stage not in ("complete", NO_FILE) and cycles < max_repairs:
            if cancel.is_set():
                result.cancelled = True
                emit("system", "Stopped.")
                return None
            tier = stage.replace("_fail", "")
            cycles += 1
            emit(
                "system",
                f"Repair {cycles}/{max_repairs} — failed at {tier}: {_one_line(error)}",
                status="running",
            )
            verdict = send(
                "repair",
                cycles,
                "repair",
                target,
                stage=tier,
                stage_hint=STAGE_HINTS.get(tier, ""),
                error=normalise_error(error),
            )
            if verdict is None:
                return None
            stage, error = verdict
        return stage, error, cycles

    # ── generate, then repair ────────────────────────────────────────────── #
    held = _read(path)
    first = (
        send("generate", 0, "edit", artifact, task=task, code=held)
        if edit and held
        else send("generate", 0, "generate", artifact, task=task)
    )
    if first is None:
        return result
    repaired = repair_until_passing(*first, artifact, max_repairs)
    if repaired is None:
        result.code = _read(path)
        return result
    result.stage, result.error, result.repair_cycles = repaired
    result.code = _read(path)

    if result.stage == NO_FILE:
        emit("system", f"No workflow was produced. {result.error}", status="error")
        return result
    if result.stage != "complete":
        emit(
            "system",
            f"Gave up after {result.repair_cycles} repair "
            f"{'cycle' if result.repair_cycles == 1 else 'cycles'}; still "
            f"failing at {result.stage}.",
            status="error",
        )
        emit("assistant", "The last version it produced:", code=result.code)
        return result

    # ── optimize ─────────────────────────────────────────────────────────── #
    c1, c2 = last[0].c1_violations, last[0].c2_violations
    if optimize and not cancel.is_set():
        if c1 == 0 and c2 == 0:
            emit("system", "Graph layout: no violations (C1 ✓, C2 ✓).", status="ok")
        elif c1 > 0 or c2 > 0:  # -1: the ladder did not count
            emit(
                "system",
                f"Optimizing graph layout ({violations_summary(c1, c2)}) …",
                status="running",
            )
            passing = result.code
            verdict = send(
                "optimize",
                result.repair_cycles + 1,
                "optimize",
                artifact,
                violations=violations_summary(c1, c2),
            )
            if verdict is None:
                path.write_text(passing, encoding="utf-8")
                return result
            if verdict[0] == "complete":
                result.code = _read(path)
                remaining = violations_summary(
                    last[0].c1_violations, last[0].c2_violations
                )
                emit(
                    "system",
                    f"Optimization done — {remaining} remaining."
                    if last[0].c1_violations > 0 or last[0].c2_violations > 0
                    else "Optimization done — no violations remain.",
                    status="ok",
                )
            else:
                # What stays in the workspace is the version that passed, so a
                # follow-up edits that and not the failed attempt.
                path.write_text(passing, encoding="utf-8")
                emit(
                    "system",
                    "Optimization produced an invalid workflow; "
                    "the validated version is kept.",
                    status="warn",
                )

    # ── follow-ups ───────────────────────────────────────────────────────── #
    for followup in followups:
        if cancel.is_set():
            result.cancelled = True
            emit("system", "Stopped.")
            break
        target = followup.artifact or artifact
        emit("system", f"Follow-up: {followup.request}", status="running")
        verdict = send(
            "followup",
            0,
            "followup",
            target,
            request=followup.request,
        )
        outcome = (
            repair_until_passing(*verdict, target, max_repairs)
            if verdict is not None
            else None
        )
        if outcome is None:
            break
        stage, error, cycles = outcome
        result.followup_results.append(
            FollowupResult(
                followup.request,
                stage,
                error,
                _read(workspace / target.filename),
                cycles,
                dict(last[0].measured) if stage == "complete" else {},
            )
        )
    return result


def _snapshot(directory: Path, code: str, error: str, cycle: int) -> None:
    """Keep one attempt for later inspection; failing to is not worth failing for."""
    try:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"workflow_attempt_{cycle}.py").write_text(code, encoding="utf-8")
        (directory / f"error_attempt_{cycle}.txt").write_text(error, encoding="utf-8")
    except OSError:
        pass
