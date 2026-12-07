"""One task's result: the :class:`BenchOutcome` record, and saving it for resume.

A finished task writes ``outcome.json`` into its directory; a later run under
the same run condition loads it instead of paying the agent again.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class BenchOutcome:
    """Everything measured for a single task.  One row of the results table."""

    task: str = ""
    tier: str = ""
    #: the harness that ran the agent, and the model it was asked for; the
    #: model the provider actually ran is ``model_id``
    harness: str = ""
    model: str = ""
    arm: str = "aiflow"

    # state straight after generation, before any repair
    syntax_ok_first: bool = False
    constructs_ok_first: bool = False
    executes_ok_first: bool = False
    plausible_ok_first: bool = False
    roundtrip_ok_first: bool = False
    stage_first: str = ""

    # state after the repair loop finished
    syntax_ok: bool = False
    constructs_ok: bool = False
    executes_ok: bool = False
    plausible_ok: bool = False
    roundtrip_ok: bool = False
    final_stage: str = ""

    #: is this task range-checked at all?  Unscored tasks auto-pass ``plausible``
    #: and are excluded from that tier's rate by :func:`summarize`.
    scored: bool = False
    #: ``{name: value}`` the workflow actually produced — the diffusion barrier,
    #: the lattice constant, whatever the task asked for.  JSON because the keys
    #: differ per task; :func:`expand_measured` turns it into real columns, which
    #: is what makes the physical results analysable after the run.
    measured_json: str = ""

    repair_cycles: int = 0
    hit_repair_cap: bool = False
    first_error: str = ""
    last_error: str = ""

    n_nodes: int = 0
    n_edges: int = 0
    n_reused_nodes: int = 0
    n_new_nodes: int = 0
    loc: int = 0

    #: did the agent actually build a graph?  A single ``@as_function_node`` with
    #: nothing wired to it is a script wearing a decorator, and scoring it as an
    #: aiflow workflow flatters the arm it is meant to test.  Always ``False`` in
    #: the scratch arm, which has no graph by construction.
    composed: bool = False

    #: where the final failure lives: ``"library"`` (deepest frame inside
    #: ``aiflow_nodes``), ``"agent"`` (inside the generated artifact),
    #: ``"harness"`` (inside the benchmark itself) or ``""`` when it passed.
    #: Two of three aiflow failures in the first full run were ``library`` — a
    #: number the pass rate alone hides.
    blamed_on: str = ""

    # Usage.  Every column is a sum over the loop's turns
    # (:attr:`aiflow.ai.loop.LoopResult.usage` and its records).  ``None``
    # means the harness could not say: it cannot price the model, or does not
    # report cache tokens.
    #: agent seconds of the generation turn, and of the repair turns that
    #: followed it; ``total_seconds`` is the wall clock of the whole task
    gen_seconds: float = 0.0
    repair_seconds: float = 0.0
    total_seconds: float = 0.0
    #: every turn: generation, repairs, optimization, follow-up and its repairs
    cost_usd: float | None = None
    num_turns: int = 0

    #: cost of the generation turn alone
    gen_cost_usd: float | None = None
    #: token breakdown for the generation turn
    gen_tokens_in: int = 0  # fresh (non-cached) input tokens
    gen_tokens_cache_write: int | None = None  # tokens written to prompt cache
    gen_tokens_cache_read: int | None = None  # tokens read from prompt cache
    gen_tokens_out: int = 0  # output tokens
    #: token breakdown over every turn
    total_tokens_in: int = 0
    total_tokens_cache_write: int | None = None
    total_tokens_cache_read: int | None = None
    total_tokens_out: int = 0
    #: per-repair-cycle detail: JSON list of {cycle, stage_before, stage_after,
    #: seconds, cost_usd, tokens_in, tokens_cache_write, tokens_cache_read,
    #: tokens_out, snapshot_file, error_file}
    repair_details_json: str = "[]"

    #: the follow-up edit ("now do the same for copper"), applied to a solution
    #: that already passed.  ``variant_stage`` climbs the same ladder; the edit
    #: cost is ``variant_diff_loc``, lines added plus lines removed.  This is the
    #: axis a one-shot pass rate cannot see and the one aiflow is built for.
    variant: str = ""
    variant_attempted: bool = False
    variant_ok: bool = False
    variant_stage: str = ""
    variant_error: str = ""
    #: the follow-up turn and its repairs
    variant_seconds: float = 0.0
    variant_cost_usd: float | None = None
    variant_diff_loc: int = 0
    #: what the *variant* produced, judged against its own ranges.  Separate
    #: from ``measured_json`` because they are answers to different questions —
    #: a variant that quietly returns the primary's number has not been edited.
    variant_measured_json: str = ""

    #: The workflow this row's numbers describe.  Both the optimization turn and
    #: the follow-up variant rewrite the agent's file **in place**, so this
    #: points at the snapshot taken before they did; without it the results
    #: table would link every scored task to a file that was edited afterwards.
    workflow_path: str = ""
    #: The same workflow after the follow-up edit, and after the optimization
    #: turn.  Empty when that step did not run.
    variant_path: str = ""
    optimized_path: str = ""
    agent_error: str = ""

    # ── the audit trail: where to look when a number needs explaining ───────
    #: the task's scratch directory, holding every per-attempt snapshot, the
    #: error text that provoked each repair, and the raw chat logs
    task_dir: str = ""
    #: :meth:`~aiflow_evals.condition.RunCondition.tag` of the condition that
    #: produced this row.  Stored so a resumed run can tell its own result from
    #: one left under a different condition in the same directory, and refuse to
    #: reuse the latter.
    run_tag: str = ""
    #: readable transcript of every agent turn, written by
    #: :func:`write_reasoning_digest`; empty when the run kept no chat logs
    reasoning_path: str = ""
    #: the harness's id of the session the task ran in; for the ``claude``
    #: harness, resuming it (``claude --resume``) replays what the agent saw
    session_id: str = ""
    #: when the task started, UTC ISO-8601 — orders the rows of a parallel run
    #: and lines a failure up against anything else happening at that hour
    started_utc: str = ""
    #: validation timeout actually applied.  Tasks whose physics legitimately
    #: takes longer raise it, so a reader cannot infer it from the run's
    #: settings alone — and "timed out" means nothing without it.
    exec_timeout_s: int = 0

    #: the generation turn ran out of wall clock rather than producing something
    #: wrong.  Separate column because the two are different failures: one is a
    #: statement about the framework, the other about the ceiling.
    timed_out: bool = False

    #: the model as the provider resolved it (``Turn.model_id``, e.g.
    #: ``claude-sonnet-4-5-20251022``), where ``model`` is what was asked for
    model_id: str = ""

    #: C1/C2 violation counts for the final validated workflow (-1 = not checked).
    c1_violations: int = -1
    c2_violations: int = -1

    #: Post-optimization fields — populated only when ``--optimize`` / ``run_optimize``
    #: is enabled and the task reached ``complete`` in the repair loop.
    optimize_attempted: bool = False
    optimize_ok: bool = False
    optimize_stage: str = ""
    optimize_error: str = ""
    optimize_diff_loc: int = 0
    optimize_cost_usd: float | None = None
    optimize_seconds: float = 0.0
    c1_violations_after: int = -1
    c2_violations_after: int = -1


#: Filename of the per-task completion record that makes a run resumable.
OUTCOME_NAME = "outcome.json"
#: Bumped whenever the record's meaning changes.  Records written under an
#: older schema are recomputed rather than guessed at.
OUTCOME_SCHEMA = 2


def save_outcome(task_dir, outcome: BenchOutcome) -> str | None:
    """Record a finished task so a later run can reuse it instead of paying again.

    Harness failures are deliberately **not** recorded.  A task that never
    reached the agent — no CLI, a wall-clock timeout — has not been measured,
    and writing it down would freeze one broken afternoon into every run that
    followed, at no cost and with no way to notice.  Returns the path written,
    or ``None`` when the outcome was not worth keeping.
    """
    if outcome.blamed_on == "harness":
        return None
    path = Path(task_dir) / OUTCOME_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"schema": OUTCOME_SCHEMA, "outcome": asdict(outcome)},
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return str(path)


def load_outcome(
    task_dir,
    *,
    task: str | None = None,
    arm: str | None = None,
    run_tag: str | None = None,
) -> BenchOutcome | None:
    """Read back a recorded result, or ``None`` if there is nothing safe to reuse.

    Every mismatch — missing file, unreadable JSON, older schema, a different
    task or arm or configuration — returns ``None`` rather than raising.  The
    cost of being wrong here is asymmetric: a needless rerun costs one agent
    turn, while reusing a foreign record puts a number in the results table
    that no run ever produced.
    """
    path = Path(task_dir) / OUTCOME_NAME
    try:
        blob = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(blob, dict) or blob.get("schema") != OUTCOME_SCHEMA:
        return None
    stored = blob.get("outcome")
    if not isinstance(stored, dict):
        return None
    # An exact field match, not a subset: a record written before a measured
    # field existed would otherwise contribute a silently defaulted column to
    # the statistics, which is indistinguishable from having measured a zero.
    if set(stored) != {f.name for f in fields(BenchOutcome)}:
        return None
    for key, want in (("task", task), ("arm", arm), ("run_tag", run_tag)):
        if want is not None and stored.get(key) != want:
            return None
    try:
        return BenchOutcome(**stored)
    except TypeError:
        return None
