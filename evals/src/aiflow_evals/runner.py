"""One cell of the benchmark: one task in one arm, on the assistant's loop.

The loop (:func:`aiflow.ai.loop.run_loop`) runs in a session of any harness;
:func:`judged` keeps the ladder's per-tier verdicts, and :func:`record_loop`
turns the loop's turns and verdicts into a :class:`~aiflow_evals.outcomes.BenchOutcome`.
"""

from __future__ import annotations

import json
from pathlib import Path

from aiflow.ai.loop import Artifact
from aiflow.ai.validation import ValidationResult
from aiflow_evals.arm_setup import ARM_ARTIFACT
from aiflow_evals.ladder import (
    blame_error,
    count_edit,
    count_loc,
    count_node_reuse,
)
from aiflow_evals.outcomes import BenchOutcome


def harness_problem(name: str) -> str:
    """Why harness *name* cannot run an agent here, or ``""`` when it can."""
    from aiflow.ai.harness import get_harness

    try:
        return get_harness(name).available()
    except KeyError as exc:
        return str(exc.args[0])


def judged(artifact: Artifact, log: list[tuple[str, ValidationResult]]) -> Artifact:
    """*artifact*, appending ``(code, verdict)`` for every file its ladder
    judges to *log*.

    The loop reports a turn's stage; the outcome also wants the per-tier
    verdicts, the graph's size and the measured values behind it, and the code
    each verdict is about, as it was when it was judged.
    """

    def validate(path: Path, stop_after: str) -> ValidationResult:
        code = Path(path).read_text(encoding="utf-8", errors="replace")
        verdict = artifact.validate(path, stop_after)
        log.append((code, verdict))
        return verdict

    return Artifact(artifact.filename, validate)


def record_loop(
    out: BenchOutcome,
    result,
    verdicts: list[tuple[str, ValidationResult]],
    task_dir: str | Path,
    max_repairs: int,
) -> BenchOutcome:
    """Fill *out* from the loop's *result*: stages, verdicts, snapshots, usage.

    *verdicts* are the ladder's ``(code, verdict)`` pairs, in the order the
    loop asked for them (:func:`judged`).  Every judged version is kept in
    *task_dir*: ``workflow_attempt_<n>.py`` and ``error_attempt_<n>.txt`` for
    the main task's turns (the optimization turn is attempt ``repairs + 1``),
    ``workflow_followup_attempt_<n>.*`` for the follow-up's.  Every usage column is a sum over turn records, so the
    row's usage is :attr:`~aiflow.ai.loop.LoopResult.usage` split by phase:
    generation, repairs, optimization, and the follow-up with its repairs.
    """
    from aiflow.ai.harness import Usage
    from aiflow.ai.loop import NO_FILE

    task_dir = Path(task_dir)
    artifact = task_dir / ARM_ARTIFACT[out.arm]
    pending = list(verdicts)
    main, follow, optimize = [], [], None
    code_of: dict[int, str] = {}
    for record in result.records:
        wrote = record.stage != NO_FILE and not record.turn.stopped
        code, verdict = pending.pop(0) if wrote else ("", None)
        pair = (record, verdict)
        if record.kind == "optimize":
            optimize = pair
        elif record.kind == "followup" or follow:
            follow.append(pair)
        else:
            main.append(pair)
        if verdict is not None:
            code_of[id(record)] = code
            stem = "followup_attempt" if follow else "attempt"
            snap = task_dir / f"workflow_{stem}_{record.cycle}.py"
            snap.write_text(code, encoding="utf-8")
            snap.with_name(f"error_{stem}_{record.cycle}.txt").write_text(
                verdict.error, encoding="utf-8"
            )

    def snapshot(record) -> Path:
        return task_dir / f"workflow_attempt_{record.cycle}.py"

    def keep(name: str, code: str) -> str:
        path = artifact.with_name(f"{artifact.stem}_{name}.py")
        path.write_text(code, encoding="utf-8")
        return str(path)

    # ── usage ──────────────────────────────────────────────────────────────
    usage = result.usage
    out.cost_usd = usage.cost_usd
    out.num_turns = usage.turns
    out.total_tokens_in = usage.tokens_in
    out.total_tokens_cache_write = usage.tokens_cache_write
    out.total_tokens_cache_read = usage.tokens_cache_read
    out.total_tokens_out = usage.tokens_out
    first, first_verdict = main[0]
    gen = first.turn.usage
    out.gen_seconds = round(gen.seconds, 1)
    out.gen_cost_usd = gen.cost_usd
    out.gen_tokens_in = gen.tokens_in
    out.gen_tokens_cache_write = gen.tokens_cache_write
    out.gen_tokens_cache_read = gen.tokens_cache_read
    out.gen_tokens_out = gen.tokens_out
    out.repair_seconds = round(sum(r.turn.usage.seconds for r, _ in main[1:]), 1)
    turns = [r.turn for r in result.records]
    out.agent_error = next((t.error for t in turns if t.error), "")
    out.timed_out = first.turn.timed_out
    out.model_id = next((t.model_id for t in turns if t.model_id), "")

    # ── the first attempt, and where the repairs left it ───────────────────
    out.stage_first = first.stage
    if first_verdict is not None:
        out.first_error = first_verdict.error
        out.syntax_ok_first = first_verdict.syntax_ok
        out.constructs_ok_first = first_verdict.constructs_ok
        out.executes_ok_first = first_verdict.executes_ok
        out.plausible_ok_first = first_verdict.plausible_ok
        out.roundtrip_ok_first = first_verdict.roundtrip_ok
    else:
        out.first_error = first.turn.error or f"the agent produced no {artifact.name}"
    out.repair_cycles = result.repair_cycles
    graded = next(((r, v) for r, v in reversed(main) if v is not None), None)
    out.final_stage, out.last_error = result.stage, result.error
    if result.stage == NO_FILE and graded is not None:
        # A repair turn that left the file as it was (it timed out, or gave
        # up): the row describes the last version the ladder graded.
        out.final_stage, out.last_error = graded[0].stage, graded[1].error
    out.repair_details_json = json.dumps(
        [
            {
                "cycle": record.cycle,
                "stage_before": before.stage,
                "stage_after": record.stage,
                "seconds": round(record.turn.usage.seconds, 1),
                "cost_usd": record.turn.usage.cost_usd,
                "tokens_in": record.turn.usage.tokens_in,
                "tokens_cache_write": record.turn.usage.tokens_cache_write,
                "tokens_cache_read": record.turn.usage.tokens_cache_read,
                "tokens_out": record.turn.usage.tokens_out,
                "snapshot_file": snapshot(record).name if verdict else "",
                "error_file": f"error_attempt_{record.cycle}.txt" if verdict else "",
            }
            for (before, _), (record, verdict) in zip(main, main[1:])
        ]
    )
    out.workflow_path = str(artifact)
    if out.final_stage == NO_FILE:
        last = main[-1][0].turn
        # A wall-clock timeout, or a harness that never reached the model, says
        # nothing about the framework under test.
        out.blamed_on = "harness" if (last.timed_out or last.error) else "agent"
    else:
        out.blamed_on = blame_error(out.last_error, artifact)
    out.hit_repair_cap = (
        out.final_stage not in ("complete", NO_FILE)
        and result.repair_cycles >= max_repairs
    )
    if graded is None:
        return out
    record, verdict = graded
    out.syntax_ok = verdict.syntax_ok
    out.constructs_ok = verdict.constructs_ok
    out.executes_ok = verdict.executes_ok
    out.plausible_ok = verdict.plausible_ok
    out.roundtrip_ok = verdict.roundtrip_ok
    out.n_nodes = verdict.n_nodes
    out.n_edges = verdict.n_edges
    out.measured_json = json.dumps(verdict.measured)
    out.c1_violations = verdict.c1_violations
    out.c2_violations = verdict.c2_violations
    primary = code_of[id(record)].strip() + "\n"
    out.loc = count_loc(primary)
    # Composition and node reuse are aiflow-arm questions: the scratch arm
    # has no graph, and is forbidden from importing the library at all.
    if out.arm == "aiflow":
        out.composed = out.n_nodes >= 3 and out.n_edges >= 2
        out.n_reused_nodes, out.n_new_nodes = count_node_reuse(primary)

    # ── the turns that edit the graded file in place ───────────────────────
    # The columns above describe the graded version; when a later turn edits
    # the file, the row points at a copy of that version instead.
    if optimize is None and not follow:
        return out
    out.workflow_path = keep("primary", primary)
    current = primary
    if optimize is not None:
        record, verdict = optimize
        usage = record.turn.usage
        out.optimize_attempted = True
        out.optimize_stage = record.stage
        out.optimize_ok = record.stage == "complete"
        out.optimize_error = (
            verdict.error
            if verdict
            else record.turn.error or f"the optimize turn wrote no {artifact.name}"
        )
        out.optimize_cost_usd = usage.cost_usd
        out.optimize_seconds = round(usage.seconds, 1)
        if verdict is not None:
            out.c1_violations_after = verdict.c1_violations
            out.c2_violations_after = verdict.c2_violations
            optimized = code_of[id(record)].strip() + "\n"
            out.optimize_diff_loc = count_edit(primary, optimized)
            if out.optimize_ok:
                out.optimized_path = keep("optimized", optimized)
                current = optimized
    if follow:
        out.variant_attempted = True
        usage = sum((r.turn.usage for r, _ in follow), Usage())
        out.variant_seconds = round(usage.seconds, 1)
        out.variant_cost_usd = usage.cost_usd
        verdicts_seen = [v for _, v in follow if v is not None]
        if verdicts_seen:
            out.variant_measured_json = json.dumps(verdicts_seen[-1].measured)
        if result.followup_results:
            done = result.followup_results[0]
            out.variant_stage = done.stage
            out.variant_error = done.error
            out.variant_ok = done.stage == "complete"
            out.variant_diff_loc = count_edit(current, done.code)
            out.variant_path = keep("variant", done.code)
    return out
