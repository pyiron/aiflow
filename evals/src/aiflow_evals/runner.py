"""One cell of the benchmark: one task in one arm, on the assistant's loop.

The loop (:func:`aiflow.ai.loop.run_loop`) runs in a session of any harness;
:func:`judged` keeps the ladder's per-tier verdicts, and :func:`record_loop`
turns the loop's turns and verdicts into a :class:`~aiflow_evals.outcomes.BenchOutcome`.
:func:`plan_suite` decides what a whole suite run will run, and where.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from aiflow.ai.loop import Artifact
from aiflow.ai.validation import ValidationResult
from aiflow_evals import (
    arm_setup,
    chat_logs,
    outcomes,
    task_suite,
)
from aiflow_evals.arm_setup import (
    ARM_ARTIFACT,
    ARMS,
    NODE_LIBRARY_ROOT,
    arm_policy,
    arm_prompt_set,
    arm_prompt_values,
    task_text,
    write_node_index,
)
from aiflow_evals.chat_logs import write_chat_logs
from aiflow_evals.condition import (
    build_condition,
    default_workdir,
    library_for,
    slugify,
    task_dirname,
)
from aiflow_evals.ladder import (
    arm_artifact,
    blame_error,
    count_edit,
    count_loc,
    count_node_reuse,
)
from aiflow_evals.outcomes import BenchOutcome
from aiflow_evals.task_suite import expect_of, get_tasks, spec_of, tier_of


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


def run_cell(
    *,
    task,
    harness,
    model,
    max_repairs,
    workdir,
    exec_timeout_s,
    max_budget_usd,
    agent_timeout_s,
    arm,
    lib_dir,
    run_variant,
    run_optimize,
    verbose,
    effort,
    save_chat,
    resume,
):
    """Run one task in one arm and measure it.

    The body of :func:`aiflow_evals.nodes.WorkflowAgent`, whose docstring
    describes the arguments.
    """
    import dataclasses
    import datetime
    import time

    from aiflow.ai.harness import HarnessSettings, get_harness
    from aiflow.ai.loop import Followup, run_loop

    t0 = time.time()
    effort = effort or None
    condition = build_condition(
        harness=harness,
        model=model,
        effort=effort,
        lib_dir=lib_dir,
        max_repairs=max_repairs,
        exec_timeout_s=exec_timeout_s,
        agent_timeout_s=agent_timeout_s,
        budget_usd=max_budget_usd,
        run_variant=run_variant,
        run_optimize=run_optimize,
    )
    tag = condition.tag()
    root = Path(workdir) if workdir else default_workdir()
    scratch = root.resolve() / arm / task_dirname(task)
    scratch.mkdir(parents=True, exist_ok=True)
    label = f"[{arm}/{slugify(task, 24)}]"

    def say(role, text="", **meta):
        if verbose and text:
            print(f"{label} {' '.join(str(text).split())[:200]}", flush=True)

    # A finished result is a measurement, not a cache of convenience: rerunning
    # it would cost an agent turn and return a *different* number.  The tag is
    # what keeps reuse honest: a record measured under any other condition is
    # not reused.
    if resume:
        cached = outcomes.load_outcome(scratch, task=task, arm=arm, run_tag=tag)
        if cached is not None:
            say("system", f"reusing finished result ({cached.final_stage})")
            return cached

    # No reusable record, so whatever is in here is the wreckage of a run that
    # did not finish.  An agent that finds a half-written artifact reads it as
    # its own work, so it goes, and so do the transcripts of the old turns.
    for stale in [scratch / ARM_ARTIFACT[arm], *scratch.glob("chat_*.jsonl")]:
        stale.unlink(missing_ok=True)
    potentials = None
    if arm == "aiflow":
        write_node_index(lib_dir or NODE_LIBRARY_ROOT, scratch)
        # aiflow only: the catalogue is what the library's GetPotential sees,
        # so the scratch arm must not get it for free.
        potentials = arm_setup.write_potential_index(scratch)
    condition.write_manifest(scratch)

    spec = spec_of(task)
    # A hard task states how long its physics legitimately takes; honour that
    # rather than failing it on a timeout meant for two-second toy graphs.
    timeout_s = max(exec_timeout_s, spec.timeout_s if spec else 0)
    expect = expect_of(task)
    variant, variant_expect = task_suite.variant_of(task)

    out = BenchOutcome(
        task=task,
        tier=tier_of(task),
        harness=harness,
        model=model,
        arm=arm,
        scored=bool(expect),
        task_dir=str(scratch),
        run_tag=tag,
        started_utc=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        exec_timeout_s=timeout_s,
    )
    if run_variant and variant:
        out.variant = variant
    verdicts = []
    followups = (
        [
            Followup(
                task_text(variant, arm, variant_expect),
                judged(arm_artifact(arm, timeout_s, variant_expect), verdicts),
            )
        ]
        if run_variant and variant
        else []
    )
    session = get_harness(harness).open(
        arm_policy(arm, scratch, lib_dir),
        HarnessSettings(
            model, effort, timeout_s=agent_timeout_s, budget_usd=max_budget_usd
        ),
    )
    try:
        result = run_loop(
            task_text(task, arm, expect, potentials=potentials is not None),
            session,
            arm_prompt_set(arm),
            judged(arm_artifact(arm, timeout_s, expect), verdicts),
            workspace=scratch,
            max_repairs=max_repairs,
            stop_after="roundtrip",
            values=arm_prompt_values(arm, lib_dir or NODE_LIBRARY_ROOT, timeout_s),
            optimize=run_optimize and arm == "aiflow",
            followups=followups,
            emit=say,
        )
    finally:
        session.close()
    # Read after the turns: a harness may only settle on an id once one ran.
    out.session_id = session.id
    record_loop(out, result, verdicts, scratch, max_repairs)
    out.total_seconds = round(time.time() - t0, 1)
    if save_chat:
        write_chat_logs(scratch, result.records)
    out.reasoning_path = chat_logs.write_reasoning_digest(
        scratch, f"{arm}: {task}", outcome=dataclasses.asdict(out)
    )
    # The record a later run resumes from.  Harness failures write nothing, so
    # a run that never reached the agent is retried rather than frozen.
    outcomes.save_outcome(scratch, out)
    return out


@dataclass(frozen=True)
class SuitePlan:
    """Everything a suite run decides before its first cell starts."""

    tasks: list[str]
    arms: list[str]
    effort: str
    library: str
    root: Path
    rep_dirs: dict[int, Path]


def plan_suite(
    *,
    tasks,
    tier,
    limit,
    arms,
    harness,
    model,
    effort,
    repeats,
    workdir,
    lib_dir,
    allow_reference_workflows,
    max_repairs,
    exec_timeout_s,
    agent_timeout_s,
    max_budget_usd,
    run_variant,
    run_optimize,
    resume,
) -> SuitePlan:
    """Resolve a suite run's tasks, arms and library, refuse a harness that
    cannot run, and lay out its run directory: the condition's manifest under
    ``<workdir>/<condition tag>`` and one ``rep_NNN`` directory per repetition.
    """
    task_list = [
        t
        for t in (list(tasks) if tasks else get_tasks(tier=tier, limit=limit))
        if str(t).strip()
    ]
    if not task_list:
        raise ValueError(
            "no tasks to run — check `tier`/`limit`, or wire a non-empty `tasks` list"
        )

    # Fail in a second rather than producing a tidy report full of zeros: every
    # task would come back `no_file` without a harness, which looks like a result.
    problem = harness_problem(harness)
    if problem:
        raise RuntimeError(
            f"the `{harness}` harness cannot run here, so no task could reach the "
            "agent — refusing to start, because the run would report 0 % for "
            f"the harness rather than for aiflow: {problem}"
        )

    arm_list = list(ARMS) if arms == "both" else [arms]
    effort_flag = "" if effort in (None, "", "default") else effort
    n_reps = max(1, int(repeats))
    base = Path(workdir).resolve() if workdir else default_workdir()

    # Inside the work dir rather than node-local /tmp, so every Slurm compute
    # node that picks up a WorkflowAgent task can read it.
    library = str(
        library_for(True, base)
        if allow_reference_workflows
        else lib_dir or library_for(False, base)
    )
    # One directory per condition under `workdir`, so a Sonnet run and an Opus
    # run of the same suite cannot land on top of each other — and, with
    # `resume`, cannot be mistaken for each other's finished work.
    condition = build_condition(
        harness=harness,
        model=model,
        effort=effort_flag,
        lib_dir=library,
        max_repairs=max_repairs,
        exec_timeout_s=exec_timeout_s,
        agent_timeout_s=agent_timeout_s,
        budget_usd=max_budget_usd,
        run_variant=run_variant,
        run_optimize=run_optimize,
    )
    root = base / condition.tag()
    root.mkdir(parents=True, exist_ok=True)
    condition.write_manifest(root)

    print(
        f"running {len(task_list)} task(s) × {len(arm_list)} arm(s) × {n_reps} rep(s) "
        f"with {harness}/{model} into {root}\n"
        f"node library visible to the agent: {library}\n"
        f"{'reusing' if resume else 'ignoring'} results already finished there\n",
        flush=True,
    )

    rep_dirs = {}
    for rep in range(1, n_reps + 1):
        # Always ``rep_NNN``, even for a single repetition.  A first run with
        # repeats=1 that wrote straight into the root could not be extended by a
        # later repeats=5: it would look for rep_001, find nothing, and pay for
        # all five instead of the four that are new.
        rep_dir = root / f"rep_{rep:03d}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep_dirs[rep] = rep_dir

    return SuitePlan(
        tasks=task_list,
        arms=arm_list,
        effort=effort_flag,
        library=library,
        root=root,
        rep_dirs=rep_dirs,
    )
