"""
workflow_bench
──────────────
Benchmark harness for *agentic generation of aiflow workflows*, with a
from-scratch control arm.

Given a plain-English task, an agent writes one solution file.  The agent is
any harness registered with :mod:`aiflow.ai.harness` (``claude`` by default),
and the benchmark drives it through :func:`aiflow.ai.loop.run_loop`, the same
generate → validate → repair loop the GUI assistant runs: the loop, not the
agent, validates the file through a five-tier ladder and, on failure, hands
the error back to the same session for repair.  Because no harness offers the
agent a tool that runs code, it cannot silently self-verify, so every repair is
observable and countable.

Two **arms** solve the identical tasks under identical conditions:

``aiflow``
    The agent composes an aiflow ``Workflow`` from the ``aiflow_nodes`` library.
``scratch``
    The agent writes plain Python — no ``aiflow``, no ``aiflow_nodes`` — with only
    the third-party stack (ASE, LAMMPS, numpy, …).  This is the control that
    says whether the framework changed the outcome.

The ladder, per arm:

    ==== ============ ======================================= ==============================
    tier name         aiflow                                  scratch
    ==== ============ ======================================= ==============================
    1    syntax       ``ast.parse(source)``                   identical
    2    constructs   module-level ``wf`` is a ``Workflow``   ``main`` callable, no framework
    3    executes     ``wf.run()`` completes                  ``main()`` returns a ``dict``
    4    plausible    named node output within range          named dict key within range
    5    roundtrip    ``Workflow.load(wf.save())`` agrees     fresh-process re-run agrees
    ==== ============ ======================================= ==============================

``plausible`` deliberately precedes ``roundtrip``: it is nearly free, and a
melting-point workflow that returns 40 000 K should be repaired before paying
for a second execution.  Tasks carrying no expected range auto-pass it.

Tiers 2–5 run in an isolated child process with a hard timeout: LLM-generated
code may hang, call ``sys.exit`` or spawn an MD engine.

Beyond the ladder, a task may declare a **variant** — one follow-up change
("now do the same for copper") applied to a solution that already passed, after
which the ladder runs again.  The pass rate answers "can it write this once";
the variant answers "what does it cost to change it", which is the question a
graph is supposed to answer better than a script.

Both arms get the same harness, model, wall clock (:data:`AGENT_TIMEOUT_S`) and
spend cap (:data:`AGENT_BUDGET_USD`).  The aiflow arm runs the assistant's own
``assistant`` prompt set, so a benchmark number describes what ships; the
scratch arm has its own prompt set (``aiflow_evals/prompts/scratch``).  What
the aiflow arm gets on top is ``NODE_INDEX.md``, a generated catalogue of the
node library (:func:`build_node_index`), and ``POTENTIALS.md``, seeded into its
working directory: the arm is meant to be tested on composing a library, not on
grepping 73 MB of it.

Everything that changes a measurement is a field of
:class:`aiflow_evals.condition.RunCondition`; the run tag that names a run's
directory, and the ``freeze_manifest.json`` beside every result, come from it.

This module holds everything benchmark-specific that can be tested without an
LLM.  What it shares with the GUI assistant — the loop, the prompts of the
aiflow arm, the validation ladder, the node index — lives in :mod:`aiflow.ai`.
The GUI-loadable workflow that wires it into aiflow nodes lives in
``evals/workflows/workflow_agent_benchmark.py``.

Command line
------------
    python -m aiflow_evals.workflow_bench --validate FILE --out VERDICT.json
    python -m aiflow_evals.workflow_bench --run --tier generic --limit 2
    python -m aiflow_evals.workflow_bench --run --tier atomistic_hard --arms both
    python -m aiflow_evals.workflow_bench --run --harness deepagents --model openai:gpt-5
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from aiflow.ai.loop import (
    Artifact,
)
from aiflow.ai.node_library import (  # noqa: F401  (re-exported for the harness)
    DEFAULT_EXCLUDE,
    NODE_DECORATORS,
    NODE_INDEX_NAME,
    NodeLibrary,
    _decorator_name,
    _module_nodes,
    registered_libraries,
)
from aiflow.ai.validation import (  # noqa: F401  (re-exported for the harness)
    STAGE_HINTS,
    STAGES,
    ValidationResult,
    _import_workflow_module,
    _jsonable,
    _results_equal,
    _short_traceback,
    _validate_child,
    add_child_arguments,
    check_plausible,
    check_syntax,
    count_c1_violations,
    count_c2_violations,
    extract_named_results_aiflow,
    failed_verdict,
    normalise_error,
    write_verdict,
)
from aiflow.core.settings import storage_paths
from aiflow_evals.aggregate import format_summary, summarize
from aiflow_evals.arm_setup import (
    AGENT_BUDGET_USD,
    AGENT_TIMEOUT_S,
    ARM_ARTIFACT,
    ARMS,
    DEFAULT_HARNESS,
)
from aiflow_evals.ladder import (
    _validate_child_scratch,
    blame_error,
    count_edit,
    count_loc,
    count_node_reuse,
)
from aiflow_evals.outcomes import BenchOutcome
from aiflow_evals.task_suite import TASK_SUITE, get_tasks


def default_workdir() -> Path:
    """Where runs go unless told otherwise: ``bench_runs`` in the AI storage.

    Outside the repository on purpose: an agent working inside it could read
    the task suite, its ranges and earlier results.
    """
    return storage_paths().ai / "bench_runs"


#: Asks for a readable write-up of a finished run.  Unlike the generation and
#: repair prompts this one is not part of the measurement — it describes a
#: result rather than producing one — so it is not part of the run's
#: :class:`~aiflow_evals.condition.RunCondition`.
SUMMARY_PROMPT = """\
You are writing the summary of a finished benchmark of agentic workflow
generation. The benchmark compares two arms: `aiflow`, where the agent wires
nodes from the `aiflow_nodes` library into a workflow, and `scratch`, where it
writes plain Python with that framework forbidden. A task is scored by how far
it climbs a validation ladder: {stages} — reaching `complete` means it
survived the whole ladder.

Read these files in the working directory:

- `summary.txt` — the formatted headline statistics
- `stats.md` — one row per group (overall, per tier, per arm, per arm x tier)
- `provenance.txt` — what the run was made with, or a note that it is unrecorded

Write `SUMMARY.md`: a short report for someone who did not run the benchmark.

Requirements:

1. Start with a single `# ` heading, then lead with the result — the one or two
   sentences a reader would keep. Do not open with method or caveats.
2. Use `##` sections. Keep it under {max_words} words. Prose and short tables;
   no bullet-point soup.
3. Quote the numbers you are given. Never invent, round misleadingly, or infer a
   figure that is not in the files — if something is not measured, say so.
4. {figure_rule}
5. Say plainly how much to trust it. A run of one repetition cannot separate a
   real difference between the arms from noise; a run whose failures are blamed
   on the harness measured the harness. Call that out when the numbers show it,
   in the body rather than in a disclaimer at the end.
6. End with a short "What to look at next" section naming the concrete follow-up
   the numbers point to.

Reply with a one-line confirmation only; `SUMMARY.md` is the deliverable.
"""

#: Inserted into :data:`SUMMARY_PROMPT` when figures were supplied.  Kept
#: separate so a run with no figures does not instruct the model to place
#: markers it has nowhere to put.
SUMMARY_FIGURE_RULE = """Place each of these figures where it belongs in the \
narrative by putting its marker on a line of its own. The markers are replaced \
with the rendered image, so do not write any other image syntax, and do not \
describe a figure you have not placed:
{figures}"""

SUMMARY_NO_FIGURE_RULE = (
    "No figures accompany this report, so do not refer the reader to one."
)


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


def slugify(text: str, max_len: int = 40) -> str:
    """Filesystem-safe stub of a task prompt, for naming scratch directories."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "task"


def task_hash(task: str, n: int = 6) -> str:
    """Short digest of a task prompt, insensitive to surrounding whitespace."""
    return hashlib.sha256(" ".join(task.split()).encode()).hexdigest()[:n]


def task_dirname(task: str, max_len: int = 40) -> str:
    """Directory name for one task: a readable slug plus a disambiguating hash.

    :func:`slugify` truncates at *max_len*, and the suite's prompts are long
    enough that most of them reach that ceiling.  Two tasks opening with the
    same forty characters would share a directory, and the second would be
    graded on the ``workflow.py`` the first one left behind — a silent wrong
    number rather than an error.  The hash is taken from the whole prompt.
    """
    return f"{slugify(task, max_len)}_{task_hash(task)}"


# --------------------------------------------------------------------------- #
#  Command line                                                                #
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--validate", metavar="FILE", help="internal: run tiers 2-5 on FILE"
    )
    parser.add_argument(
        "--out", metavar="JSON", help="internal: where to write the verdict"
    )
    parser.add_argument(
        "--arm",
        default="aiflow",
        choices=list(ARMS),
        help="internal: which ladder to apply to --validate FILE",
    )
    parser.add_argument(
        "--expect",
        metavar="JSON",
        default="",
        help="internal: {name: [lo, hi]} acceptance ranges for the plausible tier",
    )
    parser.add_argument(
        "--stop-after",
        default="roundtrip",
        choices=list(STAGES),
        help="internal: highest tier to check on --validate FILE",
    )
    parser.add_argument(
        "--run",
        "--smoke",
        dest="smoke",
        action="store_true",
        help="live end-to-end run",
    )
    parser.add_argument(
        "--arms", default="aiflow", choices=[*ARMS, "both"], help="which arm(s) to run"
    )
    parser.add_argument("--tier", default="generic", choices=[*TASK_SUITE, "all"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--harness",
        default=DEFAULT_HARNESS,
        help=f"the agent harness, by entry-point name (default: {DEFAULT_HARNESS})",
    )
    parser.add_argument(
        "--model", default="sonnet", help="any model the harness accepts"
    )
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--exec-timeout", type=int, default=300)
    parser.add_argument(
        "--agent-timeout",
        type=int,
        default=AGENT_TIMEOUT_S,
        help="wall-clock seconds per agent turn",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=AGENT_BUDGET_USD,
        help="spend cap per agent turn",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="where runs go (default: bench_runs under aiflow's AI storage)",
    )
    parser.add_argument(
        "--no-variant",
        action="store_true",
        help="skip the follow-up-edit turn on solved tasks",
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="skip saving per-turn chat logs (chat_<kind>_<n>.jsonl)",
    )
    parser.add_argument(
        "--allow-reference-workflows",
        action="store_true",
        help="let the agent read the live library and aiflow_nodes' workflows/",
    )
    parser.add_argument(
        "--effort",
        default=None,
        choices=["low", "medium", "high", "max"],
        help="reasoning effort for the harness (default: the harness's own)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        metavar="N",
        help="number of independent repetitions per cell (default: 1); "
        "each rep is saved to <workdir>/<config>/rep_NNN/ and "
        "results are aggregated across all reps at the end; "
        "raising it later only pays for the new repetitions",
    )
    parser.add_argument(
        "--rep-index",
        type=int,
        default=None,
        metavar="N",
        help="run only repetition N into <workdir>/<config>/rep_NNN; "
        "this is how a Slurm array fans repetitions out, one "
        "array task per repetition, all sharing one config "
        "directory so --aggregate can find them afterwards",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="re-run every task even if its directory already holds a "
        "finished result; by default a completed task is reused "
        "and costs nothing, so growing --repeats only pays for "
        "the new repetitions",
    )
    parser.add_argument(
        "--aggregate",
        metavar="DIR",
        help="post-hoc: load rep_*/results.csv under DIR and write "
        "stats_per_cell.csv; does not run any tasks",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="after a task reaches complete, run one LLM turn applying "
        "workflow_optimization_guide.md, then re-validate "
        "(aiflow arm only; scratch arm is skipped)",
    )
    args = parser.parse_args(argv)

    if args.validate:
        try:
            expect = json.loads(args.expect) if args.expect else {}
            child = (
                _validate_child_scratch if args.arm == "scratch" else _validate_child
            )
            verdict = child(Path(args.validate), expect, args.stop_after)
        except BaseException:
            verdict = failed_verdict(_short_traceback())
        write_verdict(verdict, args.out)
        return 0

    if args.aggregate:
        from aiflow_evals.bench_stats import aggregate_repeats

        agg_dir = Path(args.aggregate).resolve()
        print(f"aggregating repetitions under {agg_dir} …")
        stats = aggregate_repeats(agg_dir)
        out_path = agg_dir / "stats_per_cell.csv"
        print(f"wrote {len(stats)} cell(s) to {out_path}")
        print(stats.to_string())
        return 0

    if args.smoke:
        import pandas as pd

        # Drive the same WorkflowAgent node the GUI workflow uses, so the
        # generate/validate/repair loop has exactly one implementation.
        from aiflow_evals.condition import build_condition, library_for
        from aiflow_evals.nodes import WorkflowAgent

        problem = harness_problem(args.harness)
        if problem:
            print(f"the `{args.harness}` harness cannot run here: {problem}")
            return 1
        tasks = get_tasks(args.tier, args.limit)
        arms = list(ARMS) if args.arms == "both" else [args.arms]
        base = Path(args.workdir).resolve() if args.workdir else default_workdir()
        lib_dir = str(library_for(args.allow_reference_workflows, base))
        n_reps = max(1, args.repeats)
        # A directory per condition under the work dir, so runs that differ in
        # model or repair budget keep their own results instead of landing on
        # top of each other.  ``--aggregate`` is pointed at one of these.
        condition = build_condition(
            harness=args.harness,
            model=args.model,
            effort=args.effort,
            lib_dir=lib_dir,
            max_repairs=args.max_repairs,
            exec_timeout_s=args.exec_timeout,
            agent_timeout_s=args.agent_timeout,
            budget_usd=args.budget_usd,
            run_variant=not args.no_variant,
            run_optimize=args.optimize,
        )
        root = base / condition.tag()
        root.mkdir(parents=True, exist_ok=True)
        condition.write_manifest(root)
        print(
            f"running {len(tasks)} task(s) × {len(arms)} arm(s) × {n_reps} rep(s) "
            f"with {args.harness}/{args.model} into {root}\n"
            f"node library visible to the agent: {lib_dir}\n"
        )

        DISPLAY_COLS = [
            "arm",
            "tier",
            "stage_first",
            "final_stage",
            "repair_cycles",
            "n_nodes",
            "n_edges",
            "composed",
            "n_reused_nodes",
            "n_new_nodes",
            "loc",
            "blamed_on",
            "timed_out",
            "variant_ok",
            "variant_diff_loc",
            "measured_json",
            "total_seconds",
            "num_turns",
            "cost_usd",
            "model_id",
        ]

        # --rep-index claims one repetition rather than running a range, which
        # is how a Slurm array fans out: every task writes its own rep_NNN under
        # the one shared config directory.  Without it each array task would
        # write rep_001 of its own private directory -- and, with resume on,
        # tasks 2..N would reuse task 1's results and report five repetitions
        # that are one repetition copied five times.
        rep_indices = (
            [int(args.rep_index)] if args.rep_index else list(range(1, n_reps + 1))
        )
        for rep in rep_indices:
            # Always ``rep_NNN``, even for a single repetition: a first run with
            # --repeats 1 that wrote straight into the root could not be
            # extended by a later --repeats 5, which would look for rep_001 and
            # find nothing, and pay for all five.
            rep_dir = root / f"rep_{rep:03d}"
            rep_label = (
                f"rep {rep}"
                if args.rep_index
                else (f"rep {rep}/{n_reps}" if n_reps > 1 else "run")
            )

            print(f"\n{'=' * 70}")
            print(f"  {rep_label.upper()}  →  {rep_dir}")
            print(f"{'=' * 70}\n")

            outcomes = []
            for arm in arms:
                for task in tasks:
                    agent = WorkflowAgent(
                        task=task,
                        arm=arm,
                        lib_dir=lib_dir,
                        harness=args.harness,
                        model=args.model,
                        max_repairs=args.max_repairs,
                        workdir=str(rep_dir),
                        exec_timeout_s=args.exec_timeout,
                        max_budget_usd=args.budget_usd,
                        agent_timeout_s=args.agent_timeout,
                        run_variant=not args.no_variant,
                        run_optimize=args.optimize,
                        verbose=True,
                        effort=args.effort or "",
                        save_chat=not args.no_chat,
                        resume=not args.no_resume,
                    )
                    agent.run()
                    outcomes.append(agent.outputs.result.value)

            df = pd.DataFrame([asdict(o) for o in outcomes])
            print()
            print(df[[c for c in DISPLAY_COLS if c in df.columns]].to_string())
            print()
            print(format_summary(summarize(df, args.max_repairs), df))
            df.to_csv(rep_dir / "results.csv", index=False)
            print(f"\nper-task results written to {rep_dir / 'results.csv'}")

        if args.rep_index:
            print(
                f"\nrepetition {args.rep_index} written to {rep_dir}\n"
                f"aggregate the array with:\n"
                f"  python -m aiflow_evals.workflow_bench --aggregate {root}"
            )
        elif n_reps > 1:
            from aiflow_evals.bench_stats import aggregate_repeats

            print(f"\n{'=' * 70}")
            print(f"  AGGREGATING {n_reps} REPETITIONS")
            print(f"{'=' * 70}\n")
            stats = aggregate_repeats(root)
            print(f"wrote {len(stats)} cell(s) to {root / 'stats_per_cell.csv'}")
            print(stats.to_string())

        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
