"""The agent's side of the benchmark: one task in one arm, and the rows it adds.

``WorkflowAgent`` runs one cell (:func:`aiflow_evals.runner.run_cell`);
``RunSingleBenchmark`` runs one (model, task, arm, rep) cell with the standard
directory layout; ``ValidateWorkflow`` is the ladder on its own; and
``StackResults`` concatenates the arms' frames into ``results.csv``.
"""

from typing import Literal

import pandas as pd

from aiflow.core import as_function_node, as_out_dataclass_node
from aiflow_evals import (
    aggregate,
    runner,
)
from aiflow_evals.aggregate import warn_if_the_harness_never_ran, workdir_of_runs
from aiflow_evals.arm_setup import (
    AGENT_BUDGET_USD,
    AGENT_TIMEOUT_S,
    DEFAULT_HARNESS,
)
from aiflow_evals.condition import (
    build_condition,
    default_workdir,
    library_for,
)
from aiflow_evals.ladder import validate_workflow_file
from aiflow_evals.nodes.setup import BenchConfig
from aiflow_evals.task_suite import expect_of, get_tasks

# ── The agentic loop ────────────────────────────────────────────────────────


@as_out_dataclass_node
class Verdict:
    """The ladder's verdict on one file, one output port per field.

    Attributes
    ----------
    stage : str
        ``"complete"`` or ``"<tier>_fail"`` — the first tier that failed.
    syntax_ok, constructs_ok, executes_ok, plausible_ok, roundtrip_ok : bool
        Per-tier verdicts.
    error : str
        Truncated traceback or message from the failing tier; ``""`` on success.
    n_nodes, n_edges : int
        Size of the graph (aiflow) or the number of top-level definitions
        (scratch).
    measured_json : str
        The named results actually extracted, as JSON — the physical answer the
        run produced, for the record.
    c1_violations, c2_violations : int
        Violations of the workflow optimization guide's rules C1 and C2;
        ``-1`` where not counted.
    """

    stage: str = ""
    syntax_ok: bool = False
    constructs_ok: bool = False
    executes_ok: bool = False
    plausible_ok: bool = False
    roundtrip_ok: bool = False
    error: str = ""
    n_nodes: int = 0
    n_edges: int = 0
    measured_json: str = ""
    c1_violations: int = -1
    c2_violations: int = -1


@as_function_node("verdict")
def ValidateWorkflow(
    path: str = "",
    timeout_s: int = 300,
    arm: Literal["aiflow", "scratch"] | None = "aiflow",
    task: str = "",
    expect_json: str = "",
) -> Verdict:
    """Run the five-tier validation ladder on a generated file.

    Tier 1 parses the source; tiers 2-5 run in an isolated child process with a
    hard timeout, so an artifact that hangs or crashes the interpreter cannot
    take the benchmark down with it.

    ==== ================================== ==================================
    Tier aiflow arm                         scratch arm
    ==== ================================== ==================================
    1    ``ast.parse(source)``              identical
    2    module leaves a wired ``wf``       ``main`` callable, no framework
    3    ``wf.run()`` completes             ``main()`` returns a ``dict``
    4    named node output within range     named dict key within range
    5    save / load / re-run agrees        fresh-process re-run agrees
    ==== ================================== ==================================

    Parameters
    ----------
    task : str
        The task prompt.  Used only to look up the acceptance ranges for tier 4;
        tasks without ranges pass that tier automatically.
    expect_json : str
        Explicit ``{name: [low, high]}`` ranges as JSON, overriding the lookup by
        *task*.  Used when re-validating a variant, whose plausible range is not
        the original's — copper does not melt at aluminium's temperature.

    Returns
    -------
    verdict : Verdict
        The verdict as one value; wire it into ``Verdict`` to split it into
        one port per field.
    """
    import json

    expect = json.loads(expect_json) if expect_json else expect_of(task)
    v = validate_workflow_file(path, timeout_s=timeout_s, arm=arm, expect=expect)
    verdict = Verdict.pure_dataclass(
        stage=v.stage,
        syntax_ok=v.syntax_ok,
        constructs_ok=v.constructs_ok,
        executes_ok=v.executes_ok,
        plausible_ok=v.plausible_ok,
        roundtrip_ok=v.roundtrip_ok,
        error=v.error,
        n_nodes=v.n_nodes,
        n_edges=v.n_edges,
        measured_json=json.dumps(v.measured),
        c1_violations=v.c1_violations,
        c2_violations=v.c2_violations,
    )
    return verdict


@as_function_node("result")
def WorkflowAgent(
    task: str = "",
    harness: str = DEFAULT_HARNESS,
    model: str = "sonnet",
    max_repairs: int = 3,
    workdir: str = "",
    exec_timeout_s: int = 300,
    max_budget_usd: float = AGENT_BUDGET_USD,
    agent_timeout_s: int = AGENT_TIMEOUT_S,
    arm: Literal["aiflow", "scratch"] | None = "aiflow",
    lib_dir: str = "",
    run_variant: bool = True,
    run_optimize: bool = False,
    verbose: bool = True,
    effort: str = "",
    save_chat: bool = True,
    resume: bool = True,
):
    """Generate → validate → repair one task in one arm, and measure every step.

    The agent runs in a session of *harness* and the turns are the ones the
    workflow assistant takes, :func:`aiflow.ai.loop.run_loop`: the aiflow arm
    with the assistant's own prompt set, the scratch arm with the benchmark's
    (``aiflow_evals/prompts/scratch``).  A passing task then gets the
    optimization turn (aiflow arm, when *run_optimize*) and the follow-up edit
    its ``TaskSpec`` declares (when *run_variant*), judged on the follow-up's
    own ranges.

    Use two instances, one per ``arm``, to get the aiflow-vs-scratch
    comparison; everything else about them should be identical, or the
    comparison is not one.

    This node deliberately has **no** ``store`` port: it is used as a template
    inside ``IterToDataFrame``, where per-iteration caching would be wrong.

    Parameters
    ----------
    task : str
        The plain-English task — the field swept when batching.
    harness : str
        The agent harness (``claude``, ``deepagents``, …) by entry-point name.
    model : str
        Any model the harness accepts; sweep this port to compare models.
    max_repairs : int
        Repair budget.  ``0`` measures raw first-attempt quality.
    workdir : str
        Parent directory for the per-task workspaces; empty means
        ``bench_runs`` under aiflow's AI storage, outside any repository.  The
        arm is added as a subdirectory, so the two arms never overwrite each
        other.
    exec_timeout_s : int
        Hard limit for each validation run.  Tasks that declare their own
        longer timeout (the ``atomistic_hard`` tier does) override this upwards.
    max_budget_usd : float
        Spend cap per agent turn.
    agent_timeout_s : int
        Wall-clock ceiling per agent turn.  Shared by both arms — an asymmetric
        ceiling would measure the harness rather than the framework.
    arm : str
        ``"aiflow"`` writes a workflow; ``"scratch"`` writes plain Python with
        the framework forbidden.
    lib_dir : str
        Node library the aiflow arm reads — wire ``NodeLibraryMirror``.  Empty
        means the live library, which is the reference-workflows condition.
    run_variant, run_optimize : bool
        Ask for the declared follow-up edit, and spend the optimization turn,
        after a task passes.
    verbose : bool
        Print each step, tagged by arm and task.
    effort : str
        Reasoning effort for the harness; empty leaves it to the harness.
    save_chat : bool
        Keep one ``chat_<kind>_<n>.jsonl`` per turn beside the artifact.
    resume : bool
        Reuse a finished result already sitting in the task directory, when it
        was measured under the same :class:`~aiflow_evals.condition.RunCondition`,
        instead of paying for the agent again.

    Returns
    -------
    result : BenchOutcome
        A dataclass with every measured field.  ``IterToDataFrame`` expands it
        into one DataFrame column per field.
    """
    return runner.run_cell(
        task=task,
        harness=harness,
        model=model,
        max_repairs=max_repairs,
        workdir=workdir,
        exec_timeout_s=exec_timeout_s,
        max_budget_usd=max_budget_usd,
        agent_timeout_s=agent_timeout_s,
        arm=arm,
        lib_dir=lib_dir,
        run_variant=run_variant,
        run_optimize=run_optimize,
        verbose=verbose,
        effort=effort,
        save_chat=save_chat,
        resume=resume,
    )


@as_function_node("df")
def StackResults(
    df_aiflow: pd.DataFrame = None,
    df_scratch: pd.DataFrame = None,
    workdir: str = "bench_runs",
    next_to_runs: bool = False,
):
    """Stack the two arms' result frames row-wise into one table.

    ``IterToDataFrame`` sweeps a single input label, so each arm needs its own
    sweep node; this puts the two back together.  It is a concatenation, not a
    join — the ``arm`` column is what distinguishes the rows, and every
    downstream report groups on it.  Either input may be ``None``, which makes
    single-arm runs work unchanged.

    The stacked frame is also written to ``<workdir>/results.csv``, as the CLI
    path already does.  A GUI run costs real money and hours of wall clock; up to
    now its numbers lived only inside the widget and died with the kernel.

    Parameters
    ----------
    workdir : str
        Where to write ``results.csv``; wire the same value the ``WorkflowAgent``
        nodes use.  Empty disables the write.
    next_to_runs : bool
        Ignore *workdir* and write into the directory the rows themselves ran
        in, read off their ``task_dir`` column
        (``<workdir>/<config_tag>/rep_NNN/<arm>/<task>``, the layout
        ``RunSingleBenchmark`` produces).  Saves wiring the work dir across a
        whole sweep a second time — the rows already know where they live.

    Returns
    -------
    df : pd.DataFrame
        All rows from both arms, index reset.
    """
    from pathlib import Path

    frames = [f for f in (df_aiflow, df_scratch) if f is not None and len(f)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # One column per physical quantity, here rather than in the report, so the
    # numbers reach `results.csv` too — a result that only exists inside a JSON
    # string in a DataFrame cannot be analysed after the run.
    df = aggregate.expand_measured(df)
    warn_if_the_harness_never_ran(df)

    if next_to_runs:
        workdir = workdir_of_runs(df)
    if workdir:
        target = Path(workdir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        df.to_csv(target / "results.csv", index=False)
        print(f"results written to {target / 'results.csv'}")
    return df


@as_function_node("result")
def RunSingleBenchmark(
    task: str = "",
    tier: Literal["generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "generic",
    task_index: int = 0,
    model: str = "sonnet",
    arm: Literal["aiflow", "scratch"] | None = "aiflow",
    rep: int = 1,
    workdir: str = "",
    lib_dir: str = "",
    config: BenchConfig = None,
):
    """Run one (model, task, arm, rep) benchmark cell end-to-end.

    Sets up the standard directory structure
    (``<workdir>/<condition tag>/rep_NNN/<arm>/<task_slug>/``), builds the
    node-library mirror, and delegates to ``WorkflowAgent``, which writes the
    freeze manifest beside the result.  Use it to run or re-run a
    specific cell from a notebook without the full suite machinery.

    The ports are what identifies a cell; everything shared between cells is
    one ``BenchConfig`` on ``config``.  To sweep cells, use this node as the
    ``IterToDataFrame`` template and feed it from ``BenchmarkGrid`` — with a
    ``SlurmExecutor`` on the sweep each cell is its own batch job.  The sweep
    then sets ``tier``, ``task_index``, ``model``, ``arm`` and ``rep``
    for every cell (``BENCHMARK_GRID_LABELS``); the canvas hides them here, and
    they are changed on ``BenchmarkGrid``.  Wire
    ``BenchWorkDir`` into ``workdir`` and ``NodeLibraryMirror`` into
    ``lib_dir`` then, so the path is absolute and the mirror built only once.

    For the whole suite in one node use ``RunBenchmarkSuite`` instead.

    Parameters
    ----------
    task : str
        The plain-English task prompt.  If empty, ``tier`` and ``task_index``
        select a task from the curated suite.
    tier : str
        Which curated task tier to draw from when ``task`` is empty.
    task_index : int
        Zero-based index into the task list of ``tier`` (used only when
        ``task`` is empty).
    model : str
        Any model the harness of ``config`` accepts.
    arm : str
        ``"aiflow"`` writes a ``Workflow``; ``"scratch"`` writes plain Python.
    rep : int
        1-based repetition index; the artifact lands under ``rep_{rep:03d}/``.
    workdir : str
        Root output directory; empty means ``bench_runs`` under aiflow's AI
        storage.  The condition-tag subdirectory and the rep directory are
        added automatically.
    lib_dir : str
        Pre-built node-library directory; leave empty to build it automatically.
        Ignored when ``config.allow_reference_workflows`` is set, which always
        means the real repository.
    config : BenchConfig
        Harness, repair budget, timeouts, spend cap, effort and the other
        shared settings.  Unwired, the ``BenchConfig`` defaults apply.

    Returns
    -------
    result : BenchOutcome
        All measured fields for this cell.
    """
    from pathlib import Path

    if config is None:
        config = BenchConfig().run()

    effort_flag = "" if config.effort in (None, "", "default") else config.effort

    # Resolve the task text when not supplied directly.
    actual_task = task.strip()
    if not actual_task:
        suite = get_tasks(tier=tier, limit=0)
        if not suite:
            raise ValueError(f"Task tier {tier!r} is empty.")
        if task_index < 0 or task_index >= len(suite):
            raise IndexError(
                f"task_index={task_index} out of range for tier {tier!r} "
                f"(0..{len(suite) - 1})."
            )
        actual_task = suite[task_index]

    base = Path(workdir).resolve() if workdir else default_workdir()
    # The reference condition is the real repository whatever lib_dir says,
    # so a mirror wired in for the clean condition cannot contradict it.
    library = str(
        library_for(True, base)
        if config.allow_reference_workflows
        else lib_dir or library_for(False, base)
    )
    # The same directory _BenchmarkSuiteCore uses for this condition.
    tag = build_condition(
        harness=config.harness,
        model=model,
        effort=effort_flag,
        lib_dir=library,
        max_repairs=config.max_repairs,
        exec_timeout_s=config.exec_timeout_s,
        agent_timeout_s=config.agent_timeout_s,
        budget_usd=config.max_budget_usd,
        run_variant=config.run_variant,
        run_optimize=config.run_optimize,
    ).tag()
    rep_dir = base / tag / f"rep_{max(1, int(rep)):03d}"
    rep_dir.mkdir(parents=True, exist_ok=True)

    agent = WorkflowAgent(
        task=actual_task,
        harness=config.harness,
        model=model,
        max_repairs=config.max_repairs,
        workdir=str(rep_dir),
        exec_timeout_s=config.exec_timeout_s,
        max_budget_usd=config.max_budget_usd,
        agent_timeout_s=config.agent_timeout_s,
        arm=arm,
        lib_dir=library,
        run_variant=config.run_variant,
        run_optimize=config.run_optimize,
        verbose=config.verbose,
        effort=effort_flag,
        save_chat=config.save_chat,
        resume=config.resume,
    )
    agent.run()
    result = agent.outputs.result.value
    return result
