"""The whole benchmark: the grid of cells, and the suite as one node or group.

``BenchmarkGrid`` lists tasks × models × arms × repetitions for a sweep over
``RunSingleBenchmark``; ``RunBenchmarkSuite`` runs the whole benchmark as one
node, and ``BenchmarkSuite`` as an expandable group of the nodes inside it.
"""

from typing import Literal

from aiflow.core import Workflow, as_function_node, group_node
from aiflow.core.stdlib import ThreadPoolExecutor
from aiflow_evals import (
    aggregate,
    runner,
)
from aiflow_evals.aggregate import warn_if_the_harness_never_ran
from aiflow_evals.arm_setup import (
    AGENT_BUDGET_USD,
    AGENT_TIMEOUT_S,
    ARMS,
    DEFAULT_HARNESS,
)
from aiflow_evals.condition import (
    build_condition,
    default_workdir,
    library_for,
)
from aiflow_evals.nodes.agent import StackResults, WorkflowAgent
from aiflow_evals.nodes.setup import (
    ArmTasks,
    BenchSettings,
    BenchWorkDir,
    NodeLibraryMirror,
    TaskSuite,
)
from aiflow_evals.sweeps import IterToDataFrame
from aiflow_evals.task_suite import get_tasks


def _parse_indices(spec: str, n: int) -> list[int]:
    """``""`` → all of ``range(n)``; otherwise ``"0,3,5"``, ``"0-4"`` or a mix."""
    if not str(spec).strip():
        return list(range(n))
    indices = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            indices.extend(range(lo, hi + 1))
        else:
            indices.append(int(part))
    bad = [i for i in indices if not 0 <= i < n]
    if bad:
        raise IndexError(f"task indices {bad} out of range 0..{n - 1}")
    return list(dict.fromkeys(indices))


#: The ``input_label`` of an ``IterToDataFrame`` fed by ``BenchmarkGrid``: the
#: ports of the ``RunSingleBenchmark`` template that every cell sets.  Typed on
#: the sweep rather than wired from the grid, so the canvas knows them before
#: anything has run and can hide them on the template.
BENCHMARK_GRID_LABELS = "tier,task_index,model,arm,rep"


@as_function_node("cells")
def BenchmarkGrid(
    tier: Literal["generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "generic",
    task_indices: str = "",
    models: str = "sonnet",
    repeats: int = 1,
    arms: Literal["aiflow", "scratch", "both"] | None = "aiflow",
):
    """Every (task, model, arm, repetition) cell of a sweep, for ``IterToDataFrame``.

    Wire it into ``IterToDataFrame.values`` with a ``RunSingleBenchmark``
    template, and type ``"tier,task_index,model,arm,rep"`` into the
    sweep's ``input_label`` (``BENCHMARK_GRID_LABELS``).  Each cell is a dict
    keyed by those labels; the sweep refuses to start if the keys and
    ``input_label`` disagree, so the two cannot drift apart silently.  With a
    ``SlurmExecutor`` on the sweep, every cell becomes its own batch job.

    Parameters
    ----------
    tier : str
        Curated task tier the indices refer to.
    task_indices : str
        Which tasks of *tier*: ``""`` for all, else ``"0,3,5"``, ``"0-4"`` or a
        mix such as ``"0-2,7"``.
    models : str
        Comma-separated models, anything the harness accepts
        (``"sonnet,opus"``).
    repeats : int
        Independent repetitions per cell, numbered from 1.
    arms : str
        ``"aiflow"``, ``"scratch"`` or ``"both"``.

    Returns
    -------
    cells : list[dict]
        The cartesian product, one dict per cell, keyed by
        ``BENCHMARK_GRID_LABELS``.
    """
    from itertools import product

    n_tasks = len(get_tasks(tier=tier, limit=0))
    if not n_tasks:
        raise ValueError(f"Task tier {tier!r} is empty.")
    indices = _parse_indices(task_indices, n_tasks)
    model_list = [m.strip() for m in str(models).split(",") if m.strip()]
    if not model_list:
        raise ValueError("no models given — e.g. models='sonnet,opus'")
    arm_list = list(ARMS) if arms == "both" else [arms]
    reps = range(1, max(1, int(repeats)) + 1)

    cells = [
        {
            "tier": tier,
            "task_index": index,
            "model": model,
            "arm": arm,
            "rep": rep,
        }
        for model, rep, arm, index in product(model_list, reps, arm_list, indices)
    ]
    return cells


# ── The whole suite in one node ─────────────────────────────────────────────


@as_function_node(["df", "stats", "summary", "run_dir", "repair_budget"])
def _BenchmarkSuiteCore(
    tier: Literal["all", "generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "generic",
    limit: int = 0,
    tasks: list = None,
    arms: Literal["aiflow", "scratch", "both"] | None = "both",
    harness: str = DEFAULT_HARNESS,
    model: str = "sonnet",
    max_repairs: int = 3,
    repeats: int = 1,
    workdir: str = "",
    exec_timeout_s: int = 300,
    max_budget_usd: float = AGENT_BUDGET_USD,
    agent_timeout_s: int = AGENT_TIMEOUT_S,
    effort: Literal["default", "low", "medium", "high", "max"] | None = "default",
    allow_reference_workflows: bool = False,
    lib_dir: str = "",
    run_variant: bool = True,
    run_optimize: bool = False,
    save_chat: bool = True,
    max_workers: int = 3,
    verbose: bool = True,
    resume: bool = True,
    task_executor=None,
):
    """Implementation node — use ``RunBenchmarkSuite`` on the canvas.

    This private node holds the loop and I/O logic that cannot be expressed as a
    static DAG.  ``RunBenchmarkSuite`` wraps it in a ``@group_node`` so it is
    expandable on the canvas.

    Parameters
    ----------
    tier, limit :
        Which curated tasks to run; ignored when *tasks* is given.
    tasks : list[str]
        Run these prompts instead of the curated suite.
    arms : str
        ``"both"`` is the controlled comparison; a single arm is a cheaper probe.
    harness, model :
        The agent harness by entry-point name, and any model it accepts.
    repeats : int
        Independent repetitions.  More than one adds per-cell Wilson intervals.
    max_workers : int
        Cells launched in parallel.  Bounds the whole run, not one repetition:
        every ``(task, arm, repetition)`` is submitted at once.
    task_executor : concurrent.futures.Executor, optional
        A ready-made executor.  ``None`` (the default) uses a
        ``ThreadPoolExecutor(max_workers=max_workers)`` in-process.  Wire a
        ``SlurmExecutor`` node here (via the ``RunBenchmarkSuite`` group's
        ``task_executor`` port) for cluster execution.  The node that created
        the executor owns it; this node will not shut it down.
    workdir : str
        Parent directory; empty means ``bench_runs`` under aiflow's AI storage.
        The run goes into ``<workdir>/<condition tag>/rep_NNN``.
    resume : bool
        Reuse tasks that already finished there instead of paying for them again.
    """
    import time
    from concurrent.futures import as_completed
    from pathlib import Path

    import pandas as pd

    from aiflow_evals.sweeps import IterToDataFrame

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
    problem = runner.harness_problem(harness)
    if problem:
        raise RuntimeError(
            f"the `{harness}` harness cannot run here, so no task could reach the "
            "agent — refusing to start, because the run would report 0 % for "
            f"the harness rather than for aiflow: {problem}"
        )

    arm_list = list(ARMS) if arms == "both" else [arms]
    effort_flag = "" if effort in (None, "", "default") else effort
    n_reps = max(1, int(repeats))
    workers = max(1, int(max_workers))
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

    frames = []
    t0 = time.time()

    rep_dirs = {}
    for rep in range(1, n_reps + 1):
        # Always ``rep_NNN``, even for a single repetition.  A first run with
        # repeats=1 that wrote straight into the root could not be extended by a
        # later repeats=5: it would look for rep_001, find nothing, and pay for
        # all five instead of the four that are new.
        rep_dir = root / f"rep_{rep:03d}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep_dirs[rep] = rep_dir

    from concurrent.futures import ThreadPoolExecutor as _ThreadPool

    if task_executor is None:
        pool = _ThreadPool(max_workers=workers)
        owned = True
    else:
        pool = task_executor
        owned = False

    def run_cell(rep, arm):
        """One arm of one repetition: a sweep over every task."""
        template = WorkflowAgent(
            harness=harness,
            model=model,
            max_repairs=max_repairs,
            workdir=str(rep_dirs[rep]),
            exec_timeout_s=exec_timeout_s,
            max_budget_usd=max_budget_usd,
            agent_timeout_s=agent_timeout_s,
            arm=arm,
            lib_dir=library,
            run_variant=run_variant,
            run_optimize=run_optimize,
            verbose=verbose,
            effort=effort_flag,
            save_chat=save_chat,
            resume=resume,
        )
        sweep = IterToDataFrame(
            node=template,
            input_label="task",
            values=task_list,
            executor=pool,
            debug=False,
            store=False,
        )
        sweep.run()
        part = sweep.outputs.df.value
        if part is None or not len(part):
            return rep, None
        # The directory name, which is what aggregate_repeats puts in this
        # column when it reads the run back — so the column means the same
        # thing whether the frame came from here or from re-reading the run.
        return rep, part.assign(rep=rep_dirs[rep].name)

    # The cells are launched together rather than one repetition at a time, so
    # `pool` sees every (task, arm, repetition) at once.  Running them in series
    # would cap a Slurm run at one repetition's worth of jobs in the queue and
    # leave the cluster idle between repetitions; `pool` is still what bounds
    # the real concurrency.  This outer pool only holds blocking calls, so it is
    # sized to the number of cells rather than to `max_workers`.
    cells = [(rep, arm) for rep in rep_dirs for arm in arm_list]
    per_rep = {rep: [] for rep in rep_dirs}
    outer = _ThreadPool(max_workers=max(1, len(cells)))
    try:
        futures = [outer.submit(run_cell, rep, arm) for rep, arm in cells]
        for future in as_completed(futures):
            rep, part = future.result()
            if part is not None:
                per_rep[rep].append(part)
    finally:
        outer.shutdown(wait=True)
        if owned:
            pool.shutdown(wait=True)

    for rep, rep_frames in sorted(per_rep.items()):
        if not rep_frames:
            continue
        rep_dir = rep_dirs[rep]
        # One results.csv per repetition, which is the layout
        # ``aggregate_repeats`` reads back; the combined file goes to the root.
        rep_df = aggregate.expand_measured(pd.concat(rep_frames, ignore_index=True))
        rep_df.to_csv(rep_dir / "results.csv", index=False)
        frames.append(rep_df)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "results.csv", index=False)
    warn_if_the_harness_never_ran(df)

    stats = aggregate.summarize(df, max_repairs=max_repairs)
    summary = aggregate.format_summary(stats, df)
    print(f"\n{summary}", flush=True)
    print(
        f"\n{len(df)} row(s) in {time.time() - t0:.0f} s → {root / 'results.csv'}",
        flush=True,
    )

    if n_reps > 1:
        from aiflow_evals.bench_stats import aggregate_repeats

        stats = aggregate_repeats(root)

    repair_budget = int(max_repairs)
    return df, stats, summary, str(root), repair_budget


@group_node("df", "stats", "summary", "run_dir", "repair_budget")
def RunBenchmarkSuite(
    tier: Literal["all", "generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "generic",
    limit: int = 0,
    tasks: list = None,
    arms: Literal["aiflow", "scratch", "both"] | None = "both",
    harness: str = DEFAULT_HARNESS,
    model: str = "sonnet",
    max_repairs: int = 3,
    repeats: int = 1,
    workdir: str = "",
    exec_timeout_s: int = 300,
    max_budget_usd: float = AGENT_BUDGET_USD,
    agent_timeout_s: int = AGENT_TIMEOUT_S,
    effort: Literal["default", "low", "medium", "high", "max"] | None = "default",
    allow_reference_workflows: bool = False,
    lib_dir: str = "",
    run_variant: bool = True,
    run_optimize: bool = False,
    save_chat: bool = True,
    max_workers: int = 3,
    verbose: bool = True,
    resume: bool = True,
    task_executor=None,
):
    """Run the whole benchmark — every arm, every repetition — at once.

    Wire a ``SlurmExecutor`` node to ``task_executor`` for cluster execution;
    leave it unwired to run agents in-process with a thread pool.

    Parameters
    ----------
    tier, limit :
        Which curated tasks to run; ignored when *tasks* is given.
    tasks : list[str]
        Run these prompts instead of the curated suite.
    arms : str
        ``"both"`` is the controlled comparison; a single arm is a cheaper probe.
    harness, model :
        The agent harness by entry-point name, and any model it accepts.
    repeats : int
        Independent repetitions.  More than one adds per-cell Wilson intervals
        via :func:`aiflow_evals.bench_stats.aggregate_repeats`; the LLM is
        stochastic, so a single repetition cannot separate a real difference
        between the arms from noise.  Raising it later is cheap: existing
        repetitions are reused.
    max_workers : int
        Cells launched in parallel.  Bounds the whole run, not one repetition:
        every ``(task, arm, repetition)`` is submitted at once.
    task_executor : concurrent.futures.Executor, optional
        Wire a ``SlurmExecutor`` node here to submit each task as its own batch
        job, so a twenty-task × two-arm × five-repetition run finishes in the
        wall time of its slowest single task.  ``None`` (the default) uses a
        ``ThreadPoolExecutor(max_workers=max_workers)`` in-process.  The executor
        node owns the executor; this node will not shut it down.
    workdir : str
        Parent directory; empty means ``bench_runs`` under aiflow's AI storage.
        The run goes into ``<workdir>/<condition tag>/rep_NNN/<arm>/<task>`` so
        two conditions
        never share a directory, and a rerun of the *same* configuration reuses
        what it already finished instead of paying for it twice.
    resume : bool
        Reuse tasks that already finished in that directory instead of paying
        for them again.  This is what makes ``repeats`` extendable.

    Returns
    -------
    df, stats, summary, run_dir, repair_budget
        The per-task rows, the statistics table, the printable report, the
        directory holding ``results.csv`` and the freeze manifest, and the
        ``max_repairs`` that was actually used — wire this to
        ``BenchmarkReport.max_repairs`` so the report's repair-budget curve
        is drawn to the same scale without typing the number twice.
    """
    wf = Workflow("RunBenchmarkSuite")
    wf.suite = _BenchmarkSuiteCore(
        tier=tier,
        limit=limit,
        tasks=tasks,
        arms=arms,
        harness=harness,
        model=model,
        max_repairs=max_repairs,
        repeats=repeats,
        workdir=workdir,
        exec_timeout_s=exec_timeout_s,
        max_budget_usd=max_budget_usd,
        agent_timeout_s=agent_timeout_s,
        effort=effort,
        allow_reference_workflows=allow_reference_workflows,
        lib_dir=lib_dir,
        run_variant=run_variant,
        run_optimize=run_optimize,
        save_chat=save_chat,
        max_workers=max_workers,
        verbose=verbose,
        resume=resume,
        task_executor=task_executor,
    )
    return (
        wf.suite.outputs.df,
        wf.suite.outputs.stats,
        wf.suite.outputs.summary,
        wf.suite.outputs.run_dir,
        wf.suite.outputs.repair_budget,
    )


# ── The whole sweep as one expandable node ──────────────────────────────────


@group_node("df", "repair_budget")
def BenchmarkSuite(
    tier: Literal["all", "generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "generic",
    limit: int = 0,
    allow_reference_workflows: bool = False,
    path: str = "",
    max_workers: int = 3,
    harness: str = "claude",
    model: str = "sonnet",
    arms: Literal["aiflow", "scratch", "both"] | None = "both",
    max_repairs: int = 3,
    exec_timeout_s: int = 300,
    max_budget_usd: float = 4.0,
    agent_timeout_s: int = 1800,
    effort: Literal["default", "low", "medium", "high", "max"] | None = "default",
    run_variant: bool = True,
    run_optimize: bool = False,
    save_chat: bool = True,
    verbose: bool = False,
):
    """Both arms, every task, one node — with the graph still inside it.

    The same pipeline the canvas at the bottom of this module spells out by
    hand, collapsed to a single node whose every option is a boundary port.
    Unlike ``RunBenchmarkSuite``, which does the sweep inside one Python
    function, this is a real subgraph: expand it and the twelve nodes are
    there to inspect, rewire and re-run individually.  Use it when you want the
    canvas to show the experiment rather than the plumbing, and still be able
    to open the plumbing.

    Repetitions and their confidence intervals are not available here — one
    group is one repetition.  Use ``RunBenchmarkSuite(repeats=n)`` for error
    bars, or ``AggregateRepeats`` over a directory of finished runs.

    Parameters
    ----------
    tier, limit
        Which curated tasks to run — see ``TaskSuite``.
    allow_reference_workflows
        ``True`` points the aiflow arm at the real repository, reference
        solutions and all.  See ``NodeLibraryMirror``; leave it off unless you
        are deliberately measuring the retrieval-assisted case.
    path
        Output directory; empty means ``bench_runs`` under aiflow's AI storage.
        Use a dated one, or a rerun overwrites the last.
    max_workers
        Threads for the two sweeps.
    harness, model, arms, max_repairs, exec_timeout_s, max_budget_usd, agent_timeout_s, effort, run_variant, run_optimize, save_chat, verbose
        Forwarded to ``BenchSettings``, which feeds both arms from one place so
        they cannot drift apart.  ``arms`` switches a whole branch off.

    Returns
    -------
    df : pandas.DataFrame
        One row per task per arm — wire into ``BenchmarkReport``.
    repair_budget : int
        The ``max_repairs`` that was actually used, so the report's
        repair-budget curve is drawn to the same scale without being told
        twice.  Named apart from the input port of the same meaning so the
        canvas cannot confuse the two sides of the node.
    """
    wf = Workflow("BenchmarkSuite")

    wf.settings = BenchSettings(
        harness=harness,
        model=model,
        arms=arms,
        max_repairs=max_repairs,
        exec_timeout_s=exec_timeout_s,
        max_budget_usd=max_budget_usd,
        agent_timeout_s=agent_timeout_s,
        effort=effort,
        run_variant=run_variant,
        run_optimize=run_optimize,
        save_chat=save_chat,
        verbose=verbose,
    )
    wf.mirror = NodeLibraryMirror(allow_reference_workflows=allow_reference_workflows)
    # Inner labels must differ from every label on the canvas outside the
    # group: expanding inlines them into the parent graph, and a collision
    # silently drops the inner node and re-points its edges at the group node
    # itself — which then feeds its own children, i.e. a cycle.  Hence
    # `task_suite` and not `suite`.
    wf.task_suite = TaskSuite(tier=tier, limit=limit)
    wf.dir = BenchWorkDir(path=path)
    wf.pool = ThreadPoolExecutor(max_workers=max_workers)

    wf.tasks_aiflow = ArmTasks(
        tasks=wf.task_suite, arm="aiflow", arms=wf.settings.outputs.arms
    )
    wf.tasks_scratch = ArmTasks(
        tasks=wf.task_suite, arm="scratch", arms=wf.settings.outputs.arms
    )

    wf.agent_aiflow = WorkflowAgent(
        harness=wf.settings.outputs.harness,
        model=wf.settings.outputs.model,
        max_repairs=wf.settings.outputs.max_repairs,
        workdir=wf.dir,
        exec_timeout_s=wf.settings.outputs.exec_timeout_s,
        max_budget_usd=wf.settings.outputs.max_budget_usd,
        agent_timeout_s=wf.settings.outputs.agent_timeout_s,
        arm="aiflow",
        lib_dir=wf.mirror,
        run_variant=wf.settings.outputs.run_variant,
        run_optimize=wf.settings.outputs.run_optimize,
        effort=wf.settings.outputs.effort,
        save_chat=wf.settings.outputs.save_chat,
        verbose=wf.settings.outputs.verbose,
    )
    wf.agent_scratch = WorkflowAgent(
        harness=wf.settings.outputs.harness,
        model=wf.settings.outputs.model,
        max_repairs=wf.settings.outputs.max_repairs,
        workdir=wf.dir,
        exec_timeout_s=wf.settings.outputs.exec_timeout_s,
        max_budget_usd=wf.settings.outputs.max_budget_usd,
        agent_timeout_s=wf.settings.outputs.agent_timeout_s,
        arm="scratch",
        lib_dir=wf.mirror,
        run_variant=wf.settings.outputs.run_variant,
        run_optimize=wf.settings.outputs.run_optimize,
        effort=wf.settings.outputs.effort,
        save_chat=wf.settings.outputs.save_chat,
        verbose=wf.settings.outputs.verbose,
    )

    wf.bench_aiflow = IterToDataFrame(
        node=wf.agent_aiflow,
        input_label="task",
        values=wf.tasks_aiflow,
        debug=False,
        executor=wf.pool,
        store=True,
    )
    wf.bench_scratch = IterToDataFrame(
        node=wf.agent_scratch,
        input_label="task",
        values=wf.tasks_scratch,
        debug=False,
        executor=wf.pool,
        store=True,
    )

    wf.stack = StackResults(
        df_aiflow=wf.bench_aiflow, df_scratch=wf.bench_scratch, workdir=wf.dir
    )
    return wf.stack, wf.settings.outputs.max_repairs
