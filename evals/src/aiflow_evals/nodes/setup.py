"""Where a benchmark's tasks come from, and the settings both arms share.

``TaskSuite``, ``TaskList`` and ``ArmTasks`` give the tasks and which arm sees
them; ``BenchSettings`` and ``BenchConfig`` carry the settings both arms must
share, as ports or as one dataclass; ``NodeLibraryMirror`` and ``BenchWorkDir``
are the library the agent may read and where everything is written.
"""

from typing import Literal

from aiflow.core import as_function_node, as_inp_dataclass_node
from aiflow_evals import (
    runner,
)
from aiflow_evals.arm_setup import (
    AGENT_BUDGET_USD,
    AGENT_TIMEOUT_S,
    DEFAULT_HARNESS,
    build_node_library_mirror,
)
from aiflow_evals.condition import (
    default_workdir,
)
from aiflow_evals.task_suite import get_tasks

# ── Local node definitions ──────────────────────


@as_function_node("tasks")
def TaskSuite(
    tier: Literal["all", "generic", "aiflow_nodes", "atomistic", "atomistic_hard"]
    | None = "all",
    limit: int = 0,
):
    """Return the curated benchmark tasks for one difficulty tier.

    The suite lives in ``aiflow_evals.task_suite.TASK_SUITE`` and is graded by
    how much of aiflow a task forces the agent to understand:

    ``generic``
        plain node composition — arrays, maths, plotting.
    ``aiflow_nodes``
        higher-order composition — sweeps with ``IterToDataFrame``, group
        nodes, parallel executors.
    ``atomistic``
        the materials node stack — structures, ASE/EMT energies, surfaces.
    ``atomistic_hard``
        real simulation protocols — H diffusion barriers by NEB, the melting
        point of Al, a GaN(0001) surface phase diagram.  These are range-checked
        against physically sensible values by the ``plausible`` tier, and they
        carry their own longer per-task timeouts.

    Parameters
    ----------
    tier : str
        Which tier to run (dropdown in the GUI); ``"all"`` concatenates them.
    limit : int
        Truncate to the first *n* tasks; ``0`` means no limit.  Useful for a
        cheap smoke run before committing to a full benchmark.

    Returns
    -------
    tasks : list[str]
        The task prompts, ready to wire into ``IterToDataFrame.values``.
    """
    return get_tasks(tier=tier, limit=limit)


@as_function_node("lib_dir")
def NodeLibraryMirror(allow_reference_workflows: bool = False, dest: str = ""):
    """Build the node library the agent is allowed to read.

    the repository's ``workflows/`` directory holds finished reference workflows for several
    benchmark tasks — a GaN surface phase diagram, an Al melting point, an H NEB
    barrier.  Exposing them would turn the aiflow arm into a retrieval test, so
    by default the agent gets a mirror of the library with that directory
    removed.

    Setting ``allow_reference_workflows=True`` points it at the real repository
    instead.  That is a legitimate second condition to measure — how much does
    having a worked example help? — but it is not the number to compare against
    the from-scratch arm.

    Parameters
    ----------
    allow_reference_workflows : bool
        ``False`` (default) mirrors the library without ``workflows/``.
    dest : str
        Where to build the mirror; empty uses a fresh temporary directory.
        Slurm jobs need it on shared storage, so wire ``BenchWorkDir`` here
        when the cells run on the cluster.  Building it once, up front, also
        keeps concurrent cells from re-copying it under each other's feet.

    Returns
    -------
    lib_dir : str
        Directory to give the agent as a readable root of its policy.
    """
    from pathlib import Path

    target = Path(dest).resolve() if dest else None
    return str(build_node_library_mirror(allow_reference_workflows, dest=target))


@as_function_node("workdir")
def BenchWorkDir(path: str = ""):
    """Single source of truth for the output directory.

    Wire ``wf.workdir.path`` to change where all arms write their artifacts
    and where ``results.csv`` lands — without having to update three separate
    nodes.  Empty means ``bench_runs`` under aiflow's AI storage, outside any
    repository, so an agent's workspace never lies inside a checkout.  Use a
    dated subdirectory (e.g. ``bench_runs/generic_2026-08-28``) to avoid
    overwriting a previous run.

    The path is returned absolute: a node shipped to a Slurm job resolves a
    relative one against the job's working directory, which is the executor's
    cache, not where the run was started.
    """
    from pathlib import Path

    return str(Path(path).resolve() if path else default_workdir())


@as_function_node(
    [
        "harness",
        "model",
        "arms",
        "max_repairs",
        "exec_timeout_s",
        "max_budget_usd",
        "agent_timeout_s",
        "effort",
        "run_variant",
        "run_optimize",
        "save_chat",
        "verbose",
    ]
)
def BenchSettings(
    harness: str = DEFAULT_HARNESS,
    model: str = "sonnet",
    arms: Literal["aiflow", "scratch", "both"] | None = "both",
    max_repairs: int = 3,
    exec_timeout_s: int = 300,
    max_budget_usd: float = AGENT_BUDGET_USD,
    agent_timeout_s: int = AGENT_TIMEOUT_S,
    effort: Literal["default", "low", "medium", "high", "max"] | None = "default",
    run_variant: bool = True,
    run_optimize: bool = False,
    save_chat: bool = True,
    verbose: bool = False,
):
    """Single source of truth for everything the two arms must share.

    The comparison this benchmark makes is only a comparison if the two
    ``WorkflowAgent`` instances differ in ``arm`` and in nothing else.  Setting
    the model, the repair budget or the timeouts on each node separately makes
    that an assumption about the canvas; wiring both from here makes it a
    property of the graph.

    Parameters
    ----------
    harness : str
        The agent harness by entry-point name (``claude``, ``deepagents``, …).
    model : str
        Any model the harness accepts (``sonnet``, ``openai:gpt-5``, …).
    arms : str
        Which arm(s) to run: ``"aiflow"``, ``"scratch"`` or ``"both"``.  Wire
        into ``ArmTasks.arms`` to switch a whole branch of the graph off; a
        deselected arm sweeps an empty task list and contributes no rows.
    max_repairs : int
        Repair budget per task.  ``0`` measures raw first-attempt quality.
    exec_timeout_s : int
        Hard limit per validation run.  Tasks that declare a longer timeout of
        their own (the ``atomistic_hard`` tier does) override this upwards.
    max_budget_usd : float
        Spend cap per agent turn.
    agent_timeout_s : int
        Wall-clock ceiling per agent turn.
    effort : str
        Reasoning effort for the harness; ``"default"`` leaves it to the
        harness.
    run_variant : bool
        Ask for the declared follow-up edit after a task passes.
    run_optimize : bool
        After a task passes, spend one turn applying
        ``workflow_optimization_guide.md`` and re-validate (aiflow arm only).
    save_chat : bool
        Keep the per-turn chat logs (``chat_<kind>_<n>.jsonl``).
    verbose : bool
        Narrate each agent turn, tagged by arm and task.  A long task otherwise
        prints nothing for minutes, which is what let a run that never reached
        the agent at all look merely fast.

    Returns
    -------
    harness, model, arms, max_repairs, exec_timeout_s, max_budget_usd, agent_timeout_s, effort, run_variant, run_optimize, save_chat, verbose
        One port per setting, ready to wire into both ``WorkflowAgent`` nodes.
    """
    # Warn rather than raise: this node only configures the run.  The real run
    # still fails every task, but at least it says so before the first one.
    problem = runner.harness_problem(harness)
    if problem:
        print(
            f"WARNING: the `{harness}` harness cannot run here: {problem} "
            "No task will reach an agent: the run fails, or reports `no_file` "
            "for every task, which measures this harness, not aiflow.",
            flush=True,
        )

    # "default" is the GUI's way of saying "leave it to the harness"; the
    # agent nodes spell that as the empty string.
    effort_flag = "" if effort in (None, "", "default") else effort
    return (
        harness,
        model,
        arms,
        max_repairs,
        exec_timeout_s,
        max_budget_usd,
        agent_timeout_s,
        effort_flag,
        run_variant,
        run_optimize,
        save_chat,
        verbose,
    )


@as_function_node("tasks")
def ArmTasks(
    tasks: list = None,
    arm: Literal["aiflow", "scratch"] | None = "aiflow",
    arms: Literal["aiflow", "scratch", "both"] | None = "both",
):
    """Gate a task list on whether *arm* is one of the selected *arms*.

    Lets the single ``BenchSettings.arms`` dropdown decide which branches of the
    graph actually spend money: the deselected arm gets an empty list, its sweep
    produces an empty frame and ``StackResults`` drops it.  Without this both
    sweeps always run, and the only way to measure one arm is to delete nodes.

    Parameters
    ----------
    tasks : list
        The full task list — wire ``TaskSuite`` or ``TaskList``.
    arm : str
        Which arm this instance guards; set it to match the ``WorkflowAgent``
        it feeds.
    arms : str
        The selection — wire ``BenchSettings.arms``.

    Returns
    -------
    tasks : list
        *tasks* when this arm is selected, otherwise ``[]``.
    """
    if not tasks:
        return []
    return list(tasks) if arms in ("both", arm) else []


@as_function_node("tasks")
def TaskList(
    task_1: str = "Sample sin(x) at 50 points between 0 and 2*pi and plot it.",
    task_2: str = "",
    task_3: str = "",
    task_4: str = "",
    task_5: str = "",
):
    """Collect up to five hand-written tasks into a list.

    An ad-hoc alternative to ``TaskSuite``: each ``task_n`` is a GUI-settable
    string port and empty strings are dropped, so leaving the later ports blank
    simply runs fewer tasks.  Wire ``tasks`` into ``IterToDataFrame.values``.

    Returns
    -------
    tasks : list[str]
        Non-empty task strings, in order.
    """
    return [t for t in [task_1, task_2, task_3, task_4, task_5] if t.strip()]


@as_inp_dataclass_node
class BenchConfig:
    """The settings every cell of a benchmark sweep shares.

    Wire one ``BenchConfig`` into ``RunSingleBenchmark.config`` so that what a
    sweep varies — task, model, arm, repetition — stays on the cell's own
    ports, and everything that must *not* vary between cells lives in one
    place.  All but ``save_chat``, ``verbose`` and ``resume`` are part of the
    run's :class:`~aiflow_evals.condition.RunCondition`, whose tag names the
    run directory.

    Attributes
    ----------
    harness : str
        The agent harness by entry-point name.
    max_repairs : int
        Repair budget; ``0`` measures raw first-attempt quality.
    exec_timeout_s : int
        Hard limit per validation run; hard tasks may raise this automatically.
    max_budget_usd : float
        Spend cap per agent turn.
    agent_timeout_s : int
        Wall-clock ceiling per agent turn.
    effort : str
        Reasoning effort for the harness; ``"default"`` leaves it to the
        harness.
    allow_reference_workflows : bool
        Expose the repository's ``workflows/`` directory to the agent.  Useful as a second
        experimental condition but breaks the aiflow-vs-scratch comparison.
    run_variant : bool
        Run the declared follow-up edit after a task passes.
    run_optimize : bool
        Spend one extra turn applying the optimization guide (aiflow arm only).
    save_chat : bool
        Write per-turn chat logs alongside the artifact.
    verbose : bool
        Print per-attempt progress.
    resume : bool
        Reuse a finished result from the task directory rather than re-running.
    """

    harness: str = DEFAULT_HARNESS
    max_repairs: int = 3
    exec_timeout_s: int = 300
    max_budget_usd: float = AGENT_BUDGET_USD
    agent_timeout_s: int = AGENT_TIMEOUT_S
    effort: Literal["default", "low", "medium", "high", "max"] | None = "default"
    allow_reference_workflows: bool = False
    run_variant: bool = True
    run_optimize: bool = False
    save_chat: bool = True
    verbose: bool = True
    resume: bool = True
