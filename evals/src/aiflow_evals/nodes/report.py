"""The benchmark's report: statistics, figures and the agent's write-up.

``BenchmarkReport`` and ``SingleBenchmarkReport`` give the statistics table,
``PlotBenchmark`` the five figures (:mod:`aiflow_evals.plots`),
``SummarizeBenchmark`` the write-up (:mod:`aiflow_evals.writeup`), and
``AggregateRepeats`` re-reduces a finished multi-repetition run.
"""

import pandas as pd

from aiflow.core import as_function_node
from aiflow_evals import (
    aggregate,
    plots,
    writeup,
)
from aiflow_evals.arm_setup import (
    DEFAULT_HARNESS,
)


@as_function_node(["summary", "stats", "tasks"])
def BenchmarkReport(df: pd.DataFrame = None, max_repairs: int = 3):
    """Aggregate the per-task results into the benchmark's headline metrics.

    Reports, overall and per tier: the pass rate at each tier of the validation
    ladder (first attempt and after repair), the success-vs-repair-budget curve
    ``P(executes | <= k repairs)``, the repair-cycle distribution, the share of
    graph nodes reused from ``aiflow_nodes`` rather than newly written, the
    token budget (split by fresh input, cache writes, cache reads and output),
    and the total wall-clock and cost — including cost per *completed* task,
    which is the only cost number that compares two arms fairly.

    Returns
    -------
    summary : str
        Human-readable report (also printed).
    stats : pd.DataFrame
        One row per group (``overall`` plus one per tier, and per arm when the
        frame holds both).
    tasks : pd.DataFrame
        One row per task, with the paths that make every number checkable: the
        artifact the agent wrote and its rendered reasoning.  Viewing this port
        in the GUI renders both as clickable links — the workflow opens as a
        canvas tab, the transcript in the file view.
    """
    max_repairs = aggregate.resolve_max_repairs(max_repairs, df)
    stats = aggregate.summarize(df, max_repairs=max_repairs)
    summary = aggregate.format_summary(stats, df)
    tasks = aggregate.task_table(df)
    print(summary)
    return summary, stats, tasks


@as_function_node(["summary", "stats", "tasks"])
def SingleBenchmarkReport(result=None, max_repairs: int = 3):
    """Report for one benchmark cell — same outputs as ``BenchmarkReport``.

    Wraps the single ``BenchOutcome`` from ``RunSingleBenchmark`` into a
    one-row DataFrame and runs the same summary, statistics table, and task
    table as ``BenchmarkReport``.  Output ports are identical so both nodes
    can be swapped in any downstream wiring.

    Parameters
    ----------
    result : BenchOutcome
        The outcome returned by ``RunSingleBenchmark``.
    max_repairs : int
        Repair budget used for the success-vs-repair-budget curve.  Should
        match the value given to ``RunSingleBenchmark``.

    Returns
    -------
    summary : str
        Human-readable report (also printed).
    stats : pd.DataFrame
        One row (``overall``) with the same columns as ``BenchmarkReport``.
    tasks : pd.DataFrame
        One row for this task with the artifact and reasoning paths.
    """
    from dataclasses import asdict

    if result is None:
        empty = pd.DataFrame()
        msg = "no result"
        print(msg)
        return msg, empty, empty

    row = (
        asdict(result)
        if hasattr(result, "__dataclass_fields__")
        else dict(vars(result))
    )
    df = pd.DataFrame([row])
    max_repairs = aggregate.resolve_max_repairs(max_repairs, df)
    stats = aggregate.summarize(df, max_repairs=max_repairs)
    summary = aggregate.format_summary(stats, df)
    tasks = aggregate.task_table(df)
    print(summary)
    return summary, stats, tasks


@as_function_node(["figure", "failures", "cost", "reliability", "reuse"])
def PlotBenchmark(df: pd.DataFrame = None, max_repairs: int = 3):
    """Draw the benchmark as five figures, one per question a reader asks.

    The ports are separate figures rather than panels of one, because the GUI
    gives every output port its own tab: five tabs are readable where fifteen
    panels on one canvas are not.

    ``figure``
        The headline, unchanged in shape: ladder pass rates first-attempt vs.
        after repair, the success-vs-repair-budget curve — now with its 95 %
        Wilson interval — and the arm comparison when both arms are present.
    ``failures``
        Where tasks died on the ladder, and who is answerable: agent, library
        or harness.  A run that never reached the agent looks nothing like a
        run the agent failed, and this is the panel that shows the difference.
    ``cost``
        What it cost per task and per *solved* task, cost against wall clock,
        and how the repair budget was actually spent.  An arm that is cheap per
        task and solves nothing is not the cheap arm.
    ``reliability``
        Per-task pass rate with Wilson intervals across repetitions, hardest
        first — which separates a consistently hard task from a flaky one.
        Needs ``repeats > 1`` to say anything; it says so when it cannot.
    ``reuse``
        The arm × tier pass-rate grid, and how much of each solution was
        assembled from ``aiflow_nodes`` rather than written fresh — the claim
        aiflow exists to make.

    Every port always returns a Figure.  When the data cannot support a panel
    it carries a sentence naming what is missing, because an empty axes reads
    as a measured zero.

    Returns
    -------
    figure, failures, cost, reliability, reuse : matplotlib.figure.Figure
    """
    return plots.plot_benchmark(
        df=df,
        max_repairs=max_repairs,
    )


@as_function_node(["report", "path"])
def SummarizeBenchmark(
    summary: str = "",
    stats: pd.DataFrame = None,
    df: pd.DataFrame = None,
    figure=None,
    failures=None,
    cost=None,
    reliability=None,
    reuse=None,
    run_dir: str = "",
    harness: str = DEFAULT_HARNESS,
    model: str = "sonnet",
    effort: str = "",
    max_words: int = 700,
    max_budget_usd: float = 1.0,
    agent_timeout_s: int = 300,
    verbose: bool = True,
):
    """Ask an agent to turn a finished benchmark into a report, figures included.

    Wire ``summary``/``stats`` from :func:`BenchmarkReport`, ``df`` and
    ``run_dir`` from :func:`RunBenchmarkSuite`, and the five figure ports
    straight across from :func:`PlotBenchmark`.

    The agent is given **numbers only** — the formatted summary, the per-group
    statistics and the provenance record.  It never sees the images; it places
    them with markers that this node substitutes afterwards.  That keeps the
    turn cheap and its output reproducible, and it means a figure can never be
    described wrongly because the model misread a chart.

    This node spends money every time it runs, which is why no canvas wires it
    by default.  It refuses to spend any when there is nothing to summarise or
    no harness to ask — a report invented over an empty frame is worse than none.

    Parameters
    ----------
    harness, model, effort : str
        The agent that writes the report, in one session of one turn, with
        nothing to read or write but its own temporary workspace.
    max_words : int
        Length budget handed to the model.  A benchmark summary that runs long
        stops being read.
    max_budget_usd, agent_timeout_s : float, int
        Deliberately far below the generation defaults: this is one short
        writing turn, not an agentic loop.

    Returns
    -------
    report : str
        Markdown, with each figure base64-inlined so one Output tab shows the
        prose and the charts together.
    path : str
        The self-contained ``summary.html`` written next to the results, or an
        empty string when no ``run_dir`` was given.
    """
    return writeup.summarize_run(
        summary=summary,
        stats=stats,
        df=df,
        figure=figure,
        failures=failures,
        cost=cost,
        reliability=reliability,
        reuse=reuse,
        run_dir=run_dir,
        harness=harness,
        model=model,
        effort=effort,
        max_words=max_words,
        max_budget_usd=max_budget_usd,
        agent_timeout_s=agent_timeout_s,
        verbose=verbose,
    )


@as_function_node(["stats", "df"])
def AggregateRepeats(run_dir: str = "bench_runs"):
    """Rebuild the per-cell statistics from a finished multi-repetition run.

    Lets a run that was interrupted — or one aggregated with different
    assumptions — be re-reduced without paying for the agent again.

    Parameters
    ----------
    run_dir : str
        The directory holding the ``rep_NNN/`` subdirectories — that is
        ``RunBenchmarkSuite``'s ``run_dir`` output, which is one level *below*
        its ``workdir``.  Pointing this at the work dir instead finds no
        repetitions, because each configuration keeps its own subdirectory
        there and mixing two of them would average different measurements
        together.

    Returns
    -------
    stats, df
        The per-cell table (mean and Wilson interval per group) and the raw rows
        from every repetition, with a ``rep`` column.
    """
    from pathlib import Path

    import pandas as pd

    from aiflow_evals.bench_stats import aggregate_repeats

    root = Path(run_dir).resolve()
    stats = aggregate_repeats(root)
    raw = root / "results_aggregated.csv"
    df = pd.read_csv(raw) if raw.is_file() else pd.DataFrame()
    return stats, df
