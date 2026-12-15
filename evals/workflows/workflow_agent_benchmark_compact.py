"""
Agentic workflow-generation benchmark — the compact canvas
==========================================================
``RunBenchmarkSuite`` wired to the report and the plot.  It is a function node
that handles ``repeats ≥ 1``: it cannot be expanded, but every flag is a port —
including ``repeats`` — and statistical error bars appear when ``repeats > 1``.
``workflow_agent_benchmark_group`` is the same canvas around the expandable
group, ``BenchmarkSuite``.

The suite exposes ``repair_budget`` so the report's repair-budget curve is drawn
to the same scale as the run, without typing the number twice.

What to do with it
------------------
1. Pick ``tier`` and ``limit``.  Start with ``limit=1`` — a single generation
   turn costs real money, and a full tier costs it once per task per arm.
2. Set ``workdir`` to a dated directory.  The run writes to
   ``<workdir>/<model>_<hash>/rep_NNN/<arm>/<task>``, so two configurations
   never share a directory, and a rerun of the *same* configuration reuses
   what it already finished instead of paying for it twice — set
   ``resume=False`` to force a fresh measurement.
3. ``arms`` switches a whole branch off: ``"aiflow"`` or ``"scratch"`` alone
   runs half the graph and spends half the money.
4. ``repeats`` adds independent repetitions and Wilson
   confidence intervals.  A single repetition cannot separate a real difference
   from noise; three or more give a meaningful interval.  Raising it later is
   cheap: ``repeats=1`` followed by ``repeats=5`` only pays for 2-5.
5. ``verbose=True`` narrates every agent turn, tagged by arm and task.  Without
   it a task prints nothing for minutes, and a run that never reached the agent
   looks merely fast.
6. Run.  ``BenchmarkReport`` prints the statistics; ``PlotBenchmark`` returns
   five figures, one per output-port tab: ``figure`` (the headline),
   ``failures`` (where tasks died and who is to blame), ``cost``,
   ``reliability`` (per-task pass rate with confidence intervals) and ``reuse``.
7. For a written summary, drop a ``SummarizeBenchmark`` node on the canvas and
   wire the report, the frame and the figure ports into it.  It is deliberately
   not wired here: it calls the agent, so it would spend money on every run.
8. Wire a ``SlurmExecutor`` node to ``task_executor`` to submit every
   ``(task, arm, repetition)`` as its own batch job — a long tier then
   finishes in the wall time of its slowest single task.  For thread
   execution (the default) leave ``task_executor`` unwired.

When to use the full canvas
---------------------------
The hand-wired graph at the bottom of ``workflow_agent_benchmark.py`` is the
same pipeline with every node already on the canvas, which is what you want
when the plumbing itself is the thing you are editing.

.. warning::
   This executes LLM-generated code.  It runs in a child process with a hard
   timeout, which contains hangs and crashes — it is **not** a security sandbox.
"""

from aiflow.core import Workflow
from aiflow_evals.nodes import (
    BenchmarkReport,
    PlotBenchmark,
    RunBenchmarkSuite,
)

wf = Workflow("workflow_agent_benchmark_repeating")
wf.storage_enabled = True

wf.benchmark = RunBenchmarkSuite(
    tier="generic",
    limit=1,
    arms="both",
    harness="claude",
    model="sonnet",
    max_repairs=3,
    repeats=1,  # increase for error bars; each extra rep reruns all tasks
    max_workers=3,
    verbose=True,
)

wf.report = BenchmarkReport(
    df=wf.benchmark.outputs.df,
    max_repairs=wf.benchmark.outputs.repair_budget,
)

wf.figure = PlotBenchmark(
    df=wf.benchmark.outputs.df,
    max_repairs=wf.benchmark.outputs.repair_budget,
)


if __name__ == "__main__":
    wf.run()
