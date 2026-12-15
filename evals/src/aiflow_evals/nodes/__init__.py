"""
Nodes for the agentic workflow-generation benchmark
===================================================
The node library for the aiflow-vs-from-scratch benchmark: every node the
experiment is built from, independent of any particular wiring of them.

``workflows/workflow_agent_benchmark`` assembles these into the canvas graph,
and ``workflows/workflow_agent_benchmark_compact`` (with ``RunBenchmarkSuite``) and
``workflows/workflow_agent_benchmark_group`` (with ``BenchmarkSuite``) into the
three-node versions.
Import from here when writing a graph of your own.  The nodes are defined by
role in :mod:`.setup`, :mod:`.agent`, :mod:`.report` and :mod:`.suite`, and
delegate their work to the other modules of :mod:`aiflow_evals`.

Entry points
------------
``RunSingleBenchmark``
    One (model, task, arm, rep) cell — sets up all directories, builds the
    library mirror, and runs ``WorkflowAgent``.  Shared settings come in as one
    ``BenchConfig``.  For notebooks and one-off re-runs, or as the template of
    an ``IterToDataFrame`` sweep.
``BenchmarkGrid``
    Tasks × models × arms × repetitions as the ``values`` of an
    ``IterToDataFrame`` over ``RunSingleBenchmark`` whose ``input_label`` is
    ``BENCHMARK_GRID_LABELS`` — with a ``SlurmExecutor`` on the sweep, one
    batch job per cell.
``RunBenchmarkSuite``
    The whole benchmark as one function node, including ``repeats`` and the
    confidence intervals that need them.  Cannot be expanded.
``BenchmarkSuite``
    The same pipeline as an expandable ``@group_node`` — twelve nodes inside,
    every option a boundary port.  One run is one repetition.
``AggregateRepeats``
    Re-reduce a finished multi-repetition run without paying the agent again.
``BenchmarkReport`` / ``PlotBenchmark``
    The statistics table, and five figures — the headline plus failure anatomy,
    cost, per-task reliability and node reuse, one per output port.
``SingleBenchmarkReport``
    Same outputs as ``BenchmarkReport`` for one ``BenchOutcome``; wire it
    directly to ``RunSingleBenchmark``.
``SummarizeBenchmark``
    Asks the agent to write the run up as markdown with the figures inlined.
    Unwired by default: it costs a turn every time it runs.

Building blocks
---------------
``TaskSuite``, ``TaskList``, ``ArmTasks``
    Where the tasks come from, and which arm sees them.
``BenchSettings``, ``BenchConfig``, ``NodeLibraryMirror``, ``BenchWorkDir``
    The settings both arms must share — as ports, or as one dataclass for
    ``RunSingleBenchmark`` — the library the agent may read, and where
    everything is written.
``WorkflowAgent``
    Generate → validate → repair for one task in one arm, on the assistant's
    loop (:func:`aiflow.ai.loop.run_loop`) in a session of any harness; the
    higher-order node the sweeps are built on.
``ValidateWorkflow``
    The validation ladder on its own.
``StackResults``
    The two arms' frames concatenated, and ``results.csv`` written.

.. warning::
   These nodes execute LLM-generated code.  It runs in a child process with a
   hard timeout, which contains hangs and crashes — it is **not** a security
   sandbox.
"""

from aiflow_evals.nodes.agent import (
    RunSingleBenchmark,
    StackResults,
    ValidateWorkflow,
    Verdict,
    WorkflowAgent,
)
from aiflow_evals.nodes.report import (
    AggregateRepeats,
    BenchmarkReport,
    PlotBenchmark,
    SingleBenchmarkReport,
    SummarizeBenchmark,
)
from aiflow_evals.nodes.setup import (
    ArmTasks,
    BenchConfig,
    BenchSettings,
    BenchWorkDir,
    NodeLibraryMirror,
    TaskList,
    TaskSuite,
)
from aiflow_evals.nodes.suite import (
    BENCHMARK_GRID_LABELS,
    BenchmarkGrid,
    BenchmarkSuite,
    RunBenchmarkSuite,
)

__all__ = [
    # Entry points
    "RunSingleBenchmark",
    "BenchmarkGrid",
    "BENCHMARK_GRID_LABELS",
    "RunBenchmarkSuite",
    "BenchmarkSuite",
    "AggregateRepeats",
    "BenchmarkReport",
    "SingleBenchmarkReport",
    "PlotBenchmark",
    "SummarizeBenchmark",
    # Task sources and gating
    "TaskSuite",
    "TaskList",
    "ArmTasks",
    # Shared configuration
    "BenchSettings",
    "BenchConfig",
    "NodeLibraryMirror",
    "BenchWorkDir",
    # The agentic loop
    "WorkflowAgent",
    "ValidateWorkflow",
    "Verdict",
    # Result assembly
    "StackResults",
]
