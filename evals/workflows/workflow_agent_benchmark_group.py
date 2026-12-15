"""
Agentic workflow-generation benchmark — the group canvas
=========================================================
``BenchmarkSuite``, the expandable group, wired to the report and the plot: the
twelve nodes of the full pipeline are inside it.  Expand the node on the canvas
to see them, rewire one, or re-run a single arm.  It has **no** ``repeats`` —
one group run is one repetition; ``workflow_agent_benchmark_compact`` repeats.

Set ``path`` on the group to a dated directory.  Its other options are those
``workflow_agent_benchmark_compact`` describes.

.. warning::
   This executes LLM-generated code.  It runs in a child process with a hard
   timeout, which contains hangs and crashes — it is **not** a security sandbox.
"""

from aiflow.core import Workflow
from aiflow_evals.nodes import BenchmarkReport, BenchmarkSuite, PlotBenchmark

wf = Workflow("workflow_agent_benchmark_group")
wf.storage_enabled = True

# `benchmark`, not `suite`: expanding a group inlines its twelve inner nodes
# into this graph, and a label shared with one of them would collapse the two
# into a single node whose edges form a cycle.
wf.benchmark = BenchmarkSuite(
    tier="generic",
    limit=1,
    arms="both",
    harness="claude",
    model="sonnet",
    max_repairs=3,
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
