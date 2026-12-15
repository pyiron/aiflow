"""Evaluation suite for the :mod:`aiflow.ai` workflow assistant.

The agentic-workflow benchmark, one responsibility per module:

* :mod:`aiflow_evals.task_suite` — the tasks, their tiers and expected ranges.
* :mod:`aiflow_evals.arm_setup` — what each arm reads and is told: the
  node-library mirror, the node index, prompts, task text and file policy.
* :mod:`aiflow_evals.condition` — :class:`~aiflow_evals.condition.RunCondition`
  and the run-directory layout.
* :mod:`aiflow_evals.ladder` — each arm's validation ladder, and static
  measures of a solution.
* :mod:`aiflow_evals.runner` — one cell: one task in one arm on the
  assistant's loop; and the plan of a whole suite run.
* :mod:`aiflow_evals.outcomes` — the per-task record, and resuming from it.
* :mod:`aiflow_evals.chat_logs` — the turn-by-turn chat logs and their digest.
* :mod:`aiflow_evals.aggregate` — statistics over a results table, as text,
  and writing a suite run's results files.
* :mod:`aiflow_evals.bench_stats` — statistics over repeated runs.
* :mod:`aiflow_evals.plots`, :mod:`aiflow_evals.plot_style` — the figures.
* :mod:`aiflow_evals.writeup` — the agent's write-up of a finished run.
* :mod:`aiflow_evals.sweeps` — ``IterToDataFrame``, the sweep the benchmark
  runs its cells with.
* :mod:`aiflow_evals.nodes` — the benchmark as aiflow nodes, for the graphs in
  ``evals/workflows/``.
* :mod:`aiflow_evals.workflow_bench` — the command line.
"""
