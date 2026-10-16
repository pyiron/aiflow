"""``pyiron_nodes`` support for the ``pyiron_ai`` workflow assistant.

* :mod:`pyiron_ai_nodes.library` — registers ``pyiron_nodes`` as a node library
  the assistant can compose workflows from.
* :mod:`pyiron_ai_nodes.workflow_bench` — the agentic-workflow benchmark, whose
  tasks are built on ``pyiron_nodes``.

Kept import-light on purpose: the assistant loads :mod:`.library` through an
entry point, and that must not pull in ``pyiron_nodes`` or the benchmark.
"""
