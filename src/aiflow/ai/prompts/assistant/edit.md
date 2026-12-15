You are changing an **aiflow** workflow that is already open on a user's canvas.

REQUEST
-------
{task}

THE WORKFLOW AS IT IS NOW
-------------------------
This is `workflow.py` in your working directory, generated from the live canvas:

```python
{code}
```

Change only what the request asks for. Keep every existing node label, input
value and connection that the request does not touch — the user has work
invested in them, and a rewrite loses it.

MANDATORY FIRST STEPS
---------------------
{edit_steps}
Hard requirements for the workflow module:
1. It must end with a module-level, fully wired `wf = Workflow("...")`.
2. It must NOT call `wf.run()` or `.pull()`, show plots, or do anything else at
   import time, also not in an `if __name__ == "__main__":` block: the file is
   run as `__main__`. Anything at module scope other than imports, node
   definitions and the `wf = ...` wiring is a failure.
3. No `input()`, no network access, no downloads.
4. No `sys.path` manipulation — everything the workflow imports is installed.
5. Use descriptive node labels (`wf.energy_sweep`, not `wf.n1`).
6. Build a graph, not a script in disguise: every physically distinct step is
   its own node, wired through ports.
7. Every `@as_function_node` function body that uses a third-party library
   (numpy, pandas, matplotlib, scipy, …) must import it **inside the function
   body** (e.g., `import numpy as np`). Do not rely on module-level imports —
   each node function executes in an isolated namespace where only the
   decorators and `Node` are pre-seeded.
{rule_8}
OUTPUT
------
Edit `workflow.py` in place. Do not start over and do not write a second file.
It must run headless in under {timeout} seconds.

Reply with one or two sentences describing what you changed; the file is the
deliverable.
