---
name: aiflow-workflows
description: Rules and pitfalls for writing aiflow nodes and workflows. Use this skill before writing or editing any `@as_function_node`, `@group_node`, `@as_inp_dataclass_node` / `@as_out_dataclass_node`, `Workflow` or `Graph` code, including test fixtures, example notebooks, docs snippets and workflows built for a user, and before searching a node library for existing nodes.
---

# Writing aiflow nodes and workflows

`src/aiflow/ai/guides/llm_workflow_guide.md` is the authoritative reference.
Read it in full before writing node or workflow code: aiflow differs from plain Python in
several ways that look wrong but are intended.  The guide is also the system
prompt of the workflow assistant (`aiflow.ai.workflow_assistant`), so a fix to
the API belongs there, not here.  This file only lists the rules that are
broken most often.

## Reuse before you write

- **Search the node library first.** Never define a node that already exists.
  For `aiflow_nodes`, its `guides/node_guide.md` (in the aiflow_nodes
  repository, `src/aiflow_nodes/guides/`) describes the package layout and how
  to search it.
- **Control flow, sweeps, executors, value and list helpers, conditions and
  file I/O come from `aiflow.core.stdlib`** (`controls`, `executors`,
  `utilities`, `files`), not from a node library and not from a node of your
  own.
- In aiflow's own tests use `tests/unit/fixtures/nodes.py` or the `toy_library`
  fixture (`tests/unit/fixtures/toy_nodes`), not `pyiron_nodes`.

## Nodes

- **Type-hint every input.**  The GUI renders input boxes from the hints; use
  `Literal[...]` for enum-like strings and `X | None` when `None` is valid
  (`Optional[X]`, common in node libraries, works too).
- **`from __future__ import annotations` is harmless:** port types resolve
  against the module's globals either way.  Import the types ports use at
  module level, not only under `TYPE_CHECKING` (such a port stays a string,
  unchecked, with a warning).
- **Import inside the node body** so the node stays self-contained.
- **Output labels** are inferred from the variable names in the `return`
  statement (`return a, b` gives ports `"a"` and `"b"`).  Pass labels to the
  decorator only when the return expression is not an identifier
  (`return a + b` needs `@as_function_node("result")`).
- **Reserved names:** a parameter called `label` is rejected.  `store`,
  `executor` and `debug` are reserved ports that every node gets
  automatically; don't use them for anything else.
- **Structured return types** are module-level `@as_out_dataclass_node`
  classes, never classes defined inside a function: the serializer must find
  them again after a restart.

## Workflows and groups

- **Name:** a workflow saved as `workflows/<name>.py` is created with
  `Workflow("<name>")`, the same lowercase snake_case string as the file name.
- **Run** a complete workflow with `wf.run()`.  Call `node.pull()` only inside
  a higher-order node when a plugged-in node must be computed on demand.
- **Group ports:** every parameter of a `@group_node` factory becomes an outer
  boundary port.  A port that outside code (`Map`, a `Node`-typed
  input) must set has to be in the factory signature.  Name scalar parameters
  after the inner port they feed, and don't give an inner node the outer
  group's label.
- **Single source of truth:** a value such as an element appears once and is
  derived everywhere else; never hard-code it in a node body.

## Sweeps and templates

- **`Map` and `Reduce`:** type `input_label` on the sweep node, don't wire it,
  so the canvas knows (and hides) the template ports the sweep sets.  Several
  labels are comma-separated, with tuple or dict values.
- **Template nodes can't take outer-workflow inputs through edges.**  Put fixed
  inputs inside the `@group_node`, or pass them to the consumer instead
  (guide §7, patterns A and B).
- **`store` on templates:** don't declare `store` in a template's signature.
  Setting the reserved port on the template (`set_reserved_port(node, "store",
  True)` or the canvas toggle) stores **every cell** as its own row, linked to
  the sweep; do that only for expensive templates.  On a cluster executor cells
  are always check-pointed and can be collected after a crash.
