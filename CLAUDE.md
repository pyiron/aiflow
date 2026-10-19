# aiflow — instructions for Claude Code

## Environment

The project uses a **mamba/conda environment named `aiflow`**.

```bash
# Activate (interactive shell)
mamba activate aiflow

# Run a single command without activating
mamba run -n aiflow python -m pytest tests/unit/ -x -q
```

The `pyiron_nodes` package lives in a sibling repository and is not installed as
a package — it is on the Python path at runtime.  When running scripts or tests
directly, add both source roots:

```python
import sys
sys.path.insert(0, "pyiron_core/src")                            # core engine
sys.path.insert(0, "/Users/jorgneugebauer/git_libs/pyiron_nodes") # node library
```

### Running tests

```bash
# Full unit test suite
mamba run -n aiflow python -m pytest tests/unit/ -x -q

# Skip the tests marked `slow` (child processes, real timeouts)
mamba run -n aiflow python -m pytest tests/unit/ -x -q -m "not slow"

# Single file
mamba run -n aiflow python -m pytest tests/unit/core/test_execution.py -v
```

The directories CI runs (`core`, `pyiron_ai`, `pyiron_database`, `pyironflow`;
the others need `pyiron_nodes`) hold ~1,775 tests: ~40 s in full, ~15 s
without the `slow` ones.  Mark a new test `@pytest.mark.slow` when it takes
more than ~0.3 s.

A pre-push hook runs that fast subset.  Install it once per clone with
`pre-commit install` (with `aiflow` active, since the hook uses the active
Python); skip it for one push with `git push --no-verify`.

### Rebuilding the JavaScript frontend (only after editing `.tsx` / `.css`)

```bash
cd pyironflow
node_modules/.bin/esbuild js/widget.tsx --minify --format=esm --bundle \
  --outdir=src/pyironflow/static \
  --loader:.css=text --loader:.svg=dataurl --loader:.jpg=dataurl
```

(`App.tsx` imports a `.jpg` logo, so the `.jpg` loader is required or the
build fails with "No loader is configured for .jpg files".)

Restart the Jupyter kernel after rebuilding to pick up the new bundle.

---

## Before writing any workflow or node code

Read `docs/llm_workflow_guide.md` in full before writing any `@as_function_node`,
`@group_node`, or `Workflow` code.  The guide is the authoritative reference for
aiflow's API, rules, and common pitfalls.  Do not guess API details from general
Python knowledge — aiflow's conventions differ from plain Python in several
important ways.

## Key rules (summary — see the guide for details)

- **Search `pyiron_nodes` first.** Never define a new node if an equivalent already
  exists. See `pyiron_ai_nodes/src/pyiron_ai_nodes/guides/node_guide.md` for the
  package layout and search commands.
- **Control flow, sweeps, executors and list helpers come from `core.stdlib`**
  (`controls`, `executors`, `utilities`), not from `pyiron_nodes`.  The stdlib
  must not add a dependency to `pyiron_core`: import anything beyond core's own
  dependencies inside the node that needs it (as `IterToDataFrame` does pandas);
  `tests/unit/core/stdlib/test_stdlib_dependencies.py` enforces this.
- **`pyiron_ai` must not depend on `pyiron_nodes`.** Anything that needs the node
  library (its plugin descriptor, the benchmark) belongs in `pyiron_ai_nodes`;
  `tests/unit/pyiron_ai/test_no_node_library_dependency.py` enforces this.
- **Output labels** on `@as_function_node` are inferred from the variable names
  in the `return` statement (`return a, b` → ports `"a"`, `"b"`).  Supply
  explicit labels in the decorator only when the return expression is not a valid
  Python identifier (e.g. `return a + b` requires `@as_function_node("result")`).
- **Reserved parameter names** that cannot be used as node input ports:
  `store`, `executor`, `debug`, and `label`.
- **Execution:** use `wf.run()` to execute a complete workflow.
  Use `node.pull()` only inside higher-order node functions when a plugged-in
  node needs to be computed on demand.
- **GroupNode port exposure:** every parameter in a `@group_node` factory function
  becomes an outer boundary port.  If external code (e.g. `IterToDataFrame` or a
  `Node`-typed input) needs to set a port, it must appear in the factory signature.
- **Template nodes and `store`:** don't declare `store` in the signature of a
  node used as a template by a higher-order function such as `IterToDataFrame`.
  Setting the reserved port on the template (`set_reserved_port(node, "store",
  True)` or the canvas toggle) deliberately stores **every cell** as its own
  row, linked to the sweep — use it only for expensive templates.
- **Sweeps (`IterToDataFrame`):** type `input_label` on the sweep node, not
  wired, so the canvas knows (and hides) the template ports the sweep sets.
  Several labels are comma-separated, with tuple or dict values.  On a cluster
  executor cells are always check-pointed and collectable after a crash.
