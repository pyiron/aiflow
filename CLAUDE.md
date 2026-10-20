# aiflow — instructions for Claude Code

## Environment

The project is pip-only.  Develop in a virtual environment with aiflow installed
in editable mode with all extras, plus the temporary `core` shim.  The install
compiles the GUI widget with npm when Node.js is on `PATH`; without it, it warns
and the widget stays empty, which the Python tests don't mind
(`SKIP_JUPYTER_BUILDER=1` skips the npm step on purpose):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt     # -e .[all,dev], -e ./core_shim
```

Layout: one distribution, `aiflow`, with the subpackages `src/aiflow/core`
(engine), `database` (storage), `ai` (assistant) and `gui` (Jupyter widget);
the widget's TypeScript project is `frontend/`.  `pyiron_ai_nodes/` is a
separate distribution.  `core_shim/` makes `import core` an alias of
`aiflow.core` for `pyiron_nodes` and `sim-atlas-toolkit`, which still import
`core`; new code imports `aiflow.core`.  It is temporary: the places that exist
only for it are marked `legacy core shim`.

The `pyiron_nodes` node library lives in a separate repository; install it
(`pip install git+https://github.com/pyiron/pyiron_nodes.git`, or `-e` a local
clone) only for `tests/unit/nodes`, `pyiron_ai_nodes` and real workflows.  The
simulation codes its nodes drive (LAMMPS and others) are set up per that
repository, not here.

### Running tests

```bash
# Full unit test suite
python -m pytest tests/unit/ -x -q

# Skip the tests marked `slow` (child processes, real timeouts)
python -m pytest tests/unit/ -x -q -m "not slow"

# Single file
python -m pytest tests/unit/core/test_execution.py -v
```

The directories CI runs (`core`, `ai`, `database`, `gui`; the others need
`pyiron_nodes`) hold ~1,780 tests: ~40 s in full, ~15 s
without the `slow` ones.  Mark a new test `@pytest.mark.slow` when it takes
more than ~0.3 s.

A pre-push hook runs that fast subset.  Install it once per clone with
`pre-commit install` (with the venv active, since the hook uses the active
Python); skip it for one push with `git push --no-verify`.

### Formatting and linting

Python files and notebooks are formatted with `ruff format .` and linted with
`ruff check .` (configuration in `[tool.ruff]` of `pyproject.toml`; Markdown is
not formatted).  The lint rules are listed explicitly in `[tool.ruff.lint]`;
add new ones one family at a time, and keep the pyupgrade rules noted there
off.  CI checks both, and the pre-commit hook installed above checks staged
files on commit.  Prefer fixing a finding to `# noqa`; when a `noqa` is
right (a pandas `== True` mask, an availability-check import), say why.
Imports are sorted by the linter (isort rules): `ruff check --fix .` sorts
them, and nothing else in a file may depend on their order.

### Rebuilding the JavaScript frontend (only after editing `.tsx` / `.css`)

```bash
cd frontend
npm install          # once
npm run build        # or `npm run dev` to rebuild on every change
npm test             # jest
```

The build writes `src/aiflow/gui/static/widget.{js,css}`, which are gitignored;
no reinstall is needed.  Restart the Jupyter kernel after rebuilding to pick up
the new bundle.

Only the release workflow (`.github/workflows/release.yml`) needs Node.js to
make the distributions: building the sdist compiles the widget into it, the
wheel is built from the sdist without npm, and installing either needs no
Node.js.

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
- **Control flow, sweeps, executors and list helpers come from `aiflow.core.stdlib`**
  (`controls`, `executors`, `utilities`), not from `pyiron_nodes`.  The stdlib
  must not add a dependency to aiflow's base install: import anything beyond
  its own dependencies inside the node that needs it (as `IterToDataFrame` does pandas);
  `tests/unit/core/stdlib/test_stdlib_dependencies.py` enforces this.
- **`aiflow.ai` must not depend on `pyiron_nodes`.** Anything that needs the node
  library (its plugin descriptor, the benchmark) belongs in `pyiron_ai_nodes`;
  `tests/unit/ai/test_no_node_library_dependency.py` enforces this.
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
