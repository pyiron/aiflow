# aiflow — instructions for Claude Code

aiflow is a graph-based workflow engine for scientific computing, with result
storage, an AI workflow assistant and a Jupyter GUI.  Python ≥ 3.11, pip-only.

## How to work

These guidelines favour care over speed; use judgement on trivial tasks.

**Think before coding.**  State your assumptions.  If a request can be read in
more than one way, name the readings instead of picking one silently.  If
something is unclear, stop and ask.  If a simpler approach exists, say so.

**Simplicity first.**  Write the least code that solves the problem: no
features, options or abstractions nobody asked for, and no error handling for
cases that cannot happen.  If 200 lines could be 50, rewrite them.

**Surgical changes.**  Every changed line must trace back to the request.
Don't reformat, refactor or "improve" neighbouring code, comments or docs;
match the existing style.  Remove imports and helpers your own change made
unused, but only *mention* pre-existing dead code.

**Goal-driven execution.**  Turn a task into a check you can run: for a bug,
write a failing test that reproduces it, then make it pass; for a feature,
write tests for it first.  For multi-step work, state a short plan with a
verification step per item.  "Done" means the relevant tests and
`ruff check . && ruff format --check .` pass.

## Layout

One distribution, `aiflow` (`src/aiflow/`):

| Subpackage | What |
|---|---|
| `core` | Engine: `node.py`, `ports.py`, `graph.py`, `workflow.py`, `groups.py`; code ↔ graph conversion in `workflow_to_graph.py` / `graph_to_workflow.py`; executors and remote execution; `stdlib/` (control flow, sweeps, executors, list helpers) |
| `database` | Result storage (HDF5/JSON/pickle, SQL and Neo4j instance databases) |
| `ai` | Workflow assistant, Claude CLI driver, MCP graph server |
| `gui` | Jupyter widget backend; its TypeScript project is `frontend/` |

- `core_shim/` makes `import core` an alias of `aiflow.core` for `pyiron_nodes`
  and `sim-atlas-toolkit`.  It is temporary: new code imports `aiflow.core`,
  and code that exists only for the shim is marked `legacy core shim`.
- `pyiron_ai_nodes/` is a separate distribution (plugin descriptor and
  benchmark for `pyiron_nodes`).  The `pyiron_nodes` library itself lives in its
  own repository.

## Invariants (enforced by tests or easy to break)

- **The base install stays headless:** `numpy`, `executorlib`, `h5py`.
  Everything else is an extra (`gui`, `ai`, `mcp`, `pandas`, `format`,
  `sqlalchemy`, `neo4j`, `all`).  `aiflow.core.stdlib` imports anything beyond
  that inside the node that needs it (as `IterToDataFrame` does pandas);
  `tests/unit/core/stdlib/test_stdlib_dependencies.py` enforces this.
- **`aiflow.ai` must not depend on `pyiron_nodes`.**  Anything that needs the
  node library belongs in `pyiron_ai_nodes`;
  `tests/unit/ai/test_no_node_library_dependency.py` enforces this.
- **Annotations are evaluated at runtime.**  Don't quote annotations in node
  signatures (this is why ruff's UP037 stays off).  Write `X | None` (ruff's
  UP007/UP045 enforce it); node libraries still use `Optional[X]`, so code
  that inspects port types must accept both: use
  `aiflow.core.ports.is_union`, never `get_origin(t) is Union`.
- **A node's hash includes its module path.**  Moving or renaming a node
  invalidates cached results; note it in the changelog.
- **Saved workflows must keep loading.**  Changes to serialization or code
  export must round-trip (`tests/unit/core/test_roundtrip_corpus.py`) and
  migrate old files (`core/migration.py`).
- **`docs/llm_workflow_guide.md` is a runtime prompt** for the workflow
  assistant and is hashed into the benchmark's freeze manifest.  Edit it
  deliberately, and keep it in step with the API.

## Writing node or workflow code

Use the `aiflow-workflows` skill (`.claude/skills/aiflow-workflows/`) before
writing any `@as_function_node`, `@group_node` or `Workflow` code, including in
tests and docs.  It points to `docs/llm_workflow_guide.md` and lists the rules
that are broken most often.  Don't guess the API from general Python
knowledge.

## Environment

Your shell is not activated: every Bash call starts fresh, and a bare
`python` may be a system or conda-base interpreter.  Before the first
command, find the developer's environment and run every command
(`python`, `pytest`, `ruff`, `pre-commit`, `npm`) through it:

1. **`CLAUDE.local.md`** (gitignored) names one: use that.
2. **Already active** (`$VIRTUAL_ENV`, `$PIXI_PROJECT_ROOT`, or a
   `$CONDA_PREFIX` other than base): use bare commands.
3. **`.venv/`** in the repo: `.venv/bin/python -m pytest …`,
   `.venv/bin/ruff …`.
4. **`pixi.toml`** in a parent directory (a workspace that also holds
   `pyiron_nodes` and the simulation codes): `pixi run python -m pytest …`,
   `pixi run ruff …`; pixi finds the manifest upwards.
5. **None of these**: stop and ask.

Check once that `python -c "import aiflow; print(aiflow.__file__)"` points
into this checkout's `src/`.  Never create an environment or install,
upgrade or remove packages without asking, and never `pip install` into a
conda or pixi env: pixi changes go through its `pixi.toml`.

Setting up a standalone venv (aiflow only):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt     # -e .[all,dev], -e ./core_shim
pre-commit install                      # once per clone, with the venv active
```

The install compiles the GUI widget with npm when Node.js is on `PATH`;
without Node.js it warns and the widget stays empty, which the Python tests
don't mind.  `SKIP_JUPYTER_BUILDER=1` skips the npm step on purpose.

Install `pyiron_nodes` (`pip install
git+https://github.com/pyiron/pyiron_nodes.git`, or `-e` a local clone) only
for `tests/unit/nodes`, `tests/unit/pyiron_ai_nodes` and real workflows.  The
simulation codes its nodes drive (LAMMPS and others) are set up as that
repository describes.

## Tests

```bash
CI_TESTS="tests/unit/core tests/unit/ai tests/unit/database tests/unit/gui"
python -m pytest $CI_TESTS -q                        # what CI runs
python -m pytest $CI_TESTS -x -q -m "not slow"       # what the pre-push hook runs
python -m pytest tests/unit/core/test_execution.py -v
```

- CI runs `core`, `ai`, `database` and `gui` (~1,780 tests, ~40 s, ~15 s
  without `slow`).  The other directories need `pyiron_nodes`.
- Mark a test `@pytest.mark.slow` when it takes more than ~0.3 s (child
  processes, real timeouts).  The pre-push hook runs the CI directories
  without them; `git push --no-verify` skips it once.
- Build test nodes from `tests/unit/fixtures/nodes.py` or the `toy_library`
  fixture, not from `pyiron_nodes`.

## Formatting and linting

- `ruff format .` formats Python files and notebooks; `ruff check .` lints
  them (`--fix` applies the safe fixes and sorts imports).  CI and the
  pre-commit hook check both.  Markdown is not formatted.
- Configuration lives in `[tool.ruff]` of `pyproject.toml`; never add a
  `ruff.toml`.  ruff is pinned in both the `dev` extra and
  `.pre-commit-config.yaml`; bump them together.
- Lint rules are listed explicitly; add new ones one family at a time.
- Prefer fixing a finding over `# noqa`; when a `noqa` is right (a pandas
  `== True` mask, an availability-check import), say why in the comment.
- Nothing in a file may depend on import order.

## Frontend (only after editing `.tsx` / `.css` in `frontend/js`)

```bash
cd frontend
npm install          # once
npm run build        # or `npm run dev` to rebuild on every change
npm test             # jest; CI runs it too
```

The build writes `src/aiflow/gui/static/widget.{js,css}` and copies NGL's
`ngl.js` there for the nglview viewer; all three are gitignored.  No
reinstall is needed, but restart the Jupyter kernel.  Only the release workflow needs Node.js to build the distributions: the sdist compiles
the widget in, and the wheel is built from the sdist.

## Docs

The mkdocs site is built from `docs/` with `mkdocs build --strict` (warnings
fail CI).  Install its dependencies with `pip install --group docs`
(pip ≥ 25.1).  A new page must be added to `nav` in `mkdocs.yml` or to
`exclude_docs`.

## Branches, commits and changelog

- Never commit to `main`.  Work on a branch named in short kebab-case
  (`add-mailmap`).  Push it and open a PR against `main` only when asked; the
  PR description says what changed, why, and how it was verified.
- Commit subjects are short and imperative, in sentence case ("Sort imports
  with ruff").  Keep mechanical changes such as a reformat in a commit of their
  own, and add it to `.git-blame-ignore-revs`.
- Record user-visible changes under `[Unreleased]` in `CHANGELOG.md` (Keep a
  Changelog format), with breaking changes under "Changed (breaking)".
