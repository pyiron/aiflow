# aiflow — instructions for coding agents

This file is for any coding agent (Claude Code, Codex, Copilot, Cursor, …)
and for human contributors.  `CLAUDE.md` only imports it; edit this file.

aiflow is a graph-based workflow engine for scientific computing, with result
storage, an AI workflow assistant and a Jupyter GUI.  Python ≥ 3.11, pip-only.

## How to work

These guidelines favour care over speed; use judgement on trivial tasks.

**Think before coding.**  State your assumptions.  If a request can be read in
more than one way, name the readings instead of picking one silently.  Treat a
bug report or feature request as one instance of a general rule: name the rule,
and check whether the same problem exists elsewhere (other node types,
executors, storage backends, the code ↔ graph converters).  If something is
unclear, stop and ask.  If a simpler approach exists, say so.

Only `ARCHITECTURE.md` and the code describe the current design.

**Simplicity first.**  Write the least code that solves the problem: no
features, options or abstractions nobody asked for, and no error handling for
cases that cannot happen.  A special case that patches one symptom is not
simpler than a general fix; it adds a branch every future reader has to
understand.  If 200 lines could be 50, rewrite them.

**Focused changes.**  Every changed line must trace back to the request, and
the request includes the general rule behind it, not only the reported symptom.
Refactoring the code the task touches is in scope when it removes a special
case or puts the rule in one place; when such a refactor spans several
subpackages or changes a public API, propose it (minimal patch vs. structural
fix, with tradeoffs) and wait for confirmation.  Don't reformat or "improve"
unrelated neighbouring code, comments or docs; match the existing style.
Remove imports and helpers your own change made unused, but only *mention*
pre-existing dead code.

**Goal-driven execution.**  Turn a task into a check you can run.  For a bug,
first find every place the rule applies (a throwaway probe is the right tool),
then write a test for the rule the bug violates, at the one place that enforces
it; confirm it fails for the right reason, then make it pass.  For a feature, write tests for its behaviour
first.  For multi-step work, state a short plan with a verification step per
item.  Before finishing, review your diff: is any part of it a special case a
reviewer would ask you to generalise?  "Done" means the relevant tests and
`ruff check . && ruff format --check .` pass.

## Layout

One distribution, `aiflow` (`src/aiflow/`):

| Subpackage | What |
|---|---|
| `core` | Engine: `node.py`, `ports.py`, `graph.py`, `workflow.py`, `groups.py`; code ↔ graph conversion in `workflow_to_graph.py` / `graph_to_workflow.py`; executors and remote execution; result storage (`result_store.py`, HDF5/JSON/pickle under `storage/`); `stdlib/` (control flow, sweeps, executors, value and list helpers, conditions, file I/O); the sweep engine under it is `sweep.py` |
| `database` | The PostgreSQL backend: the instance database, a `CheckpointStore` |
| `discovery` | Node discovery: the local sim-atlas index of a library's node modules, the catalogs the sidebar queries (the local index, sim-atlas servers over HTTP) |
| `ai` | Workflow assistant: the harness interface and its harnesses (`claude`, `deepagents`), the shared loop, the assistant session and its hosts |
| `gui` | Jupyter widget backend; its TypeScript project is `frontend/` |

- `evals/` is a separate distribution, `aiflow-evals` (`aiflow_evals`): the
  evaluation suite for `aiflow.ai`, i.e. the agentic-workflow benchmark (task
  suite, run conditions, the runner on the shared loop, reports, the benchmark
  as nodes, and the graphs in `evals/workflows/`; `ARCHITECTURE.md` lists its
  modules).  Its task suite is
  written for `aiflow_nodes`, the node library in its own repository, which
  registers itself with `aiflow.ai` through the `aiflow.node_libraries` entry
  point.

## Invariants (enforced by tests or easy to break)

- **The base install is everything `aiflow.core` needs, and stays headless:**
  numpy, h5py (core's HDF5 storage, through which it stores and hashes
  nodes), cloudpickle, `executorlib[cluster]`, pysqa, pandas and
  black.  The other subpackages have one extra each: `ai`, `database` (the
  PostgreSQL backend), `discovery` (sim-atlas) and `gui` (which includes the
  other three); a harness in
  `aiflow.ai.harnesses` that needs more than `ai` has its own (`deepagents`:
  LangChain Deep Agents), which the rest of `aiflow.ai` never loads; `all`
  is `gui` and those harness extras.  Test, lint and docs tooling is the
  `dev` dependency group, which includes the `test` group (what the unit
  tests need).  Importing
  `aiflow.core` and its stdlib loads none of these, and the stdlib runs
  without pandas: no stdlib node uses pandas or takes or returns a DataFrame
  (DataFrame nodes belong in a node library, on top of `Sweep`'s records).
  `tests/unit/core/stdlib/test_stdlib_dependencies.py` enforces both, and
  `tests/unit/ai/test_package_dependencies.py` the harness extras.
- **`aiflow.ai` must not depend on a node library.**  Anything that needs
  `aiflow_nodes` belongs in that library or in `evals/`;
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
- **`src/aiflow/ai/guides/llm_workflow_guide.md` is a runtime prompt** for
  the workflow assistant, shipped as package data, and is hashed into the
  benchmark's freeze manifest.  Edit it deliberately, and keep it in step
  with the API.  It is not part of the docs site.

## Writing node or workflow code

Read `.claude/skills/aiflow-workflows/SKILL.md` before writing any
`@as_function_node`, `@group_node` or `Workflow` code, including in tests and
docs (Claude Code loads it as the `aiflow-workflows` skill).  It points to `src/aiflow/ai/guides/llm_workflow_guide.md` and
lists the rules that are broken most often.  Don't guess the API from general Python
knowledge.

## Environment

The shell is usually not activated, every command may start fresh, and a bare
`python` may be a system or conda-base interpreter.  Before the first
command, find the developer's environment and run every command
(`python`, `pytest`, `ruff`, `pre-commit`, `npm`) through it:

1. **A local, gitignored note** (`CLAUDE.local.md`, `AGENTS.local.md`) names
   one: use that.
2. **Already active** (`$VIRTUAL_ENV`, `$PIXI_PROJECT_ROOT`, or a
   `$CONDA_PREFIX` other than base): use bare commands.
3. **`.venv/`** in the repo: `.venv/bin/python -m pytest …`,
   `.venv/bin/ruff …`.
4. **`pixi.toml`** in a parent directory (a workspace that also holds
   `aiflow_nodes` and the simulation codes): `pixi run python -m pytest …`,
   `pixi run ruff …`; pixi finds the manifest upwards.
5. **None of these**: stop and ask.

Check once that `python -c "import aiflow; print(aiflow.__file__)"` points
into this checkout's `src/`.  Never create an environment or install,
upgrade or remove packages without asking, and never `pip install` into a
conda or pixi env: pixi changes go through its `pixi.toml`.

Setting up a standalone venv (aiflow only):

```bash
python -m venv .venv && . .venv/bin/activate
pip install --upgrade "pip>=25.1"       # for --group
pip install -e ".[all]" --group dev
pre-commit install                      # once per clone, with the venv active
```

The install compiles the GUI widget with npm when Node.js is on `PATH`;
without Node.js it warns and the widget stays empty, which the Python tests
don't mind.  `SKIP_JUPYTER_BUILDER=1` skips the npm step on purpose.

Install the evals with `pip install -e ./evals`.  Install `aiflow_nodes`
(`-e` a local clone of pyiron/aiflow_nodes) only for real workflows and the
evals tests that read the real library; the simulation codes its nodes drive
(LAMMPS and others) are set up as that repository describes.

### Git worktrees

Independent work (an agent's task, a second branch) goes into a git worktree
off `origin/main`: in the `aiflow_env` workspace into its gitignored
`worktrees/` folder, otherwise next to the clone.

```bash
git fetch origin
git worktree add -b <branch> ../worktrees/aiflow-<branch> origin/main
git -C ../worktrees/aiflow-<branch> branch --unset-upstream  # a bare `git push` must not reach main
```

- **Don't create an environment in it.**  Use the clone's: in the workspace,
  `pixi run` finds its `pixi.toml` upwards from `worktrees/` as well;
  otherwise use the clone's venv (`<clone>/.venv/bin/python -m pytest …`),
  since the worktree has no `.venv/`.
- **pytest tests the worktree's code** (`pythonpath = src evals/src`); everything else
  imports the clone the environment's editable install points at.  Run
  scripts, notebooks and the `aiflow.__file__` check above with
  `PYTHONPATH=src` (`PYTHONPATH=src:evals/src` for evals code), and add
  aiflow_nodes' worktree when the work spans both repositories:
  `PYTHONPATH=src:../aiflow_nodes-<branch>/src`.
- **Gitignored files are missing**: the local environment note (copy
  `CLAUDE.local.md` / `AGENTS.local.md` from the clone) and the built GUI
  widget, which the Python tests don't need.
- Remove the worktree (`git worktree remove`) once its PR is merged.

## Tests

```bash
python -m pytest -q                       # what CI runs
python -m pytest -x -q -m "not slow"      # what the pre-push hook runs
python -m pytest tests/unit/core/test_execution.py -v
```

- Bare `pytest` collects the directories in `testpaths` of `pytest.ini`;
  CI and the pre-push hook name none themselves, so a new test directory
  needs no other change.  `testpaths` is `tests` (~3,840 tests, ~110 s,
  ~50 s without `slow`), `docs`, whose ```` ```python ```` blocks are
  tests (see "Docs"), and `evals/tests` (~280 tests, ~3 s without
  `slow`); times are with a warm disk.  `pythonpath` puts `src` and
  `evals/src` first, so the tests import this checkout's `aiflow` and
  `aiflow_evals`, also from a worktree.
- Mark a test `@pytest.mark.slow` when it takes more than ~0.3 s (child
  processes, real timeouts).  The pre-push hook runs the same tests
  without them; `git push --no-verify` skips it once.  Markers must be
  registered in `pytest.ini` (`--strict-markers`).  The hook uses the active
  environment and stops without one; from a non-activated shell, push with
  `. .venv/bin/activate && git push` or the workspace's `pixi run git push`.
- Build test nodes from `tests/unit/fixtures/nodes.py` or the `toy_library`
  fixture, not from `aiflow_nodes`.
- A contract that several implementations keep (every result store, every
  assistant host) is a suite in `tests/unit/contracts`, written once and run
  by each implementation's own tests; see its `__init__.py`.
- A package imports only itself and the packages below it (core at the
  bottom, database and discovery on core, ai on core and discovery, gui on all
  four), and so do its tests, at
  any depth; no package imports another's `_private` names.  The table in
  `tests/unit/test_layout.py` is the rule and enforces it.  Helpers in
  `tests/unit/fixtures` and suites in `tests/unit/contracts` count as core
  unless they declare `LAYER = "<package>"` (e.g. `memory_db.py`).  Check a
  core rule through core's own API, not through what the GUI shows; a test of
  the GUI goes into `tests/unit/gui`, of the assistant into `tests/unit/ai`.
  A rule that spans packages (every consumer of a secret, every writer of the
  config file) is tested directly in `tests/unit`, where the cases of a
  package whose extra is missing skip (`@needs_gui` from
  `tests/unit/fixtures/extras.py`).
- Everything but `tests/unit/ai` and `tests/unit/gui` passes on the base
  install (`pip install -e . --group test`; CI's `base-install` job).  A
  database case that needs the PostgreSQL backend skips without it:
  `pytest.importorskip("sqlalchemy")`.  Never install a stand-in module into
  `sys.modules` to get past a missing dependency: which tests then see the
  stand-in depends on their order.
- Tests specify behaviour, not the current implementation: they should keep
  passing after any correct refactor and fail for any change that breaks the
  rule.  Test through the public API (workflows, nodes, ports, the database
  interface), not private helpers.
- Name a test by the rule it protects
  (`test_port_types_accept_optional_and_pipe_unions`), not by the bug or issue
  that prompted it.
- When a rule applies across a range of inputs and no single place enforces
  it, parametrize over them (all executors, all storage backends,
  `Optional[X]` and `X | None`) or extend a corpus.

### What earns a new test

A test that fails before the fix and passes after it is necessary, not
sufficient.  Most tests that add count but no protection mirror the patch.
Before adding one:

- **Extend first.**  Name the existing test that should have caught the bug
  and say why it didn't; extend it, or add a corpus entry, rather than a new
  test function.  "No new test; extended `test_x`" is a valid outcome.
- **Protect the rule, not the patch.**  Where a rule is enforced in one place,
  test that place's contract: its cases, not its callers.  Example: a fix that
  expands `~` in user-supplied paths routes every one through a single
  helper; the helper's test covers `~`, `str` and `Path` inputs and paths it
  must leave alone, so it is where a later change (say, expanding `$VAR`)
  lands.  Don't add a test per caller: it shows a call was made, not that the
  next path argument makes it.  Find the callers with a throwaway probe that
  runs each entry point under a fake `HOME`, and run it again after the fix;
  commit a per-caller test only for an entry point with logic of its own.
  Where no single place can enforce the rule, test through the public API over
  every input it spans.
- **Catch variants.**  The test must also fail for a plausible other way of
  getting it wrong (a mutation of the fix), not only for the pre-fix code.
- **Anti-patterns:** tests that restate the implementation or a stdlib call;
  tests of an internal helper that doesn't enforce a rule, whose result the
  user never sees; tests per caller of a helper that already has a contract
  test; tests that mock away the part that broke.

Spend effort where large bugs live: invariant, property-based and corpus
tests (round trips, hashing, migration, storage backends) and a few real
end-to-end runs (executors, queues, the filesystem).  When a bug escapes,
ask which layer should have caught it and fix that layer.

## Formatting and linting

- `ruff format .` formats Python files and notebooks; `ruff check .` lints
  them (`--fix` applies the safe fixes and sorts imports).  CI and the
  pre-commit hook check both.  Markdown is not formatted.
- Configuration lives in `[tool.ruff]` of `pyproject.toml`; never add a
  `ruff.toml`.  ruff is pinned in the `dev` group, in
  `.pre-commit-config.yaml` and in the pixi workspace's `pixi.toml`; bump them
  together.
- `pylint src/aiflow evals/src tests evals/tests` checks for names that no
  longer exist, unbound variables and wrong calls; `deptry src` (and, from
  `evals/`, `deptry src`) checks that every imported package is declared.  Both
  read the installed packages, so they run in CI after the full install, not in
  pre-commit.  Their configuration is in `pyproject.toml`.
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

The docs site is built from `docs/` with Zensical, which reads `mkdocs.yml`:

```bash
python docs/gen_ref_pages.py    # writes the API reference into docs/reference/
zensical build --strict         # or `zensical serve` to preview
```

Warnings fail CI, and so do griffe's docstring warnings, which `--strict`
doesn't count.  The dependencies are in the `dev` group (`pip install --group
dev`, pip ≥ 25.1).  A new page must be added to `nav` in `mkdocs.yml` or to
`exclude_docs`; `tests/docs/test_site_structure.py` checks this, and that no
page links to an excluded file, which Zensical builds without a warning.

The docs' code is tested with the other tests (all `slow`, so not in the
pre-push hook):

```bash
python -m pytest docs -q                       # every ```python block in docs/**/*.md
python -m pytest tests/docs -q                 # the notebooks in docs/notebooks, site structure
```

Each ```` ```python ```` block runs in a temporary working directory and
`HOME`, as the `__main__` script.  Mark an illustrative fragment (`...`,
undefined names, cluster submission) ```` ```{.python notest} ````.  Mark a
block ```` ```{.python continuation} ```` to run it after the block before it,
together with that block's own chain of continuations; `notest` blocks are left
out of the chain.

## Branches, commits and changelog

- Never commit to `main`.  Work on a branch named in short kebab-case
  (`add-mailmap`).  Push it and open a PR against `main` only when asked; the
  PR description says what changed, why, and how it was verified.
- Commit subjects are short and imperative, in sentence case ("Sort imports
  with ruff").  Keep mechanical changes such as a reformat in a commit of their
  own, and add it to `.git-blame-ignore-revs`.
- Record user-visible changes under `[Unreleased]` in `CHANGELOG.md` (Keep a
  Changelog format), with breaking changes under "Changed (breaking)".
