# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- **A group made by a `@group_node` factory is restored from a saved graph,
  nested or not, and its children keep their hashes.**  The group is saved under
  the factory's dotted path, which need not be importable on restore; it is now
  recognised by its saved keys and rebuilt from its state.  Its children load
  with the hashes they had in memory, so their cached results are found after a
  reload instead of being recomputed.  A group port wired into several children
  now reaches all of them after a reload, not only the first.  Stored outputs
  are looked up in the database's, the graph's and the default storage
  directory.
- **A node restored from the database runs with its stored literal inputs.**
  `restore_node_from_database` wrote the stored value into an input port that
  stayed not ready, so the GUI showed `temperature = 300.0` while the node ran
  with the port's default (`None` for a parameter without one).  The restored
  port is now ready; the hash is unchanged.
- **Saving a workflow as code keeps a `@group_node` signature's defaults.**  The
  regenerated factory used to list every parameter without its default, because
  the hash flag the exporter read is cleared on ports still at their default.  The
  group now records the signature's defaults (`factory_defaults` in its state) and
  the code generator writes them back, so a GUI save no longer turns defaulted
  parameters into required ones or lets the inner node's default replace the
  factory's.  Groups stored before this change keep the old output.

### Changed (breaking)
- **The benchmark's task nodes return one JSON record.** `WorkflowAgent` and
  `RunSingleBenchmark` (`aiflow-evals`) return a string instead of a
  `BenchOutcome`: `{"schema", "outcome", "artifacts"}`, with every outcome field
  and the text of the task directory's files (attempt snapshots, errors,
  primary/variant/optimized sources, chat logs, `reasoning.md`), so
  `store=True` keeps the whole task in the database (set the reserved port on
  the sweep template to store every cell; a sweep needs a database for that).
  `workflow_bench.outcome_from_record` reads a record,
  `restore_artifacts` writes its files back, and `expand_records` (also the new
  `ExpandOutcomes` node, and applied by `StackResults`) turns a sweep's `result`
  column into the usual one column per field.  The canvas
  `workflows/workflow_agent_benchmark_stored.py` in the aiflow_nodes checkout runs and checks all this,
  free of charge by default, with `BenchCell` (its `synthetic` port switches to the real agent; `RepeatTasks` runs every task `repeats` times in the arms you pick, `aiflow`, `scratch` or `both`, and `SelectTasks` chooses the set of tasks, a curated tier or a custom list, by index and limit; `CompareArms` reports the spread over the repetitions per task and arm), `SyntheticTask` and `CheckRecords`.  Code that read
  `node.outputs.result.value` as a `BenchOutcome` must parse it, and the changed
  nodes hash differently, so earlier cached results are recomputed.
- **One distribution, `aiflow`.** The four packages are now subpackages:
  `core` → `aiflow.core`, `pyiron_database` → `aiflow.database`,
  `pyiron_ai` → `aiflow.ai`, `pyironflow` → `aiflow.gui`.  Install with
  `pip install ".[all]"`; `pip install .` alone is the headless engine.  The
  widget's TypeScript project moved to `frontend/`.
- **One extra per subpackage.**  The base install is everything `aiflow.core`
  needs: numpy, h5py, cloudpickle, `executorlib[cluster]`, pysqa, pandas and
  black.  The extras are `ai` (with the MCP server), `database` (sqlalchemy
  ≥ 2.1 and the psycopg 3 driver, `psycopg[binary]`, which a `postgresql://`
  URL uses from SQLAlchemy 2.1 on; a URL naming `postgresql+psycopg2://`
  needs psycopg2 installed separately), `gui` (which includes `ai` and
  `database`) and `all`.  The extras `mcp`, `pandas`, `format`, `queue`, `sqlalchemy`,
  `postgresql` and `neo4j` are gone; pip only warns about an unknown extra and
  installs without it, so replace them in install commands and requirement
  files.  The test, lint and docs tooling moved from the `dev` extra and the
  `docs` group into the `dev` dependency group:
  `pip install -e ".[all]" --group dev` (pip ≥ 25.1).
- **No `core` alias.** Import `aiflow.core`; `import core` fails.  Workflow
  files, JSON graphs, database rows and pickles saved before the move that
  refer to `core.…` no longer load; rewrite `core.` to `aiflow.core.` in them.
  The GUI needs `sim-atlas` / `sim-atlas-toolkit` 0.0.19, which import
  `aiflow.core`.
- **Cached results are recomputed once.** A node's hash includes its module
  path, so stdlib nodes, plain groups and everything downstream of them hash
  differently; old rows and files in `~/pyiron_core_data/.storage` are no
  longer found and can be deleted.  Data and config locations are unchanged.
- Generated workflow code imports `from aiflow.core`.
- The node-library entry-point group is `aiflow.node_libraries`; plugins
  registered under `pyiron_ai.node_libraries` are still found.
- `SubgraphExecutorNode` and `aiflow.core.subgraph_executor` are removed.  They
  subclassed `executorlib.Executor`, which executorlib dropped in 0.1.0, so
  they never worked.  Use `SlurmExecutor` or `FluxClusterExecutor`.  Saved
  workflows that contain the node no longer load.
- The executor node `aiflow.core.stdlib.executors.RemoteGraphExecutor`
  (formerly `ProcessPoolExecutorNode`) and the module
  `aiflow.core.remote_graph_executor` are removed.  `Graph.run()` returns the
  last node's output, not the per-node dict the client read back, so every
  run through them failed; they never worked.  Pass a `ProcessPoolExecutor`
  to `wf.run(executor=...)` instead.  Saved workflows that contain the node
  no longer load; rewrite them with `rename_node_type(
  "aiflow.core.stdlib.executors.RemoteGraphExecutor",
  "aiflow.core.stdlib.executors.ProcessPoolExecutor")` (or the old
  `ProcessPoolExecutorNode` path), and note that `max_workers` defaults to 1
  there, not 4.
- **`pyiron_ai_nodes` is gone.**  Its node-library plugin and guide now ship
  with `aiflow_nodes`, which registers itself with `aiflow.ai`.  The
  agentic-workflow benchmark is the new distribution `aiflow-evals` in `evals/`
  (`pip install ./evals`): `pyiron_ai_nodes.workflow_bench` and `.bench_stats`
  are `aiflow_evals.workflow_bench` and `.bench_stats`, the benchmark nodes
  (`aiflow_nodes.benchmark`) are `aiflow_evals.nodes`, and the benchmark graphs
  are in `evals/workflows/`.  The task suite targets `aiflow_nodes`; its tier
  `pyiron_nodes` is now `aiflow_nodes`.  Benchmark runs made before this hash
  differently (prompts, guide, node paths) and are not resumed.
- **The stdlib sweeps are `Map` and `Reduce`.**  `IterToDataFrame` and
  `iterate` are gone from `aiflow.core.stdlib.controls`, as are the toy
  `recursive` node and `utilities.InputVector`; saved workflows that use them no
  longer load.  `Map` returns a list (port `results`), also for a single value,
  and raises on a failing cell; `iterate` dropped failing cells when sequential
  and returned a single result unwrapped.  `aiflow_nodes.controls` still has
  `IterToDataFrame` and `iterate`.  The benchmark's `IterToDataFrame` is now
  `aiflow_evals.sweeps.IterToDataFrame`, so its cached cells hash differently.
- **The stdlib is cleaned up.**  `branch` is `Branch`.  Rewrite workflow `.py`
  files and database rows with `aiflow.core.rename_node_type`, e.g.
  `rename_node_type("aiflow.core.stdlib.controls.branch",
  "aiflow.core.stdlib.controls.Branch", targets=[...])`, and replace the old
  path in JSON graphs by hand.  `utilities.Index` is gone: use `GetItem`,
  whose input `values` is `obj` and whose output `value` is `item`.
  `SetAttribute` (it changed its input in place) and `Sleep` are gone too;
  saved workflows that use any of the three no longer load.  `GetAttribute`
  raises `AttributeError` for a missing attribute instead of returning
  `None`.  `Or` is a logical condition, `bool(x) or bool(y)`, like the new
  `And` and `Not`; it no longer combines array masks element-wise.
- **`loop_until` is `WhileLoop`.**  Its port `recursive_function` is `step`,
  the port of the template it feeds back into is named by `loop_variable`
  (default `"x"`, as before), it also returns `n_steps`, and it raises
  instead of returning an unconverged value after `max_steps` (default 100,
  was 10).  Migrate workflow `.py` files and database rows with
  `rename_node_type("aiflow.core.stdlib.controls.loop_until",
  "aiflow.core.stdlib.controls.WhileLoop")` followed by
  `rename_port("aiflow.core.stdlib.controls.WhileLoop", "recursive_function",
  "step")`.
- The workflow guide (`llm_workflow_guide.md`), the README, the
  functional-approach notebook and the `aiflow-workflows` skill describe the
  new stdlib.  The guide is hashed into the benchmark's freeze manifest, so
  benchmark runs made before this hash differently and are not resumed.

### Added
- `Map`, `Sweep`, `Reduce` and `WhileLoop` in `aiflow.core.stdlib.controls`.
  `Sweep` is `Map` that goes on past a failing cell and returns one flat
  record per cell (swept inputs, outputs, `error`), so a library can make a
  table of it without the stdlib needing pandas.  The engine under them is
  `aiflow.core.sweep`: `run_sweep`, `run_fold`, `run_until` and
  `sweep_records`, for node libraries that build their own sweeps.  A failed
  cell's output is `None`, not `NaN`.
- Stdlib helpers: `Zip` and `Product` (the values of a multi-label sweep),
  `Len`, `DictOf`, `Value` (a Python literal, parsed with `ast.literal_eval`),
  the conditions `Equal`, `Less`, `Greater`, `And` and `Not` (next to `Or`),
  and the new module `aiflow.core.stdlib.files` with `ReadText`, `WriteText`,
  `ReadJSON` and `WriteJSON`.

### Removed
- Root-level status documents (`*_SUMMARY.md`, `*_FIX.md`, `*_COMPLETE.md`, ...),
  `pyiron_core/EXECUTOR_IMPLEMENTATION.md` and `pyiron_core/REMOTE_EXECUTION.md`.
- Debug scripts and stray artefacts at the repository root.
- The generated mkdocs output `site/` is no longer tracked (now in `.gitignore`).
- Notebook data: `notebooks/data/mgca.pckl.tgz` (40 MB), the LAMMPS `dump.out` files.
- `aiflow.gui.themes` (`get_color`, `light_mode`): nothing used it.
- `aiflow.gui.treeview` (`TreeView`, `RemoteNode`, `remote_artifact_to_node`)
  and the `ipytree` dependency of the `gui` extra: the widget never built the
  ipytree node browser; its node tree is drawn by the frontend.
- `GroupNode.get_canonical_hash`: an unused second hashing scheme that
  disagreed with `aiflow.database.get_hash`, the hash results are cached
  under.  Use `aiflow.database.get_hash`.
- `aiflow.gui.backend_api`: the widget used only `get_file_tree` (now in
  `aiflow.gui.gui_utilities`) and `load_workflow`; the other functions were
  unused wrappers of `Graph` methods.  Load a workflow file with
  `Workflow.load`.
- `docs/execution/remote-execution.md`, which documented `SubgraphExecutor`.
- `aiflow.database.instance_database.Neo4jInstanceDatabase` and the `neo4j`
  dependency of the `database` extra: the backend was untested, could not
  store the fields check-pointing and remote execution rely on, and raised on
  a missing hash.

### Changed
- The `ai` extra declares `anyio`, and `aiflow-evals` declares `numpy` and
  `pandas`, which they import; before, other packages happened to install them.
- The GUI looks for the default node library as `aiflow_nodes`; it still
  looked for `pyiron_nodes`.
- CI runs pylint (a few checks that need the installed packages) and deptry.
- `cloudpickle` is a base dependency: the sweeps import it, and it had only
  been installed because executorlib requires it.
- pysqa comes with `executorlib[cluster]`, so it is the version executorlib
  pins.  `SlurmExecutor` reads the queues of a pysqa config through pysqa
  instead of parsing `queue.yaml` with PyYAML.
- Sweeps inject an executor's resource settings (`threads_per_core`, …) into a
  GroupNode template, as `GroupNode.execute` does.
- `.gitignore` no longer ignores `*.json` globally (JSON is a workflow save format).
- Stdlib port types now say what they accept: `SlurmExecutor`'s `memory_max`
  is `int | None` and `advanced` is `SlurmAdvancedSettings | None`;
  the `executor` port of `IterToDataFrame` and `iterate` is
  `object` (it was `type`), like the reserved `executor` port of other nodes;
  `SetAttribute`'s output is untyped (it was the builtin `any`).  Port types
  are not part of the node hash, so cached results are unaffected.

### Fixed
- **A workflow file that ends in `if __name__ == "__main__": wf.run()` loads in
  the GUI.**  Loading a file from code neutralises its bare `wf.run()` calls,
  and it did so by commenting them out, which left the `if` with no body:
  "expected an indented block".  The call is now replaced by `pass`.
- **A stored result is restored from wherever the run found it.**  Before a
  run, the ancestors of a `store=True` node whose result is already stored are
  skipped.  That check searched the database's storage directory, the graph's
  `storage_path` and `DATA_STORAGE`, but the restore searched only the first
  of them that was set — so a result stored without a database (in
  `DATA_STORAGE`) was found under the GUI's database and then not restored,
  and the node ran with its ancestors skipped: on `None` inputs, or failing
  with "wired to an executor, but that executor port resolved to None".  Both
  now search the same directories, and the GUI's "will load from cache" mark
  does too.  A stored file that cannot be read back now runs the node instead
  of being reported as restored.
- **A run no longer waits forever on a queued job that died.**  A job the
  scheduler kills (time limit, memory, a failed node) never writes its result,
  and executorlib waits for nothing else, so the node or sweep cell waiting
  for it hung with an empty queue.  The `SlurmExecutor` and
  `FluxClusterExecutor` nodes now register their executor with
  `aiflow.core.watch_queue`: a watchdog notices the death (every
  `remote_cache.WATCH_INTERVAL_S`, 30 s), fails the waiting future with
  `QueueJobDied` — a `QueueJobFailed` carrying the job report and the tail of
  `error.out` — and logs it as a warning, which the GUI shows in its Log
  window.  The cache keeps the record of the dead job as before: a node, or a
  sweep cell keyed on its hash, is still not submitted over it without
  `retry=True`; other submissions are re-run by executorlib as before.
- **Saved code no longer imports a local node's local variables.**  The code
  export matched every name in a notebook-defined node's body against the
  notebook's globals, so a local such as `_` in `popt, _ = curve_fit(...)`
  became `from aiflow.gui.gui import _` (IPython's `_`) and the saved
  workflow failed to load.  Only names the node reads without binding them
  itself (parameters, assignments, loop variables, local imports and
  functions) are now treated as imports.
- The workflow assistant works from an installed wheel.  Its guides
  (`llm_workflow_guide.md`, `workflow_optimization_guide.md`) moved from
  `docs/` into the package, `src/aiflow/ai/guides/`; before, the agent was
  told to read a path that only a source checkout has.  They are no longer part
  of the mkdocs site.
- The nglview structure viewer in the GUI works from an installed wheel.  The
  frontend build copies `ngl.js` into the package, and the wheel and sdist ship
  it; before, it was read from `frontend/node_modules`, which only a source
  checkout has.
- Node ports typed with `X | None` or `X | Y` (PEP 604) are type-checked and
  shown in the GUI like `Optional[X]` / `Union[X, Y]`; before, on Python
  3.11–3.13, the GUI treated them as non-primitive.
- Running workflow code from the GUI no longer runs the workflow twice when
  the code itself calls `wf.run()`.
- Saving a workflow, searching the node library or expanding an indexed module
  in the GUI no longer waits while the background node index imports a module.
- Re-saving a node module or refreshing the node library no longer drops the
  module's unchanged nodes from the sidebar search.
- A node dropped onto the canvas under a name that is already taken (so it is
  renamed, e.g. `Add_1`) is drawn where it was dropped; before, the position
  went to the existing node of that name.
- Results stored in the default storage directory (`paths.DATA_STORAGE`) are
  found before the first run, by the cache check that prunes upstream nodes
  and by the GUI's cache indicator; before, those checks only saw the
  directory after some run had stored a result.
- Where a connected input comes from is read from the graph's edges, so it
  follows `group_nodes()` and `ungroup_node()`.  Hashes, provenance and the
  executor column of nodes downstream of a grouped or ungrouped node now name
  the node that actually feeds them; this can invalidate cached results of
  such nodes.  Other graphs hash as before.  An input whose edge was deleted
  and that was then given a value keeps that value when the graph is saved.
