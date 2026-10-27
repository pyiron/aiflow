# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed (breaking)
- **One distribution, `aiflow`.** The four packages are now subpackages:
  `core` → `aiflow.core`, `pyiron_database` → `aiflow.database`,
  `pyiron_ai` → `aiflow.ai`, `pyironflow` → `aiflow.gui`.  Install with
  `pip install ".[all]"`; `pip install .` alone is the headless engine.  Extras:
  `gui`, `ai`, `mcp`, `pandas`, `format`, `sqlalchemy`, `neo4j`, `all`.  The
  widget's TypeScript project moved to `frontend/`.
- `import core` keeps working through the temporary `core_shim/` distribution
  (`pyiron-core` 0.2.0), an alias of `aiflow.core` with a `DeprecationWarning`.
  It is needed by `pyiron_nodes` and `sim-atlas-toolkit` (0.0.17) and will be
  removed; new code imports `aiflow.core`.
- **Cached results are recomputed once.** A node's hash includes its module
  path, so stdlib nodes, plain groups and everything downstream of them hash
  differently; old rows and files in `~/pyiron_core_data/.storage` are no
  longer found and can be deleted.  Data and config locations are unchanged.
- Generated workflow code imports `from aiflow.core`.  Workflow files and JSON
  graphs saved before the move still load (the `.py` loader maps `core`
  itself; JSON graphs and pickles need the shim).
- The node-library entry-point group is `aiflow.node_libraries`; plugins
  registered under `pyiron_ai.node_libraries` are still found.
- `SubgraphExecutorNode` and `aiflow.core.subgraph_executor` are removed.  They
  subclassed `executorlib.Executor`, which executorlib dropped in 0.1.0, so
  they never worked.  Use `SlurmExecutor` or `FluxClusterExecutor`.  Saved
  workflows that contain the node no longer load.

### Removed
- Root-level status documents (`*_SUMMARY.md`, `*_FIX.md`, `*_COMPLETE.md`, ...),
  `pyiron_core/EXECUTOR_IMPLEMENTATION.md` and `pyiron_core/REMOTE_EXECUTION.md`.
- Debug scripts and stray artefacts at the repository root.
- The generated mkdocs output `site/` is no longer tracked (now in `.gitignore`).
- Notebook data: `notebooks/data/mgca.pckl.tgz` (40 MB), the LAMMPS `dump.out` files.
- `aiflow.gui.themes` (`get_color`, `light_mode`): nothing used it.
- `docs/execution/remote-execution.md`, which documented `SubgraphExecutor`.

### Changed
- `.gitignore` no longer ignores `*.json` globally (JSON is a workflow save format).
- Stdlib port types now say what they accept: `SlurmExecutor`'s `memory_max`
  is `int | None` and `advanced` is `SlurmAdvancedSettings | None`;
  the `executor` port of `IterToDataFrame` and `iterate` is
  `object` (it was `type`), like the reserved `executor` port of other nodes;
  `SetAttribute`'s output is untyped (it was the builtin `any`).  Port types
  are not part of the node hash, so cached results are unaffected.

### Fixed
- The nglview structure viewer in the GUI works from an installed wheel.  The
  frontend build copies `ngl.js` into the package, and the wheel and sdist ship
  it; before, it was read from `frontend/node_modules`, which only a source
  checkout has.
- Node ports typed with `X | None` or `X | Y` (PEP 604) are type-checked and
  shown in the GUI like `Optional[X]` / `Union[X, Y]`; before, on Python
  3.11–3.13, the GUI treated them as non-primitive.
- Running workflow code from the GUI no longer runs the workflow twice when
  the code itself calls `wf.run()`.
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
