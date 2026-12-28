# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed (breaking)
- **`Workflow(name)` and `Graph(label)` raise `TypeError` for a name that is not
  a string**, such as `Workflow(my_group)` for `Workflow("my_group")`, which
  used to fail only when the workflow was saved or indexed.
- **Groups made with the GUI's Group command or by assigning a list to a
  `Workflow` are now local `@group_node` factories** named after the group
  (`Graph.group_nodes`), exactly the group their saved code loads back to.
  Their hashes and the hashes of every node downstream change, so cached
  results are recomputed once.  Files saved before this still load, but
  saving one as `.py` asks you to regroup such a group.
  Such a group shows the ports of a `PortList` as ordinary inputs; add or
  remove ports on the node inside the group.  A pasted group that gets a
  new label because its name is taken becomes a factory of that name.
- **`rename_node_type` and `rename_port` also rewrite saved JSON workflows and
  the database's group definitions**, and report one change record per
  changed file or database row, saying what was renamed, instead of one per
  edited line.  `targets` now collects `.json` files too; a saved workflow
  (`aiflow.graph` or `aiflow.group`) is renamed as a document and written back
  in the current format version, other JSON files are left alone.  In `.py`
  files a rename now touches only the references that resolve, through the
  file's imports, to the renamed class or to the port on its nodes; the rest
  of the file is left byte for byte.  A rename to a name that would leave a
  file invalid Python is reported as an error and the file is not written.
- **Workflows saved as JSON use version 2 of the document.**  It holds tuples,
  `Path`s, `inf`/`nan`, numpy scalars and small arrays as tagged values, and
  records each node's output labels, its `isolate` switch and, for a node
  defined in a script, notebook or workflow file, its definition.  Version 1
  files and database definitions still load, through
  `aiflow.core.graph_format.upgrade`; a file written by a newer aiflow is
  refused.  Loading a file runs the definitions in it, as loading a `.py`
  workflow does.  `graph_format.graph_from_dict` takes only the document, not a class.
- **A workflow saved as code is printed from its save document**
  (`aiflow.core.graph_to_workflow.document_to_code`; `graph_to_workflow_code`
  prints a graph's document).  Groups are always written as `@group_node`
  factories: the list style and the `group_style` and `inline_local_nodes`
  arguments of `graph_to_workflow_code` and `Graph.save_as_code` are removed,
  and so are the GUI's code-view options; `graph_to_workflow_code` no longer
  takes `workflow_name` or `wf_var`, `group_node_definition_code` no longer
  takes `group_label` or `inline_local_nodes`, and
  `aiflow.core.node_source.node_definition` no longer takes `isolate`.  A printed file starts with a marker line
  naming the document version (`PRINTED_MARKER`, `is_printed_by_aiflow`), writes
  values as the codec's expressions (`float("inf")`, `pathlib.Path(...)`,
  `np.array(...)`), every set input of a node including those at their
  default (a group's call leaves out parameters at the factory's default),
  ports whose label is a keyword or a port-collection name in brackets
  (`.outputs["or"]`), and the definitions of nodes defined in a script or
  notebook as they were saved.  Older `.py` files still load.  The sim-atlas
  index identifies a group by a hash of its printed code, so every group's
  identity in the index changes.
- **`Graph.save_as_code` raises `aiflow.core.values.UnsavableValue`**, naming
  `node.port`, for a value it can't save, before writing anything; it used to
  write the value's `repr`, which did not load.
- **`Graph.load` applies its `force_module_reload` argument**, which it used to
  ignore, and a saved JSON workflow no longer carries the setting.
- **`Graph.save` raises `aiflow.core.values.UnsavableValue`**, a `ValueError`
  that names `node.port`, for a value it can't save, instead of listing the
  ports it would omit.  `Graph.to_dict` and `GroupNode.to_dict` raise it too;
  the database still stores such a group without the value.
- **Workflow code loads as a real module, and must define exactly one
  module-level `Workflow` or `Graph`**, under any name (the GUI's file browser
  still opens only files that name it `wf`, `graph`, `workflow` or `g` as
  workflows).  `Graph.load_from_code`,
  `workflow_code_to_graph` and the GUI used to pick the variable named `wf`,
  `graph`, `workflow` or `g`; code with no module-level graph, or several, is now
  refused, naming what it defines.  The code no longer runs with names it didn't
  import (`Node`, `group_node`, …), nor with an added `from __future__ import
  annotations`: an annotation that names something undefined fails, as it does
  when the file is run.  `workflow_code_to_graph` and `workflow_code_to_graph_and_run` also take a
  path, and their `force_module_reload` is keyword-only.
- **`force_module_reload` of `Graph.load_from_code` and `workflow_code_to_graph`
  applies to the node modules the workflow imports** and is the loaded graph's
  setting; without it, `PYIRONFLOW_RELOAD_MODULES` decides, as for imported
  nodes.  aiflow itself is never reloaded.
- **Hashes of dataclass nodes defined in a loaded workflow file change**: they
  report the module `__main__`, like the same file run as a script, instead of
  `builtins`, so their cached results are not found.  So do those of function
  nodes whose `return` the loader labelled in its own way (`output_1` for an
  unnamed value among named ones); a `return` with no name at all now needs
  explicit output labels, as everywhere else.
- **`get_node_from_path` no longer takes the path of a `.py` file**; that never
  worked (it raised `TypeError`).  Such a path gives `None` with a logged error,
  like any failed import.
- **The compact benchmark canvas is two files**: the expandable group moved from
  `evals/workflows/workflow_agent_benchmark_compact.py` (`wf_group`) to
  `workflow_agent_benchmark_group.py`.
- **Port types are resolved against the module that defines the node**
  (`aiflow.core.ports.resolve_port_types`), once per node class.  Under
  `from __future__ import annotations` a port annotated `np.ndarray`, `Atoms`
  or any other name the module imports used to keep the string and went
  unchecked; it now gets the real type, so values on it are type checked and
  the GUI shows the type the code names.  `from __future__ import annotations`
  makes no difference to a node any more.  A name the module can't resolve
  (imported only under `TYPE_CHECKING`) stays a string, unchecked, and warns,
  naming the node and the port.
- **A node library registers itself with an entry point in
  `aiflow.node_libraries` that names its package** (`my_nodes = "my_nodes"`
  in the `[project.entry-points."aiflow.node_libraries"]` table of its
  `pyproject.toml`).  The library is exactly the package named, with its
  subpackages: `my_nodes.sub` is the library `my_nodes.sub`, not `my_nodes`.
  aiflow locates the package without importing it and reads no description
  from it.  An entry point of the old form (`my_nodes.plugin:library`) no
  longer finds `my_nodes`; `NodeDiscovery.problems()` reports it.
- **`allow_remote_source_exec` is removed, and aiflow no longer runs a
  server's node source in place.**  A sim-atlas node that is not installed
  shows its install hint (`pip install …` / `conda install …`, from the
  server's record) in a dialog, and, with a `custom_nodes` package set,
  **Use locally**: after consent for that node its source is saved into
  `<custom_nodes>.atlas.<module>` and imported from there
  (`NodeDiscovery.use_locally`), so it saves, reloads and hashes like any
  other node.  The workflow assistant's `add_node` names the install hint
  instead.  The setting in an old config file is ignored.
- **The GUI's `nodes_path` and `node_catalog_url` settings are replaced by
  the `discovery` settings** (Settings → Node libraries: library modules, one
  per line; sim-atlas servers, one per line; the `custom_nodes` package).  An
  old config file is migrated once, when the GUI starts: the catalog URL
  becomes the only server, and a node folder that is an installed package
  becomes `custom_nodes`.  The catalog client no longer reads the
  `SIM_ATLAS_API_URL` environment variable.
- **`PyironFlow(nodes_path=)`, `PyironFlowWidget(nodes_path=)`,
  `WorkflowHost(nodes_path=)` and `AssistantHost.nodes_path` are removed.**
- **Node folders must be installed as packages.**  aiflow no longer adds a
  node folder's parent to `sys.path`; install the folder with
  `pip install -e <folder>` and name its module under Settings → Node
  libraries.  The GUI log says which folder an old config named.
- **The workflow assistant reads node libraries through `aiflow.discovery`.**
  It reads every discovered library (installed plugins, and the libraries of
  the `discovery` settings), not one taken from `nodes_path` or the first
  plugin.  `NODE_INDEX.md` lists their installed nodes, with typed ports but
  no default values, and says which modules cannot be imported; `search_node_library` searches them
  and any configured sim-atlas servers, marking nodes that are not installed.
  A library's guide, description and example import no longer reach the
  prompts.  `create_node_in_library` writes only into the `custom_nodes`
  package, and says so when none is set; `library_prompt_values` takes a list
  of `aiflow.discovery.NodeLibrary`, and `AssistantSession` and
  `GraphToolContext` take a `discovery` instead of reading `nodes_path`.  The
  `ai` extra now includes the `discovery` extra.
- **The validation ladder runs a workflow file as `__main__`**, and its child
  process has not even the file's folder on `sys.path`, so
  the nodes a workflow file defines are saved by their source and a workflow
  that passes the round-trip tier reloads anywhere.  A workflow that imports a
  module beside it now fails to construct, a node that relied on a helper
  defined beside it in the file fails the round trip, and an
  `if __name__ == "__main__":` block in the file now runs (the prompts forbid
  it).
- **Benchmark results from before do not carry over.**  The benchmark hands
  the aiflow arm what the shipped assistant gets: the new `NODE_INDEX.md`, no
  library guide (`guides_sha256` covers the aiflow guides only), and the new
  ladder, recorded as `RunCondition.ladder_version`.  `arm_setup.NODE_GUIDE`,
  `GUIDES_DIR` and `EXAMPLE_IMPORT` are gone.
- **aiflow requires Python ≥ 3.12.**  sim-atlas, which the `discovery` and
  `gui` extras install, already did.
- **sim-atlas 0.20, with aiflow's own parser.**  The `discovery` extra installs
  `sim-atlas`, `sim-atlas-toolkit` and `sim-atlas-models` 0.20.  sim-atlas-toolkit
  no longer ships a parser for aiflow nodes; aiflow ships its own,
  `aiflow.discovery.parser.AiflowParser`, registered as the `aiflow` entry point
  of `sim_atlas_toolkit.parsers`, so sim-atlas no longer imports aiflow.  An
  editable install from before this change must be reinstalled
  (`pip install -e .`) for sim-atlas to find the parser.
- **Node indexing moved into a new package, `aiflow.discovery`.**
  `aiflow.gui.sim_atlas_index` is now `aiflow.discovery.index`,
  `aiflow.gui.node_sources` is `aiflow.discovery.sources` and
  `aiflow.gui.node_catalog_client` is `aiflow.discovery.catalog_client`; the
  old paths are gone.  sim-atlas moved from the `gui` extra into a new
  `discovery` extra, which `gui` includes, so `pip install "aiflow[gui]"`
  still installs it.
- **`aiflow_evals` is split into modules with one responsibility each.**
  `workflow_bench` is now only the command line (`python -m
  aiflow_evals.workflow_bench` is unchanged); what it held moved to
  `task_suite`, `arm_setup`, `condition` (the run-directory layout:
  `default_workdir`, `task_dirname`, `slugify`, `MANIFEST_NAME`), `ladder`,
  `runner`, `outcomes`, `chat_logs`, `aggregate` and `writeup`, and it no
  longer re-exports names from `aiflow.ai.validation` and
  `aiflow.ai.node_library`.  `aiflow_evals.nodes` is a package (`setup`,
  `agent`, `report`, `suite`) whose nodes delegate to those modules and to
  `plots` / `plot_style`; the public nodes are still importable from
  `aiflow_evals.nodes`, `_BenchmarkSuiteCore` from `aiflow_evals.nodes.suite`,
  and `warn_if_the_harness_never_ran` moved to `aggregate`.  Every node's
  module path changed, so cached benchmark results computed by these nodes are
  not reused.  `ValidateWorkflow` returns one `verdict` (a `Verdict`
  dataclass node, which splits it into the former twelve ports) instead of
  twelve outputs.
- **The benchmark runs the assistant's loop through any harness.**  The evals
  (`aiflow-evals`) no longer drive the `claude` CLI: `WorkflowAgent` opens a
  session of the harness named by the new `harness` port (`--harness` on the
  command line, default `claude`) and runs `aiflow.ai.loop.run_loop`, the aiflow
  arm with the assistant's own `assistant` prompt set and the scratch arm with
  `aiflow_evals/prompts/scratch/`.  `model` is free text on every node and on
  the command line (`--model openai:gpt-5` with `--harness deepagents`); the
  `model_other` ports are gone, and `BENCHMARK_GRID_LABELS` sweeps `model`.
  `GenerateWorkflow`, `RepairWorkflow`, `VaryWorkflow`, `OptimizeWorkflow`, the
  benchmark's own aiflow-arm prompts, `RUN_CONFIG_KEYS`, `run_config_tag`,
  `write_freeze_manifest` and `update_freeze_manifest_model_id` are gone.  A
  run is identified by `aiflow_evals.condition.RunCondition` (harness and
  version, model, effort, prompt-set digests, digests of the guides, of the
  text added to each task and of the library, file access, budgets and
  switches): its tag names the run directory
  (`<harness>-<model>_<digest>`) and its `freeze_manifest.json` is written
  beside every result.  Result columns: `harness` is new, `model_id_actual` is
  `model_id`, `*_tokens_cache_created` is `*_tokens_cache_write`, and cost and
  cache-token columns are empty when the harness cannot report them;
  `optimize_attempted` is set only when the optimization turn ran (the loop
  skips it for a workflow without C1/C2 violations).  A scored task's result
  contract, and for the aiflow arm the pointer to `POTENTIALS.md`, are appended
  to the task text.  Chat logs
  are one `chat_<kind>_<n>.jsonl` of neutral events per turn.  The work
  directory defaults to `bench_runs` under aiflow's AI storage instead of the
  current directory, `--budget-usd` and `--agent-timeout` set the per-turn
  limits, a generation turn that times out is no longer retried, and the
  manifest no longer records the digest of `SummarizeBenchmark`'s prompt (it
  describes the run, not a report written later).  Results of earlier runs are
  not reused (`OUTCOME_SCHEMA` 2).
- **The workflow assistant runs on the harnesses.**  `AssistantSession` (the
  GUI's AI panel and `WorkflowHost`) opens the harness named in the new
  `AssistantConfig.harness` setting (`"claude"`, the default, or `"deepagents"`)
  and runs `aiflow.ai.loop.run_loop` with the `assistant` prompt set; the
  panel's engine list is the installed harnesses.  The setting replaces
  `AssistantConfig.backend`: a settings file with `"backend"` (or a harness that
  is not installed) loads with the default harness, and keeps its model only if
  it was chosen for that harness.  `available_models(harness_name)` and
  `check_model(config)` answer for the configured harness.  The
  OpenAI-compatible endpoint and key now serve the `deepagents` harness's
  `openai:` models; the stored key keeps its slot.  Removed:
  `workflow_assistant.Backend`, `Reply`, `ClaudeCodeBackend`, `OpenAIBackend`,
  `make_backend`, `run_assistant`, `CLAUDE_MODELS` (a harness lists its
  own, `Harness.models()`), the `refresh` argument of `available_models`,
  `describe_stream_event` and
  `progress_listener` (re-exports), the `ASSISTANT_*_PROMPT` and
  `OPENAI_SYSTEM_PROMPT` constants, `settings.BACKENDS`,
  `graph_tools.openai_tool_schema`, `GraphToolContext.applied_code`, and the
  modules `aiflow.ai.tool_bridge` and `aiflow.ai.mcp_graph_server` (graph
  tools reach the agent through the harness).  `AssistantResult` reports
  `usage` instead of `cost_usd`, `text` and `attempts`, and a run whose agent
  wrote no file ends with stage `"no_file"` (was `"no_code"`).  The `ai` extra no longer installs `openai`,
  `mcp` or `anyio`.  Re-install aiflow (`pip install -e ".[all]"`) so the GUI
  finds the harnesses' entry points.
- **The graph save format is one versioned document, written and read in one
  place.**  `Graph.to_dict()` / `Graph.from_dict()` and `GroupNode.to_dict()` /
  `GroupNode.from_dict()` replace `__getstate__` / `__setstate__` as the way to
  save a graph or group (`Graph.save` / `Graph.load` and the instance database
  use them; `aiflow.core.graph_format` holds the code).  Groups are written
  nested, the document carries `format` and `version`, and the flat form and
  every legacy reader (`WorkflowGroup`, `group_input_ports`, old-format files and
  database rows) are gone: a `.json` graph or a stored group definition written
  by an earlier version raises a `ValueError` naming the version.  Re-create it
  from the workflow's `.py` source.  Lists and dicts of primitives are now
  written (they used to vanish); a value JSON cannot hold (an array, an object)
  is listed under `"omitted"`, `Graph.save` refuses to write it, and a node type
  that cannot be imported on load warns instead of silently becoming a plain
  node.  A graph loaded from its `.json` file now hashes like the graph that
  was saved (the children of groups, and nodes holding a list, used to differ).
  `_serialise_port` and `_restore_port_from_dict` moved into
  `aiflow.core.graph_format`.
- **Graphs and groups travel through `__reduce__`, not through the save
  format.**  `Graph.__getstate__` / `__setstate__` and `GroupNode.__getstate__` /
  `__setstate__` are gone (`aiflow.core.transport` holds the one state routine),
  `GroupNode.execute` hands the subgraph itself to its executor and the
  `_dynamic_inputs` side channel is deleted.  Pickles of groups and graphs and
  executorlib cache files written by an earlier version do not load.  A value
  that cannot be pickled now raises `TypeError` naming the node and the port
  when a graph or group is sent to a worker, instead of arriving as `None`.
  The values of a group's `store` and `executor` ports stay behind on the way to
  a worker (`debug` travels); a copy that stays in process keeps them.
  `GroupNode.copy` is now a deep copy under a new label: it keeps the factory
  metadata and the hash, as it did not before.
- **The assistant runs on an `AssistantHost`, not on the widget.**
  `GraphToolContext(widget, …)` is now `GraphToolContext(host, …)`, taking any
  `aiflow.ai.AssistantHost`; `handle_ai_request(widget, prompt, config,
  cancel)` is replaced by `AssistantSession(host, config).run(prompt, cancel)`,
  and `save_would_overwrite(widget, name)` by `host.save_path(name).is_file()`.
  None of these was in `aiflow.ai.__all__`; the GUI is updated with them.
- **A node can no longer be labelled `graph` in a `Workflow`.**  `wf.graph` is
  the workflow's `Graph` now, like `wf.run` or `wf.copy`, so `wf.graph =
  SomeNode()` raises `AttributeError`, and a saved workflow file containing
  such a line no longer loads.  Rename the node (`wf.graph_1 = …`, and its
  uses) in the file.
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
- The node-library entry-point group is `aiflow.node_libraries`.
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
- **Deep module paths are private.**  aiflow's public API is the `__all__` of
  `aiflow.core`, `aiflow.core.stdlib`, `aiflow.database` and `aiflow.ai`;
  every other module (`aiflow.core.node`, `aiflow.core.sweep`,
  `aiflow.core.remote_cache`, `aiflow.database.instance_database`,
  `aiflow.gui`, …) may change without notice, whatever its names look like.
  Nothing was removed: import from the public packages instead, e.g.
  `from aiflow.core import run_sweep` rather than `from aiflow.core.sweep
  import run_sweep`.

- **Secrets kept in the config file must be entered again.**  On a machine
  without a usable keyring, the settings panel stores API keys and the
  database password in `~/.pyiron_aiflow_config.json`.  They now live under
  the section `secrets` instead of `SECRETS`, and the old section is ignored:
  enter those secrets again in the settings panel, then delete the `SECRETS`
  section.  Secrets in the keyring are not affected.
- **The GUI's settings must be entered again.**  They now live in the section
  `gui` of `~/.pyiron_aiflow_config.json`, together with the layout
  (`gui.layout`); the old sections `CONTROL_SETTINGS` and `GUI_LAYOUT` are
  ignored, so enter the settings again in the settings panel, then delete
  those two sections.  `aiflow.gui.gui_config` no longer writes the config
  file when it is imported, and the saved layout is read when `PyironFlow`
  builds its own.
- **`hash_nodes` is removed** (#105): the `PyironFlow` argument and attribute,
  the setting and its checkbox in the settings panel.  It was saved and shown
  but did nothing.  `PyironFlow(hash_nodes=...)` now raises `TypeError`; drop
  the argument.
- **`PyironFlow` arguments default to `None`, meaning "use the saved
  setting".**  Any other value wins, `False` included:
  `PyironFlow(debug=False)` now turns off a saved `debug`, which it used to
  leave on.  This holds for `debug`, `force_module_reload`, `workflow_path`,
  `nodes_path`, `extra_workflow_paths` and `gui_layout`.
- **`PyironFlow` no longer exports `SIM_ATLAS_API_URL`.**  The node catalog
  client reads the catalog URL from the saved settings on every request, and
  falls back to `SIM_ATLAS_API_URL` when none is saved; code that read the
  variable after the GUI set it gets nothing now.
- **Stored results follow the `core` section of the config file.**  Without a
  database or a workflow `storage_path`, `store=True` results go to the
  `data` entry of the section `core` in `~/.pyiron_aiflow_config.json`
  (default `<root>/.storage`, with `root` defaulting to `~/pyiron_core_data`),
  and so do a PostgreSQL database's files and a relative executor
  `cache_directory`.  The location is read each time a result is stored or
  looked up, so a changed setting takes effect without restarting the kernel;
  before, `GraphExecutor` and `store_node_outputs` kept the directory of
  import time.  The old top-level keys `PYIRON_CORE_ROOT` and `DATA_STORAGE`
  no longer move stored results: write `{"core": {"root": "…"}}` (or
  `"data"`) instead.
- **`PYIRON_CORE_ROOT` and `DATA_STORAGE` are gone from
  `aiflow.database.instance_database.node`.**  The `storage_path` of
  `store_node_outputs` and `restore_node_outputs` defaults to `None`, the
  configured data directory at the time of the call; use
  `aiflow.core.settings.storage_paths().data` for that directory.
- **Storage directories are created on first write.**  Importing
  `aiflow.database` no longer creates `~/pyiron_core_data` and its `.storage`,
  and creating a `PostgreSQLInstanceDatabase` no longer creates its storage
  directory; the code that writes a result creates the directory it writes
  into.
- **The assistant's settings and endpoint must be set again.**  They now live
  in the section `ai` of `~/.pyiron_aiflow_config.json`
  (`{"assistant": {…}, "openai_base_url": "…"}`); the old sections
  `AI_SETTINGS` and `AI_CREDENTIALS` are ignored.  Choose the backend, model
  and options in the AI panel and the OpenAI-compatible endpoint in the
  settings panel again, then delete the old sections.
- **The assistant keeps its files in `~/pyiron_core_data/ai_storage`** (more
  precisely `<root>/ai_storage`, with `root` from the config file's `core`
  section), not in `~/pyiron_core_data/pyiron_core_data/ai_storage`.  Sessions
  and saved chats in the old directory are not moved; move them by hand to
  keep them.
- **`AssistantConfig`, `load_config` and `save_config` moved** from
  `aiflow.ai.workflow_assistant` to `aiflow.ai.settings`, together with
  `BACKENDS`, `MODES` and `VERIFY_LEVELS`.  `aiflow.ai.settings` also holds
  `get_api_key`, `get_anthropic_api_key`, `get_api_base` and the new
  `set_api_base`.
- **`aiflow.ai.llm_settings` is removed.**  Read the keys and the endpoint
  with `get_api_key`, `get_anthropic_api_key` and `get_api_base` from
  `aiflow.ai.settings` (`llm_settings.API_KEY` is `get_api_key()`); the
  `openai` backend's default model, `llm_settings.MODEL`, is
  `aiflow.ai.settings.DEFAULT_OPENAI_MODEL`.  The direct-call helpers
  `extract_code`, `_openai_generate` and `_ollama_generate` are gone without a
  replacement; call the `openai` client directly.  The `ai` extra no longer
  installs `requests`.
- **The database settings must be entered again.**  They now live in the
  section `database` of `~/.pyiron_aiflow_config.json`; a `database` entry in
  the GUI's settings (`CONTROL_SETTINGS` or `gui`) is ignored.  Enter the
  connection again in the settings panel.  A password in the keyring is
  found again, since its keyring entry is unchanged; one that was kept in the
  config file must be entered again too (see "Secrets kept in the config
  file").
- **`aiflow.gui.credentials` and `aiflow.gui.database_connect` are removed**,
  and so are `DatabaseConfig`, `DATABASE_TYPES` and `ControlSettings.database`
  in `aiflow.gui.settings_manager`.  Look secrets up with
  `aiflow.core.secrets` and the slots their owners declare:
  `aiflow.ai.settings.OPENAI_API_KEY` / `ANTHROPIC_API_KEY` and
  `DatabaseSettings.password_slot()`.  `DatabaseSettings`, `DATABASE_TYPES`,
  `connect`, `test_connection` and `DatabaseConnectError` are in
  `aiflow.database.settings`.  `PyironFlow.update_settings(settings,
  database=None)` takes the database as its own argument (`None` leaves it
  as it is), and `PyironFlow.database_config` is a `DatabaseSettings`, its
  disabled default rather than `None` when no database is configured.
- **`aiflow.core.config` is removed**, and with it `paths`.  Use
  `aiflow.core.settings.storage_paths()`, whose `root`, `workflows`, `data`
  and `ai` are read from the `core` section of the config file each time it
  is called.  `load_section` and `save_section` are gone from
  `aiflow.gui.settings_manager` too; use those of `aiflow.core.settings`,
  whose `save_section` raises `OSError` rather than warning.
- **Importing aiflow writes nothing.**  It no longer creates
  `~/.pyiron_aiflow_config.json` (which the first import used to fill with
  the old top-level path keys) or the storage directories under
  `~/pyiron_core_data`; the config file is written when a setting is saved,
  and a directory when something is stored in it.
- **`run()` returns every node's outputs.**  `Graph.run()` and
  `Workflow.run()` return `{label: {port: value}}`, one entry per top-level
  node in topological order, instead of the output of the last node that
  executed.  A node without a value from this run (trimmed because a stored
  result downstream made it unnecessary, skipped behind a queue submission,
  the workflow's `executor` node) maps its ports to `NotData`; a GroupNode
  appears with its own outputs.  Replace `result = wf.run()` by
  `wf.run()["<label>"]["<port>"]`, or read `wf.<label>.outputs.<port>.value`
  (#103).
- **One execution engine.**  `aiflow.core.executor` is gone, with
  `GraphExecutor`, `run_graph` and `execution_stats`.  `Graph.run(executor=…,
  store_all=…)` and `Workflow.run(executor=…)` run the independent nodes of
  each dependency level in parallel on the graph engine, which looks results
  up, trims, pins keys and reports statuses as a sequential run does.  A
  failing node raises its own exception, not a `RuntimeError` wrapping it.
  `Workflow.run`'s `verbose` no longer changes the engine and prints nothing
  (use `logging`); `global_store=False` no longer stops `store=True` nodes
  from storing (#55).
- The workflow guide (`llm_workflow_guide.md`) describes the new return value,
  so benchmark runs made before this hash differently and are not resumed.
- **`store=` replaces the storage arguments.**  `Workflow(name, store=…)` and
  `Graph(label, force_module_reload, store=…)` take a result store
  (`aiflow.core.FileStore`, or `aiflow.database.PostgreSQLInstanceDatabase`)
  instead of `db` and `storage_path`; `Workflow.run` and `Graph.run` take
  `store=` and `store_all=` instead of `db`, `store_path`, `global_store` and
  `verbose`.  A run uses the store given to `run()`, else the one given to the
  constructor, else, for a GroupNode's subgraph, the store of the run around
  it, else `FileStore()` on the data directory.  `Graph.load` and
  `Graph.load_from_code` take `store=` instead of `db=`.  The properties
  `Workflow.db` and `Workflow.storage_path` are gone; `Workflow.storage_enabled`
  stays.  `Node.run()` no longer takes `db`: a single node's run neither looks
  up nor stores; a graph run does.  To migrate: `Workflow(name, db=x)` →
  `Workflow(name, store=x)`, `storage_path=p` → `store=FileStore(p)`,
  `run(store_path=p)` → `run(store=FileStore(p))`, `run(global_store=True)` →
  `run(store_all=True)`, and drop `verbose` (use `logging`).
- **`aiflow.database` is the PostgreSQL side only.**  It exports
  `PostgreSQLInstanceDatabase`, `restore_node_from_database`,
  `load_pyiron_db`, `read_db_table` and `check_db_info`.  `get_hash` is
  `aiflow.core`'s: `from aiflow.database import get_hash` →
  `from aiflow.core import get_hash`.  `store_node_outputs`,
  `restore_node_outputs`, `store_node_in_database` and the `STATUS_*`
  constants are gone from it; store and look up results through a store
  (`store.save(node, get_hash(node), outputs=True)`, `store.lookup(key)`).
- **The `InstanceDatabase` base class is gone**
  (`aiflow.database.instance_database.InstanceDatabase`).  A store implements
  the protocol `aiflow.core.ResultStore`, or `CheckpointStore` for queue
  check-pointing, as `PostgreSQLInstanceDatabase` does; the row type is
  `PostgreSQLInstanceDatabase.NodeData`.
- **Cached results may be recomputed once.**  Every path now stores under the
  key taken before the node runs, and the serialization the key is computed
  from moved into `aiflow.core`, so a result stored by an earlier version may
  not be found.  Delete the old files if you need the space.
- The workflow guide (`llm_workflow_guide.md`) describes `store=` and
  `store_all=`, so benchmark runs made before this hash differently and are
  not resumed.

### Added
- **The canvas runs without Jupyter, as a local web page**
  (`python -m aiflow.gui.serve`), so it can stay open in the Browser pane of the
  Claude desktop app.  `python -m aiflow.gui.mcp_bridge` gives Claude Code, or
  another MCP client, the assistant's graph tools on that same live graph; its
  edits can be undone on the canvas and its runs stopped there.  Setup:
  `docs/user-guide/claude-code.md`.  The `gui` extra now also needs `tornado` and
  `mcp`.
- **The canvas of an aiflow that runs on a cluster**, on your own computer:
  `python -m aiflow.gui.remote <login node>` starts the canvas server there and
  tunnels to it over SSH.  The server keeps running when the connection ends, and
  listens on a socket only you can open (`aiflow.gui.serve --socket`, `--background`,
  `--stop`).  See `docs/user-guide/remote-canvas.md`.
- **Nodes that take a value from the user**, in `aiflow.core.stdlib.inputs`.
  `IntSlider`, `FloatSlider`, `ComboBox`, `Checkbox` and `TextInput` are set on
  the canvas before the run; `Confirm`, `ChooseFrom`, `AskNumber` and `AskText`
  ask while the workflow runs, in a dialog on the canvas (or on the console
  without one), and return the answer.  Stop ends a waiting run.
- **Widgets on ports**: `Annotated[float, Slider(0, 1)]` (also `Choice`, `Text`,
  `Checkbox`, from `aiflow.core.widgets`) makes the canvas draw a slider or a
  drop-down for any node's port.  The port keeps its bare type; a value the
  widget does not offer is refused; the widget is not part of the hash.  A
  limit given as a string (`Slider("minimum", "maximum")`) is read from that
  port of the same node.
- **`as_function_node(deterministic=False)`** marks a node whose outputs are not
  a function of its inputs (it asks the user, reads a sensor).  It always runs
  and is never restored from or saved to a store; what is downstream of it is
  keyed by the values it returned, so the same answer reuses the results
  downstream and a different one recomputes them.  A loop or branch whose
  template is such a node is too.  `interactive=True` (implies it) also runs
  the node on the thread of the run, never on an executor.  Hashes of
  deterministic nodes are unchanged.  New status `WaitingForInput`.
- **The Deep Agents harness suggests the models its OpenAI-compatible
  endpoint lists.**  The GUI asks `/models` (5 s, no retries) with the stored
  `OPENAI_API_KEY`; without a key or an answer it suggests the default
  endpoint's model and the Anthropic ones as before.
- **The GUI warns when a workflow's name differs from its file name.**  Opening
  or restoring `<name>.py` whose `Workflow("...")` is not `<name>` logs a
  warning, since the workflow would be saved and restored under another name.
- **`aiflow.discovery.NodeDiscovery`: one interface to installed, configured
  and remote node libraries.**  It lists the installed plugins (an entry point
  in `aiflow.node_libraries` whose value names the package), the libraries and
  sim-atlas servers listed in the new `discovery` section of
  `~/.pyiron_aiflow_config.json` (`libraries`, `servers`, `custom_nodes`;
  `DiscoveryConfig`), and the `custom_nodes` package, the one place it writes
  node modules to.  Libraries are found without importing them; a broken
  library or server shows up in `problems()` instead of raising.  Nothing uses
  it yet.
- **One generate → validate → repair loop above the harness interface.**
  `aiflow.ai.loop.run_loop` drives a harness `Session` through generate,
  repair, an optional layout optimization and follow-up requests for one
  `Artifact` (the file the agent writes and the ladder that judges it), with
  the prompts of one `PromptSet` (`load_prompt_set("assistant")`; the
  templates ship as package data in `aiflow/ai/prompts/assistant/`, and
  `PromptSet.sha256` identifies them).  The loop judges only the artifact
  file, never the reply text, and `LoopResult.usage` is the sum of every
  turn.  The assistant's prompts moved there unchanged, with a new
  `followup` template; nothing uses the loop yet.
- **A harness interface for the workflow assistant.**  `aiflow.ai.harness`
  defines how the assistant talks to an agent, whatever the agent is: a
  `Harness` opens a `Session` under a `Policy` (the workspace it may write,
  the roots it may read, whether it may execute code) and `HarnessSettings`;
  each `Session.send` returns a `Turn` of neutral `Event`s and `Usage`.
  `Policy.check` is the one place that decides file access.  Harnesses are
  found through the new `aiflow.harnesses` entry point group
  (`available_harnesses()`, `get_harness(name)`).  Nothing uses it yet.
- **A LangChain Deep Agents harness.**  `pip install "aiflow[deepagents]"`
  (included in `all`) adds the `deepagents` harness: an agent with Deep
  Agents' file tools and the graph tools, on any LangChain chat model named as
  `"provider:model"`, such as `anthropic:claude-sonnet-5-5` or an
  OpenAI-compatible endpoint's `openai:openai-gpt-oss-120b` (the configured
  endpoint and `OPENAI_API_KEY`, or `options["base_url"]`).  Every file
  operation goes through `Policy.check`; it has no tool that executes code and
  no subagents.  Nothing uses it yet.
- **A Claude Agent SDK harness.**  The `ai` extra now installs
  `claude-agent-sdk`, and with it the `claude` harness: Claude Code with its
  file tools (`Read`, `Grep`, `Glob`, `Write`, `Edit`) and the graph tools,
  served in-process; no `Bash`.  Every tool call passes a hook that sends file
  operations through `Policy.check`, and an isolated session
  (`Policy(isolated=True)`) loads none of the user's settings, `CLAUDE.md`,
  auto-memory or hooks.  It authenticates as Claude Code does: an Anthropic
  key, a provider setup, or the CLI's own login.  Nothing uses it yet.
- **The assistant without Jupyter.**  `aiflow.ai` exports `AssistantHost`,
  the protocol of what the workflow assistant edits (a graph, where it is
  saved and loaded, how the user is asked to confirm); `WorkflowHost`, a host
  for a graph in a script or a service; and `AssistantSession(host,
  config).run(prompt)`, which runs the assistant on any host.  The GUI's
  widget is one such host.
- **Core's API for the other packages.**  What `aiflow.database`,
  `aiflow.gui` and `aiflow.ai` used to reach through private names is public:
  `Node.run_info` (a `RunInfo`, exported from `aiflow.core`: start time,
  execution time, user and the parent hash stored as `master_hash`),
  `Node.source`, `Node.module_path`, `Node.copy(detached=True)` (a copy in no
  graph), `Port.has_explicit_default`, `Port.restore(value, *,
  explicit_default=True)` (puts back a stored value as it was, without
  coercion), the `Graph.store` property, `Workflow.graph`,
  `aiflow.core.graph_utils.find_node` and
  `aiflow.core.identity.format_hash_diff`.  A node restored from the database
  now carries its row's run metadata; running it again starts a new record,
  without the parent hash.
- **`aiflow.core.is_non_modal`.**  Whether an executor was built with
  `non_modal=True`, the counterpart of `mark_non_modal`, so a node library can
  ask without importing `aiflow.core.remote_cache`.
- **`aiflow.core.get_hash`.**  A node's hash, which keys cached results,
  provenance and queue recovery, now lives in core.
- **Result stores in `aiflow.core`.**  `ResultStore` (`lookup`, `exists`,
  `save`) is the interface to stored results, keyed by a node's hash, and
  `Hit` is what `lookup` returns.  `FileStore(path)` keeps each result in
  `<path>/<hash>.hdf5`; without a path it uses the configured data directory.
  `CheckpointStore` adds the run rows queue check-pointing needs
  (`mark_submitted`, `record`), and `PostgreSQLInstanceDatabase` implements
  it.
- **`aiflow.database.settings.connect_configured()`** opens the instance
  database configured in the settings panel, with the password stored for it
  (keyring, config file, this session or `PGPASSWORD`), so a script no longer
  needs the GUI for it; it returns `None` when no database is configured.
  `aiflow.database.settings` holds the `database` section of the config file
  (`DatabaseSettings`, `load`, `save`) and `connect` / `test_connection`.
- **A declared public API.**  `aiflow.core`, `aiflow.core.stdlib` and
  `aiflow.ai` now list their public names in `__all__`, as `aiflow.database`
  already did, and `tests/unit/test_public_api.py` pins those lists: removing
  a public name needs a deliberate edit there and an entry under "Changed
  (breaking)".  New exports: `DataArray`, `EmptyArrayField`, `run_sweep` and
  `sweep_records` from `aiflow.core`, and the node-library plugin interface
  `NodeLibrary`, `ENTRY_POINT_GROUP` and `registered_libraries` from
  `aiflow.ai`.
- **`aiflow.database.nodes`**, moved from `aiflow_nodes.databases.node_hash_db`:
  the nodes that query and edit the instance database (`CreateDB`,
  `DeleteDB`, `DeleteNode`, `ShowTable`, `FilterTable`, `GetDownstreamNodes`,
  `GetNode`, `GetHash`, `GetIdFromHash`, `GetHashesByUpstreamQualname`,
  `GetStoredOutput`, `GetUpstreamGraph`, `ShowVariedInputs`,
  `ShowOutstandingSubmissions`).  They need the `database` extra.  `GetNode`
  returns the `aiflow.core.Graph` instead of a GUI `GuiGraph`; the GUI opens it
  in a new tab, like `GetUpstreamGraph`'s.  A node's hash includes its module
  path, so results these nodes stored under their old path are recomputed
  once.
- `Map`, `Sweep`, `Reduce` and `WhileLoop` in `aiflow.core.stdlib.controls`.
  `Sweep` is `Map` that goes on past a failing cell and returns one flat
  record per cell (swept inputs, outputs, `error`), so a library can make a
  table of it without the stdlib needing pandas.  The engine under them is
  `aiflow.core.sweep`; node libraries that build their own sweeps use
  `run_sweep` and `sweep_records` from `aiflow.core`.  A failed
  cell's output is `None`, not `NaN`.
- Stdlib helpers: `Zip` and `Product` (the values of a multi-label sweep),
  `Len`, `DictOf`, `Value` (a Python literal, parsed with `ast.literal_eval`),
  the conditions `Equal`, `Less`, `Greater`, `And` and `Not` (next to `Or`),
  and the new module `aiflow.core.stdlib.files` with `ReadText`, `WriteText`,
  `ReadJSON` and `WriteJSON`.

### Removed
- `aiflow.ai.node_library`, and what `aiflow.ai` exported from it:
  `aiflow.ai.NodeLibrary`, `aiflow.ai.ENTRY_POINT_GROUP` and
  `aiflow.ai.registered_libraries`.  Node libraries are found through
  `aiflow.discovery` (`NodeDiscovery`, `get_discovery`).  The pre-aiflow
  entry-point group `pyiron_ai.node_libraries` is no longer read.
- `aiflow.ai.claude_cli`, the `claude -p` driver (`run_claude_code`,
  `ClaudeRun`, `claude_bin`, `AGENT_TOOLS`, `ISOLATION_ARGS`, …) and the
  `AIFLOW_CLAUDE_BIN` variable it read: the assistant and the benchmark run on
  the harnesses (`aiflow.ai.harness`).
- Unused code: `Workflow.get_node_groups`, `GroupNode.get_input_port`,
  `get_output_port` and `as_subgraph`, `Port.set_input_value`, `Node._get_value`,
  `EmptyListField`, the `DataNumber` and `OptionalDataNumber` aliases (use
  `Scalar` and `OptionalScalar`), `ValidationResult.complete` and `as_dict`,
  `PostgreSQLInstanceDatabase.check_output_paths`, `node_outputs_to_dict` and
  `PyironFlowWidget.update_graph_view`, plus unreachable branches and
  helpers only tests used (#60).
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
  disagreed with `get_hash`, the hash results are cached under.  Use
  `aiflow.core.get_hash`.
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
- **The GUI's Nodes section lists node libraries from `aiflow.discovery`.**
  It shows one entry per library (installed plugins, the configured
  libraries and the `custom_nodes` package), with its modules nested by
  package, instead of the folder tree of `nodes_path`; the sidebar search
  goes through `NodeDiscovery.search`, so it asks the `discovery` settings'
  servers.  Node files can be created, edited, renamed and deleted only in the
  `custom_nodes` package; a module of an installed library opens read-only.
  `NodeDiscovery.search` takes `case_sensitive`, and its entries carry
  `availability`, `availability_detail` and, for nodes only a server holds,
  the `source` it returned.
- **Sweep cells are cached without a database too.**  A `Map`, `Reduce` or
  loop whose template has `store=True` stores and restores each cell in the
  run's store, a `storage_path` directory or the data directory included, not
  only in a database.  A failed lookup or save of a cell is logged as a
  warning with its exception.  In a database a cell is now saved as a node of
  a graph is: its row is checked by rebuilding the cell from it, and nodes
  wired into the template get rows too.  A remote cell whose result does not
  fit the template's outputs fails instead of only logging a warning.  With
  `storage_enabled = False` stored cells are still restored, as a graph's
  nodes are; only saving is off.
- **The GUI finds its default node library through the
  `aiflow.node_libraries` entry point.**  Without a `nodes_path` argument or
  a saved `nodes_path` setting, the GUI opens the source root of the first
  registered node library, as the workflow assistant already did, instead of
  importing one particular library by name.  With no library registered it
  falls back to the workflow storage, as before.
- **The workflow assistant waits for an answer to its confirmation prompts.**
  A destructive tool call (writing to the node library, replacing the canvas,
  deleting nodes, …) used to give up after five minutes and report the call to
  the model as declined by the user.  It now waits until the user answers or
  presses Stop, and the model is told which happened: declined, stopped, or no
  one to ask.  A call still waiting when a run ends is released with it, and
  its question in the chat is marked "Stopped before it was answered." instead
  of keeping live Apply/Discard buttons.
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
- **A node that asks the user now works from every Run button of the GUI.**  The
  Flow panel's Run ran the whole workflow on the kernel's own thread, so a
  question was never shown and the run hung.  It now runs like a node's Run
  button (a worker thread, the question on the canvas, Stop ends the wait).  A
  script run from the panel cannot be answered and fails with a message.
- **The GUI no longer drops a command sent in the same tick as another.**  The
  browser sends every command through one widget trait, so of two commands set
  together only the last arrived: releasing a slider (value change plus node
  selection) lost the value, and the next run used the old one.  Commands now
  go out one at a time, in order.  The slider is also wider.
- **The nodes of aiflow's standard library are listed and found like those of
  any node library**: in the GUI's node tree, in node search and in the
  assistant's `NODE_INDEX.md`.  aiflow registers `aiflow.core.stdlib` under
  `aiflow.node_libraries`.  Reinstall aiflow to get the new entry point, also
  an editable install (`pip install -e .`).
- **Renaming a node class or port touches only its references** (#42, #89).
  `rename_node_type` no longer renames a class of the same name imported from
  another module, keeps an import alias (`as`) at the call sites, splits an
  import when only one of its names moves, and handles parenthesised
  multi-line imports, which it used to turn into a syntax error.
  `rename_port` no longer renames an output when an input of the same name is
  renamed (or the other way round), follows nodes inside `@group_node` bodies,
  and writes a port renamed to a Python keyword in the bracket form
  (`n.inputs["class"]`, `Node(**{"class": ...})`).  In the database, renaming
  an output now also renames it in the inputs connected to it.
- **Workflows saved as code load back as they were saved** (#41, #80, #215):
  `inf`, `nan`, numpy values, arrays and `Path`s; an explicit `None` on a port
  whose default is not `None`; ports labelled with a keyword (`or`) or a
  port-collection name (`items`, `keys`); a group's own defaults beside the
  values its call sets; and a group defined in a workflow file keeps the label
  of its inner workflow.
- A run computes each node's cache key once.  The key of a node with many
  paths to its sources (a chain of diamonds) took time exponential in their
  number, so a run of such a graph with a store never finished; keys are
  unchanged.
- **The assistant's `load_workflow` reads only workflow files.**  A name is
  looked up in the workflow directories (the workflow path and the extra ones,
  as `list_saved_workflows` lists them) and loads only if the file resolves to
  somewhere inside them: `../x.py` and absolute paths elsewhere are no longer
  found, in the GUI and in the headless host.  When nothing loads, the tool
  now says so instead of reporting the old canvas as loaded.
- A node defined in a script, notebook or workflow file saves to JSON and loads
  as the node it was, not as a placeholder that can't run.  Saving warns when
  its definition uses a name that is neither defined in it nor imported.
- Exported code keeps the output labels of a node made by calling
  `as_function_node(...)` on a function, and imports names under their alias.
- A node's `isolate` switch is saved to JSON, and a workflow with a group fed by
  another node, or a nested group left at its defaults, can be saved to JSON.
- **Nodes defined in a workflow file accept `store=`, `executor=` and `debug=`**
  after the file is loaded, like imported ones (#81), and dataclass nodes defined
  there can be copied and pickled, unless a port holds an instance of the
  dataclass.
- **`Graph.load_from_code(force_module_reload=True)` picks up changed node
  modules**; it used to reload `aiflow.core` instead (#108).
- **`get_node_from_path` fails cleanly on a `.py` path** (#85).
- **Deleting a chat can no longer remove every assistant session.**  The
  session directory named in a saved chat is deleted only if it is a direct
  child of `AI_STORAGE/sessions`; the sessions root itself and paths below a
  session are left alone.
- **Running workflow code from the GUI loads it the way opening it does.**  The
  run action (`workflow_code_to_graph_and_run`) had its own copy of the loading
  steps, which had drifted: it gave no lazy annotations (an annotation not
  defined yet raised `NameError`), set no description from the module
  docstring, and in indented code inferred other output labels (so the node
  hashed differently) and built nodes that could not be copied.  It now loads
  through `workflow_code_to_graph` and then runs the graph (#82).
- **A sweep cell run on a queue keeps who ran it, when, and for how long.**  A
  cell never goes through `Node.run` on the client, so its check-point and
  completed rows had no user, start time or cpu time.  The cell is now stamped
  when it is submitted, and when it is collected it takes the user and start
  time from its check-point row and the job's runtime from the executor's cache
  directory (`remote_cache.stamp_submission`, `carry_over_provenance`).
- **A node restored from the database runs with its stored literal inputs.**
  `restore_node_from_database` put the stored value back into an input port
  that stayed not ready, so the GUI showed `temperature = 300.0` while the node
  ran with the port's default (`None` for a parameter without one).  The
  restored port is now ready; the hash is unchanged.
- **Saving a workflow as code keeps a `@group_node` signature's defaults.**  The
  regenerated factory used to list every parameter without its default, because
  the hash flag the exporter read is cleared on ports still at their default.  The
  group now records the signature's defaults (`factory_defaults` in its saved and
  transported state) and the code generator writes them back, so a GUI save no
  longer turns defaulted parameters into required ones or lets the inner node's
  default replace the factory's.  Groups saved before this change keep the old
  output.
- The catalog client fetches a node by id from `GET /nodes/{id}`, the route
  sim-atlas servers have, instead of `artifacts/{id}`, and keeps a record's
  `packages` and `source_url`.
- **`ForkExecutor` no longer imports torch on every fork.**  It capped torch's
  threads before forking by importing torch, which cost seconds per fork
  wherever torch is installed; the cap now applies only when torch is already
  loaded.
- **Comparing a user value never raises.**  A port value, default or factory
  argument whose `==` has no truth value (a numpy array of several elements, a
  DataFrame) made `get_hash` fail (so the node got no cache key), made building a
  group raise, and made the instance database compare reserved ports with a bare
  `==`.  All of them now use `aiflow.core.ports.values_equal`, which counts such a
  comparison as "not equal".  No existing hash changes.
- **A value that equals a port's default is no longer mistaken for the default.**
  `False`, `0.0`, `-0.0`, `np.int64(0)`, a size-1 array, `[False]` against a
  default `[0]` and the like used to be replaced by the default when a node was
  pickled, deep-copied or exported to code, which also changed the node's hash (the
  cache key).  A value is now left out only when it is the default: same type and
  value at every depth, floats compared by `repr`.  An exported `.py` file may
  therefore contain a literal that was omitted before (`x=0.0`, `x=False`); a numpy
  value equal to the default is written as its `repr`, which the file cannot load
  yet (before, it was dropped and the file loaded with the wrong value).
- **A group, a graph or a `Workflow` sent to a worker or deep-copied keeps every
  value** (arrays, DataFrames, lists, objects), on the surface of a group, in
  its body and at any depth, and a computed group keeps its outputs.  They used
  to arrive as `None` while the outputs still reported `ready`; a group used as
  the template of a sweep on a process pool ran on `None`.  After a pickle or
  deep copy of a `Workflow`, `wf.<label>` is the graph's node (#78); one
  Port-reference resolver, `resolve_port_value`, serves a run, a group and a
  copy (#56); `GroupNode.copy` is built on the same state (#57).
- **`~` is expanded in every path you supply.**  `SlurmExecutor(cache_directory=
  "~/cache")` put its cache in a directory literally named `~` under the data
  storage, and the same went for `FluxClusterExecutor`, the file nodes
  (`ReadText`, `WriteText`, `ReadJSON`, `WriteJSON`), `Workflow` and `Graph`
  `save`/`load`/`save_as_code`/`load_from_code`, `pysqa_config_directory`, the
  `cwd` of `SlurmAdvancedSettings`, `store_node_outputs(storage_path=…)` and the
  paths given to `PyironFlow`.  Inputs are still stored and hashed as typed, so
  cached results keep their hash.
- `storage_path` given as a `str` no longer turns caching off (#104).
- `Workflow.run(executor=…)`, `run(store_path=…)`, `run(global_store=True)`
  and `run(verbose=True)` store where they restore from: the run's `db`,
  `store_path` or the workflow's storage, not always the data directory
  (#148).  They also look results up in the database and no longer run a
  `Map`'s template as an ordinary node.
- `run()` no longer returns `None` or another node's output when the last
  node was restored from storage (#103).
- Sweep cells outside a graph run are restored from where they are stored (#155).
- `GetStoredOutput` and `GetHashesByUpstreamQualname` read a result from where
  its row points (`output_path`), not from the database's own directory.
- Storage failures in a graph run are logged as warnings instead of being
  swallowed or printed.  A lookup that fails is a miss and the node runs;
  a save that fails keeps the result, and the node no longer shows as failed.
- **A graph run stores where it restores from, everywhere.**  `Graph.copy()`
  keeps the database, `storage_path` and `storage_enabled` of the original,
  and a GroupNode's subgraph uses the store and the `storage_enabled` setting
  of the run around it, so its inner `store=True` nodes no longer write into
  the data directory.
- **Trimming agrees with restoring.**  A run no longer prunes the upstream of
  a node that it then executes, which made the node fail on a missing input:
  a result stored in a directory the run does not look in no longer counts, and
  a database row without outputs no longer stands in for a node, except one
  with the new status `OutputsSkipped`.  That status is written when a
  `store=True` node's outputs cannot be pickled (a figure), and such a node is
  then skipped rather than re-run, as long as nothing consumes its outputs.  A
  node recorded without `store=True` and later switched to `store=True` runs and
  is stored.
- **A database result stored after a run without storing is found.**  When a
  node ran first with `store=False` (its row recorded without outputs) and
  then with `store=True`, the second run's outputs were written but the row
  kept no `output_path`, so the result was never restored.  The row is now
  completed.
- **The assistant finds an API key saved in the settings panel on a machine
  without a keyring.**  The panel stores it in the config file there, and
  the assistant used to look only in the keyring and the environment.  The
  assistant and the `claude` CLI it starts now resolve keys in the same order
  as the panel: keyring, config file, this session, environment.  A key in
  the keyring or the config file is therefore also handed to the `claude` CLI
  ahead of an `ANTHROPIC_API_KEY` set in the environment.
- **The assistant saves its settings without the GUI installed.**  It used
  `aiflow.gui` to read and write them, so with only `aiflow[ai]` its settings
  silently reset and were never saved.
- **Saving a setting no longer loses another, and the config file is never
  readable by others** (#48).  Every write of `~/.pyiron_aiflow_config.json`
  now goes through `aiflow.core.settings.save_section`, which locks the file
  against other processes for the read-modify-write and writes a temporary
  file created at mode `0600` that replaces the old one.  Before, two
  processes saving at once could drop one's section, a crash could leave a
  truncated file, and a newly created file holding a secret was briefly
  readable by group and others.  A config file that is not valid JSON is no
  longer overwritten, so a typo made by hand does not wipe every setting.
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
