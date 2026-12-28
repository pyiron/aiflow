# Architecture

## Bird's eye view

aiflow turns Python functions into workflow nodes and runs graphs of them for
scientific computing. Decorators (`as_function_node`, `group_node`) make node
classes; a `Workflow` (code-first, edges inferred) or a `Graph` connects them.
Running a graph sorts it topologically, hashes each node (`get_hash`), reuses a
stored result from a `ResultStore` where the hash is known, and runs the rest
locally or on an executor (threads, processes, a fork, or Slurm/Flux through
executorlib and pysqa). Outputs come back on ports and are stored as
`<hash>.hdf5` files or rows in PostgreSQL. A graph is saved as a JSON document
or as Python code, and loads back from either.

Around this engine sit node discovery (which node libraries and nodes exist,
locally and on sim-atlas servers), the AI workflow assistant (an agent writes
`workflow.py`, a validation ladder judges it, the result lands on the canvas),
the PostgreSQL result store and the Jupyter GUI. The assistant's benchmark is a
separate distribution, `aiflow-evals`.

## Code map

One distribution, `aiflow`, with five subpackages under `src/aiflow/`, plus
`frontend/` (the GUI's TypeScript) and `evals/` (`aiflow-evals`).

**Layering.** A package imports only itself and the packages below it: `core` at
the bottom; `database` and `discovery` on `core`; `ai` on `core` and
`discovery`; `gui` on all four. No package imports another's `_private` names.
The `LAYERS` table in `tests/unit/test_layout.py` is the rule and enforces it,
for the source and for `tests/unit/<package>`. Nothing in `src/` imports a node
library or `aiflow_evals` (`tests/unit/ai/test_no_node_library_dependency.py`),
and `src/aiflow`, `frontend/js`, `docs/` and `README.md` name no node library
(`tests/unit/test_no_node_library_names.py`). `src/aiflow/__init__.py`
imports nothing: a node's hash records its module.

### Engine (`aiflow.core`)

The base install is everything `core` needs and is headless; each other
subpackage has its own extra. Importing `aiflow.core` and its stdlib loads no
heavy module (pandas, numpy, h5py, executorlib, sim-atlas, the higher packages),
and no stdlib node uses pandas (`tests/unit/core/stdlib/test_stdlib_dependencies.py`).

- **Nodes and ports**: `node.py` (`Node`, `FunctionNode`, `GroupNode`, the
  decorators, `get_node_from_path`), `ports.py` (`Port`, `PortList`, `NotData`),
  `groups.py`, `edge.py`.
- **Graphs**: `graph.py` (`Graph`: run, pull, save and load, grouping),
  `workflow.py` (`Workflow`), `graph_utils.py`.
- **Code ↔ graph**: `workflow_to_graph.py` (`workflow_code_to_graph`) runs workflow
  code as a fresh module with the real API and returns its one module-level graph;
  `graph_to_workflow.py` prints a document as Python (`document_to_code`; groups as
  `@group_node` factories; port references through `port_reference`).
- **Save format**: `graph_format.py` defines the document (`{"format":
  "aiflow.graph" | "aiflow.group", "version": 2, …}`), the one model of a saved
  workflow. It has one writer, one reader, and `upgrade` for older versions.
  Values go through the value codec (`values.py`: JSON-native plus tagged tuple,
  `Path`, `inf`/`nan`, numpy scalars and small arrays), which also writes them as
  Python source; any other value is refused at save. A node without an import
  path carries its self-contained definition (`node_source.py`). `transport.py`
  is pickle and copy state, not a save format.
- **Identity**: `identity.py` (`get_hash`) hashes a JSON form of the node: its
  module path, version, inputs and the hashes of the nodes its connected inputs
  come from; the `store`, `executor` and `debug` ports are left out.  It is the
  one place any key or `"<key>@<handle>"` reference comes from.  A run creates
  one `Keys`, shared by everything in it that asks for a key (the trim of the
  work list, the store lookup, the sweep's cells, the queue), so each node's key
  is computed once per run; a bare `get_hash` takes a fresh one.  A node declared
  `deterministic=False` (or running one as a template: `is_deterministic`) is not
  keyed by its inputs, since they do not name its outputs: it always runs, is
  never restored or stored, and `Keys.ref` gives what is downstream of it the key
  of the value it returned (`Keys.record_outputs`), or raises `KeyPending` before
  it has run.
- **Asking the user**: `interaction.py` (`ask`, `use_host`, `InteractionHost`)
  is how an `interactive=True` node asks; the host of the run answers (the GUI's
  `gui/interaction_host.py`, the console, a test's scripted one), and such a node
  runs on the run's own thread.  `widgets.py` (`Slider`, `Choice`, `Text`,
  `Checkbox`) describes the controls: declared on a port with `Annotated` they
  are `Port.widget`, and they type the questions; they are never hashed.
- **Execution**: `cancellation.py` (`ForkExecutor`, `run_external`,
  `GraphCancelled`) imports no other core module; `remote_cache.py` submits to
  executorlib and queues and watches queued jobs (`NodeSubmitted`,
  `watch_queue`).
- **Result storage**: `result_store.py` (`ResultStore`, `CheckpointStore`,
  `FileStore`, `resolve_store`, `run_cached`) over `storage/` (HDF5, JSON and
  pickle storage groups; `storage/outputs.py` writes `<hash>.hdf5`).
- **Sweeps and stdlib**: `sweep.py` (`run_sweep`, `run_fold`, `run_until`) is
  the engine under `stdlib/` (`Map`, `Sweep`, `Reduce`, `WhileLoop`, `Branch`,
  the executor nodes, value and list helpers, file I/O).
- **Migration**: `migration.py` (`rename_node_type`, `rename_port`) rewrites
  workflow files through `ast` and documents (files, database definitions) as
  dicts; `graph_format.upgrade` migrates documents between versions.
- **Configuration**: `settings.py` (the config file, `storage_paths`),
  `secrets.py` (`SecretSlot`), `paths.py` (`expand_user_path`).

### Database (`aiflow.database`)

The PostgreSQL backend, extra `database` (SQLAlchemy). `PostgreSQLInstanceDatabase`
is a `CheckpointStore`; `instance_database/node.py` stores, checkpoints and
restores nodes as rows; `settings.py` (`DatabaseSettings`) holds the connection;
`nodes.py` has nodes that show and filter tables. It imports only `core`.

### Node discovery (`aiflow.discovery`)

A subpackage above `aiflow.core` with its own extra, `discovery` (sim-atlas,
sim-atlas-toolkit, sim-atlas-models), which the `ai` and `gui` extras include.

- **Libraries**: one `NodeDiscovery` (per process: `get_discovery()`) answers which
  node libraries and nodes exist. Libraries are installed plugins (entry point group
  `aiflow.node_libraries`, naming a package or subpackage; aiflow registers its own
  `aiflow.core.stdlib` this way), plus module names and sim-atlas servers listed in
  the `discovery` section of the config file, and the writable `custom_nodes`
  package. That section is the only place libraries, servers and
  `custom_nodes` are configured. A library is located with `find_spec` and never imported to
  be found. Node source is written only into the `custom_nodes` package.
- **Index**: `aiflow.discovery.index` keeps a local sim-atlas index of the node
  modules of a library; `NodeDiscovery` decides which files are node modules
  (`aiflow.discovery.library.node_modules`) and indexes them one by one.
- **Sources**: `aiflow.discovery.sources` queries several catalogs (the local index,
  sim-atlas servers over HTTP through `aiflow.discovery.catalog_client`) and merges
  their hits by rank.
- **Parsing**: modules are parsed through the sim-atlas-toolkit pipeline with
  aiflow's own parser plugin, `aiflow.discovery.parser.AiflowParser` (entry point
  `sim_atlas_toolkit.parsers: aiflow`). Parsing imports each module. aiflow never
  imports `sim_atlas.server`.
- **Remote nodes**: hits from sim-atlas servers that are not installed carry an
  install hint; "use locally" (`NodeDiscovery.use_locally`) writes their source into
  the `custom_nodes` package after consent for that node and imports it from there.

Only `index` and `parser` load sim-atlas
(`tests/unit/ai/test_package_dependencies.py`), and only `catalog_client` talks
to the network.

### Workflow assistant (`aiflow.ai`)

- **Harness** (`aiflow.ai.harness`): an agent that works in a workspace. A
  `Harness` opens a `Session` for a `Policy`, `HarnessSettings` and a set of graph
  tools; `Session.send(prompt)` returns a `Turn` with neutral events and `Usage`.
  Harnesses are found through the `aiflow.harnesses` entry point group; one whose
  import fails (a missing extra) is not offered.

  Harnesses shipped with aiflow:
  - `claude`: the Claude Agent SDK; graph tools as in-process MCP tools; file access
    through a PreToolUse hook that calls `Policy.check`.
  - `deepagents`: LangChain Deep Agents, optional extra `deepagents`; any LangChain
    chat model, including OpenAI-compatible endpoints; file access through a
    backend that calls `Policy.check`.

  Each SDK is imported only in its own harness package
  (`tests/unit/ai/test_package_dependencies.py`).

- **Loop** (`aiflow.ai.loop`): generate → validate → repair, then optional optimize
  and follow-up turns, for one `Artifact` (a file in the workspace and its
  validation ladder) and one `PromptSet` (versioned templates in
  `aiflow/ai/prompts/<id>/`). Harnesses deliver code only as the artifact file.
  The guides in `aiflow/ai/guides/` are runtime prompts.

- **Validation** (`aiflow.ai.validation`): the ladder `STAGES` (syntax,
  constructs, executes, plausible, roundtrip). Only the syntax tier runs
  in-process; the others run the generated code in a child
  `python -m aiflow.ai.validation` with a timeout.

- **Graph tools** (`aiflow.ai.graph_tools`): `TOOL_SPECS`, what the agent may do
  to the host's graph, run through `GraphToolContext`; destructive tools wait
  for the user through `PendingConfirmation`.

- **Front ends**: `AssistantSession` runs the loop with the `assistant` prompt set
  on an `AssistantHost` (the GUI widget, or `WorkflowHost` headless), using the
  harness named in `AssistantConfig.harness`. The GUI offers the harnesses
  `available_harnesses()` returns. The assistant reads node libraries through
  `aiflow.discovery` (every discovered library is readable; `NODE_INDEX.md` lists
  their installed nodes) and writes new nodes only into the `custom_nodes` package.
  `aiflow.ai.settings` holds the `ai` section of the config file and the API-key
  slots.

### GUI (`aiflow.gui`, `frontend/`)

A Jupyter widget, extra `gui` (which includes `ai`, `database` and
`discovery`). `PyironFlow` (`gui.py`) lays out the app; `PyironFlowWidget`
(`flow_widget.py`) holds the graph and runs commands, nodes and the assistant
in threads; `ReactFlowWidget` (`reactflow.py`) is the anywidget. The browser
sends commands through one string trait, `commands`; Python sends state back
as JSON traits. The React source is `frontend/js/` (entry `widget.tsx`);
`npm run build` writes `src/aiflow/gui/static/`.

`serve.py` shows the same `PyironFlow` without Jupyter: a tornado server on
localhost whose page syncs the widget's traits over a WebSocket.  An outside agent
(Claude Code) edits that graph with the assistant's `TOOL_SPECS`, through
`mcp_bridge.py`, a stdio MCP server that holds no state.  Its client asks the user
before destructive calls; the server confirms nothing.  On a cluster the server listens
on a socket only its owner can open, and `remote.py`, on the user's computer, starts it
and tunnels to it over SSH; nothing else differs from a local server.

### Evaluation (`evals/`, `aiflow_evals`)

The benchmark runs `aiflow.ai.loop` through any registered harness. The aiflow arm
uses the `assistant` prompt set; the scratch arm has its own prompt set and
artifact. Everything that changes a measurement is a field of `RunCondition`; the
run tag and the manifest are derived from it, and a result is reused only under an
identical condition.

Modules of `aiflow_evals`: `task_suite` (the tasks), `arm_setup`
(what each arm reads and is told: library mirror, node index, prompts, policy; the
library comes from `aiflow.discovery`, and the agent gets exactly what the shipped
assistant gets),
`condition` (`RunCondition`, run directories), `ladder` (each arm's
validation ladder), `runner` (one cell; a suite run's plan), `outcomes` (the
record and resume), `chat_logs`, `aggregate` and `bench_stats` (statistics and
results files), `plots` and `plot_style`, `writeup` (the agent's report of a
run), `sweeps`, `nodes` (the benchmark as nodes) and `workflow_bench` (the
command line).

## Cross-cutting concerns

- **Configuration**: one file, `~/.pyiron_aiflow_config.json`, with a section
  per owner (`core`, `database`, `discovery`, `ai`, `gui`, `secrets`), read on
  every call and written only through `aiflow.core.settings` (`save_section`),
  under a lock, at mode 0600. Storage roots come from `storage_paths()`.
- **Secrets**: every secret is a `SecretSlot`, resolved from the keyring, then
  the config file, then the session, then the environment.
- **Persistence**: graphs as the `graph_format` document, written as JSON or
  printed as Python; node outputs as `<hash>.hdf5` (`FileStore`) or database rows
  (`CheckpointStore`); the
  assistant's sessions and conversations under `storage_paths().ai`; the
  benchmark's runs under `storage_paths().ai / "bench_runs"`.
- **Tests**: `tests/unit/<package>` per package and cross-package rules directly
  in `tests/unit`; contract suites in `tests/unit/contracts`, run by each
  implementation; shared helpers in `tests/unit/fixtures` (no test reaches a real
  LLM: `FakeHarness`); the `docs/` code blocks and notebooks run as tests; the
  evals in `evals/tests`. `@pytest.mark.slow` marks what the pre-push hook skips.
  The public API is pinned in `tests/unit/test_public_api.py`.

## Boundaries and rules

- Saved graphs: `Graph.save`/`load` → `graph_format`. Rule: older documents load
  through `upgrade`, and an unknown future version is refused; tests:
  `tests/unit/core/test_graph_serialization.py`. Code export: `save_as_code`,
  `load_from_code`; rule: graphs round-trip; tests:
  `tests/unit/core/test_roundtrip_corpus.py`.
- Values in saved workflows: the value codec (`values.py`). Rule: a value outside
  its set is refused at save, never written as `repr`. Tests:
  `tests/unit/core/test_values.py`.
- Workflow code → graph: `workflow_code_to_graph` is the one loader; it runs code
  with the real decorators, so a node defined in a workflow file is the same kind of
  node as an imported one. `Graph.load_from_code` and `workflow_code_to_graph_and_run`
  (the GUI's run action) call it. Rule: every entry point loads the same code into the
  same graph; tests: `tests/unit/core/test_workflow_to_graph.py` (the `load` fixture).
- Node identity: `get_hash`. Rule: a graph loaded from its file hashes like the
  graph that was saved, and a change to a hash is deliberate; tests:
  `tests/unit/core/test_hash_pins.py`.
- Port types: `resolve_port_types`. Rule: resolved once when a node class is
  created, against the defining function's globals; `from __future__ import
  annotations` makes no difference. Tests:
  `tests/unit/core/test_port_type_resolution.py`.
- Result stores: `resolve_store` → `FileStore` or a `CheckpointStore`
  (`PostgreSQLInstanceDatabase`). Rule: every store keeps one contract; tests:
  `tests/unit/contracts/result_store.py`.
- Config file: every owner → `aiflow.core.settings`. Rule: an owner writes only
  its own section, never readable by group or others; tests:
  `tests/unit/test_config_file_writers.py`. Secrets → `SecretSlot`; tests:
  `tests/unit/test_secrets.py`.
- Generated code: the assistant's and the benchmark's artifacts →
  `aiflow.ai.validation`. Rule: beyond the syntax tier it runs only in a child
  process, killed on timeout; tests: `tests/unit/ai/test_validation.py`.
- Agent file access: every harness file operation → `Policy.check`. Rule: a session
  reads only its workspace and readable roots and writes only its workspace;
  enforced by `Policy.check`; tests: `tests/unit/ai/test_harness.py`,
  `tests/unit/contracts/harness.py`.
- Agent tools: a harness exposes an execution tool only when `Policy.execute` is
  set; enforced per harness; tests: the harness contract suite.
- Operator configuration: an isolated session loads no CLAUDE.md, memory, hooks or
  settings; enforced by the `claude` harness's options (`setting_sources=[]`,
  auto-memory and hooks off in `settings`); tests: `tests/unit/ai/test_claude_harness.py`.
- Usage: a run's usage is the sum of its turns (`LoopResult.usage`); tests:
  `tests/unit/ai/test_loop.py`.
- Run identity: tag and manifest come from `RunCondition` only; tests: the
  `RunCondition` tests in `evals/tests`.
- Forking: deciding whether and how to fork (`fork_unsafe_reason`, the
  `ForkExecutor` thread caps) reads `sys.modules` only and never imports a
  library; tests: `tests/unit/core/test_cancellation.py`.
- Node libraries: plugin entry point, configured module names, `custom_nodes` →
  `NodeDiscovery.libraries()`. Rules: finding a library runs none of its code; a
  library is exactly the package named, with its subpackages (`plugin_packages`,
  `locate`); aiflow's stdlib is one of them, registered in `pyproject.toml`;
  tests: `tests/unit/discovery/test_discovery.py`.
- sim-atlas servers: search over HTTP → `NodeDiscovery.search`. Rule: an unreachable
  or malformed server degrades to `problems()`; tests: `tests/unit/discovery/`.
- Writes of node source → `NodeDiscovery.write_module`, `create_package`,
  `remove_module`, `rename_module`, each resolving its target through
  `NodeDiscovery._custom_path`. Rule: only into the `custom_nodes` package; tests:
  `tests/unit/discovery/test_discovery.py`.
- Fetched node source → `NodeDiscovery.use_locally`. Rule: never executed in place;
  written into `custom_nodes` only with consent for that node; tests:
  `tests/unit/discovery/test_discovery.py`.
- Jupyter: the browser → `ReactFlowWidget.commands` → `PyironFlowWidget`.
- Executors and queues: `remote_cache` → executorlib and pysqa (Slurm, Flux).

## Deliberate choices

- Harnesses hand over code only as a file in the workspace, never inside the reply
  text, so every harness is judged on the same artifact.
- Eval isolation is the harness policy, checked in `Policy.check`. No harness has an
  execution tool until eval runs get an environment-level sandbox; the policy alone
  does not hold once code can run.
- The benchmark's aiflow arm uses the assistant's loop and prompt set: a benchmark
  number describes what ships. A prompt change shows up as a new run condition, not
  as a separate benchmark prompt.
- aiflow's sim-atlas parser lives in aiflow (`aiflow.discovery.parser`), not in
  sim-atlas-toolkit, so that sim-atlas never imports aiflow.
- Node libraries are named by module, never by folder: aiflow does not change
  `sys.path`, because process-wide path changes are missed by subprocesses and let
  names shadow each other.
- Fetched node source is written into the `custom_nodes` package and imported, never
  `exec`ed: only an import path survives saving and reloading.
- Workflow code is loaded as a module with the real API, never with a patched
  decorator: a second constructor drifts from the first.
- Migration edits `.py` workflows in place through `ast` and never reprints them:
  hand-written workflows keep their comments and formatting.
- Workflows are written and kept as `.py`; the save document is the model. Saving
  prints the document as Python and never reads live objects, so both formats store
  the same workflow. A factory code can't import (from a script, a notebook or a
  function) is printed from its group's subgraph, which keeps edits made inside the
  group; its saved source is then the printed one, and saving again changes nothing.
  A group made from a graph's own nodes (`Graph.group_nodes`: the GUI's Group, a list
  assigned to a `Workflow`) is such a local factory, named after the group, so it is
  already the group its code reloads to.
- Exported code has one group style, `@group_node` factories: two styles drift apart,
  and a factory is how groups are written by hand.
