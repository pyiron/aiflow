# Architecture

## Workflow assistant (`aiflow.ai`)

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

- **Loop** (`aiflow.ai.loop`): generate → validate → repair, then optional optimize
  and follow-up turns, for one `Artifact` (a file in the workspace and its
  validation ladder) and one `PromptSet` (versioned templates in
  `aiflow/ai/prompts/<id>/`). Harnesses deliver code only as the artifact file.

- **Front ends**: `AssistantSession` runs the loop with the `assistant` prompt set
  on an `AssistantHost` (the GUI widget, or `WorkflowHost` headless), using the
  harness named in `AssistantConfig.harness`. The GUI offers the harnesses
  `available_harnesses()` returns.

## Evaluation (`evals/`, `aiflow_evals`)

The benchmark runs `aiflow.ai.loop` through any registered harness. The aiflow arm
uses the `assistant` prompt set; the scratch arm has its own prompt set and
artifact. Everything that changes a measurement is a field of `RunCondition`; the
run tag and the manifest are derived from it, and a result is reused only under an
identical condition.

Modules of `aiflow_evals`: `task_suite` (tasks, tiers, expected ranges), `arm_setup`
(what each arm reads and is told: library mirror, node index, prompts, policy),
`condition` (`RunCondition` and the run-directory layout), `ladder` (each arm's
validation ladder and static measures), `runner` (one cell: policy, harness, loop,
outcome; and a suite run's plan), `outcomes` (the record and resume), `chat_logs`,
`aggregate` and `bench_stats` (statistics, their text and a suite run's results
files), `plots` and `plot_style`, `writeup` (the agent's report of a run), `sweeps`
(`IterToDataFrame`), `nodes` (node definitions by role, which delegate to the
modules above) and `workflow_bench` (the command line).

## Node discovery (`aiflow.discovery`)

A subpackage above `aiflow.core` with its own extra, `discovery` (sim-atlas,
sim-atlas-toolkit, sim-atlas-models 0.20), which the `gui` extra includes.

- **Libraries**: one `NodeDiscovery` (per process: `get_discovery()`) answers which
  node libraries and nodes exist. Libraries are installed plugins (entry point group
  `aiflow.node_libraries`, naming a package), plus module names and sim-atlas servers
  listed in the `discovery` section of the config file, and the writable
  `custom_nodes` package. A library is located with `find_spec` and never imported to
  be found. Node source is written only into the `custom_nodes` package.
- **Index**: `aiflow.discovery.index` keeps a local sim-atlas index of the node
  modules of a library.
- **Sources**: `aiflow.discovery.sources` queries several catalogs (the local index,
  sim-atlas servers over HTTP through `aiflow.discovery.catalog_client`) and merges
  their hits by rank.
- **Parsing**: modules are parsed through the sim-atlas-toolkit 0.20 pipeline with
  aiflow's own parser plugin, `aiflow.discovery.parser.AiflowParser` (entry point
  `sim_atlas_toolkit.parsers: aiflow`). Parsing imports each module. aiflow never
  imports `sim_atlas.server`.

## Boundaries and rules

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
  `NodeDiscovery.libraries()`. Rule: finding a library runs none of its code;
  tests: `tests/unit/discovery/test_discovery.py`.
- sim-atlas servers: search over HTTP → `NodeDiscovery.search`. Rule: an unreachable
  or malformed server degrades to `problems()`; tests: `tests/unit/discovery/`.
- Writes of node source → `NodeDiscovery.write_module`. Rule: only into the
  `custom_nodes` package; tests: `tests/unit/discovery/test_discovery.py`.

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
