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
- Forking: deciding whether and how to fork (`fork_unsafe_reason`, the
  `ForkExecutor` thread caps) reads `sys.modules` only and never imports a
  library; tests: `tests/unit/core/test_cancellation.py`.

## Deliberate choices

- Harnesses hand over code only as a file in the workspace, never inside the reply
  text, so every harness is judged on the same artifact.
- Eval isolation is the harness policy, checked in `Policy.check`. No harness has an
  execution tool until eval runs get an environment-level sandbox; the policy alone
  does not hold once code can run.
