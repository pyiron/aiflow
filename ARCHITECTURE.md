# Architecture

## Workflow assistant (`aiflow.ai`)

- **Harness** (`aiflow.ai.harness`): an agent that works in a workspace. A
  `Harness` opens a `Session` for a `Policy`, `HarnessSettings` and a set of graph
  tools; `Session.send(prompt)` returns a `Turn` with neutral events and `Usage`.
  Harnesses are found through the `aiflow.harnesses` entry point group; one whose
  import fails (a missing extra) is not offered.

  Harnesses shipped with aiflow:
  - `deepagents`: LangChain Deep Agents, optional extra `deepagents`; any LangChain
    chat model, including OpenAI-compatible endpoints; file access through a
    backend that calls `Policy.check`.

## Boundaries and rules

- Agent file access: every harness file operation → `Policy.check`. Rule: a session
  reads only its workspace and readable roots and writes only its workspace;
  enforced by `Policy.check`; tests: `tests/unit/ai/test_harness.py`,
  `tests/unit/contracts/harness.py`.
- Agent tools: a harness exposes an execution tool only when `Policy.execute` is
  set; enforced per harness; tests: the harness contract suite.

## Deliberate choices

- Eval isolation is the harness policy, checked in `Policy.check`. No harness has an
  execution tool until eval runs get an environment-level sandbox; the policy alone
  does not hold once code can run.
