"""The ``claude`` harness: Claude Code through the Claude Agent SDK (in the ``ai`` extra).

Registered as the ``claude`` entry point of ``aiflow.harnesses``; nothing
else in ``aiflow`` imports it.  Models are Claude Code's aliases (``sonnet``,
``opus``, ``haiku``, ``fable``) or full model ids.
"""

from aiflow.ai.harnesses.claude.agent import ClaudeHarness, ClaudeSession

__all__ = ["ClaudeHarness", "ClaudeSession"]
