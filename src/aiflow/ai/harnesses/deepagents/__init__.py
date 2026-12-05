"""The ``deepagents`` harness, on LangChain Deep Agents (``pip install "aiflow[deepagents]"``).

Registered as the ``deepagents`` entry point of ``aiflow.harnesses``; nothing
else in ``aiflow`` imports it.  Any LangChain chat model works, named as
``"provider:model"`` in :class:`~aiflow.ai.harness.HarnessSettings`, including
OpenAI-compatible endpoints (``openai:<model>``); see :func:`.agent.chat_model`.
"""

from aiflow.ai.harnesses.deepagents.agent import DeepAgentsHarness, DeepAgentsSession

__all__ = ["DeepAgentsHarness", "DeepAgentsSession"]
