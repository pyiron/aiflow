"""aiflow's workflow assistant.

A front end runs the assistant with an :class:`AssistantSession` on an
:class:`AssistantHost` it implements, or on a :class:`WorkflowHost` without
one.  The assistant finds node libraries and their nodes through
:mod:`aiflow.discovery`: a node library registers itself there, not here.
"""

from .headless import WorkflowHost
from .host import AssistantHost
from .workflow_assistant import AssistantSession

__all__ = [
    "AssistantHost",
    "AssistantSession",
    "WorkflowHost",
]
