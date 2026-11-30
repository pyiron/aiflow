"""aiflow's workflow assistant.

The public interface is the node-library plugin API: a node library describes
itself with a :class:`NodeLibrary` and registers it under the
``aiflow.node_libraries`` entry point (:data:`ENTRY_POINT_GROUP`).  A front end
runs the assistant with an :class:`AssistantSession` on an
:class:`AssistantHost` it implements, or on a :class:`WorkflowHost` without one.
"""

from .headless import WorkflowHost
from .host import AssistantHost
from .node_library import ENTRY_POINT_GROUP, NodeLibrary, registered_libraries
from .workflow_assistant import AssistantSession

__all__ = [
    "ENTRY_POINT_GROUP",
    "AssistantHost",
    "AssistantSession",
    "NodeLibrary",
    "WorkflowHost",
    "registered_libraries",
]
