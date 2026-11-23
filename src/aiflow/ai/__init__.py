"""aiflow's workflow assistant.

The public interface is the node-library plugin API: a node library describes
itself with a :class:`NodeLibrary` and registers it under the
``aiflow.node_libraries`` entry point (:data:`ENTRY_POINT_GROUP`).
"""

from .node_library import ENTRY_POINT_GROUP, NodeLibrary, registered_libraries

__all__ = ["ENTRY_POINT_GROUP", "NodeLibrary", "registered_libraries"]
