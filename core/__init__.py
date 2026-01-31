"""
Top-level core package that re-exports the project's core modules from the src directory.
This allows imports like `from core import Graph, Node, Edge, GroupNode` to work
without needing to know the internal src layout.
"""

# Re-export core classes and functions
from src.core.graph import Graph
from src.core.workflow import Workflow
from src.core.node import Node, GroupNode, as_node_function, FunctionNode, Port, get_node_from_path
from src.core.edge import Edge
from src.core.graph_utils import expand_node, collapse_node
from src.core.gui import PyironFlow

__all__ = [
    "Graph",
    "Node",
    "GroupNode",
    "FunctionNode",
    "as_node_function",
    "Port",
    "get_node_from_path",
    "Edge",
    "expand_node",
    "collapse_node",
    "Workflow",
    "PyironFlow",
]
