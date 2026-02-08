"""
Top-level core package that re-exports the project's core modules from the src directory.
This allows imports like `from core import Graph, Node, Edge, GroupNode` to work
without needing to know the internal src layout.
"""

# Re-export core classes and functions
from src.core.graph import Graph
from src.core.workflow import Workflow
from src.core.node import Node, GroupNode, as_node_function, as_inp_dataclass_node, FunctionNode, Port, get_node_from_path, as_out_dataclass_node, as_macro_node 
from src.core.node import NotData as NOT_DATA
from src.core.node import as_node_function as as_function_node

from src.core.edge import Edge
from src.core.graph_utils import expand_node, collapse_node
from src.core.gui import PyironFlow
from . import data_fields

__all__ = [
    "Graph",
    "Node",
    "GroupNode",
    "FunctionNode",
    "as_node_function",
    "as_function_node", # fix, rename decorator
    "as_inp_dataclass_node",
    "as_macro_node",
    "as_out_dataclass_node",
    "Port",
    "get_node_from_path",
    "Edge",
    "expand_node",
    "collapse_node",
    "Workflow",
    "PyironFlow",
    "NotData",
]
