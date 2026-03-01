"""
Utilities to convert a :class:`~pyiron_aiflow.core.graph.Graph` instance back into
executable Python code that recreates the original :class:`~pyiron_aiflow.core.workflow.Workflow`.

The primary public function is :func:`graph_to_workflow_code`. It walks the graph,
generates the necessary import statements, and emits code that constructs a
``Workflow`` object and assigns each node to it using the same attribute‑style
syntax that the original ``Workflow`` implementation expects.

Typical usage
-------------
```python
from pyiron_aiflow.core.graph import Graph
from pyiron_aiflow.core.graph_to_workflow import graph_to_workflow_code

graph = Graph.load("some_graph.json")
code = graph_to_workflow_code(graph, workflow_name="my_wf")
print(code)               # or write to a .py file
exec(code)                # reproduces the workflow (assuming imports are available)
```
"""

from __future__ import annotations

from typing import Dict, Set, Tuple, List

from .graph import Graph
from core import Workflow
from .node import NotData


def _collect_imports(graph: Graph) -> Set[Tuple[str, str]]:
    """
    Return a set of ``(module, class_name)`` tuples required to instantiate all
    nodes in *graph*.

    The module name and class name are obtained from the node's stored
    ``_module_path`` attribute if present (this matches the ``type`` field in the
    JSON representation), otherwise they are derived from the class itself.
    """
    imports: Set[Tuple[str, str]] = set()
    for node in graph.nodes.values():
        full_type = getattr(
            node,
            "_module_path",
            f"{node.__class__.__module__}.{node.__class__.__name__}",
        )
        module = full_type.rpartition(".")[0]
        name = full_type.rpartition(".")[2]
        imports.add((module, name))
    return imports


def _build_edge_lookup(
    graph: Graph,
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """
    Build a mapping from a target node's input port to the source node label and
    the specific output port (source handle) that provides the data.

    The key is ``(target_node_label, target_port_label)`` and the value is a
    tuple ``(source_node_label, source_port_label)``.
    """
    lookup: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for edge in graph.edges:
        # ``sourceHandle`` may be "self" when the whole node is passed.
        lookup[(edge.target, edge.targetHandle)] = (edge.source, edge.sourceHandle)
    return lookup


def _format_literal(value) -> str:
    """
    Convert a literal value to a source‑code representation.

    ``repr`` handles built‑in types (str, int, float, bool, None, list, dict,
    etc.). Objects that are not JSON‑serialisable are unlikely to appear in a
    saved graph because the serialization logic strips them.
    """
    return repr(value)


def graph_to_workflow_code(graph: Graph, workflow_name: str = "example") -> str:
    """
    Generate Python source code that recreates *graph* as a ``Workflow``.

    Parameters
    ----------
    graph:
        The :class:`~pyiron_aiflow.core.graph.Graph` instance to translate.
    workflow_name:
        Name used when instantiating the :class:`Workflow`.  Defaults to
        ``"example"``.

    Returns
    -------
    A string containing valid Python code.  The code imports the required node
    classes, creates a ``Workflow`` instance, adds each node in topological
    order and leaves the workflow object bound to the name ``wf``.
    """
    # 1️⃣ Gather imports
    imports = _collect_imports(graph)

    # 2️⃣ Build edge lookup (includes source handle)
    edge_lookup = _build_edge_lookup(graph)

    # 3️⃣ Assemble code lines
    lines: List[str] = []

    # Import statements for node classes
    for module, cls_name in sorted(imports):
        lines.append(f"from {module} import {cls_name}")

    # Import the Workflow class using the correct package import
    lines.append("from core import Workflow")
    lines.append("")  # blank line for readability

    # Initialise the workflow
    lines.append(f'wf = Workflow("{workflow_name}")')
    lines.append("")  # blank line

    # Generate node creation statements in topological order.
    for node in graph.topological_sort():
        arg_parts: List[str] = []
        for port_name, port in node.inputs.ports.items():
            source_info = edge_lookup.get((node.label, port_name))
            if source_info:
                source_label, source_handle = source_info
                if source_handle == "self":
                    arg_parts.append(f"{port_name}=wf.{source_label}")
                else:
                    arg_parts.append(
                        f"{port_name}=wf.{source_label}.outputs.{source_handle}"
                    )
                continue

            # Literal value (skip sentinel)
            if port.value is not None and port.value != NotData:
                arg_parts.append(f"{port_name}={_format_literal(port.value)}")
                continue

            # No connection and no explicit value – omit argument (use default)
        arg_str = ", ".join(arg_parts)
        lines.append(
            f"wf.{node.label} = {node.__class__.__name__}({arg_str})"
        )

    # The caller may invoke ``wf.run()`` themselves; we leave it out.
    return "\n".join(lines)
