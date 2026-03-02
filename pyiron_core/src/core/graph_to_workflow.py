"""
Utilities to convert a :class:`~pyiron_aiflow.core.graph.Graph` instance back
into executable Python code that recreates the original
:class:`~pyiron_aiflow.core.workflow.Workflow`.

The public function :func:`graph_to_workflow_code` walks a graph, generates
compact import statements (grouping nodes that originate from the same module)
and emits code that constructs a ``Workflow`` instance.  Input arguments that
match a port's default value and are not connected are omitted, producing a
cleaner script.

Typical usage
-------------
```python
from pyiron_aiflow.core.graph import Graph
from pyiron_aiflow.core.graph_to_workflow import graph_to_workflow_code

graph = Graph.load("some_graph.json")
code = graph_to_workflow_code(graph, workflow_name="my_wf")
print(code)               # view generated script
# exec(code)              # recreate the workflow (requires the node imports)
```
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .graph import Graph
from .node import NotData
from core import Workflow


def _collect_imports(graph: Graph) -> Set[Tuple[str, str]]:
    """
    Return a set of ``(module, class_name)`` tuples required to instantiate all
    nodes in *graph*.

    The information is taken from the node's ``_module_path`` attribute when
    present (this matches the ``type`` field stored in a saved JSON file); if it
    is absent the class's own module and name are used.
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
        # ``sourceHandle`` may be ``self`` when the whole node is passed.
        lookup[(edge.target, edge.targetHandle)] = (
            edge.source,
            edge.sourceHandle,
        )
    return lookup


def _format_literal(value) -> str:
    """
    Convert a literal value to a source‑code representation.

    ``repr`` handles built‑in types (str, int, float, bool, None, list, dict,
    etc.).  Objects that are not JSON‑serialisable are unlikely to appear in a
    saved graph because the serialization logic strips them.
    """
    return repr(value)


def graph_to_workflow_code(
    graph: Graph,
    workflow_name: str = "example",
) -> str:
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
    classes (grouped per module), creates a ``Workflow`` instance, adds each
    node in topological order and leaves the workflow object bound to the name
    ``wf``.
    """
    # 1️⃣ Gather imports and group them by module
    imports = _collect_imports(graph)
    module_to_names: Dict[str, Set[str]] = {}
    for module, name in imports:
        module_to_names.setdefault(module, set()).add(name)

    # 2️⃣ Build a lookup for edges (includes source handle)
    edge_lookup = _build_edge_lookup(graph)

    # 3️⃣ Assemble the code lines
    lines: List[str] = []

    # Import statements for node classes (combined per module)
    for module in sorted(module_to_names):
        names = sorted(module_to_names[module])
        lines.append(f"from {module} import {', '.join(names)}")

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
                # Omit the argument when it equals the default value
                if port.default is not None and port.value == port.default:
                    continue
                arg_parts.append(f"{port_name}={_format_literal(port.value)}")

        arg_str = ", ".join(arg_parts)
        lines.append(
            f"wf.{node.label} = {node.__class__.__name__}({arg_str})"
        )

    # The caller may invoke ``wf.run()`` themselves; we leave it out.
    return "\n".join(lines)
