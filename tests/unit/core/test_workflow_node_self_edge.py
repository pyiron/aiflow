import textwrap

import pytest

from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import Map
from aiflow.core.workflow import Workflow


# Simple source node that returns a constant value
@as_function_node("out")
def source_node() -> int:
    return 42


def test_workflow_self_edge_for_node_typehint():
    # Create a workflow and add the source node
    wf = Workflow("test_wf")
    wf.source = source_node()

    # Create a target node that expects a Node as input (Map)
    # Provide the source node instance, an input label and a list of values
    wf.iter = Map(node=wf.source, input_label="x", values=[0, 1, 2])

    # After assignment, the workflow should have created an edge where the sourceHandle is "self"
    edges = list(wf._graph.edges)
    # Find the edge that connects the source node to the Map node
    matching_edges = [
        e for e in edges if e.target == "iter" and e.targetHandle == "node"
    ]
    assert matching_edges, "No edge found connecting source node to Map node"
    self_edge = matching_edges[0]
    assert self_edge.sourceHandle == "self", (
        f"Expected sourceHandle 'self', got '{self_edge.sourceHandle}'"
    )


@pytest.mark.parametrize("future", ["from __future__ import annotations", ""])
def test_a_node_port_takes_a_node_by_its_label(future):
    """A ``: Node`` port given a node's label gets a self-edge from that node;
    left unset, it needs none.  The future import makes no difference."""
    ns: dict = {}
    exec(  # noqa: S102
        textwrap.dedent(
            f"""
            {future}
            from aiflow.core import Node, as_function_node

            @as_function_node("label")
            def Describe(calc: Node = None) -> str:
                return calc.label
            """
        ),
        ns,
    )
    wf = Workflow("test_wf")
    wf.source = source_node()
    wf.unset = ns["Describe"]()
    wf.describe = ns["Describe"](calc="source")

    edges = [e for e in wf._graph.edges if e.target in ("describe", "unset")]
    assert [(e.source, e.sourceHandle, e.target) for e in edges] == [
        ("source", "self", "describe")
    ]
    with pytest.raises(ValueError, match="'missing'.*not found"):
        wf.other = ns["Describe"](calc="missing")
