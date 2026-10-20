import pytest
from aiflow.core.workflow import Workflow
from aiflow.core.graph import Edge
from aiflow.core.node import Node
from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import IterToDataFrame


# Simple source node that returns a constant value
@as_function_node("out")
def source_node() -> int:
    return 42


def test_workflow_self_edge_for_node_typehint():
    # Create a workflow and add the source node
    wf = Workflow("test_wf")
    wf.source = source_node()

    # Create a target node that expects a Node as input (IterToDataFrame)
    # Provide the source node instance, an input label and a list of values
    wf.iter = IterToDataFrame(node=wf.source, input_label="x", values=[0, 1, 2])

    # After assignment, the workflow should have created an edge where the sourceHandle is "self"
    edges = list(wf._graph.edges)
    # Find the edge that connects the source node to the IterToDataFrame node
    matching_edges = [
        e for e in edges if e.target == "iter" and e.targetHandle == "node"
    ]
    assert matching_edges, (
        "No edge found connecting source node to IterToDataFrame node"
    )
    self_edge = matching_edges[0]
    assert self_edge.sourceHandle == "self", (
        f"Expected sourceHandle 'self', got '{self_edge.sourceHandle}'"
    )
