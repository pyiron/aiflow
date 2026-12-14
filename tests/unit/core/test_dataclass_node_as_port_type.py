"""
Tests that as_out_dataclass_node and as_inp_dataclass_node classes, when used
as type annotations on function node input ports, are treated as plain data
types rather than Node-reference types.

Before the fix, such ports triggered the "self"-edge path: the upstream node
object itself was passed to the downstream function instead of the data value.
"""

import dataclasses

from aiflow.core.node import (
    Node,
    _is_plain_node_type,
    as_function_node,
    as_inp_dataclass_node,
    as_out_dataclass_node,
)
from aiflow.core.workflow import Workflow


@dataclasses.dataclass
class SEFSData:
    energy: float = 0.0
    forces: list = dataclasses.field(default_factory=list)


OutSEFS = as_out_dataclass_node(SEFSData)
InpSEFS = as_inp_dataclass_node(SEFSData)


# ---------------------------------------------------------------------------
# _is_plain_node_type helper
# ---------------------------------------------------------------------------


def test_plain_node_subclass_is_plain():
    class MyNode(Node):
        pass

    assert _is_plain_node_type(MyNode) is True


def test_the_string_node_from_older_documents_is_plain():
    assert _is_plain_node_type("Node") is True
    assert _is_plain_node_type("int") is False
    assert _is_plain_node_type("NodeComponent") is False


def test_out_dataclass_node_is_not_plain():
    assert _is_plain_node_type(OutSEFS) is False


def test_inp_dataclass_node_is_not_plain():
    assert _is_plain_node_type(InpSEFS) is False


def test_non_node_type_is_not_plain():
    assert _is_plain_node_type(int) is False
    assert _is_plain_node_type(SEFSData) is False
    assert _is_plain_node_type(None) is False


# ---------------------------------------------------------------------------
# Workflow edge creation: no "self" edge for dataclass-node typed ports
# ---------------------------------------------------------------------------


@as_function_node(output_label="sefs")
def ProduceSEFS(energy: float = 1.0) -> SEFSData:
    return SEFSData(energy=energy)


@as_function_node(output_label="result")
def ConsumeSEFS(sefs: OutSEFS = None) -> float:
    if sefs is None:
        return 0.0
    return sefs.energy


def test_no_self_edge_for_out_dataclass_node_port():
    """Connecting a node to an OutSEFS-typed port must NOT create a self-edge."""
    wf = Workflow("test_wf")
    wf.producer = ProduceSEFS(energy=42.0)
    wf.consumer = ConsumeSEFS(sefs=wf.producer.outputs.sefs)

    self_edges = [e for e in wf._graph.edges if e.sourceHandle == "self"]
    assert self_edges == [], f"Unexpected self-edges: {self_edges}"


def test_data_value_flows_through_out_dataclass_node_port():
    """The plain SEFSData value, not the node, must reach the consuming function."""
    received = {}

    @as_function_node(output_label="ok")
    def Capture(sefs: OutSEFS = None) -> bool:
        received["val"] = sefs
        return True

    wf = Workflow("test_wf2")
    wf.producer = ProduceSEFS(energy=7.5)
    wf.capture = Capture(sefs=wf.producer.outputs.sefs)
    wf.run()

    assert isinstance(received["val"], SEFSData), (
        f"Expected SEFSData instance, got {type(received['val'])}"
    )
    assert received["val"].energy == 7.5
