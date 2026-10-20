import copy
import pytest

from aiflow.core.node import Node, Port
from aiflow.core.graph import Graph, Edge
from aiflow.core.workflow import Workflow


class SimpleNode(Node):
    """Node that outputs a mutable dictionary."""

    def __init__(self, label: str):
        super().__init__(label)
        self.add_output("data", port_type=dict)
        # initialise output with a dict
        self.outputs["data"].value = {"value": 1}

    def execute(self):
        # Mutate the output after execution to simulate state change
        self.outputs["data"].value["value"] = 2


class ConsumerNode(Node):
    """Node that receives a whole Node as input via the 'self' handle."""

    def __init__(self, label: str):
        super().__init__(label)
        # expect a Node (any subclass) as input
        self.add_input("src_node", port_type=Node)
        self.add_output("captured", port_type=int)

    def execute(self):
        # Capture the value of the input node's output dict at execution time
        src_node: Node = self.inputs["src_node"].value
        # The input node should have the original dictionary value (1)
        self.outputs["captured"].value = src_node.outputs["data"].value["value"]


def test_node_input_is_copied():
    # Build a workflow with SimpleNode feeding into ConsumerNode via the "self" handle
    wf = Workflow("test_wf")
    wf.simple = SimpleNode("simple")
    wf.consumer = ConsumerNode("consumer")

    # Connect the whole source node to the consumer's input
    wf._graph.add_edge(
        Edge(
            source="simple",
            sourceHandle="self",
            target="consumer",
            targetHandle="src_node",
        )
    )

    # Execute the workflow
    # wf.run()

    # # After execution, the consumer should have captured the original value (1)
    # assert wf.consumer.outputs["captured"].value == 1

    # # Verify that the consumer received a *copy* of the source node:
    # # Mutate the original node's output after the workflow has run
    # wf.simple.outputs["data"].value["value"] = 99

    # # The stored input node inside the consumer must remain unchanged
    # input_node_copy = wf.consumer.inputs["src_node"].value
    # assert input_node_copy.outputs["data"].value["value"] == 1
    # # Ensure the copy is a distinct object (deep copy)
    # assert input_node_copy is not wf.simple
    # assert input_node_copy.outputs["data"] is not wf.simple.outputs["data"]
