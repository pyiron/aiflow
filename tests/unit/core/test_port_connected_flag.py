# """
# Unit tests for the new ``Port.connected`` flag and its integration with the GUI data.
# """

# import pytest

# from aiflow.core.graph import Graph
# from aiflow.core.node import Node, Port
# from aiflow.core.edge import Edge
# from aiflow.gui.gui import gui_data


# def test_port_connected_flag_on_edge_addition():
#     # Create a simple graph with two nodes
#     g = Graph()
#     node_a = Node("A")
#     node_b = Node("B")

#     # Add an output port to node A and an input port to node B
#     node_a.add_output("out")
#     node_b.add_input("inp")

#     # Add nodes to the graph
#     g.add_node(node_a)
#     g.add_node(node_b)

#     # Connect A.out -> B.inp
#     g.add_edge(Edge(source="A", sourceHandle="out", target="B", targetHandle="inp"))

#     # After adding the edge, the input port on B should be marked as connected
#     inp_port = node_b.inputs["inp"]
#     assert inp_port.connected is True, "Port should be marked as connected after edge addition"
#     # The value of the input port should be a reference to the source output port
#     src_port = node_a.outputs["out"]
#     assert inp_port.value is src_port, "Input port should reference the source output port"


# def test_port_connected_flag_on_edge_deletion():
#     # Setup a graph with a connected edge
#     g = Graph()
#     node_a = Node("A")
#     node_b = Node("B")
#     node_a.add_output("out")
#     node_b.add_input("inp")
#     g.add_node(node_a)
#     g.add_node(node_b)
#     g.add_edge(Edge(source="A", sourceHandle="out", target="B", targetHandle="inp"))

#     # Ensure the connection exists initially
#     inp_port = node_b.inputs["inp"]
#     assert inp_port.connected is True

#     # Delete the edge
#     g.delete_edge(source="A", sourceHandle="out", target="B", targetHandle="inp")

#     # After deletion, the input port should be reset and marked as not connected
#     assert inp_port.connected is False, "Port should be marked as not connected after edge deletion"
#     # The value should be reset to the port's default value (None for ports without explicit defaults)
#     assert inp_port.value is None


# def test_gui_data_uses_port_connected_flag():
#     # Build a graph with a connected edge
#     g = Graph()
#     node_a = Node("A")
#     node_b = Node("B")
#     node_a.add_output("out")
#     node_b.add_input("inp")
#     g.add_node(node_a)
#     g.add_node(node_b)
#     g.add_edge(Edge(source="A", sourceHandle="out", target="B", targetHandle="inp"))

#     # Retrieve GUI data for node B
#     gui_info = gui_data(node_b, key="B")
#     # The target_connected list should reflect the connection status of each input port
#     # Node B has a single input port 'inp' which should be connected (True)
#     assert gui_info.target_connected == [True], "GUI data should report the input port as connected"
