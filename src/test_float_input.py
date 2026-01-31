from project_directory.core.graph import Graph
from project_directory.core.node import as_node_function

@as_node_function(output_label="out")
def foo(x: float) -> float:
    return x * 2

node = foo()
g = Graph()
g.add_node(node)
# Change input using string representation of a float
g.change_node_input(node_label=node.label, input_port_label='x', value='3.')
print("Port value:", node.inputs['x'].value, "type:", type(node.inputs['x'].value))
