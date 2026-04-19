# Core API

Reference documentation for the core module.

## Overview

The core module provides the fundamental building blocks for PyIron AI Flow:

- **Graph**: Container for organizing nodes and edges into workflows
- **Node**: Computation units with inputs and outputs
- **GroupNode**: Hierarchical grouping of nodes
- **Edge**: Data connections between nodes
- **Workflow**: Complete executable graphs

## Core Classes

### Graph

The `Graph` class is the main container for workflows. It manages nodes, edges, and execution order.

**Key Methods:**
- `add_node(node)` - Add a node to the graph
- `add_edge(edge)` - Add an edge between nodes
- `remove_node(name)` - Remove a node from the graph
- `remove_edge(edge)` - Remove an edge from the graph
- `group_nodes(node_list, name)` - Group nodes into a subgraph
- `expand(group_name)` - Expand a grouped node
- `collapse(group_name)` - Collapse a grouped node
- `run()` - Execute the graph
- `topological_sort()` - Get nodes in execution order

**Example:**
```python
from pyiron_core import Graph

graph = Graph("my_workflow")
# Add nodes and edges
results = graph.run()
```

### Node

The `Node` class represents a computational unit with inputs and outputs.

**Key Properties:**
- `label` - Unique identifier for the node
- `inputs` - Input ports
- `outputs` - Output ports

**Key Methods:**
- `add_input(name, **kwargs)` - Add an input port
- `add_output(name, **kwargs)` - Add an output port
- `execute()` - Execute the node's computation

**Example:**
```python
from pyiron_core import Node

node = Node("my_node")
node.add_input("param1", value=10)
node.add_output("result")
```

### GroupNode

The `GroupNode` class allows grouping multiple nodes into a single logical unit.

**Example:**
```python
graph.group_nodes(["node1", "node2", "node3"], group_name="my_group")
```

### Edge

The `Edge` class defines data connections between nodes.

**Example:**
```python
from pyiron_core import Edge

edge = Edge("source_node", "output_port", "target_node", "input_port")
graph.add_edge(edge)
```

### FunctionNode

A function-based node that wraps a Python function.

**Example:**
```python
from pyiron_core import FunctionNode

def add(a, b):
    return a + b

node = FunctionNode("add", func=add)
```

## Helper Functions

### as_out_dataclass_node
Decorator to convert a dataclass into a node with output ports.

### as_inp_dataclass_node
Decorator to convert a dataclass into a node with input ports.

### as_function_node
Decorator to convert a function into a node.

### as_function_node
Alias for `as_function_node`.

### get_node_from_path
Retrieve a node from a path string.

### as_macro_node
Create a macro node from a set of nodes and edges.

## See Also

- [Node API](nodes.md) - Pre-built node implementations
- [Executor API](executors.md) - Execution strategies
- [Concepts: Graphs](../concepts/graphs.md) - Graph concepts and usage
