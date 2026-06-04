# Concepts Overview

This section explains the fundamental concepts behind PyIron AI Flow. Understanding these concepts will help you build effective and efficient workflows.

## Table of Contents

- [Graphs](#graphs)
- [Nodes](#nodes)
- [Edges](#edges)
- [Workflows](#workflows)
- [Execution](#execution)
- [Grouping](#grouping)
- [Data Flow](#data-flow)

## Graphs

A **Graph** is the fundamental container for workflows in PyIron AI Flow. It represents a directed acyclic graph (DAG) where nodes are connected by edges.

### Key Properties

- **Directed**: Edges have a direction (from source to target)
- **Acyclic**: No cycles are allowed (ensures deterministic execution)
- **Container**: Holds nodes and edges, manages execution order

### Graph Visual Representation

```mermaid
graph LR
    A[Node A] -->|data| B[Node B]
    B -->|result| C[Node C]
    A -->|alt path| C
```

### Creating a Graph

```python
from pyiron_core import Graph

graph = Graph("my_workflow")
```

### Graph Operations

- `add_node(node)` - Add a node to the graph
- `add_edge(edge)` - Add an edge between nodes
- `remove_node(name)` - Remove a node from the graph
- `remove_edge(edge)` - Remove an edge from the graph
- `group_nodes(node_list, name)` - Group nodes into a subgraph
- `expand(group_name)` - Expand a grouped node
- `collapse(group_name)` - Collapse a grouped node

See [Graphs](graphs.md) for more details.

## Nodes

A **Node** represents a computational unit in the workflow. Each node has inputs, outputs, and an execution method that transforms inputs to outputs.

### Node Structure

```mermaid
graph TD
    Node[Node] --> Inputs[Inputs]
    Node --> Outputs[Outputs]
    Node --> Method[execute method]
    
    Inputs -->|values| Method
    Method -->|computes| Outputs
```

### Node Components

1. **Inputs**: Input ports that receive data
2. **Outputs**: Output ports that produce data
3. **Execute Method**: The function that processes inputs and produces outputs
4. **Metadata**: Name, description, labels, etc.

### Node Types

**Simple Node**:
```python
from pyiron_core import Node

node = Node("my_node")
node.add_input("param1", value=10)
node.add_output("result")
```

**Custom Node (Subclassing)**:
```python
class MyNode(Node):
    def execute(self):
        a = self.inputs.param1.value
        b = self.inputs.param2.value
        self.outputs.result.value = a * b

node = MyNode("my_node", param1=5, param2=3)
```

### Node Lifecycle

1. **Creation**: Node is instantiated with inputs
2. **Connection**: Node is connected to other nodes via edges
3. **Execution**: Node's execute() method is called with input values
4. **Output**: Results are written to output ports

See [Nodes](nodes.md) for more details.

## Edges

An **Edge** defines a data connection between two nodes, specifying which output port of a source node connects to which input port of a target node.

### Edge Properties

- **Source Node**: The node producing the data
- **Source Port**: The specific output port on the source node
- **Target Node**: The node consuming the data
- **Target Port**: The specific input port on the target node

### Creating Edges

```python
from pyiron_core import Edge

edge = Edge("source_node", "output_port", "target_node", "input_port")
graph.add_edge(edge)
```

### Edge Types

- **Data Flow Edge**: Transfers data values between ports
- **Node Passing Edge**: Passes entire node objects (when source port is "self")

### Edge Validation

Edges are validated to ensure:
- Source and target nodes exist in the graph
- Source and target ports exist
- No cycles are created
- Data types are compatible (if type hints are provided)

## Workflows

A **Workflow** is a complete, executable graph with all nodes, edges, and execution logic defined. Workflows can be executed sequentially, in parallel, or remotely.

### Workflow States

1. **Constructed**: Graph is built with nodes and edges
2. **Validated**: Graph structure is checked for correctness
3. **Executing**: Workflow is being executed
4. **Completed**: Execution is finished with results
5. **Error**: Execution failed with an error

### Workflow Execution

```python
# Execute workflow
results = graph.run()

# Results structure:
# {
#   "node_name": {
#     "output_port": value,
#     ...
#   },
#   ...
# }
```

See [Workflows](workflows.md) for more details.

## Execution

**Execution** refers to how workflows are run. PyIron AI Flow provides multiple execution strategies:

### Execution Modes

1. **Sequential**: Nodes execute one after another (default)
2. **Parallel**: Independent nodes execute simultaneously
3. **Remote**: Workflows execute on remote machines or HPC clusters

### Sequential Execution

```python
results = graph.run()
```

Nodes execute in topological order, ensuring dependencies are satisfied.

### Parallel Execution

```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor)
```

Nodes at the same dependency level execute in parallel.

### Remote Execution

```python
from pyiron_nodes.executors import SubgraphExecutorNode

graph.executor = SubgraphExecutorNode(
    executor_type="database",
    data_directory="/shared/storage"
)

results = graph.run()
```

See [Execution Strategies](../user-guide/execution-strategies.md) for more details.

## Grouping

**Grouping** allows you to organize complex workflows by combining multiple nodes into a single logical unit (GroupNode).

### Benefits of Grouping

- **Cleaner UI**: Reduces visual complexity in large workflows
- **Hierarchy**: Create nested workflow structures
- **Modularity**: Group related functionality together
- **Abstraction**: Treat sub-workflows as single units

### Grouping Operations

```python
# Group nodes
graph.group_nodes(["node1", "node2", "node3"], group_name="my_group")

# Expand group
graph.expand("my_group")

# Collapse group
graph.collapse("my_group")

# Remove group permanently
graph.ungroup_node("my_group")
```

### Group Node Structure

```mermaid
graph TD
    A[GroupNode] --> B[Subgraph]
    B --> C[Node 1]
    B --> D[Node 2]
    B --> E[Node 3]
    
    A --> F[Synthetic Ports]
    F -->|external| G[External Node]
    
    C -->|internal| D
    D -->|internal| E
```

Group nodes have:
- A subgraph containing the grouped nodes
- Synthetic ports for external connections
- Hidden edges for internal connections

See [Grouping](grouping.md) for detailed information.

## Data Flow

**Data Flow** describes how data moves through the workflow via edges.

### Flow Rules

1. **Directional**: Data flows from outputs to inputs
2. **Dependency-Based**: Node executes when all inputs are available
3. **Type-Safe**: Data types should match (when type hints are provided)
4. **Copying**: Values are copied between nodes (not referenced)

### Data Propagation

```python
# When node_a executes:
node_a.outputs.result.value = 42

# Value is automatically propagated to connected nodes:
node_b.inputs.input1.value = 42  # Set by edge
```

### Data Types

Supported data types:
- Scalar values (int, float, str, bool)
- Collections (list, tuple, set, dict)
- NumPy arrays
- Custom objects (must be serializable)
- Node objects (for node-passing edges)

### Data Flow Example

```mermaid
graph TD
    A[Input: 5, 3] -->|5, 3| B[Add]
    B -->|8| C[Multiply]
    C -->|16| D[Output]
    
    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#fff4e1
    style D fill:#e1ffe1
```

See [Data Flow](../user-guide/data-flow.md) for more details.

## Summary

PyIron AI Flow's core concepts work together to provide a powerful workflow system:

- **Graphs** contain and organize nodes and edges
- **Nodes** perform computations
- **Edges** define data flow between nodes
- **Workflows** are executable graphs
- **Execution** strategies determine how workflows run
- **Grouping** provides hierarchical organization
- **Data Flow** manages data movement through the system

Understanding these concepts will help you design effective workflows for your scientific computing needs.

## Next Steps

- **[Graphs](graphs.md)** - Learn about graph structure and operations
- **[Nodes](nodes.md)** - Understand node types and creation
- **[Workflows](workflows.md)** - Explore workflow design patterns
- **[User Guide](../user-guide/building-graphs.md)** - Practical how-to guides

---

**Ready to build workflows?** → [User Guide](../user-guide/building-graphs.md)