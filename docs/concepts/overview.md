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
from aiflow.core import Graph

graph = Graph("my_workflow")
```

### Graph Operations

- `add_node(node)` - Add a node to the graph
- `add_edge(edge)` - Add an edge between nodes
- `remove_node(name)` - Remove a node from the graph
- `remove_edge(edge)` - Remove an edge from the graph
- `group_nodes(node_names, group_name)` - Group nodes into a subgraph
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

### Creating Nodes

Decorate a Python function with `@as_function_node`: each parameter becomes an
input port, and the decorator argument names the output port.  The decorator
returns a node class; calling it with keyword arguments creates a node.

```python
from aiflow.core import as_function_node


@as_function_node("result")
def multiply(a: float, b: float):
    return a * b


node = multiply(a=5, b=3)
```

### Node Lifecycle

1. **Creation**: Node is instantiated with inputs
2. **Connection**: Node is connected to other nodes via edges
3. **Execution**: Node's execute() method is called with input values
4. **Output**: Results are written to output ports

## Edges

An **Edge** defines a data connection between two nodes, specifying which output port of a source node connects to which input port of a target node.

### Edge Properties

- **Source Node**: The node producing the data
- **Source Port**: The specific output port on the source node
- **Target Node**: The node consuming the data
- **Target Port**: The specific input port on the target node

### Creating Edges

```python
from aiflow.core import Edge, Graph, as_function_node


@as_function_node("result")
def add(a: float, b: float):
    return a + b


graph = Graph("my_workflow")
graph.add_node(add(a=1, b=2))  # the node's label is "add"
second = add(b=10)
second.label = "add_ten"
graph.add_node(second)

edge = Edge("add", "result", "add_ten", "a")  # source, sourceHandle, target, targetHandle
graph.add_edge(edge)
print(graph.run())  # 13.0
```

A `Workflow` creates these edges for you when a node or port is passed as an
input (see [Workflows](#workflows)).

### Edge Types

- **Data Flow Edge**: Transfers data values between ports
- **Node Passing Edge**: Passes entire node objects (when source port is "self")

### Edge Validation

`Graph.add_edge` rejects an edge that duplicates an existing one, whose
source and target nodes are both missing, that targets a `PortList`
declaration, or (once the graph has an edge) that names a port the node lacks.  A cycle is reported when the graph
is sorted for execution.  `Graph.validate()` returns `(ok, errors)` and lists
every edge whose node or port does not exist.

## Workflows

A **Workflow** is a complete, executable graph with all nodes, edges, and execution logic defined. Workflows can be executed sequentially, in parallel, or remotely.

### Workflow Execution

```{.python continuation}
from aiflow.core import Workflow, as_function_node


@as_function_node("result")
def add(a: float, b: float):
    return a + b


wf = Workflow("my_workflow")
wf.first = add(a=1, b=2)
wf.second = add(a=wf.first, b=10)  # passing a node creates an edge

results = wf.run()  # {node label: {output port: value}} for every node
print(results["second"]["result"])  # 13.0
print(wf.first.outputs.result.value)  # 3.0: every node keeps its outputs
```

## Execution

**Execution** refers to how workflows are run. PyIron AI Flow provides multiple execution strategies:

### Execution Modes

1. **Sequential**: Nodes execute one after another (default)
2. **Parallel**: Independent nodes execute simultaneously
3. **Remote**: Workflows execute on remote machines or HPC clusters

### Sequential Execution

```{.python continuation}
results = wf.run()
```

Nodes execute in topological order, ensuring dependencies are satisfied.

### Parallel Execution

```{.python continuation}
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = wf.run(executor=executor)
```

Nodes at the same dependency level execute in parallel.  Everything else
is as without an executor: the same result, the same stored results.

### Cluster Execution

```{.python notest}
from aiflow.core.stdlib.executors import SlurmExecutor

wf.slurm = SlurmExecutor(partition="normal", run_time_max=3600)
wf.calc = MyCalculation(x=wf.a, executor=wf.slurm)
wf.run()
```

See [Execution Strategies](../execution/executors.md) for more details.

## Grouping

**Grouping** allows you to organize complex workflows by combining multiple nodes into a single logical unit (GroupNode).

### Benefits of Grouping

- **Cleaner UI**: Reduces visual complexity in large workflows
- **Hierarchy**: Create nested workflow structures
- **Modularity**: Group related functionality together
- **Abstraction**: Treat sub-workflows as single units

### Grouping Operations

```{.python continuation}
# Group nodes (here the two nodes of the graph built under Edges)
graph.group_nodes(["add", "add_ten"], group_name="my_group")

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
    
    A --> F[Boundary Ports]
    F -->|external| G[External Node]
    
    C -->|internal| D
    D -->|internal| E
```

Group nodes have:
- A subgraph containing the grouped nodes and the edges between them
- Boundary ports for external connections

See [Grouping](grouping.md) for detailed information.

## Data Flow

**Data Flow** describes how data moves through the workflow via edges.

### Flow Rules

1. **Directional**: Data flows from outputs to inputs
2. **Dependency-Based**: Node executes when all inputs are available
3. **Type-Safe**: Data types should match (when type hints are provided)

### Data Propagation

```{.python continuation}
# After wf.run() above, the edge has carried the output into the connected input port
print(wf.first.outputs.result.value)  # 3.0
print(wf.second.inputs.a.value)  # 3.0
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
