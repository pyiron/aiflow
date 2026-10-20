# Graphs

This document describes the Graph component in detail.

## Overview

A `Graph` is the fundamental container for workflows in PyIron AI Flow. It represents a directed acyclic graph (DAG) where nodes are connected by edges.

## Creating a Graph

```python
from aiflow.core import Graph

graph = Graph("my_workflow")
```

## Graph Operations

### Adding Nodes

```python
from aiflow.core import Node

node = Node("my_node")
graph.add_node(node)
```

### Adding Edges

```python
from aiflow.core import Edge

edge = Edge("source_node", "output_port", "target_node", "input_port")
graph.add_edge(edge)
```

### Graph Properties

- **name**: Unique identifier for the graph
- **nodes**: Dictionary of nodes in the graph
- **edges**: Collection of edges connecting nodes

## Graph Validation

Graphs are automatically validated to ensure:
- No cycles exist (acyclic)
- All edges reference valid nodes and ports
- All node inputs are connected (optional)

## Serialization

Graphs can be serialized to JSON for storage and transmission:

```python
# Serialize
json_data = graph.to_json()

# Deserialize
graph = Graph.from_json(json_data)
```

## See Also

- [Nodes](../llm_workflow_guide.md) - Understanding nodes
- [Grouping](grouping.md) - Organizing nodes into groups
- [User Guide: Building Graphs](../llm_workflow_guide.md) - Practical examples

---

*This section is under development. For more information, see the [Concepts Overview](overview.md).*