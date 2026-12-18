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

```{.python continuation}
from aiflow.core import as_function_node


@as_function_node("result")
def add(a: float, b: float):
    return a + b


graph.add_node(add(a=1, b=2))  # label "add"; a taken label gets a suffix: "add_1"
graph.add_node(add(b=10))
```

### Adding Edges

```{.python continuation}
from aiflow.core import Edge

edge = Edge("add", "result", "add_1", "a")  # source, sourceHandle, target, targetHandle
graph.add_edge(edge)
print(graph.run())  # 13.0
```

### Graph Properties

- **label**: Name of the graph
- **nodes**: Dictionary of nodes in the graph
- **edges**: Collection of edges connecting nodes

## Graph Validation

- `Graph.add_edge` rejects an edge that duplicates an existing one, whose
  source and target nodes are both missing, that targets a `PortList`
  declaration, or (once the graph has an edge) that names a port the node
  lacks.
- A cycle is reported when the graph is sorted for execution.
- `Graph.validate()` returns `(ok, errors)` and lists every edge whose node or
  port does not exist.

## Serialization

A graph saves to and loads from a JSON file, or a Python workflow script:

```{.python continuation}
# JSON
graph.save("my_workflow.json")
graph = Graph.load("my_workflow.json")

# Python code, as written by the GUI
graph.save_as_code("my_workflow.py")
graph = Graph.load_from_code("my_workflow.py")
```

## Drawing

`draw()` draws a graph or workflow with Graphviz (the `dot` program must be
installed) into an image file and returns the file's path.  A relative path is
taken from the current directory, a notebook's own folder in Jupyter:

```{.python notest}
wf.draw()                                  # <name>.png, ports with an edge
wf.draw("graph.svg", detail="full")        # every port and the input values
wf.draw("graph.png", expand_groups=True)   # the nodes inside each group
```

`detail="names"` shows only each node's name and type.  The GUI's SVG and PNG
buttons call `draw()` too, writing `<workflow name>.svg` or `.png` in the same
directory.

## See Also

- [Grouping](grouping.md) - Organizing nodes into groups

---

*This section is under development. For more information, see the [Concepts Overview](overview.md).*