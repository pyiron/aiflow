Copyright © 2025 Jörg Neugebauer

# PyIron AI Flow - Graph Workflow System

## Project Structure

### Core Modules
- `src/core/`: Contains the main graph, node, and edge implementations
  - `graph.py`: Graph container and grouping logic
  - `node.py`: Node and port-related classes
  - `edge.py`: Edge implementation

### Execution Layer (Future)
- `src/execution/`: Will contain workflow execution capabilities
  - `engine.py`: Execution engine (run/pull_node functionality)
  - `scheduler.py`: Advanced scheduling capabilities

### Utilities
- `src/utils/`: Shared utility functions
  - `validation.py`: Validation helpers

### Tests
- `tests/unit/core/`: Unit tests for core functionality
- `tests/integration/`: Integration tests for workflow execution

## Installation 
```
pip install ./pyiron_ai ./pyiron_core ./pyiron_database ./pyiron_nodes ./pyironflow
```

## Backward Compatibility

The refactoring maintains backward compatibility through re-exports in `src/__init__.py`:

```python
from .core import Graph, Node, GroupNode, Edge
```

Existing imports will continue to work:
```python
from src import Graph
```

## Usage Examples

### Basic Graph Creation
```python
from src import Graph, Node

graph = Graph()
a = Node("A")
a.add_output("out")
b = Node("B")
b.add_input("in")
graph.add_node(a)
graph.add_node(b)
graph.add_edge(Edge("A", "out", "B", "in"))
```

### Future Execution Capabilities
```python
# Coming soon - full workflow execution
graph.run()

# Coming soon - partial execution
result = graph.pull_node("C")
```

## Development

### Running Tests
```bash
python -m unittest tests/unit/core/test_graph.py
```

This structure provides a solid foundation for:
- Complex workflow execution
- Multiple execution strategies
- Plugin architectures
- Comprehensive testing