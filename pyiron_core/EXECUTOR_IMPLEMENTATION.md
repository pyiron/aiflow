# Executor Implementation

## Overview

This document describes the implementation of the executor module (`pyiron_core/src/core/executor.py`), which provides enhanced graph execution capabilities with support for futures-based executors and hash-based storage.

## Motivation

The existing `node.run()` and `graph.run()` methods execute nodes sequentially using the `IterNode` system. This implementation extends these capabilities to:

1. Support parallel execution using `concurrent.futures` executors (ThreadPoolExecutor, ProcessPoolExecutor, custom executors)
2. Enable hash-based storage for resumable workflows
3. Provide efficient executor usage by skipping already-computed work
4. Offer detailed execution statistics and progress tracking

## Architecture

### Core Components

#### 1. `GraphExecutor` Class

Main executor class that provides enhanced graph execution:

```python
from core.executor import GraphExecutor

executor = GraphExecutor(graph)
results = executor.run(
    executor=None,                    # Optional concurrent.futures.Executor
    store_path=None,                  # Path to storage directory
    global_store=None,                # Override individual node store settings
    verbose=False                     # Print progress information
)
```

**Key Features:**
- Automatic restoration of pre-computed node outputs from hash-based storage
- Resumable workflows - kill and resume without losing progress
- Efficient executor usage - only submits actual work, not no-ops
- Execution statistics tracking
- Drop-in replacement for `Graph.run()`

#### 2. `run_graph()` Convenience Function

Functional interface for quick graph execution:

```python
from core.executor import run_graph

# Sequential execution
results = run_graph(graph, verbose=True)

# Parallel execution
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=4) as executor:
    results = run_graph(graph, executor=executor)
```

#### 3. `execution_stats` Class

Container for execution statistics:

```python
stats = execution_stats()
stats.nodes_executed    # Number of nodes executed
stats.nodes_restored    # Number of nodes restored from storage
stats.nodes_total       # Total number of nodes
stats.execution_time    # Total execution time in seconds
```

## Execution Strategy

### Sequential Execution (Default)

When no executor is provided, nodes are executed sequentially following the topological order:

1. For each node:
   - Check if outputs exist in storage (if enabled)
   - If exists: restore outputs and skip execution
   - If not: execute node and store outputs (if enabled)
   - Propagate outputs to successor nodes

### Parallel Execution

When an executor is provided, nodes are executed in parallel within dependency levels:

1. Group nodes by execution level (using topological sort)
2. For each level:
   - Execute nodes that need to be run using the executor
   - Wait for completion and handle errors
   - Propagate outputs from all nodes at this level
3. Proceed to next level

**Key Insight:** Nodes at the same level have no dependencies on each other and can safely execute in parallel.

## Hash-Based Storage Integration

### Storage Logic

Each node can be marked for storage by:
- Setting `node.inputs.store.value = True` (individual node setting)
- Using `global_store=True` parameter (override all nodes)

When storage is enabled for a node:
1. Compute hash of node configuration (inputs, code, etc.)
2. Check if `<hash>.hdf5` exists in storage path
3. If exists: restore outputs instead of executing
4. If not: execute node and save outputs to `<hash>.hdf5`

### Storage Path

- Default: `pyiron_database.DATA_STORAGE` (if available)
- Custom: Specify via `store_path` parameter
- Automatic: Dynamically added to `pyiron_database` module if missing

### Benefits

- **Resumable workflows**: Interrupt long-running workflows and resume from where you left off
- **Faster iteration**: Skip already-computed parts when testing
- **Reproducibility**: Same inputs always produce same cached outputs
- **Debugging**: Focus on failing parts without re-running everything

## Usage Examples

### Example 1: Basic Sequential Execution

```python
from core import Graph, Node, Edge
from core.executor import run_graph

# Create simple graph
graph = Graph("simple_graph")
node1 = AddNode("node1", a=5, b=3)
node2 = AddNode("node2")

graph.add_node(node1)
graph.add_node(node2)
graph.add_edge(Edge("node1", "result", "node2", "a"))

# Execute
results = run_graph(graph, verbose=True)
```

### Example 2: Parallel Execution

```python
from concurrent.futures import ThreadPoolExecutor

# Create graph with parallel branches
graph = Graph("parallel_graph")
# ... add nodes ...

# Execute in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    results = run_graph(graph, executor=executor, verbose=True)
```

### Example 3: Hash-Based Storage

```python
# Enable storage for expensive nodes
expensive_node.inputs.store.value = True

# First run - executes and stores
results1 = run_graph(graph, verbose=True)

# Second run - restores from storage (much faster)
results2 = run_graph(graph, verbose=True)
assert results1 == results2
```

### Example 4: Resumable Workflow

```python
# Long-running workflow
workflow = Graph("workflow")
expensive_node = SlowNode("expensive", delay=10.0)
expensive_node.inputs.store.value = True
# ... rest of workflow ...

# Start execution (gets interrupted)
run_graph(workflow, verbose=True)

# Resume - automatically skips completed nodes
run_graph(workflow, verbose=True)
```

## Implementation Details

### Execution Level Calculation

Uses Kahn's algorithm to determine parallel execution levels:

```python
def _get_execution_levels(self):
    """
    Group nodes by dependency level for parallel execution.
    
    Returns a list of node lists, where nodes at index i can be
    executed in parallel (they have no dependencies on each other),
    but nodes at index i+1 depend on nodes at index i.
    """
    # Calculate in-degrees and assign levels
    # Group nodes by level
    # Return sorted list of levels
```

### Input/Output Propagation

Handles both regular data flow and node passing:

```python
def _propagate_outputs(self, node):
    """
    Propagate node outputs to successor inputs.
    
    Handles:
    - Regular port-to-port data flow
    - Node-to-node passing (edge.sourceHandle == "self")
    """
    # Iterate through outgoing edges
    # Copy output values to input ports
    # Handle special case of passing node objects
```

### Storage Integration

Lazy import and dynamic configuration:

```python
def _get_pyiron_database(self):
    """
    Import pyiron_database lazily with fallback.
    
    Automatically adds DATA_STORAGE if not present.
    """
    # Try direct import
    # Try fallback import path
    # Add DATA_STORAGE if missing
    # Return module or None
```

## Testing

Comprehensive test suite in `tests/unit/core/test_executor.py`:

- `[x] TestExecutionStats` - Statistics tracking
- `[x] TestGraphExecutor` - Basic executor functionality
- `[x] TestHashBasedStorage` - Storage and restoration
- `[x] TestRunGraphFunction` - Convenience function
- `[x] TestExecutionLevels` - Level calculation
- `[x] TestWiringAndPropagation` - Data flow
- `[x] TestErrorHandling` - Error scenarios

Run tests:
```bash
pytest tests/unit/core/test_executor.py -v
```

## Demo Notebook

Interactive demo in `notebooks/executor_demo.ipynb` with 7 examples:

1. Basic sequential execution
2. Parallel execution with ThreadPoolExecutor
3. Hash-based storage demonstration
4. Resumable workflow simulation
5. Execution statistics
6. Global store override
7. ProcessPoolExecutor for CPU-bound tasks

Run demo:
```bash
jupyter notebook notebooks/executor_demo.ipynb
```

## Best Practices

### When to Use Storage

- **Long-running computations**: Enable storage for expensive calculations
- **Iterative workflows**: Faster iteration when developing/testing
- **Reproducible results**: Same inputs always produce same cached outputs
- **Debugging**: Skip already-computed parts when fixing downstream errors

### Choosing Executor Type

- **ThreadPoolExecutor**: Good for I/O-bound tasks (network, disk, database). Works in both scripts and Jupyter notebooks.
- **ProcessPoolExecutor**: Good for CPU-bound tasks (numerical computations). **Important**: Requires node classes to be defined in importable Python modules (not in Jupyter notebooks) due to pickle serialization requirements.
- **Sequential (no executor)**: Simple tasks, when overhead isn't justified

### ProcessPoolExecutor Requirements

When using `ProcessPoolExecutor`:

1. **Define node classes in a separate Python module file** (not in a notebook or script's main scope)
2. **Make the module importable** - install it or add to PYTHONPATH
3. **Import nodes from the module** in your workflow script

Example structure:
```
my_workflow/
├── custom_nodes.py  # Define your custom Node classes here
└── main.py          # Import and use nodes from custom_nodes
```

```python
# custom_nodes.py
from core import Node

class MyNode(Node):
    def execute(self):
        # Your implementation
        pass

# main.py
from custom_nodes import MyNode
from concurrent.futures import ProcessPoolExecutor

graph = Graph()
graph.add_node(MyNode())  # This works with ProcessPoolExecutor

with ProcessPoolExecutor(max_workers=4) as executor:
    run_graph(graph, executor=executor)
```

**Why this limitation exists**: ProcessPoolExecutor uses multiprocessing, which requires pickling and unpickling objects between processes. Classes defined in Jupyter notebooks or at the top-level of a script are not importable by worker processes, causing `AttributeError: Can't get attribute 'X' on <module '__main__'>`.

### Performance Tips

- Enable storage only for expensive nodes
- Use appropriate executor based on task type (I/O vs CPU-bound)
- Monitor execution statistics to identify bottlenecks
- Consider graph structure for parallelization opportunities

### Storage Management

- Store paths default to `pyiron_database.DATA_STORAGE`
- Custom store paths can be specified via `store_path` parameter
- Storage files are named by node hash (deterministic)
- Storage files persist across Python sessions

## Limitations and Future Work

### Current Limitations

1. Requires `pyiron_database` for storage functionality (optional but recommended)
2. Parallel execution assumes nodes don't have side effects on shared resources
3. Storage path must be writeable
4. Node hash calculation may not capture all configuration changes

### Future Enhancements

1. Support for distributed executors (Dask, Ray)
2. Automatic storage path configuration
3. Incremental hash-based invalidation
4. Visual progress indicators
5. Storage cleanup utilities
6. More sophisticated parallelization strategies (e.g., dynamic scheduling)

## Backward Compatibility

The implementation maintains backward compatibility:

- `GraphExecutor.run()` returns results in same format as `Graph.run()`
- Works with existing `Graph` objects without modifications
- Optional features (storage, parallel execution) don't interfere with basic usage
- `run_graph()` is a drop-in replacement for `graph.run()`

## API Reference

### GraphExecutor

```python
class GraphExecutor:
    def __init__(self, graph: Graph)
    
    def run(
        self,
        db=None,
        executor=None,                          # concurrent.futures.Executor
        store_path: Optional[Union[str, Path]] = None,
        global_store: Optional[bool] = None,
        verbose: bool = False
    ) -> dict
```

### run_graph

```python
def run_graph(
    graph: Graph,
    db=None,
    executor=None,
    store_path: Optional[Union[str, Path]] = None,
    global_store: Optional[bool] = None,
    verbose: bool = False
) -> dict
```

### execution_stats

```python
class execution_stats:
    nodes_executed: int
    nodes_restored: int
    nodes_total: int
    execution_time: float
```

## Files

- **Implementation**: `pyiron_core/src/core/executor.py`
- **Tests**: `tests/unit/core/test_executor.py`
- **Demo**: `notebooks/executor_demo.ipynb`
- **Documentation**: `pyiron_core/EXECUTOR_IMPLEMENTATION.md`

## Summary

The executor module provides a robust, feature-rich implementation for graph execution with:

- ✅ Hash-based storage for automatic caching
- ✅ Resumable workflows that can be interrupted and resumed
- ✅ Parallel execution with concurrent.futures
- ✅ Progress tracking with detailed statistics
- ✅ Flexible API with both class-based and functional interfaces
- ✅ Backward compatibility with existing Graph objects

This implementation allows workflows to leverage modern Python concurrency primitives while maintaining the simplicity and reliability of the existing aiflow framework.