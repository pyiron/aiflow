# Executor API

Reference documentation for executors in the core module.

## Overview

Executors in PyIron AI Flow determine how workflows are executed. Different executor types support various use cases, from simple sequential execution to parallel processing and remote execution on HPC clusters.

## Core Executors

### GraphExecutor

The main executor for Graph objects with hash-based storage and parallel execution support.

**Key Features:**
- Automatic restoration of pre-computed node outputs
- Resumable workflows - kill and resume without losing progress
- Parallel execution within dependency levels
- Progress tracking and statistics

**Example:**
```python
from pyiron_core.executor import GraphExecutor

executor = GraphExecutor(graph)
results = executor.run(verbose=True)
```

### execution_stats

Container for execution statistics tracking.

**Properties:**
- `nodes_executed` - Number of nodes that were executed
- `nodes_restored` - Number of nodes restored from storage
- `nodes_total` - Total number of nodes in the workflow
- `execution_time` - Total execution time in seconds

### run_graph

Convenience function for graph execution with hash-based storage.

**Example:**
```python
from pyiron_core.executor import run_graph

results = run_graph(graph, verbose=True)
```

## Remote Executors

### RemoteGraphExecutor

Enables execution on remote machines or HPC clusters.

**Key Features:**
- Serializes entire graph to JSON to avoid pickling issues
- Submits to ProcessPoolExecutor for remote execution
- Restores results back to the graph

### SubgraphExecutor

Executor for subgraphs and grouped nodes.

## Executor Types

### Sequential Executor
The default executor that runs nodes sequentially in topological order.

### Parallel Executor
Executes independent nodes in parallel using thread or process pools.

### Remote Executor
Enables execution on remote machines or HPC clusters with database storage.

### Database Executor
Stores intermediate results in a database for persistence and checkpointing.

## Usage Examples

### Basic Sequential Execution

```python
from pyiron_core import Graph

graph = Graph("my_workflow")
# ... add nodes and edges ...
results = graph.run()  # Uses default sequential executor
```

### Parallel Execution with ThreadPoolExecutor

```python
from pyiron_core import Graph
from concurrent.futures import ThreadPoolExecutor

graph = Graph("my_workflow")
# ... add nodes and edges ...

with ThreadPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor)
```

### Parallel Execution with GraphExecutor

```python
from pyiron_core.executor import GraphExecutor
from concurrent.futures import ThreadPoolExecutor

graph = Graph("my_workflow")
# ... add nodes and edges ...

with ThreadPoolExecutor(max_workers=4) as executor:
    results = GraphExecutor(graph).run(executor=executor, verbose=True)
```

### Resume Workflow with Hash-Based Storage

```python
from pyiron_core.executor import GraphExecutor

# First run - executes all nodes
results = GraphExecutor(graph).run(verbose=True)

# Resume - automatically skips completed nodes
results = GraphExecutor(graph).run(verbose=True)
```

### Remote Execution

```python
from pyiron_core import Graph
from pyiron_core.executor import RemoteGraphExecutor

graph = Graph("remote_workflow")
# ... add nodes and edges ...

executor = RemoteGraphExecutor(max_workers=4)
results = graph.run(executor=executor)
```

## See Also

- [Core API](core.md) - Core classes and Graph API
- [Execution: Executors](../execution/executors.md) - Detailed execution strategies
- [Execution: Remote Execution](../execution/remote-execution.md) - Remote execution guide
