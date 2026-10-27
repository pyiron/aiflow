# Executors

PyIron AI Flow provides multiple execution strategies for running workflows, from simple sequential execution to distributed computing on HPC clusters.

## Overview

Executors control how workflows are executed, offering different trade-offs between simplicity, performance, and scalability:

| Executor | Use Case | Complexity | Scalability |
|----------|----------|------------|-------------|
| Sequential | Simple workflows, debugging | Low | Limited to single machine |
| ThreadPool | I/O-bound tasks, lightweight parallel | Medium | Limited to single machine |
| ProcessPool | CPU-bound tasks, heavy computation | Medium | Limited to single machine |
| SlurmExecutor / FluxClusterExecutor | HPC cluster jobs | High | Cluster scale |

## Sequential Execution

The default execution mode where nodes run one at a time in topological order.

### Characteristics

- **Simple**: No configuration needed
- **Predictable**: Easy to debug
- **Single-threaded**: No parallel execution
- **Deterministic**: Same order every time

### Usage

```python
from aiflow.core import Graph, Node

graph = Graph("my_workflow")
# ... add nodes and edges ...

# Sequential execution (default)
results = graph.run()
```

### When to Use

- Simple workflows with few nodes
- Debugging and development
- When nodes have side effects that require order
- When dependencies are complex

## Parallel Execution (ThreadPoolExecutor)

Execute independent nodes in parallel using threads. Best for I/O-bound tasks.

### Characteristics

- **Multi-threaded**: Executes multiple nodes simultaneously
- **I/O-optimal**: Great for network, disk, database operations
- **Jupyter-compatible**: Works in notebooks without issues
- **Shared memory**: All threads access same memory space

### Usage

```python
from concurrent.futures import ThreadPoolExecutor
from aiflow.core import Graph

graph = Graph("parallel_workflow")
# ... add nodes ...

with ThreadPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor, verbose=True)
```

### When to Use

- I/O-bound tasks (network requests, file operations)
- When many nodes can run independently
- In Jupyter notebooks
- When memory overhead is acceptable

### Limitations

- Limited by Python's Global Interpreter Lock (GIL)
- Not suitable for CPU-intensive tasks
- Shared memory can cause race conditions (rare in workflows)

## Parallel Execution (ProcessPoolExecutor)

Execute independent nodes in parallel using processes. Best for CPU-bound tasks.

### Characteristics

- **Multi-process**: True parallelism across CPU cores
- **CPU-optimal**: Great for numerical computations
- **Isolated memory**: Each process has its own memory space
- **Requires pickling**: Nodes must be importable modules

### Usage

```python
from concurrent.futures import ProcessPoolExecutor
from aiflow.core import Graph

graph = Graph("cpu_intensive_workflow")
# ... add nodes ...

with ProcessPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor, verbose=True)
```

### When to Use

- CPU-bound tasks (numerical computations, simulations)
- When you want to use multiple CPU cores
- When tasks are independent and isolated

### Requirements

**Important**: Nodes must be defined in importable Python modules, not in Jupyter notebooks or script main scope.

**Correct structure:**
```
my_workflow/
├── custom_nodes.py  # Define Node classes here
└── main.py          # Import from custom_nodes
```

```python
# custom_nodes.py
from aiflow.core import Node

class MyNode(Node):
    def execute(self):
        # Your computation
        pass

# main.py
from custom_nodes import MyNode
from concurrent.futures import ProcessPoolExecutor

graph = Graph()
graph.add_node(MyNode())
```

**Incorrect (will fail):**
```python
# Defining Node class in Jupyter or __main__
class MyNode(Node):  # This won't work with ProcessPoolExecutor
    def execute(self):
        pass
```

## Cluster Execution (SLURM / Flux)

`SlurmExecutor` and `FluxClusterExecutor` from `aiflow.core.stdlib.executors`
submit each node wired to them as a job on the cluster, through executorlib.

```python
from aiflow.core.stdlib.executors import SlurmExecutor

wf.slurm = SlurmExecutor(partition="normal", run_time_max=3600)
wf.calc = MyCalculation(x=wf.a, executor=wf.slurm)
wf.run()
```

- `pysqa_config_directory` points to the site's pysqa queue configuration;
  `partition` then names one of its queues.
- With `non_modal=True` the run submits the jobs and ends without waiting.
  A later run, or the Database panel, collects the results by node hash.
- Stop cancels the jobs (`scancel` via pysqa): every job in the executor's
  `cache_directory`, not only the stopped node's.

## Execution Levels and Parallelism

PyIron AI Flow automatically determines execution levels for parallel execution:

```mermaid
graph TD
    A[Level 0] --> B[Level 1]
    A --> C[Level 1]
    A --> D[Level 1]
    B --> E[Level 2]
    C --> E[Level 2]
    D --> F[Level 2]
    
    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#fff4e1
    style D fill:#fff4e1
    style E fill:#ffe1f5
    style F fill:#ffe1f5
```

**Level 0**: Independent nodes (run in parallel)  
**Level 1**: Nodes depending on Level 0 (run in parallel)  
**Level 2**: Nodes depending on Level 1 (run in parallel)

### Accessing Execution Levels

```python
from aiflow.core.executor import GraphExecutor

executor = GraphExecutor(graph)
levels = executor._get_execution_levels()
```

Returns a list where each element is a list of nodes that can run in parallel.

## Hash-Based Storage

Enable automatic caching for resumable workflows:

```python
from aiflow.core.executor import run_graph

# Enable storage for expensive nodes
expensive_node.inputs.store.value = True

# First run - executes and stores
results1 = run_graph(graph, verbose=True)

# Second run - restores from storage
results2 = run_graph(graph, verbose=True)
```

### Benefits

- **Resumable**: Interrupt and resume without losing progress
- **Faster iteration**: Skip already-computed parts
- **Reproducible**: Same inputs always produce same cached outputs
- **Debugging**: Focus on failing parts


## Execution Statistics

Track execution metrics:

```python
from aiflow.core.executor import GraphExecutor, execution_stats

executor = GraphExecutor(graph)
results = executor.run(verbose=True)

stats = executor.stats
print(f"Nodes executed: {stats.nodes_executed}")
print(f"Nodes restored: {stats.nodes_restored}")
print(f"Execution time: {stats.execution_time:.2f}s")
print(f"Total nodes: {stats.nodes_total}")
```

## Choosing the Right Executor

### Decision Tree

```mermaid
graph TD
    A[Need to execute workflow] --> B{Need remote/HPC?}
    B -->|Yes| C[SlurmExecutor / FluxClusterExecutor]
    B -->|No| D{CPU or I/O bound?}
    D -->|I/O bound| E[ThreadPoolExecutor]
    D -->|CPU bound| F{Many CPU-intensive nodes?}
    F -->|Yes| G[ProcessPoolExecutor]
    F -->|No| H[Sequential]
    
    style C fill:#ffe1e1
    style E fill:#e1ffe1
    style G fill:#ffe1e1
    style H fill:#e1f5ff
```

### Quick Reference

| Scenario | Recommended Executor |
|----------|---------------------|
| Simple workflow, debugging | Sequential |
| Network/file operations, database queries | ThreadPoolExecutor |
| Heavy numerical computations | ProcessPoolExecutor |
| HPC cluster execution | SlurmExecutor or FluxClusterExecutor |
| Jupyter notebook development | Sequential or ThreadPoolExecutor |

## Performance Tips

1. **Enable storage** for expensive, repeated computations
2. **Use appropriate executor** based on task type (I/O vs CPU)
3. **Monitor statistics** to identify bottlenecks
4. **Optimize graph structure** for parallelization opportunities
5. **Tune worker pools** to match available resources

## Troubleshooting

### ProcessPoolExecutor Issues

**Error: `AttributeError: Can't get attribute 'X'`**
- **Solution**: Define Node classes in importable modules, not in notebooks

### Storage Issues

**Error: Storage path not writable**
- **Solution**: Ensure directory exists and has write permissions
