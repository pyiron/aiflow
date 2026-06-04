# Executors

PyIron AI Flow provides multiple execution strategies for running workflows, from simple sequential execution to distributed computing on HPC clusters.

## Overview

Executors control how workflows are executed, offering different trade-offs between simplicity, performance, and scalability:

| Executor | Use Case | Complexity | Scalability |
|----------|----------|------------|-------------|
| Sequential | Simple workflows, debugging | Low | Limited to single machine |
| ThreadPool | I/O-bound tasks, lightweight parallel | Medium | Limited to single machine |
| ProcessPool | CPU-bound tasks, heavy computation | Medium | Limited to single machine |
| SubgraphExecutor | Remote execution, HPC, distributed | High | Unlimited (cluster scale) |

## Sequential Execution

The default execution mode where nodes run one at a time in topological order.

### Characteristics

- **Simple**: No configuration needed
- **Predictable**: Easy to debug
- **Single-threaded**: No parallel execution
- **Deterministic**: Same order every time

### Usage

```python
from pyiron_core import Graph, Node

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
from pyiron_core import Graph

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
from pyiron_core import Graph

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
from pyiron_core import Node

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

## SubgraphExecutor (Remote Execution)

Execute workflows on remote machines and HPC clusters using executorlib backends.

### Characteristics

- **Remote execution**: Run on different machines
- **JSON serialization**: No pickling issues
- **HPC integration**: Compatible with SLURM, PBS, and other schedulers
- **Queue-based**: Built-in job management
- **Distributed**: Scale to multiple machines

### Supported Backends

| Backend | Description | Use Case |
|---------|-------------|----------|
| `database` | Database-backed queue | Multi-machine execution |
| `filesystem` | File-based queue | NFS/shared storage |
| `singlenode` | Local execution for testing | Development and testing |
| `hsqs` | HPC Simple Queue System | SLURM/PBS HPC clusters |
| `workqueue` | Work Queue system | Distributed computing |

### Usage

```python
from pyiron_nodes.executors import SubgraphExecutorNode
from pyiron_core import Workflow

workflow = Workflow("remote_workflow")

workflow.executor = SubgraphExecutorNode(
    executor_type="database",
    working_directory="./temp_executor",
    data_directory="./results"
)

# ... add workflow nodes ...

results = workflow.run()
```

### When to Use

- HPC cluster execution with SLURM/PBS
- Multi-machine distributed computing
- When ProcessPoolExecutor is insufficient
- Need for queue-based job management
- Submit from laptop, execute on cluster

### Starting Workers

**Database Worker:**
```bash
pyiron-worker --executor-type database \
              --data-dir /shared/results \
              --working-dir /tmp/workflow
```

**HPC Worker (SLURM):**
```bash
#!/bin/bash
#SBATCH -J pyiron_worker
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --partition=compute

module load python/3.9
pyiron-worker --executor-type hsqs \
              --data-dir /shared/workflows
```

### Detailed Configuration

See [Remote Execution](remote-execution.md) for comprehensive documentation.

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
from pyiron_core.executor import GraphExecutor

executor = GraphExecutor(graph)
levels = executor._get_execution_levels()
```

Returns a list where each element is a list of nodes that can run in parallel.

## Hash-Based Storage

Enable automatic caching for resumable workflows:

```python
from pyiron_core.executor import run_graph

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

See [Storage Management](../user-guide/storage-management.md) for details.

## Execution Statistics

Track execution metrics:

```python
from pyiron_core.executor import GraphExecutor, execution_stats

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
    B -->|Yes| C[SubgraphExecutor]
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
| HPC cluster execution | SubgraphExecutor (hsqs) |
| Multi-machine distributed | SubgraphExecutor (database/filesystem) |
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

### Remote Execution Issues

**Error: `FileNotFoundError for results`**
- **Solution**: Ensure `data_directory` is shared and accessible on all workers

**Error: Job hangs or timeout**
- **Solution**: Check worker status and queue, ensure workers are running

### Storage Issues

**Error: Storage path not writable**
- **Solution**: Ensure directory exists and has write permissions

## See Also

- [Local Execution](local-execution.md) - Detailed local execution guide
- [Remote Execution](remote-execution.md) - Comprehensive remote execution documentation
- [HPC Integration](hpc-integration.md) - HPC-specific best practices

---

**Ready to execute workflows?** → [Local Execution](local-execution.md)