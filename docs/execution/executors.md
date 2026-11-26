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
from aiflow.core import Workflow, as_function_node


@as_function_node("result")
def add(a: float, b: float):
    return a + b


wf = Workflow("my_workflow")
wf.first = add(a=1, b=2)
wf.second = add(a=wf.first, b=10)

# Sequential execution (default)
results = wf.run()
print(results["second"]["result"])  # 13.0: {node label: {output port: value}}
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

```{.python continuation}
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = wf.run(executor=executor)
```

The run goes level by level (see [Execution Levels](#execution-levels-and-parallelism)):
the nodes of a level that have no stored result are submitted to the
executor together, and the next level starts when all of them are back.
Everything else is as in a sequential run: the same returned dict, the same
stored results, the same statuses, and Stop takes effect between levels.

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
- **Requires pickling**: Each node is pickled to send it to a worker process

### Usage

```{.python continuation}
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":  # required where worker processes are spawned
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = wf.run(executor=executor)
```

Each node is pickled to its worker, and its outputs come back as the return
value of its run.  A node that itself runs other nodes (a group, a `Map`)
looks up and stores its inner results through the run's storage only when it
runs in the same process, as under a `ThreadPoolExecutor`.

### When to Use

- CPU-bound tasks (numerical computations, simulations)
- When you want to use multiple CPU cores
- When tasks are independent and isolated

## Cluster Execution (SLURM / Flux)

`SlurmExecutor` and `FluxClusterExecutor` from `aiflow.core.stdlib.executors`
submit each node wired to them as a job on the cluster, through executorlib.

```{.python notest}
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

## Hash-Based Storage

Every node has a reserved `store` input.  Set it to `True` and the node's
outputs are saved under a hash of the node and its inputs; a later run with the
same hash restores them instead of running the node again:

```python
from aiflow.core import FileStore, Workflow, as_function_node


@as_function_node
def expensive(x: float):
    result = x**2
    return result


for _ in range(2):  # the second run restores the result
    wf = Workflow("cached", store=FileStore("storage"))
    wf.square = expensive(x=3.0, store=True)
    wf.run()
    print(wf.square.outputs.result.value)  # 9.0
```

`wf.run(store_all=True)` stores every node's outputs, as if each had
`store=True`.

A run looks results up in, and stores them into, the first of:

1. the store given to the run, `wf.run(store=...)`
2. the store given to the workflow, `Workflow(name, store=...)`
3. for the subgraph of a GroupNode, the store of the run it is part of
4. `FileStore()`: the `data` entry of the section `core` in
   `~/.pyiron_aiflow_config.json` (`<root>/.storage` by default, with `root`
   defaulting to `~/pyiron_core_data`), read each time a result is stored or
   looked up

A `FileStore(path)` keeps each result in `<path>/<hash>.hdf5`; `path` may be a
`str` or a `pathlib.Path`, and `~` is expanded.  A
`PostgreSQLInstanceDatabase` is a store too: it keeps the files in its own
`storage_path` and records each node in its table; see
[PostgreSQL tables](../database/multiple-tables.md).

### Benefits

- **Resumable**: Interrupt and resume without losing progress
- **Faster iteration**: Skip already-computed parts
- **Reproducible**: Same inputs always produce same cached outputs
- **Debugging**: Focus on failing parts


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

## Troubleshooting

### Storage Issues

**Error: Storage path not writable**
- **Solution**: Ensure directory exists and has write permissions
