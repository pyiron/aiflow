# Remote Execution for Workflows

## Overview

The `SubgraphExecutor` enables true remote execution of workflow subgraphs, overcoming the pickling limitations of `ProcessPoolExecutor`. By serializing subgraphs as JSON and submitting them to executorlib backends, you can:

- Execute workflows on remote machines and HPC clusters
- Use queue-based job management (database, filesystem, HPC schedulers)
- Achieve true distributed computing without pickling issues
- Submit from a laptop, execute on a cluster

## Key Advantages

✅ **No pickling of nodes or closures** - Only JSON serialization
✅ **HPC integration** - Compatible with SLURM, PBS, and other schedulers
✅ **Multi-machine execution** - Submit from anywhere, execute anywhere
✅ **Queue-based job management** - Built-in queuing and scheduling
✅ **Fault tolerance** - Automatic retry and error handling
✅ **Backward compatible** - Existing workflows work unchanged

## Architecture

```
Local Machine                          Remote Workers
      │                                        │
      │ 1. Serialize subgraph                  │
      │    (Graph → JSON)                      │
      ├───────────────────────────────────────>│
      │                                        │
      │ 2. Submit to queue                     │
      │    (executorlib backend)               │
      ├───────────────────────────────────────>│
      │                                        │
      │                            3. Poll queue
      │                            4. Deserialize (JSON → Graph)
      │                            5. Execute nodes
      │                            6. Serialize results
      │                                        │
      │ 7. Retrieve results                     │
      │<───────────────────────────────────────┤
```

## Quick Start

### 1. Database Backend (Multi-Machine)

```python
from pyiron_nodes.executors import SubgraphExecutorNode

# Create workflow with remote executor
wf = Workflow("my_workflow")
wf.executor = SubgraphExecutorNode(
    executor_type="database",
    working_directory="./temp_executor",
    data_directory="./temp_results"
)

# Add workflow nodes...
wf.input = ...
wf.process = ...
wf.output = ...

# Execute - jobs submitted to database queue
results = wf.run()
```

### 2. HPC Queue (SLURM)

```python
# Configure for HPC
wf.executor = SubgraphExecutorNode(
    executor_type="hsqs",  # HPC Simple Queue System
    working_directory="/scratch/$USER/workflows",
    data_directory="/shared/storage/workflows"
)
```

On HPC nodes, start workers in a SLURM job:

```bash
#!/bin/bash
#SBATCH -J pyiron_worker
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --partition=compute
#SBATCH --time=24:00:00

module load python/3.9
pyiron-worker --executor-type hsqs \
              --data-dir /shared/storage/workflows \
              --working-dir /scratch/$USER/workflows
```

### 3. File System Queue (NFS)

```python
wf.executor = SubgraphExecutorNode(
    executor_type="filesystem",
    data_directory="/nfs/shared/workflows"
)
```

## Supported Backends

| Backend | Use Case | Description |
|---------|----------|-------------|
| `database` | Multi-machine | Database-backed queue, shared across machines |
| `filesystem` | NFS/shared storage | File-based queue on shared filesystem |
| `singlenode` | Testing/Local | Local execution for testing and development |
| `hsqs` | HPC clusters | HPC Simple Queue System (SLURM/PBS integration) |
| `workqueue` | Distributed computing | Work Queue system for distributed execution |

## Detailed Configuration

### SubgraphExecutor Reference

```python
SubgraphExecutor(
    executor_type: str = "database",
    working_directory: str = None,  # Defaults to paths.WORKING_DIRECTORY
    data_directory: str = None,    # Defaults to paths.DATA_STORAGE
    **kwargs  # Backend-specific config
)
```

**Parameters:**

- `executor_type`: Backend type (see supported backends above)
- `working_directory`: Temporary storage for graph files
- `data_directory`: Permanent storage for results (must be shared across machines)
- `**kwargs`: Backend-specific configuration (database credentials, queue names, etc.)

### SubgraphExecutorNode Reference

```python
from pyiron_nodes.executors import SubgraphExecutorNode

wf.executor = SubgraphExecutorNode(
    executor_type="database",
    working_directory="./temp",
    data_directory="./results"
)
```

Equivalent to creating a SubgraphExecutor directly:

```python
from aiflow.core.subgraph_executor import SubgraphExecutor

executor = SubgraphExecutor(
    executor_type="database",
    working_directory="./temp",
    data_directory="./results"
)
```

## How It Works

### 1. Subgraph Extraction

When a workflow contains nodes marked for remote execution, the executor:

1. Identifies target nodes and their dependencies
2. Extracts minimal subgraph containing only required nodes
3. Serializes subgraph to JSON using `Graph.__getstate__()`

### 2. Job Submission

The serialized graph is submitted to executorlib:

```python
job_id = executor.submit_subgraph(
    graph=full_graph,
    target_nodes=["expensive_calc_1", "expensive_calc_2"],
    inputs={"node_with_deps": {"port": value}}
)
```

### 3. Remote Execution

Workers poll the queue and:

1. Deserialize graph using `Graph.__setstate__()`
2. Execute nodes in topological order
3. Collect and serialize results
4. Return to queue

### 4. Result Retrieval

```python
results = executor.get_subgraph_results(job_id)
```

Results contain:
```python
{
    'status': 'completed',
    'nodes': {'node1': 'node1', ...},
    'outputs': {
        'node1': {'port1': value1, 'port2': value2, ...},
        'node2': {'port1': value1, ...},
        ...
    }
}
```

## Comparison: Before and After

### Before (ProcessPoolExecutor limitation)

❌ Nodes not picklable - ProcessPool unusable  
❌ No HPC integration  
❌ Limited to single machine  
❌ Closures cause serialization failures  

### After (SubgraphExecutor solution)

✅ Nodes serialize as JSON - no pickling issues  
✅ HPC integration via executorlib (SLURM, PBS)  
✅ Distributed execution across machines  
✅ Subgraph-based - closures resolved on worker  
✅ Queue-based job management  
✅ Backward compatible with existing workflows  

## Use Cases

### High-Throughput Screening

```python
# Submit 100 structure optimizations from laptop
wf = Workflow("screening")
wf.executor = SubgraphExecutorNode(executor_type="database")

for i, structure in enumerate(structures):
    wf[f"calc_{i}"] = Optimizer(structure=structure)

results = wf.run()  # Distributed across cluster workers
```

### Large-Scale Ab Initio Calculations

```python
# DFT calculations on HPC cluster
wf.executor = SubgraphExecutorNode(
    executor_type="hsqs",
    data_directory="/shared/dft_results"
)

wf.scf = SCFCalculation(cutoff=500, kpoints=[8,8,8])
wf.relax = Relaxation(...)
wf.phonons = PhononCalculation(...)

results = wf.run()  # Each node as separate HPC job
```

### Parameter Studies

```python
# Parameter sweep distributed across machines
wf.executor = SubgraphExecutorNode(executor_type="filesystem")

for temp in temperatures:
    for pressure in pressures:
        wf[f"calc_{temp}_{pressure}"] = MDRun(
            temperature=temp,
            pressure=pressure
        )
```

## Installation Requirements

### Core Dependencies

```bash
pip install aiflow pyiron-core pyiron-nodes   # pyiron-core: the temporary core alias
```

### Optional Dependencies

```bash
# For database backend
pip install sqlalchemy

# For HPC queue system
pip install hsqs

# For Work Queue
pip install work_queue
```

## Starting Workers

### Database Workers

```bash
pyiron-worker --executor-type database \
              --data-dir /shared/results \
              --working-dir /tmp/workflow
```

### HPC Workers (SLURM)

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

### File System Workers

```bash
# Machine 1
pyiron-worker --executor-type filesystem \
              --data-dir /nfs/shared/workflows

# Machine 2
pyiron-worker --executor-type filesystem \
              --data-dir /nfs/shared/workflows
```

## Troubleshooting

### Issue: Job hangs or timeout

**Solution:** Check worker status and queue

```python
from executorlib import Executor
executor = Executor(executor_type="database")
queue_status = executor.queue_status()
print(queue_status)
```

### Issue: FileNotFoundError for results

**Solution:** Ensure `data_directory` is shared and accessible

```python
# Check data directory is accessible
from pathlib import Path
assert Path("/shared/storage").exists()
assert Path("/shared/storage").is_dir()
```

### Issue: Import errors on remote machines

**Solution:** Ensure node library available on all workers

```bash
# On worker machines
pip install aiflow pyiron-core pyiron-nodes   # pyiron-core: the temporary core alias
export PYTHONPATH=/path/to/pyiron:$PYTHONPATH
```

### Issue: Serialization errors

**Solution:** Check numpy arrays and custom objects

```python
# Results must be JSON-serializable
# numpy arrays: converted to lists automatically
# custom objects: implement __dict__ or use to_dict()
```

## Performance Tips

1. **Minimize subgraph size**: Only submit dependencies needed by remote nodes
2. **Use shared storage**: NFS or object storage for faster data access
3. **Batch similar jobs**: Group similar calculations to reduce overhead
4. **Tune worker pools**: Match workers to available resources
5. **Enable storage**: Use `store=True` for repeated calculations

## Future Enhancements

1. **Automatic node-level routing**: Mark nodes with `remote_execute=True`
2. **Distributed monitoring**: Real-time progress tracking across workers
3. **Resource-aware scheduling**: Match jobs to available resources
4. **Checkpointing**: Support for long-running calculations
5. **Priority queues**: Urgent jobs get processed first

## References

- executorlib documentation: https://executorlib.readthedocs.io
- Graph serialization: `src/aiflow/core/graph.py`
- Remote worker script: `src/aiflow/core/subgraph_executor.py`
- Example notebook: `notebooks/atomistic_executor_demo.ipynb`

## Contributing

To extend remote execution capabilities:

1. Add new backend to `SubgraphExecutor`
2. Update `SubgraphExecutorNode` documentation
3. Add test cases in `tests/unit/core/test_subgraph_executor.py`
4. Update this README with examples

## License

Part of pyiron ecosystem. See project LICENSE file.