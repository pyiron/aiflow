# Examples Overview

This section showcases various examples demonstrating PyIron AI Flow capabilities. From simple workflows to complex distributed computing scenarios, these examples will help you understand and apply the system effectively.

## Example Categories

### Getting Started Examples

**[Quick Start Example](../quick-start.md)**
- Basic workflow creation
- Node connections
- Simple execution

### Notebooks

The notebooks are in [`docs/notebooks`](https://github.com/pyiron/aiflow/tree/main/docs/notebooks).

**[Basic Graph Demo](https://github.com/pyiron/aiflow/blob/main/docs/notebooks/graph_demo.ipynb)**
- Creating graphs
- Adding nodes and edges
- Basic execution
- Accessing results

**[Grouping Demo](https://github.com/pyiron/aiflow/blob/main/docs/notebooks/grouping_ungrouping_demo.ipynb)**
- Node grouping
- Expanding and collapsing groups
- Nested grouping
- Managing grouped workflows

**[Functional Approach](https://github.com/pyiron/aiflow/blob/main/docs/notebooks/functional_approach.ipynb)**
- Passing a node as an input to another node
- `pull()` vs `run()`
- Sweeps, branches and convergence loops with `Map`, `Branch` and `WhileLoop`
- Writing your own higher-order nodes

## Running the Examples

### Prerequisites

Ensure you have installed PyIron AI Flow:

```bash
pip install ".[all]"
```

### Running Notebooks

**Using Jupyter:**
```bash
jupyter notebook docs/notebooks/
```

**Using JupyterLab:**
```bash
jupyter lab docs/notebooks/
```

## Example Workflows by Use Case

The examples below define their nodes on the page.  In practice, nodes come
from a node library you have installed and from aiflow's standard library,
`aiflow.core.stdlib`.

### Materials Science

```python
# Lattice constant → volume → energy, with a toy energy model
from aiflow.core import Workflow, as_function_node


@as_function_node
def CubicVolume(lattice_constant: float = 4.05):
    volume = lattice_constant**3
    return volume


@as_function_node
def ToyEnergy(volume: float, equilibrium_volume: float = 66.4, stiffness: float = 0.01):
    energy = stiffness * (volume - equilibrium_volume) ** 2
    return energy


@as_function_node
def IsStable(energy: float, tolerance: float = 0.1):
    stable = energy < tolerance
    return stable


workflow = Workflow("materials_screening")
workflow.volume = CubicVolume(lattice_constant=4.05)
workflow.energy = ToyEnergy(volume=workflow.volume)
workflow.analysis = IsStable(energy=workflow.energy)

workflow.run()
print(workflow.analysis.outputs.stable.value)
```

### Data Processing

```python
# Load → process → save, with the file nodes of aiflow's standard library
import json

from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.files import ReadJSON, WriteJSON

with open("data.json", "w") as f:
    json.dump({"values": [3.0, 1.0, 2.0]}, f)


@as_function_node
def Summarize(data: dict):
    summary = {"count": len(data["values"]), "max": max(data["values"])}
    return summary


workflow = Workflow("data_pipeline")
workflow.load = ReadJSON(path="data.json")
workflow.process = Summarize(data=workflow.load)
workflow.save = WriteJSON(data=workflow.process, path="results.json")

workflow.run()
```

### Parameter Studies

```python
# Parameter sweep: run a template node once per value with Map
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Map


@as_function_node
def Scale(base_value: float = 10.0, factor: float = 1.0):
    result = base_value * factor
    return result


workflow = Workflow("parameter_sweep")
workflow.scale_template = Scale(base_value=10.0)
workflow.sweep = Map(
    node=workflow.scale_template,
    input_label="factor",
    values=[1.0, 2.0, 3.0, 4.0, 5.0],
)

workflow.run()
print(workflow.sweep.outputs.results.value)  # [10.0, 20.0, 30.0, 40.0, 50.0]
```

### Parallel Execution

```{.python continuation}
# The same sweep, with its iterations run on a thread pool
from aiflow.core.stdlib.executors import ThreadPoolExecutor

workflow = Workflow("parallel_processing")
workflow.scale_template = Scale(base_value=10.0)
workflow.pool = ThreadPoolExecutor(max_workers=4)
workflow.sweep = Map(
    node=workflow.scale_template,
    input_label="factor",
    values=[1.0, 2.0, 3.0, 4.0],
    executor=workflow.pool,
)

workflow.run()
```

## Project-Based Examples

### Example 1: Structure Optimization

```mermaid
graph TD
    A[Structure Input] --> B[Geometry Optimization]
    B --> C[Energy Calculation]
    C --> D[Convergence Check]
    D -->|Not converged| B
    D -->|Converged| E[Band Structure]
    E --> F[DOS Calculation]
    F --> G[Results Analysis]
```

### Example 2: High-Throughput Screening

```mermaid
graph LR
    A[Materials Database] --> B[Generate Structures]
    B --> C[Parallel Calculations]
    C --> D{Energy Filter}
    D -->|Pass| E[Property Calculation]
    D -->|Fail| F[Discard]
    E --> G[Ranking]
    G --> H[Best Candidates]
```

### Example 3: Machine Learning Workflow

```mermaid
graph TD
    A[Raw Data] --> B[Preprocessing]
    B --> C[Feature Extraction]
    C --> D[Train/Test Split]
    D --> E[Model Training]
    E --> F[Validation]
    F --> G[Hyperparameter Tuning]
    G --> H[Final Model]
```

## Contributing Examples

We welcome contributions! If you have an example you'd like to share:

1. Create a new notebook or Python script
2. Add clear documentation and comments
3. Include expected outputs
4. Submit a pull request

## Getting Help with Examples

If you encounter issues running examples:

1. Check your installation
2. Verify all dependencies are installed
3. Review the [Troubleshooting](../getting-started.md#troubleshooting) guide
4. Ask questions on [GitHub Issues](https://github.com/pyiron/aiflow/issues)

## Next Steps

- **[API Reference](../reference/aiflow/core/index.md)** - Complete API documentation