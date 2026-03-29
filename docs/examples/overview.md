# Examples Overview

This section showcases various examples demonstrating PyIron AI Flow capabilities. From simple workflows to complex distributed computing scenarios, these examples will help you understand and apply the system effectively.

## Example Categories

### Getting Started Examples

**[Quick Start Example](../quick-start.md)**
- Basic workflow creation
- Node connections
- Simple execution

### Core Functionality

**[Basic Graph Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/graph_demo.ipynb)**
- Creating graphs
- Adding nodes and edges
- Basic execution
- Accessing results

**[Executor Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/executor_demo.ipynb)**
- Sequential execution
- Parallel execution with ThreadPoolExecutor
- ProcessPoolExecutor for CPU-bound tasks
- Hash-based storage demonstration
- Execution statistics
- Resumable workflows

**[Grouping Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/grouping_ungrouping_demo.ipynb)**
- Node grouping
- Expanding and collapsing groups
- Nested grouping
- Managing grouped workflows

### Advanced Features

**[Node Store Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/nodestore_demo.ipynb)**
- Using the node store
- Saving and loading nodes
- Node serialization

**[Atomistic Executor Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/atomistic_executor_demo.ipynb)**
- Atomistic simulation workflows
- Remote execution for atomistic calculations
- HPC integration examples
- ProcessPoolExecutor usage
- SubgraphExecutor for distributed computing

### GUI and Visualization

**[PyIron Flow Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/pyiron_flow.ipynb)**
- Using the visual workflow editor
- Interactive graph manipulation
- GUI features and controls

**[AI Flow Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/aiflow_demo.ipynb)**
- AI-powered workflow generation
- LLM integration
- Dynamic node creation

## Running the Examples

### Prerequisites

Ensure you have installed PyIron AI Flow:

```bash
pip install ./pyiron_core ./pyiron_nodes ./pyiron_database ./pyironflow
```

### Running Notebooks

**Using Jupyter:**
```bash
jupyter notebook notebooks/
```

**Using JupyterLab:**
```bash
jupyter lab notebooks/
```

### Running Python Scripts

Some examples may be available as standalone Python scripts:

```bash
python examples/basic_workflow.py
```

## Example Workflows by Use Case

### Materials Science

```python
# High-throughput screening workflow
from pyiron_nodes.atomistic import StructureGenerator, EnergyCalculation, Analyzer

workflow = Graph("materials_screening")

workflow.add_node(StructureGenerator("gen_struct"))
workflow.add_node(EnergyCalculation("calc_energy"))
workflow.add_node(Analyzer("analyze"))

workflow.add_edge(Edge("gen_struct", "structure", "calc_energy", "structure"))
workflow.add_edge(Edge("calc_energy", "energy", "analyze", "energy"))

results = workflow.run()
```

### Data Processing

```python
# Data processing pipeline
from pyiron_nodes.dataframe import LoadData, ProcessData, SaveData

workflow = Graph("data_pipeline")

workflow.add_node(LoadData("load", filepath="data.csv"))
workflow.add_node(ProcessData("process"))
workflow.add_node(SaveData("save", filepath="results.csv"))

workflow.add_edge(Edge("load", "data", "process", "data"))
workflow.add_edge(Edge("process", "processed", "save", "data"))

results = workflow.run()
```

### Parameter Studies

```python
# Parameter sweep
from pyiron_nodes.math import Multiply

workflow = Graph("parameter_sweep")

# Create nodes for different parameter values
for i, factor in enumerate([1, 2, 3, 4, 5]):
    node = Multiply(f"mult_{i}", factor=factor, base_value=10)
    workflow.add_node(node)

results = workflow.run()
```

### Parallel Execution

```python
# Parallel data processing
from concurrent.futures import ThreadPoolExecutor
from pyiron_nodes.dataframe import ProcessData

workflow = Graph("parallel_processing")

# Add independent processing nodes
for i in range(4):
    workflow.add_node(ProcessData(f"process_{i}", data_partition=i))

# Execute in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    results = workflow.run(executor=executor)
```

## Example Patterns

### Pattern 1: Conditional Execution

```python
class ConditionalNode(Node):
    def execute(self):
        if self.inputs.condition.value:
            self.outputs.result.value = self.inputs.if_true.value
        else:
            self.outputs.result.value = self.inputs.if_false.value
```

### Pattern 2: Iteration

```python
class IterationNode(Node):
    def execute(self):
        results = []
        for item in self.inputs.items.value:
            processed = self.process_item(item)
            results.append(processed)
        self.outputs.results.value = results
```

### Pattern 3: Error Handling

```python
class SafeCompute(Node):
    def execute(self):
        try:
            result = self.computation(self.inputs.data.value)
            self.outputs.result.value = result
            self.outputs.error.value = None
        except Exception as e:
            self.outputs.error.value = str(e)
            self.outputs.result.value = None
```

### Pattern 4: Data Aggregation

```python
class AggregateData(Node):
    def execute(self):
        data_list = self.inputs.data_list.value
        aggregated = self.aggregate(data_list)
        self.outputs.aggregate.value = aggregated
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
3. Review the [Troubleshooting](../user-guide/troubleshooting.md) guide
4. Ask questions on [GitHub Issues](https://github.com/JNmpi/pyiron_aiflow/issues)

## Next Steps

- **[Jupyter Notebooks](notebooks.md)** - Detailed notebook examples
- **[Tutorials](../tutorials/overview.md)** - Step-by-step tutorials
- **[API Reference](../api/core.md)** - Complete API documentation

---

**Ready to try examples?** → [Jupyter Notebooks](notebooks.md)