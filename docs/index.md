# PyIron AI Flow

[![GitHub stars](https://img.shields.io/github/stars/pyiron/aiflow?style=social)](https://github.com/pyiron/aiflow)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/pyiron/aiflow/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.12+-green.svg)](https://www.python.org/downloads/)

**PyIron AI Flow** is a powerful graph-based workflow system designed for scientific computing and complex data processing pipelines. It provides a flexible, scalable framework for building, executing, and managing computational workflows with support for parallel execution, remote processing, and HPC integration.

## ✨ Key Features

- **Graph-Based Workflows**: Build complex workflows as directed acyclic graphs (DAGs) with nodes and edges
- **Flexible Execution**: Execute workflows sequentially, in parallel, or remotely on HPC clusters
- **Hash-Based Storage**: Outputs of nodes marked `store=True` are cached by hash, so a re-run restores them instead of recomputing
- **Grouping & Hierarchy**: Organize complex workflows into logical groups and subgraphs
- **Remote Execution**: Deploy workflows to remote machines and HPC clusters (Slurm, Flux)
- **Interactive GUI**: Visual workflow editor with ReactFlow integration
- **Extensible**: Easy to create custom nodes and executors
- **Python-Native**: Pure Python implementation with excellent compatibility

## 🚀 Quick Start

```python
from aiflow.core import Workflow, as_function_node


# Define simple operations; the decorator argument names the output port
@as_function_node("result")
def add(a: float, b: float):
    return a + b


@as_function_node("result")
def multiply(value: float, factor: float):
    return value * factor


# Create a workflow
workflow = Workflow("my_workflow")

# Add operations; passing a node as an input connects them
workflow.add = add(a=5, b=3)
workflow.multiply = multiply(value=workflow.add, factor=2)

# Execute workflow
workflow.run()
print(workflow.multiply.outputs.result.value)  # Output: 16.0
```

For a complete introduction, see the [Getting Started](getting-started.md) guide.

## 📚 Documentation

- [Getting Started](getting-started.md) - Installation and quick start guide
- [Concepts](concepts/overview.md) - Understanding graphs, nodes, and workflows
- [Execution](execution/executors.md) - Local, parallel, and remote execution
- [API Reference](reference/aiflow/core/index.md) - Complete API documentation
- [Examples](examples/overview.md) - Example workflows and notebooks

## 🏗️ Architecture

```mermaid
graph TD
    A[Workflow Graph] --> B[Nodes]
    A --> C[Edges]
    B --> D[Executor]
    D --> E[Local Execution]
    D --> F[Remote Execution]
    D --> G[Parallel Execution]
    C --> H[Data Flow]
    B --> I[Storage/Cache]
    A --> J[GUI Editor]
```

The system consists of several key components:

- **Graph Container**: Manages nodes, edges, and grouping logic
- **Nodes**: Computational units with inputs, outputs, and execution logic
- **Edges**: Define data flow between nodes
- **Executors**: Handle workflow execution strategies (sequential, parallel, remote)
- **Storage System**: Hash-based caching for resumable workflows
- **GUI**: Visual editor for interactive workflow design

## 📦 Installation

Install the complete PyIron AI Flow system:

```bash
pip install ".[all]"
```

Nodes beyond aiflow's standard library come from node libraries, installed on
their own: a library that registers under the `aiflow.node_libraries` entry
point is found when it is installed, and any other is named by its module under
**Settings → Node libraries**.  For detailed installation instructions, see the
[Installation Guide](getting-started.md), and for node libraries,
[Node libraries](getting-started.md#node-libraries).

## 🔄 Execution Modes

### Local Execution
Execute workflows locally with sequential or parallel execution:

```{.python continuation}
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = workflow.run(executor=executor)
```

### HPC Integration
Run nodes as jobs on a SLURM or Flux cluster by wiring a cluster executor into
their `executor` port:

```{.python notest}
from aiflow.core.stdlib.executors import SlurmExecutor

wf.slurm = SlurmExecutor(partition="normal", run_time_max=3600)
wf.calc = MyCalculation(x=wf.a, executor=wf.slurm)
wf.run()
```

See [Executors](execution/executors.md) for details.

## 💡 Examples

Explore our example notebooks to see PyIron AI Flow in action:

- [Basic Workflow Demo](https://github.com/pyiron/aiflow/blob/main/docs/notebooks/graph_demo.ipynb) - Simple graph creation and execution
- [Grouping Demo](https://github.com/pyiron/aiflow/blob/main/docs/notebooks/grouping_ungrouping_demo.ipynb) - Node grouping and hierarchy

## 📄 License

This project is part of the PyIron ecosystem and is licensed under the MIT License. See the [LICENSE](https://github.com/pyiron/aiflow/blob/main/LICENSE) file for details.

## 🔗 Links

- **GitHub Repository**: [https://github.com/pyiron/aiflow](https://github.com/pyiron/aiflow)
- **PyIron Home**: [https://pyiron.org](https://pyiron.org)
- **Issues**: [GitHub Issues](https://github.com/pyiron/aiflow/issues)

## 🙏 Acknowledgments

Built by the PyIron team at the Max Planck Institute for Iron Research.

---

**Ready to get started?** → [Installation Guide](getting-started.md)