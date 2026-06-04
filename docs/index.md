# PyIron AI Flow

[![GitHub stars](https://img.shields.io/github/stars/JNmpi/pyiron_aiflow?style=social)](https://github.com/JNmpi/pyiron_aiflow)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JNmpi/pyiron_aiflow/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org/downloads/)

**PyIron AI Flow** is a powerful graph-based workflow system designed for scientific computing and complex data processing pipelines. It provides a flexible, scalable framework for building, executing, and managing computational workflows with support for parallel execution, remote processing, and HPC integration.

## ✨ Key Features

- **Graph-Based Workflows**: Build complex workflows as directed acyclic graphs (DAGs) with nodes and edges
- **Flexible Execution**: Execute workflows sequentially, in parallel, or remotely on HPC clusters
- **Hash-Based Storage**: Automatic caching and resume capability for long-running computations
- **Grouping & Hierarchy**: Organize complex workflows into logical groups and subgraphs
- **Remote Execution**: Deploy workflows to remote machines and HPC schedulers (SLURM, PBS)
- **Interactive GUI**: Visual workflow editor with ReactFlow integration
- **Extensible**: Easy to create custom nodes and executors
- **Python-Native**: Pure Python implementation with excellent compatibility

  ## 🚀 Quick Start

  ```python
  from pyiron_core import Workflow, as_function_node

  # Define simple operations
  @as_function_node
  def add(a, b):
      return a + b

  @as_function_node
  def multiply(value, factor):
      return value * factor

  # Create a workflow
  workflow = Workflow("my_workflow")

  # Add operations
  workflow.add = add("add", a=5, b=3)
  workflow.multiply = multiply("multiply", factor=2)

  # Connect operations automatically
  workflow.multiply.value = workflow.add

  # Execute workflow
  workflow.run()
  print(workflow.multiply.outputs.result.value)  # Output: 16
  ```

  For a complete introduction, see the [Getting Started](getting-started.md) guide.

## 🏢 Use Cases

PyIron AI Flow is designed for a wide range of scientific and engineering applications:

- **Materials Science**: High-throughput screening, workflow orchestration for atomistic simulations
- **Computational Chemistry**: Automated parameter studies, multi-scale modeling workflows
- **Data Science**: Complex data processing pipelines, machine learning workflows
- **Bioinformatics**: Analysis pipelines, sequence processing workflows
- **Physics**: Simulation workflows, data analysis pipelines
- **Engineering**: Optimization workflows, parameter sweep studies

## 📚 Documentation

- [Getting Started](getting-started.md) - Installation and quick start guide
- [Concepts](concepts/overview.md) - Understanding graphs, nodes, and workflows
- [User Guide](user-guide/building-graphs.md) - Practical how-to guides
- [Execution](execution/executors.md) - Local, parallel, and remote execution
- [API Reference](api/core.md) - Complete API documentation
- [Tutorials](tutorials/basic-workflow.md) - Step-by-step tutorials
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
pip install ./pyiron_core ./pyiron_nodes ./pyiron_database ./pyironflow
```

For detailed installation instructions, see the [Installation Guide](getting-started.md).

## 🔄 Execution Modes

### Local Execution
Execute workflows locally with sequential or parallel execution:

```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor)
```

### Remote Execution
Execute workflows on remote machines or HPC clusters:

```python
graph.executor = SubgraphExecutorNode(
    executor_type="database",
    data_directory="/shared/storage"
)
results = graph.run()
```

### HPC Integration
Submit workflows to HPC job schedulers:

```python
graph.executor = SubgraphExecutorNode(
    executor_type="hsqs",  # HPC Simple Queue System
    data_directory="/shared/storage"
)
```

## 💡 Examples

Explore our example notebooks to see PyIron AI Flow in action:

- [Basic Workflow Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/graph_demo.ipynb) - Simple graph creation and execution
- [Executor Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/executor_demo.ipynb) - Parallel execution and storage
- [Grouping Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/grouping_ungrouping_demo.ipynb) - Node grouping and hierarchy
- [Atomistic Executor Demo](https://github.com/JNmpi/pyiron_aiflow/blob/main/notebooks/atomistic_executor_demo.ipynb) - Remote execution for atomistic workflows

## 🤝 Contributing

We welcome contributions! Please see the [Contributing Guide](contributing/development.md) for details.

## 📄 License

This project is part of the PyIron ecosystem and is licensed under the MIT License. See the [LICENSE](../LICENSE) file for details.

## 🔗 Links

- **GitHub Repository**: [https://github.com/JNmpi/pyiron_aiflow](https://github.com/JNmpi/pyiron_aiflow)
- **PyIron Home**: [https://pyiron.org](https://pyiron.org)
- **Issues**: [GitHub Issues](https://github.com/JNmpi/pyiron_aiflow/issues)

## 🙏 Acknowledgments

Built by the PyIron team at the Max Planck Institute for Iron Research.

---

**Ready to get started?** → [Installation Guide](getting-started.md)