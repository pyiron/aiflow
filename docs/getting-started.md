# Getting Started

Welcome to PyIron AI Flow! This guide will help you get up and running quickly.

## Prerequisites

Before installing PyIron AI Flow, ensure you have:

- **Python 3.9 or higher**
- **pip** (Python package installer)
- **git** (for cloning the repository)

## Installation

### Option 1: Install from Source (Recommended)

Clone the repository and install all components:

```bash
# Clone the repository
git clone https://github.com/JNmpi/pyiron_aiflow.git
cd aiflow

# Install all components
pip install ./pyiron_core ./pyiron_nodes ./pyiron_database ./pyironflow
```

### Option 2: Install Individual Components

You can also install components separately based on your needs:

```bash
# Core functionality (required)
pip install ./pyiron_core

# Pre-built nodes (optional but recommended)
pip install ./pyiron_nodes

# Database and storage (optional, for persistent storage)
pip install ./pyiron_database

# GUI and visualization (optional, for visual workflow editor)
pip install ./pyironflow
```

### Option 3: Development Installation

For development, install in editable mode with development dependencies:

```bash
# Install all components in editable mode
pip install -e ./pyiron_core
pip install -e ./pyiron_nodes
pip install -e ./pyiron_database
pip install -e ./pyironflow

# Install development dependencies (if available)
# pip install -e ./pyiron_core[dev]
```

## Verification

Verify your installation by running a simple test:

```python
from pyiron_core import Graph, Node, Edge

# Create a simple workflow
graph = Graph("test_workflow")

# Add a simple node
node = Node("Test")
node.add_output("result", value=42)
graph.add_node(node)

# Execute
results = graph.run()
print(f"Success! Node output: {results['Test']['result']}")
```

If you see `Success! Node output: 42`, your installation is working correctly.

## Optional Dependencies

### For Enhanced Functionality

Install these optional packages based on your needs:

```bash
# For remote execution (database backend)
pip install sqlalchemy

# For HPC queue system integration
pip install hsqs

# For Work Queue distributed execution
pip install work_queue

# For Jupyter notebook support
pip install jupyter jupyterlab

# For testing
pip install pytest pytest-cov
```

### For Documentation

If you want to build the documentation locally:

```bash
pip install mkdocs mkdocs-material mkdocstrings mkdocs-bibtex mkdocs-glightbox
```

## Project Structure

After installation, you'll have access to the following main components:

```
aiflow/
├── pyiron_core/           # Core graph and execution engine
│   └── src/core/
│       ├── graph.py       # Graph container
│       ├── node.py        # Node implementation
│       ├── edge.py        # Edge implementation
│       ├── executor.py    # Local executors
│       └── workflow.py    # Workflow interface
├── pyiron_nodes/          # Pre-built node types
│   └── src/pyiron_nodes/
│       ├── math.py        # Mathematical nodes
│       ├── dataframe.py   # Data processing nodes
│       ├── atomistic/     # Atomistic simulation nodes
│       └── executors.py   # Executor nodes
├── pyiron_database/       # Storage and persistence
│   └── src/pyiron_database/
│       └── generic_storage/
├── pyironflow/            # GUI and visualization
│   └── src/pyironflow/
│   └── js/                # ReactFlow components
└── notebooks/             # Example notebooks
    ├── graph_demo.ipynb
    ├── executor_demo.ipynb
    └── ...
```

## Quick Start Example

Let's create a simple workflow to get familiar with the system:

```python
from pyiron_core import Graph, Node, Edge

# 1. Create a workflow graph
graph = Graph("my_first_workflow")

# 2. Define a simple addition node
class AddNode(Node):
    def execute(self):
        a = self.inputs.a.value
        b = self.inputs.b.value
        self.outputs.result.value = a + b

# 3. Define a multiplication node
class MultiplyNode(Node):
    def execute(self):
        a = self.inputs.a.value
        factor = self.inputs.factor.value
        self.outputs.result.value = a * factor

# 4. Create node instances
add_node = AddNode("add_numbers", a=5, b=3)
mult_node = MultiplyNode("multiply_result", factor=2)

# 5. Add nodes to graph
graph.add_node(add_node)
graph.add_node(mult_node)

# 6. Connect nodes
graph.add_edge(Edge("add_numbers", "result", "multiply_result", "a"))

# 7. Execute workflow
results = graph.run()

# 8. Print results
print(f"Addition result: {results['add_numbers']['result']}")
print(f"Multiplication result: {results['multiply_result']['result']}")
```

Expected output:
```
Addition result: 8
Multiplication result: 16
```

## Next Steps

Now that you have PyIron AI Flow installed, explore these resources:

- **[Quick Start Guide](quick-start.md)** - Learn the basics with more examples
- **[Concepts Overview](concepts/overview.md)** - Understand graphs, nodes, and workflows
- **[Building Graphs](user-guide/building-graphs.md)** - Learn how to create complex workflows
- **[Example Notebooks](examples/overview.md)** - Explore practical examples

## Troubleshooting

### Import Errors

If you encounter import errors, ensure that:

1. You installed all required components
2. Your Python environment is correct (check with `python --version`)
3. The packages are in your Python path

```bash
# Check installed packages
pip list | grep pyiron
```

### Version Conflicts

If you experience version conflicts, consider using a virtual environment:

```bash
# Create virtual environment
python -m venv aiflow_env

# Activate (Linux/Mac)
source aiflow_env/bin/activate

# Activate (Windows)
aiflow_env\Scripts\activate

# Install packages
pip install ./pyiron_core ./pyiron_nodes ./pyiron_database ./pyironflow
```

### Missing Dependencies

If you see errors about missing dependencies:

```bash
# Install missing package
pip install <package_name>

# Or install all optional dependencies
pip install ./pyiron_core[all]
```

## Getting Help

If you run into issues:

1. Check the [Documentation](index.md) for more detailed guides
2. Look at the [Example Notebooks](../notebooks/) for working examples
3. Search [GitHub Issues](https://github.com/JNmpi/pyiron_aiflow/issues) for similar problems
4. Create a [new issue](https://github.com/JNmpi/pyiron_aiflow/issues/new) if your problem isn't addressed

## Uninstallation

To uninstall PyIron AI Flow components:

```bash
pip uninstall pyiron-core pyiron-nodes pyiron-database pyironflow
```

---

**Ready to dive deeper?** → [Quick Start Guide](quick-start.md)