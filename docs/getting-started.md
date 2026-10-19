# Getting Started

Welcome to PyIron AI Flow! This guide will help you get up and running quickly.

## Prerequisites

Before installing PyIron AI Flow, ensure you have:

- **Python 3.11 or higher**
- **pip** (Python package installer)
- **git** (for cloning the repository)

## Installation

### Option 1: Install from Source (Recommended)

Clone the repository and install all components:

```bash
# Clone the repository
git clone https://github.com/pyiron/aiflow.git
cd aiflow

# Install all components (pyironflow requires Node.js for its JS build)
pip install ./pyiron_database ./pyironflow ./pyiron_core

# Install the node library (separate repo)
pip install git+https://github.com/pyiron/pyiron_nodes.git
```

### Option 2: Install Individual Components

You can also install components separately based on your needs:

```bash
# Core functionality (required)
pip install ./pyiron_database ./pyiron_core

# Pre-built nodes (required for most examples; external repo)
pip install git+https://github.com/pyiron/pyiron_nodes.git

# GUI and visualization (optional, requires Node.js)
pip install ./pyironflow
```

### Option 3: Development Installation

For development, install in editable mode with development dependencies:

```bash
# Install all components in editable mode
pip install -e ./pyiron_database
pip install -e ./pyironflow
pip install -e ./pyiron_core
pip install git+https://github.com/pyiron/pyiron_nodes.git

# Install development dependencies (if available)
# pip install -e ./pyiron_core[dev]
```

  ## Verification

  Verify your installation by running a simple test:

  ```python
  from core import Workflow, as_function_node

  # Create a simple workflow
  @as_function_node("output")
  def simple_calculation(x):
      return x * 2

  workflow = Workflow("test_workflow")
  workflow.compute = simple_calculation(x=21)

  # Execute
  workflow.run()
  result = workflow.compute.outputs.output.value
  print(f"Success! Node output: {result}")
  ```

  If you see `Success! Node output: 42`, your installation is working correctly.

## Optional Dependencies

### For Enhanced Functionality

Install these optional packages based on your needs:

```bash
# For remote execution (database backend)
pip install sqlalchemy

# For HPC queue system integration
pip install pysqa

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

  ## Configuration

  After installation, you can configure PyIron AI Flow to suit your workflow needs. Configuration options include:

  - **Debug mode** - Enable detailed logging for troubleshooting
  - **Module reloading** - Control when Python modules are reloaded
  - **Node caching** - Optimize execution through node hashing
  - **Path configurations** - Set custom workflow and node storage paths
  - **Database settings** - Configure storage backends (coming soon)

  Settings can be configured:
  - **Via constructor parameters** when creating a workflow
  - **Through the GUI Settings panel** in the sidebar
  - **Using a config file** `~/.pyiron_aiflow_config.json`

  For detailed information about all settings and their priority system, see the **[Settings Configuration Guide](user-guide/settings.md)**.

  ### Quick Configuration Example

  ```python
  from pyironflow import PyironFlow

  # Create workflow with custom settings
  flow = PyironFlow(
      debug=True,                      # Enable detailed logging
      force_module_reload=True,       # Always reload modules
      hash_nodes=False,                # Disable caching for development
      workflow_path="/my/workflows",   # Custom workflow storage
      nodes_path="/my/nodes"          # Custom node modules location
  )

  print("Workflow initialized with custom settings!")
  ```

  ## Quick Start Example

Let's create a simple workflow to get familiar with the system:

```python
from core import Workflow, as_function_node

# 1. Define simple operations as nodes with explicit output labels
@as_function_node("result")
def add_numbers(a, b):
    return a + b

@as_function_node("result")
def multiply_result(a, factor):
    return a * factor

# 2. Create a workflow
workflow = Workflow("my_first_workflow")

# 3. Add operations to workflow; connect by wiring output ports explicitly
workflow.add = add_numbers(a=5, b=3)
workflow.multiply = multiply_result(a=workflow.add.outputs.result, factor=2)

# 4. Execute workflow
workflow.run()

# 5. Access results
add_result = workflow.add.outputs.result.value
mult_result = workflow.multiply.outputs.result.value

print(f"Addition result: {add_result}")
print(f"Multiplication result: {mult_result}")
```

Expected output:
```
Addition result: 8
Multiplication result: 16
```

!!! tip
    The Workflow interface automatically manages the underlying graph structure. You work with operations and connections, not with Graph, Node, and Edge objects directly. Connections are made by passing node references as parameters when creating new nodes.

## Next Steps

Now that you have PyIron AI Flow installed, explore these resources:

- **[Quick Start Guide](quick-start.md)** - Learn the basics with more examples
- **[Concepts Overview](concepts/overview.md)** - Understand graphs, nodes, and workflows
- **[Building Graphs](llm_workflow_guide.md)** - Learn how to create complex workflows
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
2. Look at the [Example Notebooks](https://github.com/pyiron/aiflow/tree/develop/docs/notebooks) for working examples
3. Search [GitHub Issues](https://github.com/pyiron/aiflow/issues) for similar problems
4. Create a [new issue](https://github.com/pyiron/aiflow/issues/new) if your problem isn't addressed

## Uninstallation

To uninstall PyIron AI Flow components:

```bash
pip uninstall pyiron-core pyiron_database pyironflow pyiron_ai pyiron_nodes
```

---

**Ready to dive deeper?** → [Quick Start Guide](quick-start.md)