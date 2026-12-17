# Getting Started

Welcome to PyIron AI Flow! This guide will help you get up and running quickly.

## Prerequisites

Before installing PyIron AI Flow, ensure you have:

- **Python 3.12 or higher**
- **pip** (Python package installer)
- **git** (for cloning the repository)

## Installation

### Option 1: Install from Source (Recommended)

Clone the repository and install all components:

```bash
# Clone the repository
git clone https://github.com/pyiron/aiflow.git
cd aiflow

# Install aiflow with all extras (building the GUI widget needs Node.js)
pip install ".[all]"
```

Then install the node libraries you want to use (see [Node libraries](#node-libraries)).

### Option 2: Install Only What You Need

aiflow is one distribution; its extras select the optional parts:

```bash
# Headless engine and storage only (aiflow.core, aiflow.database)
pip install .

# GUI and visualization (building the widget needs Node.js); the AI assistant
pip install ".[gui]"
pip install ".[ai]"
```

### Option 3: Development Installation

For development, install in editable mode with the test tooling (without
Node.js the GUI widget build is skipped with a warning):

```bash
python -m venv .venv && . .venv/bin/activate
pip install --upgrade "pip>=25.1"   # for --group
pip install -e ".[all]" --group dev
pre-commit install
```

### Node libraries

Nodes come from aiflow's standard library (`aiflow.core.stdlib`: control flow,
sweeps, executors, values and lists, conditions, file I/O), from nodes you
define yourself, and from node libraries: Python packages of nodes, installed
on their own.  aiflow finds an installed node library in one of two ways:

- **It registers itself.**  A library with an entry point in the
  `aiflow.node_libraries` group, naming its package or subpackage, as aiflow
  does for its standard library, is found as soon as it is installed:

  ```toml
  # the node library's pyproject.toml
  [project.entry-points."aiflow.node_libraries"]
  my_nodes = "my_nodes"
  ```

- **You name it.**  Any other installed package of nodes is named by its module
  under **Settings → Node libraries** in the GUI.  A folder of nodes has to be
  installed first (`pip install -e <folder>`).

The same settings list sim-atlas servers to search and the custom package new
nodes are written into; see [Node libraries](user-guide/settings.md#node-libraries).

## Verification

Verify your installation by running a simple test:

```python
from aiflow.core import Workflow, as_function_node


# Create a simple workflow
@as_function_node("output")
def simple_calculation(x: int):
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

`pip install .` installs everything `aiflow.core` needs, including HDF5
result storage and the Slurm and Flux executors.  The other parts are extras:

```bash
pip install ".[ai]"         # the AI workflow assistant and its tool server
pip install ".[database]"   # the PostgreSQL instance database
pip install ".[discovery]"  # node discovery: the sim-atlas index of node modules
pip install ".[gui]"        # the Jupyter editor, with ai, database and discovery
pip install ".[deepagents]" # the LangChain Deep Agents harness, with ai
pip install ".[all]"        # everything
```

The tests, the linters and the documentation build are in the `dev`
dependency group (`pip install --group dev`, pip ≥ 25.1).

## Project Structure

After installation, you'll have access to the following main components:

```
aiflow/
├── src/aiflow/
│   ├── core/              # Engine: nodes, ports, graphs, workflows, executors
│   │   └── stdlib/        # Control flow, sweeps, executors, helpers, file I/O
│   ├── database/          # Result storage (HDF5/JSON/pickle, PostgreSQL)
│   ├── discovery/         # Node discovery: node libraries, their index, sim-atlas
│   ├── ai/                # AI workflow assistant
│   │   └── guides/        # Prompts shipped with the assistant
│   └── gui/               # Jupyter widget (Python side)
├── frontend/js/           # ReactFlow components (TypeScript)
├── evals/                 # Evaluation suite for the assistant (benchmark)
└── docs/notebooks/        # Example notebooks
```

Nodes beyond the standard library come from node libraries, installed on
their own (see [Node libraries](#node-libraries)).

## Configuration

After installation, you can configure PyIron AI Flow to suit your workflow needs. Configuration options include:

- **Debug mode** - Print how nodes are imported when you add them in the GUI
- **Module reloading** - Control when Python modules are reloaded
- **Path configurations** - Set custom workflow and node storage paths
- **Database settings** - Connect the GUI to a PostgreSQL instance database

Settings can be configured:
- **Via constructor parameters** when creating the `PyironFlow` widget; a
  parameter you pass wins over the saved setting, one you leave out takes it
- **Through the GUI Settings panel** in the sidebar
- **Using a config file** `~/.pyiron_aiflow_config.json`, whose `gui` section
  holds the GUI's settings

For detailed information about all settings and their priority system, see the **[Settings Configuration Guide](user-guide/settings.md)**.

### Quick Configuration Example

```python
from aiflow.gui import PyironFlow

# Create the GUI with custom settings
flow = PyironFlow(
    debug=True,  # Print node-import details
    force_module_reload=True,  # Always reload modules
    workflow_path="my_workflows",  # Custom workflow storage
)

print("Workflow initialized with custom settings!")
```

Node libraries, sim-atlas servers and the custom package new nodes are written
into are set under **Settings → Node libraries** (see
[Node libraries](#node-libraries)).

## Quick Start Example

Let's create a simple workflow to get familiar with the system:

```python
from aiflow.core import Workflow, as_function_node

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
- **[Example Notebooks](examples/overview.md)** - Explore practical examples

## Troubleshooting

### Import Errors

If you encounter import errors, ensure that:

1. You installed all required components
2. Your Python environment is correct (check with `python --version`)
3. The packages are in your Python path

```bash
# Check installed packages
pip list | grep aiflow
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
pip install ".[all]"
```

## Getting Help

If you run into issues:

1. Check the [Documentation](index.md) for more detailed guides
2. Look at the [Example Notebooks](https://github.com/pyiron/aiflow/tree/main/docs/notebooks) for working examples
3. Search [GitHub Issues](https://github.com/pyiron/aiflow/issues) for similar problems
4. Create a [new issue](https://github.com/pyiron/aiflow/issues/new) if your problem isn't addressed

## Uninstallation

To uninstall PyIron AI Flow:

```bash
pip uninstall aiflow
```

---

**Ready to dive deeper?** → [Quick Start Guide](quick-start.md)