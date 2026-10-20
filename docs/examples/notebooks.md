# Jupyter Notebooks

This section provides detailed information about the Jupyter notebooks included with PyIron AI Flow, demonstrating various features and use cases.

## Available Notebooks

### Core Functionality

#### [graph_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/graph_demo.ipynb)
**Basic graph operations and workflow creation**

Demonstrates:
- Creating graphs
- Adding nodes and edges
- Configuring node inputs and outputs
- Executing workflows
- Accessing results

**Prerequisites**: Basic Python knowledge

**Running time**: ~5 minutes

---

#### [executor_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/executor_demo.ipynb)
**Executor patterns and execution strategies**

Demonstrates:
- Sequential execution
- Parallel execution with ThreadPoolExecutor
- ProcessPoolExecutor for CPU-bound tasks
- Hash-based storage and caching
- Execution statistics
- Resumable workflows

**Prerequisites**: Familiarity with concurrent.futures

**Running time**: ~15 minutes

---

#### [grouping_ungrouping_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/grouping_ungrouping_demo.ipynb)
**Node grouping and workflow organization**

Demonstrates:
- Grouping nodes into GroupNodes
- Expanding and collapsing groups
- Managing grouped workflows
- Nested grouping
- Port management in groups

**Prerequisites**: Understanding of basic graphs

**Running time**: ~10 minutes

---

#### [nodestore_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/nodestore_demo.ipynb)
**Node storage and serialization**

Demonstrates:
- Using the node store
- Saving nodes to storage
- Loading nodes from storage
- Node serialization formats
- Node versioning

**Prerequisites**: Basic graph knowledge

**Running time**: ~8 minutes

---

### Advanced Features

#### [atomistic_executor_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/atomistic_executor_demo.ipynb)
**Atomistic simulation workflows with remote execution**

Demonstrates:
- Atomistic simulation nodes
- ProcessPoolExecutor for calculations
- SubgraphExecutor for remote execution
- HPC integration
- Distributed computing patterns

**Prerequisites**: Basic understanding of atomistic simulations, executors

**Running time**: ~20 minutes (requires computational resources)

---

#### [pyiron_flow.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/pyiron_flow.ipynb)
**Visual workflow editor usage**

Demonstrates:
- Launching the GUI
- Creating workflows visually
- Connecting nodes
- Configuring node parameters
- Saving and loading workflows

**Prerequisites**: Basic graph knowledge

**Running time**: ~15 minutes

---

#### [aiflow_demo.ipynb](https://github.com/pyiron/aiflow/blob/develop/docs/notebooks/aiflow_demo.ipynb)
**AI-powered workflow generation**

Demonstrates:
- LLM integration for workflow generation
- Dynamic node creation
- Natural language to workflow
- AI-assisted workflow design

**Prerequisites**: API access to LLM service

**Running time**: ~10 minutes (plus API time)

---

## Running Notebooks

### Setup

1. **Install dependencies**:
```bash
pip install jupyter jupyterlab
```

2. **Navigate to notebooks directory**:
```bash
cd aiflow/notebooks
```

3. **Start Jupyter**:
```bash
jupyter notebook
# or
jupyter lab
```

### Tips for Running Notebooks

- **Execute cells in order**: Notebooks are designed to be run sequentially from top to bottom
- **Read before running**: Each notebook includes explanatory text before code cells
- **Check outputs**: Verify that cell outputs match expected results
- **Clear outputs**: If you want to rerun a notebook, clear all outputs first (Kernel → Restart & Clear Output)
- **Save progress**: Save your notebook frequently as you work through examples

## Notebook Structure

Each notebook follows this structure:

1. **Introduction**: Overview of what the notebook demonstrates
2. **Prerequisites**: Required knowledge and dependencies
3. **Step-by-step examples**: Code cells with explanations
4. **Expected outputs**: What you should see when running the code
5. **Exercises**: Optional exercises to reinforce learning
6. **Further reading**: Related documentation and resources

## Data Files

Some notebooks use a pandas DataFrame pickle (`mgca.pckl`). It is no longer stored in the
repository (it was 40 MB and inflated every clone). Download it into `notebooks/data/` and load
it with pandas:

```python
import pandas as pd
df = pd.read_pickle("data/mgca.pckl")
```

!!! note
    TODO: add the download URL once the file is published (e.g. as a release asset or on Zenodo).

## Customizing Notebooks

You can customize notebooks for your own use cases:

1. **Copy the notebook** to a new file to avoid modifying the original
2. **Modify parameters** to match your specific needs
3. **Add new nodes** from `pyiron_nodes` or your own custom nodes
4. **Experiment** with different execution strategies

## Troubleshooting

### Jupyter Won't Start

```bash
# Check Jupyter installation
jupyter --version

# Install if missing
pip install jupyter
```

### Import Errors

```bash
# Ensure pyiron packages are installed
pip install -e ".[all]" -e ./core_shim     # from the root of the aiflow checkout
pip install git+https://github.com/pyiron/pyiron_nodes.git

# Restart Jupyter kernel after installation
```

### Notebook Won't Execute

- Check that all cells are executed in order
- Look for error messages in cell outputs
- Restart the kernel if needed
- Clear all outputs and restart

### Slow Execution

- Some notebooks perform actual computations (especially `atomistic_executor_demo.ipynb`)
- Reduce problem sizes for faster execution
- Use parallel execution where available
- Enable storage to cache results

## Contributing Notebooks

We welcome contributions! If you create a useful notebook:

1. **Follow the structure**: Introduction, prerequisites, examples, exercises
2. **Add documentation**: Explain what each section does
3. **Include expected outputs**: Show what users should see
4. **Test thoroughly**: Ensure the notebook runs without errors
5. **Submit a PR**: Share your notebook with the community

## Additional Resources

- **[Documentation Index](../index.md)** - Main documentation
- **[Examples Overview](overview.md)** - More code examples
- **[Tutorials](../tutorials/overview.md)** - Step-by-step tutorials
- **[API Reference](../api/core.md)** - Complete API documentation

## Getting Help

If you encounter issues with notebooks:

1. Check the troubleshooting section above
2. Search [GitHub Issues](https://github.com/pyiron/aiflow/issues)
3. Ask questions in the [PyIron Discord](https://discord.gg/pyiron)
4. Check the [PyIron Forum](https://pyiron.org/forum)

---

**Ready to start learning?** → [Examples Overview](overview.md)