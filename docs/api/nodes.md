# Node API

Reference documentation for nodes in the pyiron_nodes module.

## Overview

The `pyiron_nodes` package provides a collection of pre-built nodes for common scientific computing tasks. These nodes can be used to build workflows without having to implement custom functionality.

## Available Node Categories

### Math Nodes

Mathematical operations and functions.

**Example:**
```python
from pyiron_nodes import math

node = math.Add("add", a=5, b=3)
```

### Dataframe Nodes

Data manipulation and analysis with pandas.

**Example:**
```python
from pyiron_nodes import dataframe

node = dataframe.LoadCSV("load", path="data.csv")
```

### Plotting Nodes

Visualization and plotting capabilities.

**Example:**
```python
from pyiron_nodes import plotting

node = plotting.Plot("plot", x_data=x_values, y_data=y_values)
```

### Utilities

General utility functions and helpers.

### Controls

Control flow and decision nodes (if/else, loops, etc.)

### Atomistic Nodes

Atomistic simulation and material science computations.

### Thermodynamics Nodes

Thermodynamic calculations and phase diagram analysis.

### Electrochemistry Nodes

Electrochemical simulations and battery modeling.

### Experiment Nodes

Experimental data processing and analysis.

### Database Nodes

Database operations and data storage.

### SciPy Nodes

Scientific computing functions from SciPy.

## Creating Custom Nodes

You can create custom nodes by extending the base `Node` class:

```python
from pyiron_core import Node

class MyCustomNode(Node):
    def __init__(self, label, **kwargs):
        super().__init__(label, **kwargs)
        self.add_input("param1")
        self.add_output("result")
    
    def execute(self):
        a = self.inputs.param1.value
        self.outputs.result.value = a * 2

node = MyCustomNode("my_node", param1=5)
```

## See Also

- [Core API](core.md) - Core classes and Graph API
- [Executor API](executors.md) - Execution strategies  
- [Examples](../examples/overview.md) - Usage examples
- [Jupyter Notebooks](../examples/notebooks.md) - Interactive tutorials
