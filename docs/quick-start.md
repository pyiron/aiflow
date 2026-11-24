# Quick Start

This guide will help you get up and running with PyIron AI Flow in just a few minutes.

<!-- The pyiron_nodes examples on this page are marked notest: they are rewritten
     with the node-discovery rework (see #101). -->

  ## Your First Workflow

Let's create a simple workflow that calculates the result of a mathematical expression.

```{.python notest}
from aiflow.core import Workflow
from pyiron_nodes.math import Add, Multiply

# Create a workflow
wf = Workflow("simple_math")

# Add operations (nodes)
# Nodes are created by calling the class/function with parameters
# Pass node references directly to connect them
wf.add = Add(x=5, y=3) 
wf.multiply = Multiply(x=2, y=wf.add)

# Execute
results = wf.run()

# Results: (5 + 3) * 2 = 16
print(f"Final result: {wf.multiply.outputs.result.value}")
```

## Understanding the Basics

### Creating a Workflow

A `Workflow` is a container for your computational tasks:

```python
from aiflow.core import Workflow

workflow = Workflow("my_workflow_name")
```

The workflow automatically manages:
- **Nodes** - Your computational operations
- **Connections** - Data flow between operations
- **Execution** - Running computations in the right order

  ### Adding Operations

Add operations to your workflow by assigning nodes as attributes:

```{.python notest}
# Using pre-built nodes
from pyiron_nodes.math import Add
workflow.addition = Add(x=10, y=5)

# Using custom node classes with @as_function_node
from aiflow.core import as_function_node

# Option 1: Explicitly specify output label
@as_function_node("result")
def my_calculation(a, b):
    return a * b + a / b

workflow.compute = my_calculation(a=10, b=2)

# Option 2: Return a named variable (output label inferred)
@as_function_node
def my_calculation2(a, b):
    result = a * b + a / b
    return result

workflow.compute2 = my_calculation2(a=10, b=2)
```

!!! warning
    When using `@as_function_node` without an explicit output label, the return statement must return a named variable (not an expression). Expressions like `return a * b` cannot be automatically converted to a valid Python identifier for the output port name.

When you assign a node to a workflow attribute, it:
1. Adds the node to the workflow
2. Gives it a label (from the assignment)
3. Automatically creates connections based on inputs

  ### Connecting Operations

Connect operations by passing node references directly when creating nodes:

```{.python notest}
# Connection is made by passing a node reference as a parameter
workflow.multiplies = Multiply(x=workflow.add, y=2)

# For nodes that accept multiple inputs (like lists of nodes)
from pyiron_nodes.math import Add, Sum

workflow.add1 = Add(x=5, y=3)
workflow.add2 = Add(x=2, y=4)
workflow.total = Sum(x=[workflow.add1, workflow.add2])

# The workflow automatically detects connections and creates edges
```

!!! tip
    Connections are made when you pass a node reference as an input parameter. The workflow automatically connects the output of the referenced node to the input of the new node.

### Executing a Workflow

Run your workflow and access results:

```{.python notest}
# Execute the workflow
workflow.run()

# Access results from node outputs
result = workflow.my_node.outputs.result.value
```

All outputs are available through the `outputs` attribute of each node.

  ## Example: Data Processing Workflow

Let's create a workflow that processes a list of numbers:

```python
from aiflow.core import Workflow, as_function_node
import numpy as np

# Define operations with explicit output labels
@as_function_node("data")
def generate_data(n):
    return np.random.randn(n)

@as_function_node("mean")
def calculate_mean(data):
    return float(np.mean(data))

@as_function_node("std")
def calculate_std(data):
    return float(np.std(data))

@as_function_node("normalized")
def normalize_data(data, mean, std):
    return (data - mean) / std

# Create workflow
workflow = Workflow("data_processing")

# Add operations with connections
workflow.generate = generate_data(n=100)
workflow.mean = calculate_mean(data=workflow.generate)
workflow.std = calculate_std(data=workflow.generate)
workflow.normalize = normalize_data(
    data=workflow.generate,
    mean=workflow.mean,
    std=workflow.std
)

# Execute
workflow.run()

# Display results
print(f"Data count: {len(workflow.generate.outputs.data.value)}")
print(f"Mean: {workflow.mean.outputs.mean.value:.4f}")
print(f"Std: {workflow.std.outputs.std.value:.4f}")
print(f"Normalized mean: {np.mean(workflow.normalize.outputs.normalized.value):.4f}")
```

  ## Parallel Execution

Execute independent operations in parallel:

```python
from concurrent.futures import ThreadPoolExecutor

from aiflow.core import Workflow, as_function_node

@as_function_node("result")
def process_task(task_id, delay=1):
    import time
    time.sleep(delay)
    return f"Task {task_id} completed"

# Create workflow with independent branches
workflow = Workflow("parallel_workflow")

# Add independent operations (no dependencies)
workflow.task_a = process_task(task_id="TaskA", delay=1)
workflow.task_b = process_task(task_id="TaskB", delay=1)
workflow.task_c = process_task(task_id="TaskC", delay=1)

# Execute in parallel
with ThreadPoolExecutor(max_workers=3) as executor:
    results = workflow.run(executor=executor, verbose=True)
```

Operations with no dependencies execute in parallel automatically.

## Using Pre-built Nodes

PyIron AI Flow includes many pre-built nodes:

```{.python notest}
from aiflow.core import Workflow
from pyiron_nodes.math import Add, Multiply, Sum

# Create workflow
workflow = Workflow("using_builtin_nodes")

# Add operations with connections
workflow.add1 = Add(x=5, y=3)
workflow.add2 = Add(x=2, y=4)

# Connect add1 result to multiply, multiply by 2
workflow.multiply = Multiply(x=workflow.add1, y=2)

# Sum both multiply and add2 results
workflow.total = Sum(x=[workflow.multiply, workflow.add2])

# Execute
workflow.run()

# Result: (5+3) * 2 + (2+4) = 8 * 2 + 6 = 22
print(f"Total: {workflow.total.outputs.result.value}")  # 22
```

## Visualizing Your Workflow

Use the built-in GUI to visualize and interact with your workflow:

```{.python continuation}
from aiflow.gui import PyironFlow

# Create GUI with your workflow
flow = PyironFlow()
flow.workflow_name = "my_workflow"

# The GUI displays your workflow graphically
# You can add nodes, connect them, and execute interactively
```

## Customizing Configuration

You can customize workflow behavior through settings:

```{.python continuation}
from aiflow.gui import PyironFlow

# Create GUI with custom settings
flow = PyironFlow(
    debug=True,                      # Enable detailed logging
    force_module_reload=True,        # Always reload modules
)
```

An argument you pass wins over the saved setting, `False` included; an
argument you leave out (or pass as `None`) takes the saved setting.

Settings can also be:
- **Modified via the GUI** - Click the Settings tab in the sidebar
- **Persisted to a config file** - the `gui` section of `~/.pyiron_aiflow_config.json`
- **Changed programmatically** - Using `flow.update_settings()`

For complete details on all settings and their priority system, see the **[Settings Configuration Guide](user-guide/settings.md)**.

## Storage and Caching

Enable automatic caching for resumable workflows:

```{.python continuation}
# Run with global storage enabled
results = workflow.run(global_store=True, verbose=True)

# First run - executes and caches
# Second run - restores from cache (much faster)
```

## Best Practices

### 1. Use Descriptive Names

```{.python notest}
# Good
workflow.calculate_total_force = ForceCalc("calc_force", ...)

# Avoid
workflow.task1 = ForceCalc("task1", ...)
```

### 2. Reuse Pre-built Nodes

```{.python notest}
# Prefer pre-built nodes when available
from pyiron_nodes.math import Add, Multiply

# Only create custom nodes for unique functionality
```

### 3. Enable Storage for Expensive Operations

```{.python continuation}
# Cache expensive computations
workflow.run(global_store=True, verbose=True)
```

### 4. Use Parallel Execution for Independent Tasks

```{.python continuation}
from concurrent.futures import ThreadPoolExecutor

# Independent operations run in parallel automatically
with ThreadPoolExecutor(max_workers=4) as executor:
    results = workflow.run(executor=executor)
```

## Next Steps

You've learned the basics! Now explore:

- **[Execution Strategies](execution/executors.md)** - Different execution modes
- **[Examples](examples/overview.md)** - Practical examples and tutorials

  ## Common Patterns

### Conditional Operations

```{.python notest}
from aiflow.core import as_function_node

@as_function_node("output")
def conditional_output(condition, if_true, if_false):
    if condition:
        return if_true
    else:
        return if_false

workflow.condition_check = conditional_output(
    condition=True,
    if_true=workflow.path_a,
    if_false=workflow.path_b
)
```

### Processing Lists

```{.python notest}
@as_function_node("results")
def process_all_items(items):
    results = []
    for item in items:
        processed = process_item(item)
        results.append(processed)
    return results

workflow.batch_process = process_all_items(
    items=workflow.input_data
)
```

### Error Handling

```{.python notest}
@as_function_node("result_error")  # Returns tuple (result, error)
def safe_compute(data):
    try:
        result = computation(data)
        return result, None  
    except Exception as e:
        return None, str(e)

workflow.safe_task = safe_compute(data=workflow.input)
```

## Getting Help

- **Documentation**: [Home](index.md)
- **Examples**: [Example Notebooks](https://github.com/pyiron/aiflow/tree/main/docs/notebooks)
- **Issues**: [GitHub Issues](https://github.com/pyiron/aiflow/issues)

---

**Ready to learn more?** → [Concepts Overview](concepts/overview.md)