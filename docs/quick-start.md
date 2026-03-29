# Quick Start

This guide will help you get up and running with PyIron AI Flow in just a few minutes.

## Your First Workflow

Let's create a simple workflow that calculates the result of a mathematical expression.

```python
from pyiron_core import Graph, Node, Edge

# Create a workflow graph
graph = Graph("simple_math")

# Create nodes
add = Node("Add", a=5, b=3)
multiply = Node("Multiply", factor=2)

# Add nodes to graph
graph.add_node(add)
graph.add_node(multiply)

# Connect: Add.result -> Multiply.a
graph.add_edge(Edge("Add", "result", "Multiply", "a"))

# Execute
results = graph.run()

# Results: (5 + 3) * 2 = 16
print(f"Final result: {results['Multiply']['result']}")
```

## Understanding the Basics

### Creating a Graph

A `Graph` is a container for your workflow:

```python
graph = Graph("my_workflow_name")
```

### Adding Nodes

Nodes perform computations. You can create nodes in two ways:

**Using the generic Node class:**
```python
node = Node("node_name")
node.add_input("param1", value=10)
node.add_output("result")
```

**Or by subclassing:**
```python
class MyNode(Node):
    def execute(self):
        self.outputs.result.value = self.inputs.param1.value * 2

node = MyNode("my_node", param1=10)
```

### Connecting Nodes

Edges define data flow between nodes:

```python
edge = Edge("source_node", "source_port", "target_node", "target_port")
graph.add_edge(edge)
```

### Executing a Workflow

Run your workflow and get results:

```python
results = graph.run()
# results is a dict: {node_name: {port_name: value}}
```

## Example: Data Processing Workflow

Let's create a workflow that processes a list of numbers:

```python
from pyiron_core import Graph, Node, Edge
import numpy as np

# Create graph
graph = Graph("data_processing")

# Node 1: Generate data
class GenerateData(Node):
    def execute(self):
        n = self.inputs.n.value
        self.outputs.data.value = np.random.randn(n)
        self.outputs.count.value = n

# Node 2: Calculate statistics
class CalculateStats(Node):
    def execute(self):
        data = self.inputs.data.value
        self.outputs.mean.value = float(np.mean(data))
        self.outputs.std.value = float(np.std(data))

# Node 3: Normalize data
class NormalizeData(Node):
    def execute(self):
        data = self.inputs.data.value
        mean = self.inputs.mean.value
        std = self.inputs.std.value
        self.outputs.normalized.value = (data - mean) / std

# Create nodes
gen = GenerateData("generate", n=100)
stats = CalculateStats("calculate_stats")
norm = NormalizeData("normalize")

# Add to graph
graph.add_node(gen)
graph.add_node(stats)
graph.add_node(norm)

# Connect: generate -> calculate_stats -> normalize
graph.add_edge(Edge("generate", "data", "calculate_stats", "data"))
graph.add_edge(Edge("calculate_stats", "mean", "normalize", "mean"))
graph.add_edge(Edge("calculate_stats", "std", "normalize", "std"))
graph.add_edge(Edge("generate", "data", "normalize", "data"))

# Execute
results = graph.run()

# Display results
print(f"Data count: {results['generate']['count']}")
print(f"Mean: {results['calculate_stats']['mean']:.4f}")
print(f"Std: {results['calculate_stats']['std']:.4f}")
print(f"Normalized mean: {np.mean(results['normalize']['normalized']):.4f}")
```

## Parallel Execution

Execute independent nodes in parallel:

```python
from concurrent.futures import ThreadPoolExecutor

# Create workflow with independent branches
graph = Graph("parallel_workflow")

# Add nodes that don't depend on each other
node_a = Node("TaskA", delay=1)
node_b = Node("TaskB", delay=1)
node_c = Node("TaskC", delay=1)

graph.add_node(node_a, node_b, node_c)

# Execute in parallel
with ThreadPoolExecutor(max_workers=3) as executor:
    results = graph.run(executor=executor, verbose=True)
```

## Using Pre-built Nodes

PyIron AI Flow includes many pre-built nodes:

```python
from pyiron_nodes.math import Add, Multiply, Sum

# Use pre-built nodes
graph = Graph("using_builtin_nodes")

add1 = Add("add1", a=5, b=3)
add2 = Add("add2", a=2, b=4)
mult = Multiply("multiply", factor=2)
total = Sum("total")

graph.add_nodes(add1, add2, mult, total)

# Connect: (5+3) * 2 + (2+4) = 8 * 2 + 6 = 22
graph.add_edge(Edge("add1", "result", "multiply", "a"))
graph.add_edge(Edge("multiply", "result", "total", "values"))
graph.add_edge(Edge("add2", "result", "total", "values"))

results = graph.run()
print(f"Total: {results['total']['result'][0]}")  # 22
```

## Visualizing Your Workflow

Use the built-in GUI to visualize and interact with your workflow:

```python
from pyironflow import show_graph

# Display workflow in browser
show_graph(graph)
```

## Storage and Caching

Enable automatic caching for resumable workflows:

```python
from pyiron_core.executor import run_graph

# Enable storage for expensive computations
expensive_node.inputs.store.value = True

# First run - executes and caches
results1 = run_graph(graph, verbose=True)

# Second run - restores from cache (much faster)
results2 = run_graph(graph, verbose=True)
```

## Best Practices

### 1. Use Descriptive Names

```python
# Good
node = Add("calculate_total_force", a=10, b=5)

# Avoid
node = Add("node1", a=10, b=5)
```

### 2. Group Related Nodes

```python
# Group preprocessing steps
graph.group_nodes(["load_data", "clean_data", "transform_data"], 
                 group_name="preprocessing")
```

### 3. Enable Storage for Expensive Operations

```python
# Store results from slow computations
slow_node.inputs.store.value = True
```

### 4. Use Parallel Execution for Independent Tasks

```python
from concurrent.futures import ThreadPoolExecutor

# Nodes at the same execution level run in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    results = graph.run(executor=executor)
```

## Next Steps

You've learned the basics! Now explore:

- **[Building Graphs](user-guide/building-graphs.md)** - Advanced graph construction
- **[Execution Strategies](user-guide/execution-strategies.md)** - Different execution modes
- **[Storage Management](user-guide/storage-management.md)** - Caching and resumability
- **[Remote Execution](execution/remote-execution.md)** - HPC and cluster computing
- **[Tutorials](tutorials/basic-workflow.md)** - Step-by-step tutorials

## Common Patterns

### Conditional Execution

```python
class ConditionalNode(Node):
    def execute(self):
        if self.inputs.condition.value:
            self.outputs.result.value = self.inputs.if_true.value
        else:
            self.outputs.result.value = self.inputs.if_false.value
```

### Looping

```python
class LoopNode(Node):
    def execute(self):
        results = []
        for i in range(self.inputs.iterations.value):
            # Process each iteration
            processed = self.process_item(self.inputs.data.value[i])
            results.append(processed)
        self.outputs.results.value = results
```

### Error Handling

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

## Getting Help

- **Documentation**: [Home](index.md)
- **Examples**: [Example Notebooks](../notebooks/)
- **Issues**: [GitHub Issues](https://github.com/JNmpi/pyiron_aiflow/issues)

---

**Ready to learn more?** → [Concepts Overview](concepts/overview.md)