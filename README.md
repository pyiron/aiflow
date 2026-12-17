Copyright © 2025 Jörg Neugebauer

# aiflow — Python Dataflow Workflows

aiflow is a Python dataflow programming framework that lets you compose, execute, and persist computational workflows as directed acyclic graphs (DAGs). Define nodes with a decorator, wire them by attribute assignment, and run everything locally, in parallel, or on an HPC cluster. An optional Jupyter GUI provides a drag-and-drop editor with live execution.

![aiflow GUI — visual workflow editor](docs/assets/aiflow_demo.png)

---

## Features

- **Decorator-based nodes** — turn any Python function into a workflow node with `@as_function_node`; parameters become input ports, return values become output ports
- **Pythonic wiring** — connect nodes by attribute assignment: `wf.b = NodeB(inp=wf.a)` auto-creates the edge
- **Composable sub-workflows** — bundle groups of nodes into reusable, nestable units with `@group_node`
- **Functional control flow** — pass nodes as inputs to other nodes, enabling for-loops, while-loops, and conditionals inside a clean DAG model
- **Visual Jupyter editor** — drag-and-drop workflow canvas (ReactFlow widget) with live execution and node browser
- **Hash-based caching** — expensive nodes are skipped automatically when their inputs are unchanged
- **Save / load** — workflows serialise to executable Python (`.py`) or JSON and round-trip perfectly
- **Parallel & remote execution** — thread and process pools, Slurm and Flux executors out of the box
- **Pluggable node libraries** — install a package of nodes that registers itself, or name one in the settings, and aiflow finds its nodes; the standard library covers control flow, sweeps, executors and file I/O
- **AI-assisted workflow generation** — `aiflow.ai` uses an LLM to search the node catalog and draft workflows from natural-language prompts

---

## Installation

aiflow is not yet published on PyPI. Install directly from GitHub with pip:

```bash
git clone https://github.com/pyiron/aiflow.git
cd aiflow

# aiflow with the GUI and the AI assistant (building the GUI widget from a
# clone needs Node.js)
pip install ".[all]"

# Optional: the evaluation suite for the AI assistant (the agentic-workflow
# benchmark)
pip install ./evals
```

`pip install .` alone installs the headless engine (`aiflow.core`, with its
HDF5 result cache) without the GUI or the assistant.  The
extras are `ai` (the assistant and its tool server), `database` (the SQL
databases), `discovery` (node discovery with sim-atlas), `gui` (which includes
`ai`, `database` and `discovery`) and `all`.

> **Python 3.12+** required. Installing from a clone also needs **Node.js** to build the `aiflow.gui` widget; install it with your system package manager or from [nodejs.org](https://nodejs.org). The released wheel and sdist ship the built widget and need no Node.js.

### Node libraries

Nodes beyond aiflow's standard library (`aiflow.core.stdlib`) come from node
libraries: Python packages of nodes, installed on their own.  A library that
registers itself with an entry point in the `aiflow.node_libraries` group,
naming its package or subpackage, as aiflow does for its standard library, is
found as soon as it is installed:

```toml
# the node library's pyproject.toml
[project.entry-points."aiflow.node_libraries"]
my_nodes = "my_nodes"
```

Any other installed package of nodes is named by its module under
**Settings → Node libraries** in the GUI.  See
[Node libraries](docs/getting-started.md#node-libraries).

### Development install

For working on aiflow itself, install the packages in editable mode together with the test tooling, then the pre-push hook that runs the fast unit tests.  Without Node.js the install skips the widget build with a warning, which is enough for work on the Python side:

```bash
python -m venv .venv && . .venv/bin/activate
pip install --upgrade "pip>=25.1"   # for --group
pip install -e ".[all]" --group dev
pre-commit install
```

### Working directly from source (without pip install)

If you prefer to use the cloned source without installing, set `PYTHONPATH` so Python can find the packages:

```bash
# Run from inside the cloned aiflow directory
export PYTHONPATH="$(pwd)/src:$(pwd)/evals/src"
```

Verify the installation:

```python
from aiflow.core import Workflow, as_function_node

@as_function_node
def Double(x: float = 0.0):
    result = x * 2
    return result

wf = Workflow("hello")
wf.compute = Double(x=21.0)
wf.run()
print(wf.compute.outputs.result.value)  # 42.0
```

---

## Quick Start

Define node functions with a decorator, compose them into a workflow, and run:

```python
from aiflow.core import Workflow, as_function_node, group_node

@as_function_node
def Add(x: float = 0.0, y: float = 0.0):
    result = x + y
    return result

@as_function_node
def Mul(a: float = 1.0, b: float = 1.0):
    product = a * b
    return product

# Bundle a sub-workflow into a reusable node
@group_node("out")
def ScaledAdd(x: float = 1.0, scale: float = 2.0):
    wf = Workflow("ScaledAdd")
    wf.add = Add(x=x, y=1.0)
    wf.mul = Mul(a=wf.add.outputs.result, b=scale)
    return wf.mul

# Top-level workflow — edges are wired automatically
wf = Workflow("demo")
wf.scaled_add   = ScaledAdd(x=3.0, scale=5.0)   # (3 + 1) * 5 = 20
wf.final_offset = Add(x=wf.scaled_add.outputs.out, y=100.0)

result = wf.run()   # → 120.0

wf.save(".")              # writes demo.py
wf2 = Workflow.load("demo.py")
assert wf2.run() == result
```

---

## Beyond DAGs: functional control flow

Pure DAGs cannot express loops or conditionals. aiflow extends the model by letting a node be **passed as a typed input** to another node (`: Node` annotation). The receiving function gets the live node object and can call it repeatedly — enabling for-loops, while-loops, and conditional branching without leaving the graph model.

### For-loop — parameter sweep

`Sweep` receives a template node and sweeps one of its inputs over a list of values, returning one record per value (`Map` returns just the results):

```python
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Sweep

@as_function_node
def Scale(x: float = 1.0, factor: float = 2.0):
    result = x * factor
    return result

wf = Workflow("parameter_sweep")
wf.template = Scale(factor=3.0)          # template — factor is fixed
wf.sweep = Sweep(
    node=wf.template,                    # ← a node, not a value
    input_label="x",
    values=[1.0, 2.0, 3.0, 4.0],
)
wf.run()
print(wf.sweep.outputs.records.value[0])   # {'x': 1.0, 'result': 3.0, 'error': None}
```

`pandas.DataFrame(records)` turns the records into a table.

### While-loop — convergence iteration

`WhileLoop` calls a node repeatedly until it says it is done. The step returns `(new_x, done: bool)`; the loop starts from the step's own `x` and feeds each `new_x` back into it.

```python
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import WhileLoop

@as_function_node
def SqrtStep(x: float = 1.0, tolerance: float = 1e-6):
    x_new = 0.5 * (x + 2.0 / x)          # Heron's method for sqrt(2)
    converged = abs(x_new - x) < tolerance
    return x_new, converged

wf = Workflow("convergence")
wf.step     = SqrtStep(x=1.0, tolerance=1e-6)
wf.converge = WhileLoop(step=wf.step, max_steps=100)
wf.run()
print(wf.converge.outputs.x.value)   # ≈ 1.4142135623730951  (sqrt(2))
```

The same pattern gives lazy `if/else`: `Branch` receives two alternative nodes and runs only the one its condition selects.

---

## Application Cases

### Materials science — a potential-energy scan

Domain nodes (structures, calculators, analysis) come from a node library; the
example defines a toy one itself.  It scans the Lennard-Jones energy of a dimer
over a range of distances, with one record per distance, as a reproducible,
cacheable graph:

```python
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Sweep
from aiflow.core.stdlib.utilities import Linspace


@as_function_node
def LennardJones(distance: float = 3.8, epsilon: float = 0.0104, sigma: float = 3.4):
    energy = 4 * epsilon * ((sigma / distance) ** 12 - (sigma / distance) ** 6)
    return energy


wf = Workflow("dimer_scan")
wf.distances  = Linspace(x_min=3.2, x_max=6.0, num_points=15)
wf.lj_tmpl    = LennardJones()
wf.scan       = Sweep(node=wf.lj_tmpl, input_label="distance", values=wf.distances)
wf.run()
records = wf.scan.outputs.records.value   # [{"distance": 3.2, "energy": ..., "error": None}, ...]
```

### Scientific parameter sweeps

Connect a simulation node to `Map` (or `Sweep`) to run it over temperatures,
pressures, concentrations, or any other parameter:

```python
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Map
from aiflow.core.stdlib.executors import ThreadPoolExecutor
from aiflow.core.stdlib.utilities import Linspace


@as_function_node
def ThermalEnergy(temperature: float = 300.0, n_atoms: int = 100):
    energy = 1.5 * n_atoms * 8.617e-5 * temperature   # eV
    return energy


wf = Workflow("temperature_sweep")
wf.temperatures = Linspace(x_min=300.0, x_max=1200.0, num_points=10)
wf.energy_tmpl  = ThermalEnergy(n_atoms=256)
wf.pool         = ThreadPoolExecutor(max_workers=4)
wf.results      = Map(
    node=wf.energy_tmpl,
    input_label="temperature",
    values=wf.temperatures,
    executor=wf.pool,   # leave out to run the iterations one after another
)
wf.run()
```

### Visual workflow editor

Launch the Jupyter GUI to edit and run workflows interactively:

```python
from aiflow.gui import PyironFlow

flow = PyironFlow(
    wf_list=[wf],            # pass existing workflows
    workflow_path="./wf",    # directory for saving/loading
)
flow.gui                     # renders the widget in a Jupyter cell
```

The canvas shows nodes as cards, ports as coloured handles, and edges as draggable connections. Double-clicking a group node expands it to reveal its inner workflow.

### AI-assisted workflow generation

The AI panel in `aiflow.gui` is backed by `aiflow.ai`: an agent (Claude Code or
any OpenAI-compatible model) that writes a workflow from a natural-language
request, validates it, and repairs it until it builds and runs. It composes
workflows from the installed node libraries and those named in the `discovery`
settings (Settings → Node libraries: installed packages, by module name), and writes its
own nodes when there is none. `aiflow.ai` itself does not depend
on any node library: it finds them through `aiflow.discovery`, where a library
registers itself.  The agentic-workflow benchmark that evaluates the assistant
lives in `evals/`.

```python
from aiflow.discovery import get_discovery

discovery = get_discovery()          # every discovered library, as the assistant sees them
print([library.name for library in discovery.libraries()])
print(discovery.search("energy")[:5])   # the nodes the agent picks from
```

---

## Package Overview

| Distribution | Import name | Role |
|--------------|-------------|------|
| `aiflow` | `aiflow.core` | Graph, node, edge, workflow engine, hash-based result caching |
| | `aiflow.database` | PostgreSQL instance database: a result store with a queryable table |
| | `aiflow.discovery` | Node discovery: node libraries, their nodes, sim-atlas servers (extra `discovery`) |
| | `aiflow.ai` | AI workflow assistant, independent of any node library (extra `ai`) |
| | `aiflow.gui` | Jupyter visual editor (ReactFlow widget, extra `gui`) |
| `aiflow-evals` (`evals/`) | `aiflow_evals` | Evaluation suite for `aiflow.ai`: the agentic-workflow benchmark |

The widget's TypeScript sources live in `frontend/` and are compiled into
`src/aiflow/gui/static/` when aiflow is built.

---

## Documentation

Full documentation lives in [docs/](docs/):

- [Getting Started](docs/getting-started.md)
- [Concepts Overview](docs/concepts/overview.md) — graphs, nodes, edges, grouping, data flow
- [Execution Strategies](docs/execution/executors.md)

---

## License

BSD 3-Clause License — see [LICENSE](LICENSE) for details.
