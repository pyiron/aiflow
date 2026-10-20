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
- **Parallel & remote execution** — thread pool, SLURM, and Work Queue executors out of the box
- **Rich node library** — `pyiron_nodes` ships nodes for math, plotting, DataFrames, and atomistic simulations
- **AI-assisted workflow generation** — `aiflow.ai` uses an LLM to search the node catalog and draft workflows from natural-language prompts

---

## Installation

aiflow is not yet published on PyPI. Install directly from GitHub with pip:

```bash
git clone https://github.com/pyiron/aiflow.git
cd aiflow

# aiflow with the GUI and the AI assistant (building the GUI widget from a
# clone needs Node.js),
# plus the temporary `core` alias that pyiron_nodes and the GUI still import
pip install ".[all]" ./core_shim

# Install the node library (lives in a separate repo)
pip install git+https://github.com/pyiron/pyiron_nodes.git

# Optional: pyiron_nodes support for the AI assistant, plus the
# agentic-workflow benchmark
pip install ./pyiron_ai_nodes
```

`pip install .` alone installs the headless engine (`aiflow.core`,
`aiflow.database`) without the GUI or the assistant.  The extras are `gui`,
`ai`, `mcp` (the assistant's tool server), `pandas`, `format`, `sqlalchemy`,
`neo4j` and `all`.

> **Python 3.11+** required. Installing from a clone also needs **Node.js** to build the `aiflow.gui` widget; install it with your system package manager or from [nodejs.org](https://nodejs.org). The released wheel and sdist ship the built widget and need no Node.js.

The simulation codes some `pyiron_nodes` nodes drive (LAMMPS and others) are not pip packages; see the `pyiron_nodes` repository for setting them up.

### Development install

For working on aiflow itself, install the packages in editable mode together with the test tooling, then the pre-push hook that runs the fast unit tests.  Without Node.js the install skips the widget build with a warning, which is enough for work on the Python side:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

### Working directly from source (without pip install)

If you prefer to use the cloned source without installing, set `PYTHONPATH` so Python can find the packages:

```bash
# Run from inside the cloned aiflow directory
export PYTHONPATH="$(pwd)/src:$(pwd)/core_shim:$(pwd)/pyiron_ai_nodes/src"
# pyiron_nodes still needs pip:
pip install git+https://github.com/pyiron/pyiron_nodes.git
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

`IterToDataFrame` receives a template node and sweeps one of its inputs over a list of values, collecting results in a DataFrame:

```python
from aiflow.core import Workflow, as_function_node
from pyiron_nodes.controls import IterToDataFrame

@as_function_node
def Scale(x: float = 1.0, factor: float = 2.0):
    result = x * factor
    return result

wf = Workflow("parameter_sweep")
wf.template = Scale(factor=3.0)          # template — factor is fixed
wf.sweep = IterToDataFrame(
    node=wf.template,                    # ← a node, not a value
    input_label="x",
    values=[1.0, 2.0, 3.0, 4.0],
)
wf.run()
# wf.sweep.outputs.df.value → DataFrame with columns x, result
```

### While-loop — convergence iteration

`loop_until` calls a node repeatedly until a stopping condition is met. The iterative step must return `(new_x, converged: bool)`; `loop_until` seeds `x` from the node's initial input value.

```python
import math
from aiflow.core import Workflow, as_function_node
from pyiron_nodes.controls import loop_until

@as_function_node
def SqrtStep(x: float = 1.0, tolerance: float = 1e-6) -> tuple[float, bool]:
    x_new = 0.5 * (x + 2.0 / x)          # Heron's method for sqrt(2)
    converged = abs(x_new - x) < tolerance
    return x_new, converged

wf = Workflow("convergence")
wf.step    = SqrtStep(x=1.0, tolerance=1e-6)
wf.converge = loop_until(
    recursive_function=wf.step,
    max_steps=100,
)
wf.run()
print(wf.converge.outputs.x.value)   # ≈ 1.4142135623730951  (sqrt(2))
```

The same pattern supports `if/else` branching: a function node that receives two alternative nodes and calls the appropriate one based on a condition.

---

## Application Cases

### Materials science — atomistic simulations

aiflow ships a complete node library for atomistic simulation workflows. The example below builds a Mg grain boundary, relaxes it with a machine-learning interatomic potential (GRACE), and computes formation energies across a set of Al defect concentrations — all as a reproducible, cacheable graph:

```python
from aiflow.core import Workflow
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.structure.transform import RepeatXYZ, RotateAxisAngle, Stack
from pyiron_nodes.atomistic.engine.ase import GRACE
from pyiron_nodes.atomistic.calculator.ase import Relax
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.math_utils import Linspace

wf = Workflow("mg_grain_boundary")
wf.bulk_mg     = Bulk(name="Mg", crystalstructure="hcp")
wf.grain1      = RepeatXYZ(structure=wf.bulk_mg.outputs.structure, repeat_x=2, repeat_y=2, repeat_z=3)
wf.grain2      = RotateAxisAngle(structure=wf.grain1.outputs.structure, angle=21.79)
wf.bicrystal   = Stack(bottom=wf.grain1.outputs.structure,
                        top=wf.grain2.outputs.structure)
wf.engine      = GRACE(model="GRACE-2L-OAT22")
wf.relax_tmpl  = Relax(engine=wf.engine)
wf.sweep       = IterToDataFrame(
    node=wf.relax_tmpl,
    input_label="structure",
    values=wf.bicrystal.outputs.structure,
)
wf.run()
```

### Scientific parameter sweeps

Connect a simulation node to `IterToDataFrame` to sweep over temperatures, pressures, concentrations, or any other parameter:

```python
from pyiron_nodes.math_utils import Linspace
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.atomistic.engine.lammps import LammpsEngine

wf = Workflow("temperature_sweep")
wf.temperatures   = Linspace(start=300.0, stop=1200.0, num=10)
wf.engine         = LammpsEngine()
wf.lammps_tmpl    = RunLammps(engine=wf.engine)
wf.results        = IterToDataFrame(
    node=wf.lammps_tmpl,
    input_label="temperature",
    values=wf.temperatures.outputs.linspace,
    executor=None,   # swap in ThreadPoolExecutor for parallel runs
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
    nodes_path="./nodes",    # custom node modules
    hash_nodes=True,         # enable result caching
)
flow.gui                     # renders the widget in a Jupyter cell
```

The canvas shows nodes as cards, ports as coloured handles, and edges as draggable connections. Double-clicking a group node expands it to reveal its inner workflow.

### AI-assisted workflow generation

The AI panel in `aiflow.gui` is backed by `aiflow.ai`: an agent (Claude Code or
any OpenAI-compatible model) that writes a workflow from a natural-language
request, validates it, and repairs it until it builds and runs. It composes
workflows from whatever node library the editor is pointed at (`nodes_path`),
and writes its own nodes when there is none. `aiflow.ai` itself does not depend
on any node library; `pyiron_ai_nodes` registers `pyiron_nodes` with it and
holds the agentic-workflow benchmark.

```python
from aiflow.ai.node_library import resolve_library

library = resolve_library()          # the installed plugin's library, or None
print(library.index()[:500])         # the catalogue the agent picks nodes from
```

---

## Package Overview

| Distribution | Import name | Role |
|--------------|-------------|------|
| `aiflow` | `aiflow.core` | Graph, node, edge, workflow engine |
| | `aiflow.database` | Hash-based result caching and persistent storage |
| | `aiflow.ai` | AI workflow assistant, independent of any node library (extra `ai`) |
| | `aiflow.gui` | Jupyter visual editor (ReactFlow widget, extra `gui`) |
| `pyiron_nodes` | `pyiron_nodes` | Pre-built nodes: math, plotting, DataFrames, atomistic simulations |
| `pyiron_ai_nodes` | `pyiron_ai_nodes` | `pyiron_nodes` support for `aiflow.ai`, and the agentic-workflow benchmark |
| `pyiron-core` (`core_shim/`) | `core` | Temporary alias for `aiflow.core`, for code written before the move; will be removed |

The widget's TypeScript sources live in `frontend/` and are compiled into
`src/aiflow/gui/static/` when aiflow is built.

---

## Documentation

Full documentation lives in [docs/](docs/):

- [Getting Started](docs/getting-started.md)
- [Concepts Overview](docs/concepts/overview.md) — graphs, nodes, edges, grouping, data flow
- [LLM Workflow Guide](docs/llm_workflow_guide.md) — complete API reference for node and workflow construction
- [Execution Strategies](docs/execution/executors.md)

---

## License

BSD 3-Clause License — see [LICENSE](LICENSE) for details.
