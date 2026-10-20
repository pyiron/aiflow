# Workflow graph optimization guide

This guide explains how to structure aiflow workflows so the visual graph in the
GUI remains readable as the workflow grows.  It complements the authoring rules in
`llm_workflow_guide.md` (especially §3 Group nodes) with layout-level reasoning.

---

## 1. Why graph structure matters

The GUI renders the workflow as a directed acyclic graph using the ELK auto-layout
engine.  ELK routes every edge independently: an edge that skips two topological
layers produces a long diagonal line that visually crosses other edges and makes
it hard to see the data flow.

A second constraint comes from the GUI's output display: when you click **Run** on
a node, the result widget shows the node's single output.  If the node exposes
multiple output ports the display is ambiguous.  Terminal nodes (sink nodes with
no downstream consumers) therefore need exactly one output port.

---

## 2. The two hard criteria

**C1 — Single-output terminal nodes.**
Every sink node must expose exactly one output port.  A sink node is any node that
has no outgoing edges — it is the "answer" the user runs the workflow to obtain.
Typical sinks: a matplotlib `Figure`, an animation, a scalar pressure value.

If a natural result has several parts (e.g. seven analysis outputs), do **not**
bundle them into one group node with seven outputs.  Instead, create separate
single-output nodes for each part, or wrap each in a thin single-output group.

**C2 — Nearest-neighbour edges only.**
No edge should connect a node in layer N to a node in layer N+2 or beyond.
Every connection must go from layer N to layer N+1.

A *layer* here is informal — it means the topological depth of the node in the
data-flow graph.  Concretely: if you have to draw an arrow that skips over another
node, that is a skip-level edge and violates C2.

---

## 3. Diagnosing a workflow

**Identifying skip-level edges.**
List every connection in the workflow and check the source/target pair.  Any pair
where the target is more than one "hop" from the source in the topological order
is a skip-level edge.  Common culprits:

- A "setup" parameter (e.g. `charges`, `initial_structure`) produced early in the
  workflow and consumed by a late analysis node.
- A value used by both an engine node and an analysis node, wired separately to
  both.

**Identifying multi-output terminals.**
Find nodes that: (a) have more than one output port, and (b) have no outgoing
edges.  A group node with six analysis outputs is the most common offender.

---

## 4. Strategy A — Group nodes to compress layers

**When to apply:** three or more nodes share the same set of upstream inputs AND
all their outputs flow to the same downstream node.

**How:**  Wrap them in a `@group_node`.  The group replaces N individual nodes
with one node that exposes a clean set of named output ports.

```python
# Before — three top-level nodes, all feeding Lammps
wf.slab        = Surface(element=element, ...)
wf.electrolyte = add_water_film(electrode=wf.slab, ...)
wf.potential   = IonPotential(quasi_2d=True)
wf.pbc_cell    = ConfigurePBC(structure=wf.electrolyte,
                              charges=wf.potential.outputs.charges)
wf.Lammps      = Lammps(structure=wf.pbc_cell,
                        potential=wf.potential.outputs.water_potential, ...)

# After — one SimulationSetup group feeds Lammps
@group_node("structure", "water_potential", "bond_dict", "charges")
def SimulationSetup(element, size, vacuum, ..., metal_charge, quasi_2d):
    inner_wf = Workflow("SimulationSetup")
    inner_wf.cell      = ElectrochemicalCell(element=element, ...)
    inner_wf.potential = IonPotential(metal_charge=metal_charge, quasi_2d=quasi_2d)
    inner_wf.pbc       = ConfigurePBC(structure=inner_wf.cell,
                                      charges=inner_wf.potential.outputs.charges)
    return (inner_wf.pbc,
            inner_wf.potential.outputs.water_potential,
            inner_wf.potential.outputs.bond_dict,
            inner_wf.potential.outputs.charges)

wf.setup  = SimulationSetup(element='Al', ...)
wf.Lammps = Lammps(structure=wf.setup.outputs.structure,
                   potential=wf.setup.outputs.water_potential, ...)
```

The group compresses four nodes into one; the connection from `SimulationSetup`
to `Lammps` is a clean nearest-neighbour edge.

---

## 5. Strategy B — Context bundles to eliminate fan-out

**When to apply:** one upstream value (or a small set of values) is wired to
many distant downstream nodes.

**How:**  Introduce a `BuildXxxContext` function node that merges several values
into a single Python dict.  Downstream nodes each receive the dict and unpack
what they need.

```python
# Problem — three separate long-range edges from setup to each plot node
wf.plot_potential = PlotElectrostaticPotential(
    Data=wf.density, initial_structure=wf.setup.outputs.structure,
    charges=wf.setup.outputs.charges)              # ← skips Lammps + density

wf.plot_charge = PlotChargeDensity(
    Data=wf.density, charges=wf.setup.outputs.charges)  # ← same

# Solution — bundle once, distribute once
@as_function_node
def BuildDensityContext(density_data: dict, initial_structure, charges: dict):
    context = {"density_data": density_data,
               "initial_structure": initial_structure,
               "charges": charges}
    return context

wf.density_ctx    = BuildDensityContext(
    density_data=wf.density,
    initial_structure=wf.Lammps.outputs.initial_structure,  # passthrough
    charges=wf.Lammps.outputs.charges)                      # passthrough

wf.plot_potential = PlotElectrostaticPotential(context=wf.density_ctx)  # 1 edge
wf.plot_charge    = PlotChargeDensity(context=wf.density_ctx)           # 1 edge
wf.plot_water     = PlotWaterDensity(context=wf.density_ctx)            # 1 edge
```

**Rule:** bundle values that are *always consumed together*.  Do not bundle
unrelated values just to reduce edge count — that makes the dict opaque.

**Node signature change:** consumer nodes switch from multiple individual
parameters to a single `context: dict` and unpack inside:

```python
@as_function_node
def PlotElectrostaticPotential(context: dict, ...) -> Figure:
    Data              = context["density_data"]
    initial_structure = context["initial_structure"]
    charges           = context["charges"]
    ...  # computation unchanged
```

---

## 6. Strategy C — Passthrough ports to thread values through groups

**When to apply:** a value produced at layer N is needed at layer N+2, but the
layer-N+1 group node does not naturally process it.

**The problem:** `@group_node` cannot return an input parameter (sentinel) directly.
Returning a sentinel raises `TypeError: Return value must be a Node or Port`.

**How:**  Pass the value in as an extra group parameter, route it through a trivial
identity node inside the group, and expose it as an output port.

```python
# Define once at the top of the workflow cell
@as_function_node
def _Any(x):
    return x

@group_node("out", "electrode_forces", "initial_structure", "charges")
def Lammps(potential, structure, calc_dataclass, bond_dict=None,
           initial_structure=None, charges=None):        # ← extra passthrough inputs
    inner_wf = Workflow("Lammps")
    # ... normal Lammps nodes ...
    inner_wf.pass_structure = _Any(x=initial_structure)  # ← identity node
    inner_wf.pass_charges   = _Any(x=charges)
    return (inner_wf.lammps_output.outputs.out,
            inner_wf.electrode_force.outputs.electrode_forces,
            inner_wf.pass_structure,   # ← exposed as output
            inner_wf.pass_charges)

# Now the layer-N+2 analysis node connects to Lammps (nearest neighbour)
wf.density_ctx = EnrichDensityContext(
    trajectory        = wf.Lammps.outputs.out,
    initial_structure = wf.Lammps.outputs.initial_structure,  # no skip
    charges           = wf.Lammps.outputs.charges)
```

The threading is visible in the group's port list, which is intentional: it
documents that this value crosses the group boundary.

---

## 6b. Strategy D — `@as_out_dataclass_node` bundles for typed multi-field ports

**When to apply:** one group produces 3+ values that are all consumed by the
next group or several downstream nodes.  The alternatives are:

| Mechanism | Best for |
|---|---|
| Dict bundle (Strategy B) | Terminal function nodes; simple unpacking outside groups |
| `@as_out_dataclass_node` | Crossing group-node boundaries; typed fields; IDE autocomplete |

**The sentinel constraint** is the deciding factor when the bundle travels
*into* a `@group_node` factory.  Inside a factory every parameter is a
`_SentinelPort` — it cannot be subscripted (`d["key"]`) or accessed via
attribute (`d.field`).  A dict bundle therefore requires an ugly
`_GetKey(d=sentinel, key="field")` node per field.

An `@as_out_dataclass_node` sidesteps this completely: pass the sentinel to
the dataclass's own splitter node inside the group.

```python
# 1. Define the bundle at module scope (can be in data.py or the workflow cell)
from aiflow.core import as_out_dataclass_node

@as_out_dataclass_node
class SimSetupBundle:
    structure:       object = None
    water_potential: object = None
    bond_dict:       object = None
    charges:         object = None

# 2. Pack inside the producer group using an explicit-label function node
@as_function_node("sim_setup")
def _PackSetup(structure, water_potential, bond_dict, charges):
    return SimSetupBundle.pure_dataclass(
        structure=structure, water_potential=water_potential,
        bond_dict=bond_dict, charges=charges,
    )

# 3. Use the splitter inside the consumer group — valid node call on a sentinel
@group_node("out", "sim_setup")
def Lammps(sim_setup, calc_dataclass):
    inner_wf = Workflow("Lammps")
    inner_wf.unpacked = SimSetupBundle(input=sim_setup)   # ← splitter node
    inner_wf.run = CreateLammpsStructure(
        structure = inner_wf.unpacked.outputs.structure,  # ← typed output port
        potential = inner_wf.unpacked.outputs.water_potential,
        bond_dict = inner_wf.unpacked.outputs.bond_dict,
    )
    inner_wf.pass_setup = _Any(x=sim_setup)
    return inner_wf.run, inner_wf.pass_setup

# 4. At the outer workflow level, use another splitter to unpack for terminal nodes
wf.sim_parts   = SimSetupBundle(input=wf.Lammps.outputs.sim_setup)
wf.pressure_Al = ElectrodePressure(
    electrode_forces  = wf.Lammps.outputs.electrode_forces,
    initial_structure = wf.sim_parts.outputs.structure)  # 1 edge, not 2
```

**Comparison table:**

| Criterion | Dict bundle | `@as_out_dataclass_node` |
|---|---|---|
| Sentinel-safe inside group | Needs `_GetKey` per field | `Bundle(input=sentinel)` — one node |
| Static typing / IDE autocomplete | No | Yes |
| Extra splitter at outer level | None | 1 splitter node per consumer layer |
| Key-name typos | Silent `KeyError` | Error at instantiation |
| Matches existing aiflow patterns | Somewhat | Yes — same as `OutputCalcMD` |

**Rule:** use `@as_out_dataclass_node` when the bundle crosses a group boundary;
use a plain dict when the bundle stays inside function nodes.

---

## 7. The canonical three-layer pattern

For scientific MD/DFT workflows the combination of the three strategies produces
a clean three-layer graph:

```
Layer 1 — SimulationSetup   (parameter-only; structure build, potential, PBC)
Layer 2 — Simulation        (compute-heavy engine; exposes trajectory + passthroughs)
Layer 3 — Context + sinks   (context bundle followed by single-output analysis nodes)
```

```
SimulationSetup ─(4 ports)─→ Lammps ─(3 ports)─→ EnrichDensityContext ─→ PlotPotential
                                                                        ─→ PlotCharge
                                                                        ─→ PlotWater
                                     ──────────→ Animate
                                     ─(2 ports)→ PressureAl
                                     ─(2 ports)→ PressureNe
                 ────────────────────────────────────────────────────→ Plot3d
md_params ───────────────────→ Lammps
```

**Every edge connects nearest neighbours.  Every terminal node has one output.**

Compared to the equivalent flat workflow:

| Metric | Flat | Optimized |
|---|---|---|
| Top-level nodes | 14 | 9 |
| Skip-level edges | 6 | 0 |
| Multi-output terminal nodes | 1 (Analysis ×7) | 0 |

---

## 8. Anti-patterns to avoid

**The analysis mega-group.**  Wrapping all analysis nodes in one group and
exposing 7 outputs violates C1.  Every output that requires GUI display must be
its own terminal node.

**Wiring the same value to many distant nodes.**  If `charges` appears as a
direct input to four analysis nodes spread across the graph, those are four
skip-level edges.  Use Strategy B to bundle it.

**Relying on `@group_node` to return a sentinel.**  The sentinel objects passed as
factory arguments are not `Port` instances; returning one directly raises a
`TypeError` at group instantiation time.  Always route through `_Any`.

**Over-nesting groups.**  Groups are useful for compressing layers.  Adding a
group around a single node, or nesting three levels deep, makes it harder to
understand the data flow without expanding every group.  Two levels of nesting is
usually the maximum that stays readable.

---

## 9. Quick-reference

| Symptom | Strategy |
|---|---|
| Terminal node has more than one output | Split into separate single-output nodes (C1) |
| Edge skips 2+ topological layers | Bundle the carried value (B/D) or add a passthrough port (C) |
| 3+ nodes all feed the same downstream node | Group them (A) |
| Same value wired to many distant nodes | Context bundle (B) |
| Value needed 2 layers ahead | Passthrough port in the intermediate group (C) |
| Group factory raises `TypeError` on return | Value is a sentinel — route through `_Any` (C) |
| Bundle must cross a group boundary | Use `@as_out_dataclass_node` splitter (D), not a dict |
| Dict key access on a group parameter fails | Sentinel constraint — switch to dataclass splitter (D) |
