# aiflow — workflow & node construction guide (LLM reference)

## Imports

```python
from core import Workflow, as_function_node, group_node, PortList
from core.node import Node, GroupNode, RESERVED_PORTS   # RESERVED_PORTS = {"store","executor","debug"}
from core.graph import Graph
from core.edge import Edge
```

---

## 0. ALWAYS reuse nodes from pyiron_nodes — do not reinvent them

**Before defining any new node, search `pyiron_nodes` for an existing one.**
Reinventing nodes that already exist is the most common and most costly
mistake when constructing aiflow workflows.  `pyiron_nodes` contains
ready-to-use, tested nodes for maths, array manipulation, I/O, plotting,
control flow, atomistic structure building, DFT/MD engines, executors, and
more.  Only write a new `@as_function_node` (or dataclass node) when a
thorough search confirms that nothing equivalent exists.

### Package layout

```
pyiron_nodes/
  controls.py          IterToDataFrame, loop_until, iterate, pick_element,
                       ExtractList, Filter, GetAttribute, SetAttribute,
                       InputVector, Slice, Code, Print, Sleep
  math_utils.py        Add, Subtract, Multiply, Divide, Linspace, Arange,
                       Range, Sin, Cos, Mean, Sum, Array, Reshape, SVD,
                       DotProduct, Transpose, BSpline, WeightedHistogram, …
  utilities.py         Index, Prepend, Append, GetItem, ListOf,
                       ListOfStrings, ListOfIntegers, ListOfFloats,
                       ListOfBooleans
  dataframe.py         ReadDataFrame, ReadCSV, GetColumnFromDataFrame,
                       GetRowsFromDataFrame, MergeDataFrames,
                       ApplyFunctionToSeries, DisplayDataFrame
  plotting.py          Plot, MultiPlot, Scatter, Histogram, PlotDataFrame,
                       PlotDataFrameXY, ShowArray, LinearFittingCurve,
                       Subplot, Title, MergePlots
  executors.py         ThreadPoolExecutor, ProcessPoolExecutor, ForkExecutor,
                       SingleNodeExecutor, FluxClusterExecutor,
                       SlurmExecutor, SubgraphExecutorNode
  databases/
    node_hash_db.py    CreateDB, ShowTable, GetNode, GetUpstreamGraph,
                       GetHash, DeleteDB
  atomistic/
    structure/build.py       Bulk, Surface, CubicBulkCell, HighIndexSurface
    structure/transform.py   Repeat, RepeatXYZ, ApplyStrain, CreateVacancy,
                             RotateAxisAngle, FixAtoms, FixSpecies,
                             LayerShift, Stack, Rattle, RattleLoop, Stretch,
                             StretchLoop, GenerateStrainedStructures
    engine/ase.py            EMT, M3GNet, GRACE, Ace, LammpsEngine
    engine/lammps.py         ListPotentials, CreateLammpsStructure,
                             CreateLammpsMDInput, RunLammpsCalculation,
                             ParseLammpsOutput
    engine/quantumespresso.py  calculate_qe, converge_energy_cutoff
    calculator/ase.py        Static, Relax, Minimize, StaticEnergy,
                             MapCalculatorOnStructures,
                             GenericOptimizerSettings
    calculator/data.py       (inp/out dataclass nodes for calculator I/O)
    property/elastic.py      ComputeElasticConstants,
                             StressStrainElasticConstants, ApplyVoigtStrain
    property/bulk.py         CalculateEVCurve, FitBirchMurnaghanEOS,
                             PlotEVCurve
    property/phonons.py      GenerateSupercells, phonopy, GetTotalDos,
                             GetThermalProperties, HasImaginaryModes, …
    property/calphy.py       SolidFreeEnergyWithTemp,
                             LiquidFreeEnergyWithTemp, FindMeltingTemperature,
                             PlotSolidLiquidFreeEnergy, InputClass,
                             CalphyDiagnostics, CalphyDiagnosticsTable,
                             PlotCalphyHysteresis,
                             EstimateCalphyTemperatureRange,
                             MeltingTemperature [group],
                             CalphyMeltingTemperatureSearch,
                             SuggestTemperatureWindow,
                             CalphyMeltingFromTrajectory,
                             CalphySystem, BuildCalphySystem,
                             ApplyTemperatureWindow, …
    thermodynamics/landau/   LinePhase, TemperatureLinePhase, IdealSolution,
                             PhasesFromDataFrame, CalcPhaseDiagram,
                             TransitionTemperature, PlotConcPhaseDiagram, …
    ml_potentials/fitting/linearfit.py
                             RunLinearFit, SplitTrainingAndTesting,
                             PredictEnergiesAndForces, SavePotential, …
    assyst2/                 ElementInput, FilterSize, SpaceGroupSampling,
                             CombineStructureSets, SaveStructures
  experiment/
    youngs_modulus.py    ConvertLoadToStress, CalculateYoungsModulus,
                         PlotStressStrain
  thermodynamics/
    cp_models.py       fit_G, compute_entropy, compute_cp, LoadGibbsData, …
  scipy_nodes/
    interpolate/…      BSpline interpolation nodes
```

### Choosing a LAMMPS potential

- Only installed potentials can run. When `./POTENTIALS.md` is present it lists
  all of them (`name` | species | pair_style); Grep it for your elements. A
  potential that is not listed is not installed, however well known it is.
- Select with `GetPotential(structure=..., type_filter=..., name_filter=...)`,
  taking the `name_filter` words from a listed name. Never invent a name.
- `GetPotential` and `ListPotentials` offer only potentials that cover **every
  species in `structure`**. For an interstitial, solute or adsorbate, pass the
  structure that already contains it. A pure host returns host-only potentials,
  and LAMMPS then fails with `KeyError: '<element>'` when the extra atom appears.

### Domain note — calphy melting temperatures

**For a melting point, use `MeltingTemperature` (group node).**  It takes only a
`structure` and a `potential` string, then runs the complete two-pass protocol
automatically: an NPT superheating ramp to find a safe starting window, a first
calphy pass to locate the crossing, and a second pass centred on that estimate.
The search bounds are fixed internally (100–6000 K) and wide enough to cover
everything from light metals to refractory metals such as W — do not add
`t_start` or `t_stop` arguments, those parameters no longer exist on this node.
Check `bracketed` before trusting `T_melt`: `True` means the crossing was measured
inside the sampled window; `False` means the second pass still missed and `T_melt`
is an extrapolation (escalate to `CalphyMeltingTemperatureSearch` with a manual
window in that case).  `Workflows/calphy_melt_auto_window.py` shows a complete
pipeline.

**Supercell size for calphy**: use at least `repeat_scalar=5` with `Repeat` (giving
500 atoms for an FCC conventional cell).  Smaller cells — 3×3×3 (108 atoms) —
can stochastically solidify or melt during the averaging phase and cause
`SolidifiedError` / `MeltedError` at temperatures where a larger cell would be
stable.  This is not a window-placement problem; it is a finite-size effect.

**Do not pick the temperature window yourself.**  The window is fragile in both
directions at once: reversible scaling holds the thermostat at `temperature` and
reaches `temperature_stop` by scaling the potential, so the solid leg is superheated
at the top and the liquid undercooled at the bottom.  A window that contains `T_m`
necessarily pushes both phases into metastability, and calphy does not degrade
gracefully when either gives up — it aborts with `MeltedError` or `SolidifiedError`,
saying nothing about where the window should have been.  `MeltingTemperature`
measures the window with `EstimateCalphyTemperatureRange` (an NPT ramp with the
*same* potential calphy will use) so you never guess.

**`CalphyMeltingTemperatureSearch` is the underlying search loop**, not the entry
point.  It takes a pre-built `InputClass` (with a manually chosen `temperature` and
`temperature_stop`), runs the solid and liquid legs, and turns every outcome into a
bound on `T_m`, then places the next window inside the resulting bracket — but it
cannot find a safe starting window on its own.  Use it only when `MeltingTemperature`
is not flexible enough: e.g., you already have a tight window from
`EstimateCalphyTemperatureRange` and need full control over sampling settings.
Check `converged` before using `T_melt`: `False` means the number is an
extrapolation, and `temperature_min` / `temperature_max` are then the window to
re-run in.

**A window can miss the melting point without anything failing at all.**  Above
`T_m` the liquid is the stable phase and sits at `temperature_min` quite happily,
while a defect-free periodic solid superheats past `temperature_max`; both legs
finish clean and produce two `G(T)` curves that never cross.  This is not rare —
`EstimateCalphyTemperatureRange` reports a *superheating* limit and leaves a 15 %
margin below it, which for `1995--Angelo-J-E--Ni-Al-H` is not enough and puts the
whole window above `T_m`.  `FindMeltingTemperature` returns the curves' closest
approach for this, i.e. a window endpoint, with a warning and no way to tell it
from a result.

The fix is a second pass, not a wider window (widening pushes both phases further
into metastability until one aborts).  `SuggestTemperatureWindow(temp_solid,
fe_solid, temp_liquid, fe_liquid)` takes any pair of legs and returns `T_melt`
plus `temperature_min` / `temperature_max` — named to match
`EstimateCalphyTemperatureRange`, so they drop straight into a fresh
`InputClass(temperature=…, temperature_stop=…)` — and a `bracketed` flag that is
`False` when `T_melt` is an extrapolation.  It refuses rather than guessing when
the curves are parallel or when the crossing lands more than
`max_extrapolation` (default 0.5) window-spans outside the sampled range.
`CalphyMeltingTemperatureSearch` uses it internally; wire it in explicitly when
running the manual `SolidFreeEnergyWithTemp` / `LiquidFreeEnergyWithTemp` route.

The manual route — `SolidFreeEnergyWithTemp` + `LiquidFreeEnergyWithTemp` +
`FindMeltingTemperature` — is still right when the window is already known, e.g.
for a phase diagram at fixed conditions.  `FindMeltingTemperature` intersects the
fitted `G_solid(T)` and `G_liquid(T)` curves and cannot tell a physical crossing
from an artefact, so two `InputClass` settings decide whether the answer means
anything:

- **The temperature window must bracket the expected melting point.**
  `temperature` / `temperature_stop` define the reversible-scaling sweep.  A
  window far below `T_m` still produces a crossing — of a solid against a
  "liquid" that is not a physical phase — and it is returned without a warning.
- **Keep the window narrow, too.**  Reversible scaling holds the thermostat at
  `temperature` and scales the potential by λ = `temperature`/T, so a low
  `temperature` means a small λ and a badly converged sweep.  Measured for fcc
  Al with `1999--Mishin-Y--Al`: 700→1100 K (λ = 0.64) gives a switching
  hysteresis of 2.2e-03 eV/atom, 100→1100 K (λ = 0.09) gives 5.6e-02 — 550×
  calphy's 1e-4 threshold, biasing `G` by +18 meV/atom.  Keep
  `temperature/temperature_stop ≳ 0.5`.  Do not go as wide as that bound
  allows, though: the liquid leg is anchored at `temperature`, so a window
  spanning λ = 0.5 asks for a liquid at half the melting point, which freezes
  and aborts with `SolidifiedError` (measured for Cu with
  `1985--Foiles-S-M--Ni-Cu`).  `EstimateCalphyTemperatureRange` keeps
  `temperature/temperature_stop` at `window_fraction` = 0.85 for that reason.
  It must be given an ASE-style `engine`, not a LAMMPS potential name; use
  `LammpsEngine(potential=...)` so the window is measured with the *same*
  potential calphy then runs — a window is only valid for the potential it came
  from.
- **Keep `melting_cycle=True` for the liquid leg** (the default).  It is what
  makes calphy melt the input structure at `temperature_high` and check that it
  actually melted.  With it off, the liquid free energy is computed for whatever
  configuration was handed in.
- **calphy can only issue one `pair_coeff` command**, because its
  reversible-scaling routine rewrites that single line into a
  `pair_style hybrid/scaled` pair to apply λ.  A `pair_style eam` (funcfl)
  catalogue entry instead carries one diagonal `pair_coeff i i <file>` line per
  element.  Such an entry works for a *single-element* structure — the node keeps
  the one file that structure needs and renumbers it onto type 1 — but a
  multi-element structure on a funcfl potential raises with a list of
  alternatives.  Prefer `eam/alloy`, `eam/fs` or `meam`, which map every type in
  one line.  `GetPotential(structure=...)` without filters returns the *first* catalogue
  entry, which is often an alloy potential (for Cu: `1985--Foiles-S-M--Ni-Cu`;
  for Al: a Ni-Al-H potential whose Al melts near 400 K).  Use `name_filter`
  to select a specific family:
  `GetPotential(structure=wf.bulk, type_filter="eam", name_filter="Mishin-Y--Cu", index=0)`
  If the task names a specific potential (`1999--Mishin-Y--Al--LAMMPS--ipr1`),
  pass it as a literal string to `LammpsEngine(potential=...)`.  For a variant
  that changes the element, prefer `GetPotential` with `name_filter` over
  guessing an analogous potential name string — name strings are not
  predictable from one element to another (e.g. Cu adds a `-1` suffix:
  `2001--Mishin-Y--Cu-1--LAMMPS--ipr1`).  Never guess a potential name; use
  `ListPotentials(structure=...)` or `GetPotential` with `name_filter`.

Both free-energy nodes emit a third `diagnostics` port carrying a
`CalphyDiagnostics` bundle.  Wire it into `CalphyDiagnosticsTable` (scalars and
calphy's own WARNING lines) and `PlotCalphyHysteresis` (forward vs. backward
`G(T)`) to check a run.  `rs_max_dissipation` above calphy's 1e-4 eV/atom
threshold means the switching was too fast or the structure changed — raise
`n_switching_steps` / `n_equilibration_steps`.  See `demo_workflows/calphy.json`
for the complete wiring.

**When a solid leg fails with `MeltedError`, do not re-run MD to find out why.**
calphy dumps the sweep trajectory every `n_print_steps` and only checks for
melting *after* the sweep, so the frames are all on disk.  The exception carries
the run directory both as a note and as an `exc.simfolder` attribute (which is
how `CalphyMeltingTemperatureSearch` reads it from inside its own `except` block); pass
it to `CalphyMeltingFromTrajectory(simfolder=...)` and it maps each frame onto
`T = temperature/λ`, classifies it with the same pyscal q6 test calphy uses, and
returns the temperature at which the solid fraction crossed 0.7 — at no
simulation cost.  Cap `temperature_stop` below that.  Run it on *successful*
solid legs too: partial melting biases `G` without raising anything, and a large
`rs_max_dissipation` cannot say where along the sweep it happened.  It needs
`n_print_steps > 0` (the default 1000 is fine) and a two-temperature (`ts`-mode)
run — an `fe`-mode failure has no temperature axis to place the event on.

### How to search for a node

```bash
# 1. Search by function name or keyword in the source
grep -rn "def MyNode\|def.*keyword" /path/to/pyiron_nodes/ --include="*.py"

# 2. List all node definitions in a module
grep -n "^def \|^@as_function_node\|^@as_inp_dataclass\|^@as_out_dataclass" \
     pyiron_nodes/controls.py

# 3. Search by input/output type
grep -rn "Atoms\|pd.DataFrame\|np.ndarray" pyiron_nodes/ --include="*.py" -l
```

### How to import and use an existing node

```python
# Import by full module path — the node name is the class name (PascalCase)
from pyiron_nodes.controls      import IterToDataFrame, loop_until
from pyiron_nodes.math_utils    import Linspace, Add, Mean
from pyiron_nodes.plotting      import Plot, PlotDataFrame
from pyiron_nodes.executors     import ThreadPoolExecutor
from pyiron_nodes.dataframe     import ReadDataFrame, GetColumnFromDataFrame
from pyiron_nodes.atomistic.structure.build     import Bulk
from pyiron_nodes.atomistic.engine.ase          import EMT
from pyiron_nodes.atomistic.calculator.data     import OutputSEFS
from pyiron_nodes.atomistic.calculator.generic  import ApplyEngine, CreateSEFSContainer

from core import Workflow

# Energy vs. lattice constant for fcc Al with the EMT potential.
wf = Workflow("lattice_scan")
wf.engine            = EMT()
wf.lattice_constants = Linspace(x_min=3.9, x_max=4.2, num_points=10)
# `Bulk` acts as a *template*: `a` is left unset and IterToDataFrame supplies
# one value per iteration, collecting the resulting structures in a DataFrame.
wf.bulk       = Bulk(name="Al", crystalstructure="fcc", cubic=True)
wf.scan       = IterToDataFrame(
    node=wf.bulk, input_label="a", values=wf.lattice_constants
)
wf.structures = GetColumnFromDataFrame(df=wf.scan, column_name="structure")
wf.container  = CreateSEFSContainer(structures=wf.structures)
wf.calculated = ApplyEngine(sefs_container=wf.container, engine=wf.engine)
wf.results    = OutputSEFS(input=wf.calculated)
wf.plot       = Plot(x=wf.lattice_constants, y=wf.results.outputs.energies)
```

---

## 1. Function nodes

Decorate a plain Python function with `@as_function_node`.  
Each function parameter becomes an **input port**; the return variable name
becomes the **output port label** (inferred from the `return` statement).

```python
@as_function_node
def Add(x: float = 0.0, y: float = 0.0) -> float:
    result = x + y
    return result          # output port is named "result"

@as_function_node("out")   # explicit output label
def Scale(value: float, factor: float = 2.0) -> float:
    return value * factor

# Multiple outputs → return a tuple; label each by inferred name or explicit list
@as_function_node
def MinMax(values: list):
    minimum = min(values)
    maximum = max(values)
    return minimum, maximum  # ports: "minimum", "maximum"
```

### ⚠️ Type hints are mandatory — the GUI cannot render input boxes without them

**Every parameter of every `@as_function_node` and `@group_node` must carry a
type annotation.**  The GUI inspects the annotation to decide what widget to
draw next to a port:

| Annotation | GUI widget |
|------------|------------|
| `str` | text input |
| `int` | integer spinner |
| `float` | number input |
| `bool` | checkbox |
| `Literal["a", "b"]` | dropdown |
| none / complex type | connection socket only (no input box) |

A missing annotation does not raise an error, but the port silently becomes
connection-only: the user must wire an edge to set its value and cannot type a
literal into the GUI.  For parameters like `temperature`, `n_steps`, or
`element` this is a serious usability loss.

**Rules:**
- Annotate *all* scalar parameters (`str`, `int`, `float`, `bool`).  Complex
  objects (ASE `Atoms`, trajectories, node outputs) that are always connected
  via an edge may omit the annotation.
- Use `Optional[T]` (or `T | None` on Python ≥ 3.10) when `None` is a valid
  value; `Optional[str] = None` renders a text input that the user can leave
  blank.
- **Do NOT add `from __future__ import annotations`** to any module that
  contains a `@group_node` factory or a `@as_function_node` with a `: Node`-typed
  parameter.  That future-import turns every annotation into a plain string at
  parse time.  A parameter annotated `: Node` (or any Node subclass) becomes the
  string `"Node"`, which breaks the self-edge injection that `IterToDataFrame` and
  similar higher-order nodes depend on.  `Optional` and `Literal` resolve correctly
  without the future import on all supported Python versions — just import them
  from `typing` at the top of the module.
- `@group_node` factory parameters follow the same rule — they become the
  outer boundary ports that users see on the canvas.

```python
# WRONG — no type hints; GUI shows sockets only, no text boxes
@as_function_node
def MyNode(element, n_steps=1000, temperature=300.0):
    ...

# CORRECT — GUI shows text box for element, spinners for the numbers
from __future__ import annotations
from typing import Optional
from core import as_function_node

@as_function_node
def MyNode(element: str, n_steps: int = 1000, temperature: float = 300.0):
    ...
```

---

### Internal imports — nodes must be self-contained

Each node function executes in an isolated namespace where only the aiflow
decorators and `Node` are pre-seeded.  **Any third-party library the function
body uses must be imported inside the function body itself.**  Do not rely on
module-level imports being available at execution time.

```python
@as_function_node
def Normalize(values: list):
    import numpy as np          # must be here, not only at module level
    arr = np.asarray(values, dtype=float)
    normalized = arr / arr.max()
    return normalized
```

This applies to numpy, pandas, matplotlib, scipy, and any other package.
Module-level `import numpy as np` is fine for readability but is not
sufficient on its own — duplicate the import inside the function body.

### Enum-like string inputs — `Literal` type annotation

When a parameter accepts only a fixed set of string values, annotate it with
`Literal` so the GUI can render it as a dropdown and static checkers can
validate it:

```python
from __future__ import annotations
from typing import Literal
from core import as_function_node

@as_function_node
def InterstitialSite(site_type: Literal['octahedral', 'tetrahedral'] = 'tetrahedral'):
    positions = {
        'octahedral':  [0.5, 0.0, 0.0],
        'tetrahedral': [0.25, 0.25, 0.25],
    }
    if site_type not in positions:
        raise ValueError(f"site_type must be 'octahedral' or 'tetrahedral', got {site_type!r}")
    frac_pos = positions[site_type]
    return frac_pos
```

Use `from __future__ import annotations` at the top of the module so the
annotation is evaluated lazily — this avoids `NameError` when `Literal` is
referenced before the import is processed in some runtime contexts.

### Output label inference vs. explicit labels

`@as_function_node` infers output port names from the variable names in the
`return` statement.  This works for any simple name or tuple of names:

```python
@as_function_node
def MinMax(values: list):
    minimum = min(values)
    maximum = max(values)
    return minimum, maximum   # ports: "minimum", "maximum" — inferred automatically
```

Supply explicit labels in the decorator **only when the return expression is not
a valid Python identifier** — e.g. an arithmetic expression, a subscript, or a
function call:

```python
@as_function_node("result")          # required: "value * factor" is not an identifier
def Scale(value: float, factor: float = 2.0):
    return value * factor

@as_function_node(["sin_val", "cos_val"])   # required: function calls are not identifiers
def SinCos(theta: float):
    return math.sin(theta), math.cos(theta)
```

### Rules
- Parameters **with** a default → port is pre-initialised and `ready=True`.
- Parameters **without** a default → port is `NotData` (`ready=False`) and
  must receive a value or edge before the node can run.
- The decorator returns a **class** (not a function).  Instantiate it to get a
  node object: `node = Add(x=1.0, y=2.0)`.
- `RESERVED_PORTS = {"store", "executor", "debug"}` are special parameter
  names with framework meaning (see §6).  They may appear in a function
  signature; if so they are passed to the function normally.
- **`label` is also a reserved name** and cannot be used as an input port.
  Use a different name (e.g. `title`, `name`, `tag`) if your function needs
  a string label parameter.

### Variable number of inputs — `PortList`

When a node takes "N inputs of the same kind" — several structures to merge,
an arbitrary number of values to collect — declare **one** parameter with a
`PortList` default instead of a fixed row of optional parameters
(`x1, x2=None, x3=None, …`).  A `PortList` parameter expands into a variable
number of real input ports that the user can grow, rename and remove in the
GUI with the **+** button on the node and the **✕** on each dynamic row.

```python
from core import as_function_node, PortList

@as_function_node("result")
def Combine(c: str, inputs_list: PortList = PortList[str](["a", "b"]), d: str = "test") -> list:
    # inputs_list arrives as an ordered dict {port label -> port value}
    result = list(inputs_list.values())
    return result
```

The declaring parameter itself is **not** a port the user sees or connects to;
the labels it carries are.  `Combine` above shows input ports `c, a, b, d` —
the dynamic ports appear **in place of the declaration**, so clicking **+**
gives `c, a, b, inputs_list_1, d` and `d` stays last.

Inside the function body the parameter is an ordered `dict`, never a list and
never `NotData`.  Iteration order follows the port order, and a declaration
with no ports yields `{}`.

**Constructing from code.** The declaration accepts three forms; all are
applied before any child-port value, so keyword order does not matter:

```python
Combine(inputs_list=["a", "b", "c"])          # set the port labels
Combine(inputs_list={"a": 1, "b": 2})         # set labels *and* values
Combine(inputs_list=PortList(["a", "b"]))     # replace the whole declaration
Combine(a=wf.load, b=2.5)                     # values for existing dynamic ports
```

Connect an edge to a **dynamic port**, never to the declaration:
`Combine(a=wf.load)` is right, `Combine(inputs_list=wf.load)` raises.

**Always give the ports a type.**  `item_type` decides whether the GUI draws an
input box at all: an untyped `PortList` gives connection-only sockets, so the
user can wire an edge to a port but cannot type a value into it.  `str` gives a
text field, `int`/`float` a number field, `bool` a checkbox and
`Literal["a", "b"]` a dropdown — including on ports added later with **+**.
Leave `item_type` unset only when the ports really do carry arbitrary objects.

Three equivalent spellings; prefer the shorthand:

```python
items: PortList = PortList[str](["a", "b"])           # shorthand (preferred)
items: PortList = PortList(["a", "b"], item_type=str) # explicit keyword
items: PortList[str] = PortList(["a", "b"])           # type on the annotation
items: PortList[str]                                  # typed, no ports yet
```

`PortList(labels, item_type=None, prefix=None, required=True)`:

- `item_type` — type applied to every dynamic port, as above.
- `prefix` — base for auto-generated names; defaults to the parameter name,
  which is why the **+** button produces `inputs_list_1`.
- `required=True` (default) makes each dynamic port behave like an undefaulted
  parameter: unwired it is `NotData`, and running raises.  `required=False`
  passes `None` instead.

**Rules.**
- Dynamic port names share one namespace with the static ports, so a declared
  or renamed label may not collide with another parameter, with
  `RESERVED_PORTS`, with `label`/`self`, or with a `PortCollection` attribute
  (`items`, `keys`, `values`, `add`, `node`, `ports`).  Collisions raise at
  node construction.
- Outputs are always fixed — `PortList` applies to inputs only.
- Several `PortList` parameters in one signature are supported; each group of
  ports stays contiguous.
- Use `node.inputs["a"].value = 1`, not `node.inputs.a = 1`, for dynamic ports
  whose names might shadow a `PortCollection` method.

`PortList` also works as a `@group_node` factory parameter — see §3.

---

## 2. Workflow construction

```python
wf = Workflow("my_workflow")
wf.description = "One-paragraph markdown description of what this workflow does."
```

Set `wf.description` to a markdown string immediately after creating the
workflow.  It is saved as a module-level docstring in the `.py` file, loaded
back automatically, and shown as a rendered markdown preview in the GUI.
See §9 for full details and formatting rules.

Nodes are added by **attribute assignment**.  The attribute name becomes the
node's label inside the graph.

```python
wf.add   = Add(x=1.0, y=2.0)          # scalar inputs
wf.scale = Scale(value=wf.add.outputs.result, factor=3.0)   # port reference → edge
wf.mm    = MinMax(values=some_list_node.outputs.data)
```

### Edge inference rules (applied at assignment time)

| Value type assigned to an input port | Result |
|--------------------------------------|--------|
| `Port` object (`node.outputs.<name>`)| Direct edge: source port → target port |
| `Node` object (single output)        | Edge using that one output port |
| `Node` object (multi-output)         | **Error** — must specify port explicitly |
| `Node` typed-port (type is `Node`)   | Edge using the `"self"` handle |
| Scalar / literal                     | Sets the port value; no edge |

**Correct ways to wire edges at assignment:**

```python
# 1. Port reference (always unambiguous)
wf.b = NodeB(inp=wf.a.outputs.result)

# 2. Node reference (only when the source has exactly one output)
wf.b = NodeB(inp=wf.a)

# 3. Pass as input to a Node-typed port
@as_function_node
def Wrap(node: Node): ...
wf.w = Wrap(node=wf.a)   # creates edge via "self" handle
```

**After assignment, edges are immutable.**  To re-wire, rebuild the workflow.

### Label naming
Labels become the node's identity in the graph, appear in saved `.py` files,
and are shown in the GUI.  **Use descriptive, domain-specific names.**

```python
# Bad — conveys no meaning
wf.grp  = ScaledAdd(x=3.0, scale=5.0)
wf.n1   = Add(x=wf.grp.outputs.out, y=100.0)

# Good — self-documenting
wf.scaled_add    = ScaledAdd(x=3.0, scale=5.0)
wf.final_offset  = Add(x=wf.scaled_add.outputs.out, y=100.0)
```

### Label uniqueness
If the requested label already exists, `Workflow._unique_label` appends `_1`,
`_2`, … automatically.  Avoid relying on this; give nodes explicit distinct names.

### Accessing nodes after creation
```python
wf.add          # the node object
wf.add.inputs   # PortCollection
wf.add.outputs  # PortCollection
wf.add.inputs.x.value   # current value of port "x"
```

---

## 3. Group nodes

Use `@group_node(*output_aliases)` to bundle an inner workflow into a single
reusable node with named boundary ports.

```python
from core import Workflow, group_node, as_function_node

@group_node("out")
def AddAndScale(x: float = 1.0, factor: float = 2.0):
    wf = Workflow("AddAndScale")
    wf.add   = Add(x=x, y=1.0)
    wf.scale = Scale(value=wf.add.outputs.result, factor=factor)
    return wf.scale           # the return value defines the output boundary port
```

### Rules
- The decorator argument(s) are the **output boundary port names** (must match
  the number of returned values).
- The function body builds an inner `Workflow`.  The inner workflow's node
  labels become the subgraph's node labels.
- Every function parameter becomes an **input boundary port** on the group.
- Return a node (single output) or a port (`wf.node.outputs.port`); for
  multiple outputs return a tuple.
- **Do not** reference outer-scope variables inside the function body — the
  body runs in isolation.  External values must come through parameters.

### Instantiation
```python
wf.grp = AddAndScale(x=3.0, factor=5.0)       # scalar inputs
wf.grp = AddAndScale(x=wf.prev.outputs.val)    # port wired to outer node
```

Keyword-only call (no positional arguments supported).

### How external inputs reach inner nodes

External inputs (Node or Port values) are **not** wired as graph edges inside
the subgraph.  Instead, they are injected into the inner node's ports at
execution time via `GroupNode._forward_inputs()`.  As a consequence, inner
nodes have `input.connected = False` during execution — this is expected and
handled correctly by the storage layer.

### Pitfall: inner node label must not match the outer GroupNode label

The output alias passed to `@group_node` becomes the outer node's label in the
parent workflow.  If an inner node inside the subgraph shares that label, the
GUI edge-filtering code treats it as a hidden inner node and drops all edges
connected to the outer GroupNode from the canvas.

```python
# BAD — inner label "energies" collides with outer alias
@group_node("energies")
def ComputeEnergies(df, mu):
    inner = Workflow("ComputeEnergies")
    inner.energies = SomeNode(df=df)   # ← same string as the outer alias
    return inner.energies

# GOOD — inner label is distinct from the outer alias
@group_node("energies")
def ComputeEnergies(df, mu):
    inner = Workflow("ComputeEnergies")
    inner.formation = SomeNode(df=df)
    return inner.formation
```

### Pitfall: name scalar parameters after the inner port they feed

A group binds a **scalar** parameter to its inner port by *name* first; when no
inner node has a port of that name, it falls back to searching the subgraph for
a port that happens to hold the *same value*.  That fallback is what makes a
renamed parameter dangerous: `potential_index=0` finds any boolean port
(`0 == False`), so the regenerated workflow code wires the parameter to an
unrelated port and the group silently changes meaning.

```python
# BAD — no inner port is called "potential_index"; the binding is guessed
@group_node("system")
def SystemWithPotential(potential_index=0, cubic=True):
    inner.crystal   = Bulk(name="Al", cubic=cubic)          # has orthorhombic=False
    inner.catalogue = GetPotential(structure=inner.crystal, index=potential_index)

# GOOD — the parameter is named for the port it feeds
@group_node("system")
def SystemWithPotential(index=0, cubic=True):
    inner.catalogue = GetPotential(structure=inner.crystal, index=index)
```

Port values (external Node/Port inputs) are unaffected — they are bound through
sentinels, by position in the body, not by value.  Two inner nodes needing the
same *scalar* parameter is also fine at build time, but only the first is
recorded, so regenerated code hardcodes the literal in the second.

### Variable number of group inputs — `PortList`

A factory parameter may be a `PortList` (see §1).  Pass it straight to the
inner node that declares one; the group's surface ports mirror the inner
node's dynamic ports, so **+**, rename and remove on the group act on both
sides at once.

```python
@group_node("result")
def CombineGroup(inputs_list: PortList = PortList[str](["a", "b"])):
    wf = Workflow("CombineGroup")
    wf.combine = Combine(inputs_list=inputs_list)
    return wf.combine

wf.g = CombineGroup(inputs_list=["x", "y"], x=1, y=2)   # labels, then values
```

The declaration is applied before the child values, so `x=1, y=2` in the same
call reach the ports the `inputs_list=["x", "y"]` argument just created.
Give the surface declaration the same `item_type` as the inner one, or the
group's ports lose their input boxes.  Only the pass-through shape is
supported: one `PortList` parameter forwarded to exactly one inner `PortList`
port.

### Nesting
Group nodes can be nested freely:

```python
@group_node("result")
def Outer(a: float = 0.0):
    wf = Workflow("outer")
    wf.inner = AddAndScale(x=a, factor=2.0)
    wf.final = Add(x=wf.inner.outputs.out, y=10.0)
    return wf.final

wf.top = Outer(a=wf.upstream.outputs.value)
```

> **Visual quality**: for strategies on keeping group-structured workflows
> visually clean (nearest-neighbour edges, single-output terminal nodes, context
> bundles, passthrough ports), see
> [`docs/workflow_optimization_guide.md`](workflow_optimization_guide.md).

---

## 4. Manual graph construction (low-level)

When building a `Graph` directly (e.g. in `restore_node_from_database` or
graph-manipulation code) use `Graph.add_node` / `Graph.add_edge`:

```python
graph = Graph(label="my_graph")
graph.add_node(add_node)
graph.add_node(scale_node)
graph.add_edge(Edge(
    source="add",   sourceHandle="result",
    target="scale", targetHandle="value",
))
```

`Edge` fields:
- `source` / `target` — node labels (strings) as they appear in `graph.nodes`
- `sourceHandle` — output port label on the source node; use `"self"` when
  the downstream port is `Node`-typed
- `targetHandle` — input port label on the target node

`add_node` auto-renames on collision (`label → label_1`).  Check
`label in graph.nodes` first to avoid unintended duplicates.

---

## 5. Running a workflow

```python
result = wf.run()        # topological execution, returns output of sink node(s)
```

**`wf.run()` vs `node.pull()`**

| Call | When to use |
|------|-------------|
| `wf.run()` | Execute a complete **Workflow** from the outside. This is the standard way to trigger a workflow. |
| `node.pull()` | Inside a **higher-order node function** only — pull a specific plugged-in node on demand, executing all of its upstream dependencies first. |

```python
# Correct outer usage
result = wf.run()

# Correct inner usage (inside a higher-order node body)
@as_function_node("results")
def sweep(calculator: Node, x_values: list):
    results = []
    for x in x_values:
        calculator.inputs.x.value = x
        results.append(calculator.pull())   # pull inside the function body
    return results
```

Do **not** call `node.pull()` as a substitute for `wf.run()` at the top level.

`wf.run()` accepts optional arguments:
```python
wf.run(
    db=db_connection,      # InstanceDatabase for hash-based caching
    executor=executor_obj, # concurrent.futures-compatible executor
    verbose=True,
)
```

Nodes run in **topological order**.  A node whose inputs are not ready raises
`ValueError` at execution time.

---

## 6. Reserved ports

`RESERVED_PORTS = {"store", "executor", "debug"}` have framework meaning and
are **excluded from hash computation**.

| Port | Type | Default | Behaviour |
|------|------|---------|-----------|
| `store` | `bool` | `False` | When `True` and a DB is attached, node outputs are cached by hash |
| `executor` | `object` | `None` | When set to a `concurrent.futures`-compatible executor and not declared in the function signature, the function is dispatched via `executor.submit()` |
| `debug` | `bool` | `False` | Reserved for future use |

**Making a slow node stoppable.**  Pressing Stop in the GUI cancels a run
*between* nodes: the node already executing runs to completion, because Python
cannot interrupt a call in progress.  Two tools close that gap.

- A node that shells out to an engine should call `core.run_external()` instead
  of `subprocess.run()`.  It runs the command in its own process group and kills
  the group on Stop, so the MPI ranks die too rather than being orphaned by a
  signal that only reached `/bin/sh`.  The LAMMPS, VASP and Quantum ESPRESSO
  nodes already do this.
- A node that does its long work *inside* the interpreter — an ASE MD loop, a
  `calphy` routine, a long relaxation — has no child process to kill.  Mark it
  **isolated** and the node body runs in a forked child that Stop can kill
  outright.  From the GUI: the node's `Ports ▾` menu, *Run isolated
  (stoppable)*; nodes with it on carry a `⧉` mark in their header.  In a node
  definition, `@as_function_node(..., isolate=True)` — `RunASEMD`, `RunNEB`,
  `Minimize` and the `calphy` free-energy nodes already ship this way.

```python
@as_function_node("out", isolate=True)
def Minimize(structure, engine, ...):
    ...
```

  The flag is inert outside a stoppable run: `wf.run()` from a script or
  notebook never forks, so breakpoints, prints and unpicklable return values
  keep working.  It only takes effect when a Stop button exists to press.  When
  it does apply, the node's *return value* must be picklable — fine for arrays
  and dataclasses, not for a node returning a live widget or an open file.
  Because it forks rather than spawning, unpicklable *inputs* (a loaded GRACE or
  MACE calculator) never cross the process boundary and the model is not
  reloaded.  POSIX only.

  Wiring a `ForkExecutor` node into the `executor` port still works and is the
  escape hatch when you want the executor to be visible on the canvas; an
  explicitly wired executor always wins over the flag.

- A node running on a **cluster executor** (`SlurmExecutor`,
  `FluxClusterExecutor`) is stopped by cancelling its job — `scancel` via pysqa
  — which `pyiron_nodes/executors.py` registers with `core.attach_stopper()`.
  Note that this cancels every job in that executor's cache directory.
- On an executor that can neither be killed nor cancelled — a
  `ThreadPoolExecutor`, say — Stop cannot interrupt work already in progress.
  The run then *waits for that node to finish* and says so in the log, rather
  than abandoning a future that would later write into the node's output port.
  Turn on *Run isolated* for such a node to make it stoppable.

Either way the stopped node is reported as `Cancelled`, not `Failed`, and every
node still queued behind it is marked `Cancelled` too.

**Adding reserved ports dynamically** (e.g. from the GUI):
```python
node.inputs.add("store", port_type=bool, default=False, value=True, has_explicit_default=True)
```

When these ports exist **in the function signature** (like `IterToDataFrame`'s
`executor: type = None`), they behave as normal parameters and are passed to
the function.  When added dynamically, they are handled by the framework and
**not** passed to the function.

### Design rules for `store`

**Computationally expensive nodes — expose `store`.**
Add a `store` input to nodes whose outputs are worth caching (e.g.
relaxations, DFT calculations).  The preferred way is to declare it in the
function signature so users can toggle it via the GUI:

```python
@as_function_node
def Relax(structure: Atoms, engine, opt_mode: str = "full",
          store: bool = False) -> OutputCalcOpt:
    ...
```

For inner nodes inside a `@group_node` that are not in the function signature,
add the port dynamically after instantiation:

```python
inner.relaxed = Relax(structure=structure, engine=engine)
inner.relaxed.inputs.add("store", port_type=bool, default=False,
                          value=True, has_explicit_default=True)
```

**Template nodes used inside loops — don't declare `store`; switch it on deliberately.**
A node passed as a template to a higher-order function (e.g.
`RelaxStructuresDataFrame`, `IterToDataFrame`) should not declare `store` in its
signature, so storing every cell is a deliberate choice and never a default.
Setting the reserved port on the template (the `store` toggle in the canvas's
`Ports ▾` menu, or `set_reserved_port(node, "store", True)`) makes the sweep
store **every cell**: one row per executed instance, with its outputs, linked
to the sweep through `master_hash`.  A re-run restores stored cells instead of
recomputing them, and the Database panel lists a sweep's cells via its **Cells**
button.  Use it for expensive templates; leave it off for cheap ones.
`wf.storage_enabled = False` turns it off with the rest of the recording.

On a cluster executor (`SlurmExecutor`), cells are check-pointed in the
database even without `store`: each is submitted under its own hash and
recorded as `Submitted` first.  After a crashed kernel, **Collect ready** in the
Database panel completes them, and re-running the sweep re-attaches to running
jobs instead of submitting them again.  With `SlurmExecutor(non_modal=True)` the
sweep submits every cell and returns at once; the next run collects what has
finished.

```python
from core.node import set_reserved_port

# template — store every cell (expensive relaxations)
wf.relax_template = Relax(engine=wf.grace_engine, opt_parameters=wf.settings)
set_reserved_port(wf.relax_template, "store", True)

# expensive single computation — enable store
wf.bulk_relax = Relax(structure=wf.bulk_mg, engine=wf.grace_engine,
                      opt_parameters=wf.settings)
wf.bulk_relax.inputs.add("store", port_type=bool, default=False,
                          value=True, has_explicit_default=True)
```

---

## 7. Node-typed inputs — functional loops inside a DAG

DAGs do not support native loops.  The functional pattern is to pass a
**partially-wired node as a parameter** to a higher-order function node.  The
receiving node runs the template node repeatedly with different input values.

### Port semantics for `node: Node` inputs

When a function parameter is annotated with `: Node` (or any `Node` subclass),
the edge is wired to the node's **`"self"` handle** rather than to one of its
output ports.  The receiving function gets the live node object itself.

```python
from core import Node, as_function_node

@as_function_node
def LoopUntil(recursive_function: Node, max_steps: int = 10):
    x = recursive_function.inputs.x.value    # read the current input value
    for i in range(max_steps):
        x, done = recursive_function(x)       # run the node with a new value
        if done:
            break
    return x
```

Inside the function body you can:
- Read current input values: `node.inputs.<port_name>.value`
- Set an input and pull: `node.inputs.x.value = v; node.pull()` — preferred; resolves all dependencies of the node before running it
- Run the node with new inputs by calling it: `node(val)` (positional) or
  `run_closure_with_input(node, port_name=val)` (keyword, from `core.node`)
- Access outputs after a run: `node.outputs.<port_name>.value`

**Node isolation guarantee:** before the node object is passed to the higher-order
function, aiflow makes a shallow copy of it.  Mutations to input values inside the
function body do not affect the original node in the workflow graph.

**GroupNode port exposure:** a `@group_node` factory function only exposes the ports
declared in its own parameter list.  If a higher-order consumer (e.g. `IterToDataFrame`
or a custom `Node`-typed function) needs to set a port on the template, that port
**must** appear as a parameter of the factory function.

```python
# WRONG — 'x' is not exposed; IterToDataFrame cannot set it
@group_node("result")
def shift_square(offset=0.0):
    wf = Workflow("ss")
    wf.sh = Shift()                            # 'x' is an inner port, not exposed
    wf.sq = Square(x=wf.sh.outputs.shifted)
    return wf.sq

# CORRECT — 'x' is a factory parameter, so it becomes an outer boundary port
@group_node("result")
def shift_square(x=0.0, offset=0.0):          # ← x added here
    wf = Workflow("ss")
    wf.sh = Shift(x=x, offset=offset)         # ← wired in
    wf.sq = Square(x=wf.sh.outputs.shifted)
    return wf.sq

wf.pipeline = shift_square(offset=1.0)
wf.sweep = IterToDataFrame(node=wf.pipeline, input_label="x", values=[...])
```

**`Node`-typed connected inputs cannot themselves be swept:** if a node has an input
port of type `Node` that is already connected (via a self-edge), `IterToDataFrame`
cannot use that node as a template — the framework sets `port._value = NotData` for
connected `Node`-typed ports, so the inner node fails with
`ValueError: Input '...' is not ready`.  Work around this by wrapping the composition
in a `@group_node` that exposes only the scalar input to be swept.

### For-loop over a list (`IterToDataFrame` pattern)

```python
@as_function_node
def IterToDataFrame(
    node: Node,          # the computation template
    input_label: str,    # which input port to sweep
    values: list,        # the sweep values
    executor=None,       # optional concurrent.futures executor for parallel runs
):
    results = []
    for val in values:
        node.inputs.__setattr__(input_label, val)
        out = node.run()
        results.append(copy(out))
    return pd.DataFrame(results)
```

### Wiring a loop node in a workflow

```python
@as_function_node
def Scale(x: float = 1.0, factor: float = 2.0):
    result = x * factor
    return result

wf = Workflow("parameter_sweep")
wf.scale_template = Scale(factor=3.0)          # template node with fixed factor
wf.sweep = IterToDataFrame(
    node=wf.scale_template,                     # ← passes the node object via "self" edge
    input_label="x",
    values=[1.0, 2.0, 3.0, 4.0],
)
```

The `scale_template → sweep` edge uses handle `"self"` because `node` is
`Node`-typed; `sweep` receives the live `Scale` instance, not one of its
outputs.

### Sweeping several inputs at once

`input_label` may name several ports, comma-separated.  Every element of
`values` is then a tuple with one entry per label, and the DataFrame gets one
column per label.  `input_label` stays a plain string, so it remains an
editable text field on the canvas.

```python
wf.sweep = IterToDataFrame(
    node=wf.scale_template,
    input_label="x,factor",
    values=[(1.0, 2.0), (1.0, 3.0), (2.0, 2.0), (2.0, 3.0)],
)
```

A value may also be a dict keyed by label (`{"x": 1.0, "factor": 2.0}`); its
keys must match `input_label` exactly.  `values` cannot be typed on the canvas,
so wire it in.  For an ad-hoc grid use
`InputVector(vec="[(1.0, 2.0), (2.0, 3.0)]")`; for a cartesian product, a node
such as `benchmark.BenchmarkGrid`, which returns one dict per cell.  A tuple
of the wrong length, or a dict with the wrong keys, raises `ValueError` before
the first iteration, which means before anything is queued.

**Type `input_label`; don't wire it.**  The swept ports belong to the sweep: it
sets them for every cell and puts the template's own values back afterwards.
With a typed `input_label` the canvas knows them before anything runs and
hides them on the template, because a value entered there would do nothing.
In code, setting one on the template logs a warning that it is ignored.

**`store` on a template stores every cell** (see §6 design rules): each loop
iteration becomes its own database row, linked to the sweep, and is restored
instead of recomputed on the next run.  Leave it off unless the template is
expensive.

### Parallel execution with `IterToDataFrame`

By default `IterToDataFrame` runs iterations **sequentially**.  Pass a
`concurrent.futures`-compatible executor to run them in parallel.

```python
from pyiron_nodes.executors import ThreadPoolExecutor

wf = Workflow("parallel_sweep")
wf.scale_template = Scale(factor=3.0)
wf.pool  = ThreadPoolExecutor(max_workers=4)
wf.sweep = IterToDataFrame(
    node=wf.scale_template,
    input_label="x",
    values=[1.0, 2.0, 3.0, 4.0],
    executor=wf.pool,          # ← iterations run in parallel
)
```

Two practical choices from `pyiron_nodes/executors.py`:

| Executor | Best for |
|----------|----------|
| `ThreadPoolExecutor(max_workers=N)` | I/O-bound or GIL-releasing work: LAMMPS, Quantum ESPRESSO, file I/O.  N jobs run simultaneously; threads share memory so the calculator object is not reloaded. |
| `ProcessPoolExecutor(max_workers=N)` | CPU-bound pure-Python work needing true parallelism.  Return values must be picklable; engines that hold unpicklable objects (GRACE, MACE) cannot use this executor. |

For nodes that do long work **inside the interpreter** (ASE MD loops, calphy), wire
in a `ForkExecutor` node (also in `executors.py`) or annotate the node with
`isolate=True` — the run then becomes stoppable via the GUI Stop button.  See §6
for details.

### `iterate` — list-returning variant

`iterate(node, input_label, values, executor=None)` has the same signature and
parallel-execution support as `IterToDataFrame` but returns a plain Python `list`
instead of a `pd.DataFrame`.  Use it when downstream nodes expect a list, or when
the results are not tabular.

### Why template nodes cannot receive outer-workflow inputs via edges

Template nodes are **reference-only**: the execution engine detects that all
their outgoing edges carry `sourceHandle="self"` and **skips them** during
graph execution.  This means any data edge wired from the outer workflow INTO
a template node's input ports is **never processed** — the template is not
executed in the outer graph, so its outer ports are never updated from those
edges.

```python
# WRONG — the edge wf.engine → wf.template.inputs.engine is skipped at runtime
wf.engine   = LammpsEngine(...)
wf.template = my_group_node(engine=wf.engine)   # creates an edge that is NEVER resolved
wf.result   = my_sweep(node=wf.template, ...)   # template's engine port stays None/NotData
```

There are two correct patterns for supplying fixed inputs to a template.

#### Pattern A — Encapsulate fixed inputs inside the `@group_node`

Move computations that produce fixed inputs (potential lookup, engine creation,
reference structure, etc.) *inside* the factory function.  They are driven by
the factory's own parameters, which **are** forwarded correctly via
`_forward_inputs` when the template is called.

This pattern also enforces the **single-source-of-truth** principle: each
material parameter (element, crystal structure) appears exactly once — in the
factory signature — and all derived quantities flow from it internally.  The
outer workflow has no duplicate copies that could diverge.

```python
@group_node("vacancy_formation_energy_eV")
def vacancy_energy(
    element: str = "Al",
    crystalstructure: str = "fcc",
    repeat_scalar: int = 2,
):
    inner = Workflow("vac_energy")
    # element and crystalstructure have one source; potential and engine are derived here
    inner.unit_cell = Bulk(name=element, crystalstructure=crystalstructure, cubic=True)
    inner.potential = GetPotential(structure=inner.unit_cell, type_filter="eam", index=0)
    inner.engine    = LammpsEngine(potential=inner.potential.outputs.potential_name)
    inner.supercell = Repeat(structure=inner.unit_cell, repeat_scalar=repeat_scalar)
    inner.vacancy   = CreateVacancy(structure=inner.supercell, index=0)
    ...
    return inner.vfe

# outer workflow: element and crystalstructure appear exactly once
wf.template = vacancy_energy(element="Al", crystalstructure="fcc", repeat_scalar=2)
wf.result   = converge_vacancy_size(vacancy_node=wf.template, threshold_eV=0.001)
```

#### Pattern B — Pass fixed inputs to the consumer, not the template

When fixed inputs come from other outer-workflow nodes and cannot be moved
inside the group node, accept them as **data inputs on the consumer
`@as_function_node`** and set them on the template's outer ports inside the
function body.  Setting `port.value = x` marks the port ready (`ready=True`)
and the value is forwarded to the inner nodes by `_forward_inputs` when the
template is next called.

```python
@as_function_node("df")
def gsfe_sweep(node: Node, reference_surface, reference_energy: float, engine, values):
    # Set fixed inputs on the template's outer ports — not via outer-workflow edges
    node.inputs.reference_surface.value = reference_surface
    node.inputs.reference_energy.value  = reference_energy
    node.inputs.engine.value            = engine
    records = []
    for sv in values:
        node.inputs.shift_y.value = sv       # update the sweep variable
        gsfe = node()
        records.append({"shift_y": sv, "gsfe_mJ_per_m2": gsfe})
    return pd.DataFrame(records)

wf = Workflow("gsfe_line_scan")
# element appears once — in wf.ref_surface — and everything else is derived from it
wf.ref_surface  = Surface(element="Al", surface_type="fcc111",
                           size="1 2 10", vacuum=20, orthogonal=True)
wf.potential    = GetPotential(structure=wf.ref_surface, type_filter="eam", index=0)
wf.engine       = LammpsEngine(potential=wf.potential.outputs.potential_name)
wf.ref_energy   = StaticEnergy(structure=wf.ref_surface, engine=wf.engine)
wf.shift_values = Linspace(x_min=0.0, x_max=1.0, num_points=21)

wf.template     = stacking_fault_at_shift()   # no outer-workflow inputs wired here
wf.gsfe_results = gsfe_sweep(
    node=wf.template,
    reference_surface=wf.ref_surface,             # wired to consumer, not template
    reference_energy=wf.ref_energy.outputs.energy,
    engine=wf.engine,                              # wired to consumer, not template
    values=wf.shift_values,
)
```

Note: `GetPotential` only needs the chemical species, so any structure containing
the right element (surface, bulk, supercell) works.  Use the structure you already
have rather than creating a separate bulk node purely for the potential lookup.

### For-loop pattern — custom sweep node

When `IterToDataFrame` is not sufficient (multiple fixed inputs, structured
output, or logic beyond a simple sweep), write a custom `@as_function_node`
sweep.  Use Pattern B above: fixed inputs as data ports on the consumer,
sweep variable mutated directly on the template.

Checklist:
- Annotate the template parameter as `: Node` so the framework creates a
  `"self"` edge rather than a data edge.
- The return value of a DataFrame is not a bare variable name — supply an
  explicit output label: `@as_function_node("df")`.
- Mutate only the sweep variable (`node.inputs.<label>.value = val`) on each
  iteration; fixed inputs are set once before the loop.
- Call the template with `node()` and collect the scalar return value.

```python
@as_function_node("df")
def gsfe_sweep(node: Node, reference_surface, reference_energy: float, engine, values):
    import pandas as pd
    node.inputs.reference_surface.value = reference_surface   # fixed — set once
    node.inputs.reference_energy.value  = reference_energy
    node.inputs.engine.value            = engine
    records = []
    for sv in values:
        node.inputs.shift_y.value = sv   # sweep variable — updated each iteration
        records.append({"shift_y": sv, "gsfe_mJ_per_m2": node()})
    return pd.DataFrame(records)
```

### Built-in convergence loop — `loop_until`

`controls.py` provides a ready-made `loop_until` node for simple convergence jobs.

**Contract**: the template node must return a **2-tuple `(value, done: bool)`**.
`loop_until` repeats the call until `done` is `True` or `max_steps` is reached,
then exposes the final `value` as its output.

```python
from pyiron_nodes.controls import loop_until
# loop_until(recursive_function: Node, max_steps: int = 10)
```

A self-contained example using the companion `recursive` node (also in
`controls.py`), which returns `(x + 1, x + 1 >= stop_at)`:

```python
from pyiron_nodes.controls import loop_until, recursive

wf = Workflow("counter_loop")
wf.counter  = recursive(x=0, stop_at=5)          # template: returns (x+1, done)
wf.converge = loop_until(recursive_function=wf.counter, max_steps=20)
wf.run()
# wf.converge.outputs.x.value == 5
```

To use `loop_until` with a custom node, define the function so it returns
`(result_value, converged: bool)`:

```python
@as_function_node
def RefineEstimate(x: float = 0.0, target: float = 1.0, step: float = 0.1):
    x_new = x + step
    done  = abs(x_new - target) < 1e-3
    return x_new, done

wf = Workflow("refinement")
wf.refine   = RefineEstimate(target=1.0, step=0.1)
wf.converge = loop_until(recursive_function=wf.refine, max_steps=50)
```

**When to use `loop_until` vs. a custom convergence node:**

- **`loop_until`** — when convergence depends only on the *current* return value
  and the template itself can signal `done`.  Right choice for DFT energy-cutoff
  convergence, geometry relaxation steps, or any fixed-point iteration.
- **Custom `@as_function_node`** — when the stopping criterion requires a
  **history** of outputs (e.g. `|energy[-2] - energy[-1]| < threshold`), or when
  you need to return multiple named outputs (convergence flag, history list, final
  parameter value).  See the pattern below.

### While-loop pattern — convergence node

Use a custom `@as_function_node` with an internal while/for loop and a break
condition.  The template is called repeatedly, and a convergence variable on
the template's outer port is updated each iteration.

Checklist:
- **Pattern A is preferred**: move fixed inputs (potential, engine) inside the
  `@group_node` so the convergence function only receives `node: Node` and
  numeric control parameters (`threshold_eV`, `max_repeat`).  The function
  body becomes simpler and cannot accidentally forget to re-set a fixed input.
- Read the starting value of the convergence variable before the loop:
  `n = node.inputs.repeat_scalar.value`.
- Update it before each call: `node.inputs.repeat_scalar.value = n`.
- Collect both the output values and the corresponding parameter values for
  later inspection; return them as named outputs.
- Return multiple outputs with inferred names: `return converged, final_n,
  history` — no explicit label needed when all return expressions are valid
  Python identifiers.

```python
@as_function_node
def converge_vacancy_size(
    vacancy_node: Node,
    threshold_eV: float = 0.001,
    max_repeat: int = 6,
):
    n = vacancy_node.inputs.repeat_scalar.value   # read starting size
    energy_lst = [vacancy_node()]                  # evaluate at starting size
    size_lst   = [n]
    for _ in range(max_repeat):
        n += 1
        vacancy_node.inputs.repeat_scalar.value = n
        energy_lst.append(vacancy_node())
        size_lst.append(n)
        if abs(energy_lst[-2] - energy_lst[-1]) < threshold_eV:
            break
    converged_vfe = energy_lst[-1]
    final_n = n
    return converged_vfe, final_n, energy_lst, size_lst   # ports named by identifier

wf = Workflow("vacancy_convergence")
wf.template = vacancy_energy(element="Al", crystalstructure="fcc", repeat_scalar=2)
wf.result   = converge_vacancy_size(vacancy_node=wf.template, threshold_eV=0.001)
```

### Single-source-of-truth principle

Every piece of data should have **one source node** in the outer workflow.  All
consumers derive from it via edges.  Duplicating a literal (e.g. `element="Al"`
in two separate nodes) creates an inconsistency risk that is invisible to the
framework.

The structural solution is Pattern A: if two consumers need the same input, let
one be a factory parameter of a `@group_node` that encapsulates both consumers.
When that is not possible (the consumers live at the outer workflow level),
create one node that computes or holds the shared value, and wire it to all
consumers that need it.

```python
# WRONG — element appears in two places that can silently diverge
wf.bulk      = Bulk(name="Al", crystalstructure="fcc", cubic=True)
wf.potential = GetPotential(structure=wf.bulk, ...)
wf.template  = vacancy_energy(element="Al", ...)   # duplicate — can get out of sync

# CORRECT — element is a single factory parameter; potential is derived internally
wf.template  = vacancy_energy(element="Al", crystalstructure="fcc", repeat_scalar=2)

# CORRECT — for the outer workflow, derive everything from one structure node
wf.ref_surface = Surface(element="Al", ...)
wf.potential   = GetPotential(structure=wf.ref_surface, ...)   # derived from ref_surface
wf.ref_energy  = StaticEnergy(structure=wf.ref_surface, ...)   # same ref_surface
```

### Generalizability principle — never hardcode element names inside node bodies

A workflow is generic when switching from one material system to another requires
changing **one value**, not editing many node bodies.  The most common violation
is embedding a chemical element symbol, crystal structure type, or surface
orientation as a string literal *inside* a custom node function body.

**Rule:** Every system-specific string that could vary between materials must be a
**parameter** of the node, not a literal inside the body.  This applies to:
- Chemical element symbols (`"Ga"`, `"Al"`, `"N"`)
- Crystal structure names (`"fcc"`, `"wurtzite"`)
- Surface orientations (`"fcc111"`, `"(0001)"`)
- Any other per-material identifier

**Diagnostic check:** scan every `@as_function_node` and `@group_node` body you
write.  If you see a string literal that is an element symbol or structure type,
it should be a parameter instead.

```python
# WRONG — "Ga" is hardcoded in the body; switching to Al requires editing the function
@as_function_node
def AddGaAdatoms(slab, n_adatoms: int = 1):
    for i in range(n_adatoms):
        atoms.append("Ga")           # hardcoded element — must change for every system
        ...

# CORRECT — cation is a parameter; switching to Al only requires passing cation="Al"
@as_function_node
def AddCationAdatoms(slab, cation: str = "Ga", n_adatoms: int = 1):
    for i in range(n_adatoms):
        atoms.append(cation)         # generic — works for any cation
        ...
```

**Node naming:** use generic names (`AddCationAdatoms`, `RemoveCationSurfaceAtom`)
rather than element-specific ones (`AddGaAdatoms`) so the node name itself does
not need to change when the material changes.

**Workflow level — single-source-of-truth for element strings:**

Once all nodes accept `cation`/`anion` as parameters, apply the single-source-of-truth
principle: use `Identity` nodes at the top of the workflow so each element string
appears exactly once.  Wire the output to every downstream node.

```python
# WRONG — "Ga" appears in every node call; switching to Al requires N edits
wf.bulk_struct = BuildBinaryWurtziteBulk(cation="Ga", anion="N", ...)
wf.pristine    = BuildBinaryWurtziteSlab(cation="Ga", anion="N", ...)
wf.slab_plus1  = AddCationAdatoms(slab=wf.pristine, cation="Ga", ...)
wf.slab_minus1 = RemoveCationSurfaceAtom(slab=wf.pristine, cation="Ga")

# CORRECT — "Ga" appears once; change Identity(x="Ga") → Identity(x="Al") to switch
wf.cation      = Identity(x="Ga")
wf.anion       = Identity(x="N")

wf.bulk_struct = BuildBinaryWurtziteBulk(
    cation=wf.cation.outputs.x, anion=wf.anion.outputs.x, ...
)
wf.pristine    = BuildBinaryWurtziteSlab(
    cation=wf.cation.outputs.x, anion=wf.anion.outputs.x, ...
)
wf.slab_plus1  = AddCationAdatoms(
    slab=wf.pristine, cation=wf.cation.outputs.x, ...
)
wf.slab_minus1 = RemoveCationSurfaceAtom(
    slab=wf.pristine, cation=wf.cation.outputs.x
)
```

After this redesign, the entire workflow switches from GaN to AlN by changing
`Identity(x="Ga")` to `Identity(x="Al")` (and updating lattice constants, which
are unavoidably system-specific).  A reference implementation is in
`demos/surface_phase_diagram.py`.

---

## 8. Dataclass nodes

Dataclass decorators bridge typed Python dataclasses and the port system,
making structured inputs/outputs first-class citizens of the DAG.
**Do not add `@dataclass` yourself** — both decorators apply it internally.

### `@as_inp_dataclass_node` — structured input assembler

One input port per field; single output port `output` holding the assembled
instance.

**Constraints for inp dataclasses (enforced by the GUI):**
- Every field must have a **default value or factory**.
- Field types must be **primitive Python types** (`str`, `int`, `float`,
  `bool`) or **other inp dataclass nodes** (to build hierarchies).
  Complex objects (`Atoms`, arrays, etc.) belong in `@as_out_dataclass_node`
  or plain `@as_function_node` outputs.
- Use `EmptyArrayField()` from `core.data_fields` when a field is a
  list/array that needs a safe mutable default.

```python
from core import as_inp_dataclass_node
from core.data_fields import EmptyArrayField

@as_inp_dataclass_node
class SimConfig:
    temperature: float = 300.0
    pressure:    float = 1.0
    steps:       int   = 1000

# SimConfig is now a Node class — no @dataclass needed:
wf.config = SimConfig(temperature=500.0, steps=5000)
# → input ports:  temperature, pressure, steps
# → output port:  output  (SimConfig instance)
```

**Downstream use:** annotate the receiving parameter with the dataclass type;
aiflow automatically unwraps the node to its dataclass value:

```python
@as_function_node
def RunSim(config: SimConfig):
    ...   # receives a SimConfig dataclass instance, not the node

wf.sim = RunSim(config=wf.config.outputs.output)
```

### `@as_inp_dataclass_node` hierarchy

Inp dataclasses can nest other inp dataclasses:

```python
@as_inp_dataclass_node
class PotentialConfig:
    name:   str   = "EAM"
    cutoff: float = 6.5

@as_inp_dataclass_node
class RunConfig:
    potential: Optional[PotentialConfig] = None
    steps:     int                       = 1000
```

The nested field defaults to `None` and is filled by wiring the inner node in
(`wf.run_config = RunConfig(potential=wf.potential_config, steps=5000)`) — this
is how `InputClass` in `property/calphy.py` carries `md`, `tolerance`,
`nose_hoover` and `berendsen`.  Do **not** try
`PotentialConfig.pure_dataclass()` as the default: that helper exists only on
`@as_out_dataclass_node` classes (see below).

### `@as_out_dataclass_node` — result splitter

One `input` port accepting a dataclass instance; **one output port per
field**.  Field types are unrestricted (arrays, objects, etc. are fine).
Defaults are optional for output fields.

```python
from core import as_out_dataclass_node
from core.data_fields import EmptyArrayField

@as_out_dataclass_node
class LammpsOutput:
    energy: float = 0.0
    volume: float = 0.0
    stress: list  = EmptyArrayField()

# Positional arg or keyword arg both work for the single "input" port:
wf.lammps_output = LammpsOutput(wf.lammps_runner)           # positional
wf.lammps_output = LammpsOutput(input=wf.lammps_runner.outputs.result)  # explicit
# → output ports: energy, volume, stress
```

### `pure_dataclass(**kwargs)` helper

**`@as_out_dataclass_node` classes only** — an `@as_inp_dataclass_node` class
has no `pure_dataclass` (nor `dataclass`), and calling it raises
`AttributeError`.  Returns a **raw dataclass instance** (not a node).  Use this
inside `@as_function_node` bodies to construct the return value:

```python
@as_function_node
def RunLammps(inp: LammpsInput) -> LammpsOutput:
    # ... run simulation ...
    result = LammpsOutput.pure_dataclass(energy=-1.5, volume=66.3, stress=[0.0]*6)
    return result    # aiflow distributes fields to output ports automatically
```

Field distribution depends on the **output label**: with labels inferred (as
above) each field becomes its own port, but an *explicit* label keeps the whole
instance on one port — which is what to use when the bundle should travel as a
unit and be split later by the out-dataclass node itself:

```python
@as_function_node("system")               # explicit label → a single port
def BuildCalphySystem(structure: Atoms, liquid_structure: Atoms, potential: str):
    return CalphySystem.pure_dataclass(structure=structure, ...)

wf.parts = CalphySystem(input=wf.bundle.outputs.system)   # split it again
```

**Modifying an inp dataclass value:** use `dataclasses.replace()`.  It returns a
copy, so one settings node can feed several consumers that each need one field
changed, without any of them mutating the shared value:

```python
from dataclasses import replace

@as_function_node("inp")                  # explicit: the copy stays one port
def ApplyTemperatureWindow(inp: InputClass, temperature_min: float = 0.0,
                           temperature_max: float = 0.0):
    return replace(inp, temperature=temperature_min,
                   temperature_stop=temperature_max)
```

### Rule: structured return types must be module-level `@as_out_dataclass_node` classes

When a `@as_function_node` returns a structured object (e.g. a trajectory, a
result bundle), that object's class **must** be defined at module level with
`@as_out_dataclass_node`.  **Never define it as a local/inner class inside the
function body.**

The DB restore path resolves the class by its fully-qualified name
(`module.ClassName`).  A local class resolves to `module.OuterFn.<locals>.Inner`,
which does not exist after a Python restart → DB restore fails with
`AttributeError: module '...' has no attribute 'OuterFn.<locals>.Inner'`.

```python
# WRONG — inner class is unreachable by the serializer after restart
@as_function_node
def RunSimulation(structure, engine):
    ...
    class _SimResult:          # ← local, not resolvable from module scope
        def __init__(self, ...): ...
    result = _SimResult(...)
    return result

# CORRECT — class lives at module scope, serializer can always find it
from core import as_out_dataclass_node
from core.data_fields import DataArray, EmptyArrayField

@as_out_dataclass_node
class SimResult:
    species:   DataArray = EmptyArrayField()
    positions: DataArray = EmptyArrayField()
    cells:     DataArray = EmptyArrayField()

@as_function_node
def RunSimulation(structure, engine):
    ...
    result = SimResult.pure_dataclass(
        species=..., positions=..., cells=...
    )
    return result
```

This rule applies even if the inner class seems "private" — the serializer
has no access to function-local namespaces.

### Complete assembly / disassembly pattern

```python
from core import Workflow, as_function_node, as_inp_dataclass_node, as_out_dataclass_node
from core.data_fields import EmptyArrayField

@as_inp_dataclass_node
class LammpsInput:
    potential: str = "EAM"
    steps:     int = 1000

@as_out_dataclass_node
class LammpsOutput:
    energy: float = 0.0
    volume: float = 0.0
    stress: list  = EmptyArrayField()

@as_function_node
def RunLammps(inp: LammpsInput) -> LammpsOutput:
    result = LammpsOutput.pure_dataclass(energy=-1.5, volume=66.3, stress=[0.0]*6)
    return result

wf = Workflow("lammps_workflow")
wf.lammps_input  = LammpsInput(steps=2000)
wf.lammps_runner = RunLammps(inp=wf.lammps_input.outputs.output)
wf.lammps_output = LammpsOutput(wf.lammps_runner)
# wf.lammps_output.outputs.energy / .volume / .stress are now individual ports
wf.run()
```

---

## 9. Persistence

```python
# Save (default: Python source .py)
wf.save()                         # writes <name>.py in cwd
wf.save("/path/to/dir")           # writes /path/to/dir/<name>.py
wf.save("/path/to/dir", format="json")  # writes .json instead

# Load
wf2 = Workflow.load("/path/to/my_workflow.py")
wf2 = Workflow.load("/path/to/my_workflow.json")
```

The `.py` file is valid Python: it imports all required node classes and
reconstructs the graph programmatically.  Group nodes defined with
`@group_node` are serialised as self-contained factory functions with their
imports inlined.

### Workflow description (markdown)

Every workflow has a `description` string property.  Set it to a markdown
string to document what the workflow does, what inputs it expects, and what
results it produces.  The description:

- Is saved as a **module-level docstring** at the top of the `.py` file and
  is therefore human-readable in any text editor.
- Survives a `.py` round-trip: `Workflow.load()` reads the docstring back
  automatically, including docstrings written by hand or by an AI agent.
- Survives a `.json` round-trip via the normal state dict.
- Is shown as a **markdown preview** in the PyironFlow output panel whenever
  the workflow is loaded from the GUI.

```python
wf = Workflow("ev_curve_al")
wf.description = """\
# Energy–volume curve for fcc Al

Computes E(V) with the EMT potential and fits a Birch–Murnaghan EOS.

## Inputs
- `lattice_constants` — range of lattice parameters to scan (Å)

## Outputs
- `eos_fit` — fitted bulk modulus, equilibrium volume, and cohesive energy
"""

wf.save("ev_curve_al.py")   # docstring appears at the top of the file

wf2 = Workflow.load("ev_curve_al.py")
assert wf2.description == wf.description   # round-trip preserved
```

**Rules for description content:**

- Write in standard markdown.  Headings, bullet lists, bold/italic, fenced
  code blocks, and tables all render correctly in PyironFlow.
- Do **not** use triple-double-quotes (`"""`) inside the description string
  itself — they would break the docstring delimiter.  Use triple-single-quotes
  or escaped variants if needed.
- Keep the description focused on the scientific purpose and parameter
  meaning.  Node-level implementation details belong in node docstrings, not
  here.

---

## 10. Non-serializable engine objects

Some engine wrappers (e.g. GRACE ML calculators) hold objects with
protocol-buffer fields that cannot be pickled.  The `OutputEngine` dataclass
marks itself with `_do_not_serialize: bool = True` as a signal to the storage
layer to skip direct serialisation and use a stable string identifier instead.

### What `_do_not_serialize = True` means

When `node_inputs_to_jsongroup` encounters an input port whose `_value` has
`_do_not_serialize = True`, it substitutes a stable string of the form:

```
<unserializable:module.ClassName:engine_id>
```

This string is included in the hash so that nodes using different engines
produce different hashes, without ever attempting to pickle the engine object.

### Providing a stable `engine_id`

For the hash to remain consistent across Python sessions, the engine node must
set `engine_id` to a value that depends only on the engine's parameters, not on
its memory address:

```python
# inside the engine node function (e.g. Grace)
import hashlib
eid = int(hashlib.sha256(f"GRACE:{model}:{use_symmetry}".encode()).hexdigest()[:8], 16)
out = OutputEngine(calculator=grace_fm(model), engine_id=eid)
```

Without `engine_id` the string falls back to
`<unserializable:module.ClassName>`, which is still safe (no crash) but means
two engines of the same type always produce the same hash regardless of
parameters — so cross-session cache hits may be incorrect.

### Rule for new engine nodes

Any engine node whose calculator object cannot be pickled must:
1. Use `OutputEngine` (or a similar dataclass) with `_do_not_serialize = True`.
2. Set `engine_id` to a deterministic hash of all parameters that affect the
   calculation (model name, flags, cutoffs, etc.).

---

## 11. Common constraints and errors

| Situation | Error / behaviour |
|-----------|-------------------|
| Assign a node label that already exists | `ValueError: Node 'x' already exists in workflow` |
| Node with multiple outputs used as an edge source without specifying port | `ValueError: specify the port explicitly` |
| Input port has `NotData` value at run time | `ValueError: Input 'x' is not ready and has no default` |
| Return tuple length ≠ `@group_node` alias count | `ValueError: @group_node declared N output alias(es) but function returned M` |
| `@group_node` function references outer Port/Node | Treated as external connection — pass through parameter instead |
| Calling a `@group_node` factory with positional args | `TypeError` — keyword arguments only |
| Adding the same node object to two different workflows | Undefined behaviour — node objects are not shareable; always instantiate a fresh node per workflow |
| Using `label` as a function parameter name | `ValueError: Cannot use reserved keyword 'label' as an input port name` — rename to `title`, `name`, etc. |
| `@as_function_node` return expression is not a plain variable name (e.g. `return a + b`) | Wrong or missing port name — supply an explicit label in the decorator |
| `IterToDataFrame` on a GroupNode whose port is not in the factory signature | `AttributeError: Port 'x' not found` — add the port to the factory parameter list |
| Sweeping a node that has a connected `Node`-typed input | `ValueError: Input '...' is not ready` — wrap in a `@group_node` instead |

---

## 12. Minimal complete example

```python
from core import Workflow, as_function_node, group_node

@as_function_node
def Add(x: float = 0.0, y: float = 0.0):
    result = x + y
    return result

@as_function_node
def Mul(a: float = 1.0, b: float = 1.0):
    product = a * b
    return product

@group_node("out")
def ScaledAdd(x: float = 1.0, scale: float = 2.0):
    wf = Workflow("ScaledAdd")
    wf.add = Add(x=x, y=1.0)
    wf.mul = Mul(a=wf.add.outputs.result, b=scale)
    return wf.mul

# Top-level workflow
wf = Workflow("demo")
wf.description = "Demonstrates ScaledAdd followed by a constant offset."
wf.scaled_add    = ScaledAdd(x=3.0, scale=5.0)
wf.final_offset  = Add(x=wf.scaled_add.outputs.out, y=100.0)

result = wf.run()   # (3 + 1) * 5 + 100 = 120.0

wf.save(".")        # writes demo.py  (docstring at the top)
wf2 = Workflow.load("demo.py")
assert wf2.description == wf.description
assert wf2.run() == result
```
