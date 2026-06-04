# Gamma Surface Workflow Implementation Summary

## Project Overview
We're building a workflow to compute gamma surfaces (generalized stacking fault energy maps) for fcc metals in the aiflow project.

## What We Accomplished

### 1. Understanding Gamma Surface Concept
- **Gamma surface**: A 2D map showing how energy varies when one half of a crystal is shifted relative to the other in the plane of a fault
- **Purpose**: Study stacking fault energies, dislocation properties, and planar defects
- **Key application**: fcc metals with {111} fault planes are most common

### 2. Verification of Approach
The user's proposed approach is **CORRECT**:
- Create a slab structure
- Shift half of the layers in the xy-plane
- Compute the energy for each shift
- Sample shift vectors across the 2D unit cell

### 3. Implemented LayerShift Node

**Location**: `pyiron_nodes/src/pyiron_nodes/atomistic/structure/transform.py`

**Function**: `LayerShift`

**Parameters**:
- `structure` (Atoms): Input slab structure
- `shift_fraction` (float, default=0.5): Fraction of top layers to shift
- `shift_x` (float, default=0.0): First shift component in fractional coordinates
- `shift_y` (float, default=0.0): Second shift component in fractional coordinates

**Implementation Logic**:
```python
# Core algorithm:
1. Copy structure (never modify in-place)
2. Sort atoms by z-coordinate
3. Calculate z_cutoff = min(z) + fraction * (max(z) - min(z))
4. Identify upper layer atoms (z >= z_cutoff)
5. Apply shift: new_pos = old_pos + shift_x*cell[0] + shift_y*cell[1]
6. Return modified structure
```

**Design Decisions**:
- Uses fractional coordinates (periodic boundary condition aware)
- Fractional coordinates are more portable across different lattice constants
- ASE's PBC automatically wraps atoms that move beyond cell boundaries
- Does not treat vacuum atoms specially (as per user requirement)

**Example Usage**:
```python
# Create intrinsic stacking fault in fcc {111}
shifted = LayerShift(
    structure=slab,
    shift_fraction=0.5,
    shift_x=1/3,  # 1/3 of first cell vector
    shift_y=1/3   # 1/3 of second cell vector
)
```

**Key Features**:
- Works with any slab structure
- Handles periodic boundary conditions automatically
- Returns a COPY, never modifies input structure
- Well-documented with scientific context and examples

## Future Plans

### Remaining Tasks:

#### 1. Build Complete Gamma Surface Calculation Workflow

**Workflow Components Needed**:
```
[Input Parameters]
    ↓
[Bulk node] → Create fcc bulk structure
    ↓
[Surface node] → Create slab with fault plane (e.g., fcc111)
    ↓
[Repeat node] → Create larger supercell for convergence
    ↓
[LayerShift node] → Apply various shift vectors
    ↓
[Loop/Sweep node] → Iterate over shift_x, shift_y grid
    ↓
[Relax node] → Compute energy (with appropriate constraint scheme)
    ↓
[Gather/Collect node] → Collect energies
    ↓
[Output] → Gamma surface energy data
```

**Specific Implementation Steps**:

**Step A: Parameter Generation**
- Create a node that generates a grid of shift vectors
- Grid size: e.g., 6×6 or 10×10 sampling points
- Shift vectors in fractional coordinates: (shift_x, shift_y) ∈ [0,1]×[0,1]
- Optionally use symmetry to reduce number of unique points

**Step B: Energy Calculation**
- Integration with existing relaxation/energy calculation nodes
- Important: Fix bottom layers, allow top layers to relax in z-direction only
- May need to create a specialized relaxation constraint node

**Step C: Data Collection**
- Collect (shift_x, shift_y, energy) tuples
- Normalize energy per unit area of fault plane
- Calculate fault energy relative to perfect crystal

#### 2. Visualization Node

**Purpose**: Plot gamma surface as 2D heatmap/contour plot

**Features needed**:
- 2D contour plot with energy levels
- Color-coded energy map
- Mark special points (intrinsic SF, extrinsic SF, twin boundary)
- Optional: 3D surface plot

**Implementation**:
```python
@as_function_node
def PlotGammaSurface(
    shift_x_grid: np.array,
    shift_y_grid: np.array,
    energies: np.array,
    element: str,
    fault_plane: str,
) -> matplotlib.Figure
```

#### 3. Example Implementation

**Complete workflow example** (to be created):

```python
# Example: Gamma surface for Al(111)
from pyiron_nodes.atomistic.structure import Bulk, Surface, LayerShift
from pyiron_nodes.atomistic.calculator import ASECalculator
from core import Workflow

wf = Workflow("gamma_surface_al111")

# 1. Create bulk
wf.bulk = Bulk(name="Al", crystalstructure="fcc", a=4.05)

# 2. Create slab
wf.slab = Surface(element="Al", surface_type="fcc111", size="2 2 6", vacuum=10.0)

# 3. Apply shift (in loop over grid)
wf.shifted = LayerShift(structure=wf.slab, shift_fraction=0.5, 
                        shift_x=<from_grid>, shift_y=<from_grid>)

# 4. Compute energy
wf.energy = EnergyCalculation(structure=wf.shifted)

# 5. Collect results over grid
wf.results = Collect(energy=wf.energy, shift_x=..., shift_y=...)
```

#### 4. Testing

**Test scenarios**:
- Basic shift functionality ✓ (implemented but needs proper testing in workflow context)
- Intrinsic stacking fault creation
- Extrinsic stacking fault
- Twin boundary
- Energy convergence with respect to slab thickness
- PBC wrapping verification
- Integration with relaxation workflow

**Note**: The initial test script (`test_layer_shift.py`) failed because it tried to call the decorated node directly. The decorator wraps the function, so testing needs to be done within a workflow context or by testing the extracted logic.

## Technical Details

### Gamma Surface Calculation Methodology

**For fcc {111} plane**:
- Primitive translation vectors: a₁ = ½[1̅10], a₂ = ½[01̅1]
- Sample shift vectors: s = x·a₁ + y·a₂ where (x,y) ∈ [0,1]×[0,1]
- Important symmetry points:
  - Perfect crystal: (0,0)
  - Intrinsic stacking fault: (1/3, 2/3) or (2/3, 1/3)
  - Twin boundary: (1/3, 1/3)
  - Unstable stacking fault: (1/2, 1/2)

**Slab requirements**:
- Minimum 12-24 layers for DFT convergence
- Sufficient vacuum (~10-15 Å)
- pbc=[True, True, True] with large z-direction cell
- Fault plane between middle layers

**Relaxation scheme**:
- Fix bottom half of layers
- Allow top layers to relax
- Typically only allow relaxation in z-direction (perpendicular to fault)
- Keep in-plane coordinates fixed to maintain shift

### Existing Infrastructure

**Relevant nodes already available**:
- `Bulk` (build.py) - Create bulk structures
- `Surface` / `HighIndexSurface` (build.py) - Create slabs
- `Repeat` (transform.py) - Create supercells
- `ApplyStrain` (transform.py) - Apply strain if needed
- `FixSpecies` (transform.py) - Fix atoms by species
- `LayerShift` (transform.py) - **NEW** - Shift upper layers

**Calculator nodes** (likely available):
- ASE calculators (MACE, EMT, etc.)
- Relaxation workflow nodes

## Files Modified/Created

1. **Modified**: `pyiron_nodes/src/pyiron_nodes/atomistic/structure/transform.py`
   - Added `LayerShift` node (lines 212-310)

2. **Created**: `test_layer_shift.py`
   - Test script (needs revision for workflow context)

## Next Session Action Items

1. **Create proper workflow-level test for LayerShift**
   - Test within actual aiflow workflow execution
   - Verify integration with other nodes

2. **Build complete gamma surface workflow**
   - Create parameter grid generation node
   - Integrate with energy calculation
   - Implement data collection and processing

3. **Add visualization capabilities**
   - Create gamma surface plotting node
   - Generate example visualizations

4. **Create example notebook**
   - Demonstrate complete workflow
   - Show results for specific fcc metal (e.g., Al or Cu)
   - Document best practices

5. **Optimization and features**
   - Add symmetry reduction for efficiency
   - Implement convergence testing helpers
   - Add support for different fault planes ({100}, {110})

## Key Scientific Context

**Why gamma surfaces matter**:
- Stacking fault energies influence dislocation properties
- Important for understanding plastic deformation
- Used in dislocation dynamics simulations
- Critical for modeling mechanical properties

**Typical values (approximate)**:
- Intrinsic stacking fault energy (γᵢₛₓ): Al ~135 mJ/m², Cu ~45 mJ/m²
- Unstable stacking fault energy (γᵤₛ): ~1.5-2× γᵢₛₓ
- Twin boundary energy: ~2× γᵢₛₓ

**Applications**:
- Molecular dynamics simulations
- Dislocation core structure analysis
- Phase field crystal modeling
- Materials selection for mechanical properties

## References and Resources

- Original notebooks: `notebooks/GaN_surface_energies.ipynb` (shows slab relaxation approach)
- ASE documentation: surface generators and constraints
- Scientific literature on stacking faults and gamma surfaces

---
**Last Updated**: 2026-06-05
**Project**: aiflow - pyiron workflow automation
**Focus**: Gamma surface calculation for fcc metals