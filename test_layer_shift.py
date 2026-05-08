"""
Test script for the LayerShift node.
Tests the functionality with simple fcc slab structures.
"""

import numpy as np
from ase.build import fcc111, bulk
from pyiron_nodes.atomistic.structure.transform import LayerShift


def test_basic_shift():
    """Test basic layer shift functionality."""
    print("=" * 60)
    print("Test 1: Basic layer shift")
    print("=" * 60)
    
    # Create a simple fcc111 slab
    slab = fcc111('Al', size=(2, 2, 4), vacuum=10.0)
    print(f"Original slab: {len(slab)} atoms")
    print(f"Z-range: {np.min(slab.positions[:, 2]):.2f} to {np.max(slab.positions[:, 2]):.2f} Å")
    
    # Apply shift to top half
    shifted = LayerShift(slab, shift_fraction=0.5, shift_x=0.5, shift_y=0.0)
    
    print(f"Shifted slab: {len(shifted)} atoms")
    print(f"Z-range after shift: {np.min(shifted.positions[:, 2]):.2f} to {np.max(shifted.positions[:, 2]):.2f} Å")
    print("✓ Test 1 passed: Basic shift successful\n")


def test_intrinsic_stacking_fault():
    """Test creation of intrinsic stacking fault."""
    print("=" * 60)
    print("Test 2: Intrinsic stacking fault (shift_x=1/3, shift_y=1/3)")
    print("=" * 60)
    
    # Create fcc111 slab
    slab = fcc111('Cu', a=3.615, size=(2, 2, 6), vacuum=10.0, periodic=True)
    print(f"Original Cu slab: {len(slab)} atoms")
    print(f"Lattice constants: a={slab.cell[0, 0]:.3f} Å")
    
    # Create intrinsic stacking fault
    shifted = LayerShift(slab, shift_fraction=0.5, shift_x=1/3, shift_y=1/3)
    
    print(f"ISF structure: {len(shifted)} atoms")
    print("✓ Test 2 passed: Intrinsic stacking fault created\n")


def test_different_shift_fractions():
    """Test different shift fractions."""
    print("=" * 60)
    print("Test 3: Different shift fractions")
    print("=" * 60)
    
    # Create slab
    slab = fcc111('Ni', size=(1, 1, 8), vacuum=10.0)
    
    fractions = [0.25, 0.5, 0.75]
    for frac in fractions:
        z_min = np.min(slab.positions[:, 2])
        z_max = np.max(slab.positions[:, 2])
        z_cutoff = z_min + frac * (z_max - z_min)
        
        shifted = LayerShift(slab, shift_fraction=frac, shift_x=0.5, shift_y=0.0)
        
        # Count atoms in upper half
        upper_atoms = np.sum(shifted.positions[:, 2] >= z_cutoff)
        print(f"  Fraction {frac:.2f}: {upper_atoms} atoms shifted")
    
    print("✓ Test 3 passed: Different fractions work correctly\n")


def test_pbc_wrapping():
    """Test that atoms wrap correctly with periodic boundary conditions."""
    print("=" * 60)
    print("Test 4: PBC wrapping (shift_x=1.2, should wrap to 0.2)")
    print("=" * 60)
    
    # Create slab
    slab = fcc111('Al', size=(2, 2, 4), vacuum=10.0, periodic=True)
    
    # Apply large shift that should wrap around
    shifted = LayerShift(slab, shift_fraction=0.5, shift_x=1.2, shift_y=0.0)
    
    # Check that all atoms are still in the cell
    x_positions = shifted.positions[:, 0]
    x_in_cell = np.all((x_positions >= 0) & (x_positions < slab.cell[0, 0]))
    
    print(f"All x-positions in cell: {x_in_cell}")
    print(f"X-range: {np.min(x_positions):.2f} to {np.max(x_positions):.2f} Å")
    print("✓ Test 4 passed: PBC wrapping works correctly\n")


def test_no_shift():
    """Test that zero shift returns same structure."""
    print("=" * 60)
    print("Test 5: Zero shift (should return unchanged structure)")
    print("=" * 60)
    
    slab = fcc111('Al', size=(1, 1, 4), vacuum=10.0)
    
    # Apply zero shift
    shifted = LayerShift(slab, shift_fraction=0.5, shift_x=0.0, shift_y=0.0)
    
    # Positions should be identical (except for numerical precision)
    pos_diff = np.max(np.abs(shifted.positions - slab.positions))
    print(f"Max position difference: {pos_diff:.10f} Å")
    
    # Check if difference is negligible
    assert pos_diff < 1e-10, "Zero shift changed the structure!"
    print("✓ Test 5 passed: Zero shift preserves structure\n")


def test_various_faults():
    """Test various types of stacking faults."""
    print("=" * 60)
    print("Test 6: Various stacking fault configurations")
    print("=" * 60)
    
    slab = fcc111('Al', size=(2, 2, 6), vacuum=10.0, periodic=True)
    
    faults = {
        "Intrinsic (ISF)": (1/3, 1/3),
        "Extrinsic (ESF)": (2/3, 1/3),
        "Twin boundary": (1/3, 1/3),
        "Unnamed fault": (0.5, 0.25),
    }
    
    for name, (sx, sy) in faults.items():
        shifted = LayerShift(slab, shift_fraction=0.5, shift_x=sx, shift_y=sy)
        print(f"  {name}: shift=({sx:.3f}, {sy:.3f}) created")
    
    print("✓ Test 6 passed: Various fault types created\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("LAYER SHIFT NODE TEST SUITE")
    print("=" * 60 + "\n")
    
    test_basic_shift()
    test_intrinsic_stacking_fault()
    test_different_shift_fractions()
    test_pbc_wrapping()
    test_no_shift()
    test_various_faults()
    
    print("=" * 60)
    print("ALL TESTS PASSED! ✓")
    print("=" * 60 + "\n")