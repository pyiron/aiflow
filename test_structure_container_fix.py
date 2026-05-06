#!/usr/bin/env python3
"""
Test script to verify the fix for the TypeError in StructureContainer.

This script tests that the resolve_defect_row and resolve_any_row methods
properly validate that relative_index is an integer before attempting to
index into the list of indices.
"""

import sys
import traceback
from ase.atoms import Atoms
from pyiron_nodes.atomistic.structure.container import StructureContainer


def test_integer_validation_resolve_defect_row():
    """Test that resolve_defect_row validates integer input."""
    print("Testing resolve_defect_row with invalid string input...")
    
    # Create a simple test structure
    atoms = Atoms('Al4', positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                  cell=[2.0, 2.0, 2.0], pbc=True)
    
    # Create container directly
    container = StructureContainer()
    container.add_pristine(atoms)
    
    # Try with a string instead of integer - should raise TypeError with clear message
    try:
        result = container.resolve_defect_row("0")
        print(f"❌ FAILED: Should have raised TypeError but got result: {result}")
        return False
    except TypeError as e:
        if "relative_index must be an integer" in str(e):
            print(f"✅ PASSED: Got expected TypeError: {e}")
            return True
        else:
            print(f"❌ FAILED: Got TypeError but wrong message: {e}")
            return False
    except Exception as e:
        print(f"❌ FAILED: Got unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def test_integer_validation_resolve_any_row():
    """Test that resolve_any_row validates integer input."""
    print("\nTesting resolve_any_row with invalid string input...")
    
    # Create a simple test structure
    atoms = Atoms('Al4', positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                  cell=[2.0, 2.0, 2.0], pbc=True)
    
    # Create container directly
    container = StructureContainer()
    container.add_pristine(atoms)
    
    # Try with a string instead of integer - should raise TypeError with clear message
    try:
        result = container.resolve_any_row("0")
        print(f"❌ FAILED: Should have raised TypeError but got result: {result}")
        return False
    except TypeError as e:
        if "relative_index must be an integer" in str(e):
            print(f"✅ PASSED: Got expected TypeError: {e}")
            return True
        else:
            print(f"❌ FAILED: Got TypeError but wrong message: {e}")
            return False
    except Exception as e:
        print(f"❌ FAILED: Got unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def test_create_interstitial_with_string_index():
    """Test that _prepare function properly handles string parent_defect_index."""
    print("\nTesting _prepare function with string parent_defect_index...")
    
    # Import the _prepare function
    from pyiron_nodes.atomistic.structure.container import _prepare
    
    # Create a simple test structure
    atoms = Atoms('Al4', positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                  cell=[2.0, 2.0, 2.0], pbc=True)
    
    # Create container directly and add a defect first
    container = StructureContainer()
    container.add_pristine(atoms)
    
    # Create a simple defect (vacancy) to have something to reference
    import copy
    from ase.atoms import Atoms as _Atoms
    from pyiron_nodes.atomistic.structure._atoms import _ase_to_data
    defect_atoms = copy.deepcopy(atoms)
    del defect_atoms[0]
    pristine_index = container.add_pristine(atoms)
    container.add_defect(
        structure=_ase_to_data(defect_atoms),
        operation="test",
        pristine_structure_index=pristine_index,
        parent_index=pristine_index
    )
    
    # Try with string index - should raise TypeError
    try:
        result = _prepare(
            input_structure=None,
            structure_container=container,
            parent_defect_index="0"  # String instead of integer
        )
        print(f"❌ FAILED: Should have raised TypeError but got result: {result}")
        return False
    except TypeError as e:
        if "relative_index must be an integer" in str(e):
            print(f"✅ PASSED: Got expected TypeError: {e}")
            return True
        else:
            print(f"❌ FAILED: Got TypeError but wrong message: {e}")
            return False
    except Exception as e:
        print(f"❌ FAILED: Got unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def test_normal_operation_still_works():
    """Test that normal operations with integer indices still work."""
    print("\nTesting normal operations with valid integer indices...")
    
    # Import necessary functions
    from pyiron_nodes.atomistic.structure.container import _prepare
    from pyiron_nodes.atomistic.structure._atoms import _ase_to_data
    import copy
    
    # Create a simple test structure
    atoms = Atoms('Al4', positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                  cell=[2.0, 2.0, 2.0], pbc=True)
    
    # Create container directly
    container = StructureContainer()
    
    # Test resolve_any_row with valid integer
    try:
        # Add pristine
        pristine_index = container.add_pristine(atoms)
        row = container.resolve_any_row(0)
        print(f"✅ PASSED: resolve_any_row(0) returned row {row}")
        
        # Create a defect
        defect_atoms = copy.deepcopy(atoms)
        del defect_atoms[0]
        container.add_defect(
            structure=_ase_to_data(defect_atoms),
            operation="test_vacancy",
            pristine_structure_index=pristine_index,
            parent_index=pristine_index
        )
        print(f"✅ PASSED: Created vacancy successfully")
        print(f"  Container now has {len(container.table)} rows")
        
        # Test resolve_defect_row with valid integer
        defect_row = container.resolve_defect_row(0)
        print(f"✅ PASSED: resolve_defect_row(0) returned row {defect_row}")
        
        # Test _prepare with valid parent_defect_index
        structure, container2, pristine_idx, parent_idx = _prepare(
            input_structure=None,
            structure_container=container,
            parent_defect_index=0
        )
        print(f"✅ PASSED: _prepare with parent_defect_index=0 succeeded")
        
        return True
    except Exception as e:
        print(f"❌ FAILED: Got unexpected error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("Testing StructureContainer Fix for TypeError")
    print("=" * 70)
    
    results = []
    results.append(test_integer_validation_resolve_defect_row())
    results.append(test_integer_validation_resolve_any_row())
    results.append(test_create_interstitial_with_string_index())
    results.append(test_normal_operation_still_works())
    
    print("\n" + "=" * 70)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("=" * 70)
    
    if all(results):
        print("✅ All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())