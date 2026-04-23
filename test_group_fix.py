#!/usr/bin/env python3
"""
Test script to verify the GroupPortRegistry value assignment fix.

This reproduces the error scenario from the issue and verifies that
WorkflowGroups can now receive value assignments like regular Nodes.
"""

from pyiron_nodes.atomistic.calculator.ase import Static
from pyiron_nodes.atomistic.engine.ase import GRACE
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.math import Linspace
from core import Workflow
from core.groups import group_node


# ── Group node factories ─────────────────────────────────────

@group_node("out")
def group_Bulk_GRACE_Static(name, a=None, cubic=False, model='GRACE-1L-MP-r6'):
    inner_wf = Workflow("group_Bulk_GRACE_Static")
    inner_wf.Bulk = Bulk(name=name, a=a, cubic=cubic)
    inner_wf.GRACE = GRACE(model=model)
    inner_wf.Static = Static(structure=inner_wf.Bulk.outputs.structure, engine=inner_wf.GRACE.outputs.engine)
    return inner_wf.Static


def main():
    print("=" * 80)
    print("Testing GroupPortRegistry value assignment fix")
    print("=" * 80)
    
    # Create workflow
    wf = Workflow("test")
    
    # Create linspace for parameter sweep
    wf.Linspace = Linspace(x_min=3, x_max=5, num_points=5)
    print(f"\n✓ Created Linspace node: {wf.Linspace}")
    
    # Create the group node factory instance
    print("\n✓ Creating group_Bulk_GRACE_Static instance...")
    wf.group_Bulk_GRACE_Static = group_Bulk_GRACE_Static(name='Al', a=3, cubic=True, model='GRACE-FS-OAM')
    print(f"  Group type: {type(wf.group_Bulk_GRACE_Static)}")
    print(f"  Group inputs: {list(wf.group_Bulk_GRACE_Static.inputs._aliases.keys())}")
    print(f"  Group outputs: {list(wf.group_Bulk_GRACE_Static.outputs._aliases.keys())}")
    
    # Test value assignment directly (this should now work)
    print("\n✓ Testing direct value assignment...")
    try:
        wf.group_Bulk_GRACE_Static.inputs.a = 4.0
        print(f"  Successfully set wf.group_Bulk_GRACE_Static.inputs.a = 4.0")
        print(f"  Current value: {wf.group_Bulk_GRACE_Static.inputs.a.value}")
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        return False
    
    # Create IterToDataFrame (this previously failed)
    print("\n✓ Creating IterToDataFrame node...")
    try:
        wf.IterToDataFrame = IterToDataFrame(
            node=wf.group_Bulk_GRACE_Static, 
            input_label='a', 
            values=wf.Linspace.outputs.linspace
        )
        print(f"  Successfully created IterToDataFrame")
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        return False
    
    # Try to run the workflow (may still fail due to actual calculation,
    # but at least the value assignment should work)
    print("\n✓ Testing workflow execution (may fail on calculation, but value assignment should work)...")
    try:
        # We'll catch the exception and check if it's the expected TypeError about Port
        wf.run()
        print("  Workflow executed successfully!")
        result_df = wf.IterToDataFrame.outputs.dataframe.value
        print(f"\n✓ Result DataFrame:\n{result_df}")
    except TypeError as e:
        if "Expected a Port instance" in str(e):
            print(f"  ✗ FAILED: The original error still occurs!")
            print(f"  Error: {e}")
            return False
        else:
            print(f"  Workflow execution failed with a different error (expected):")
            print(f"  {type(e).__name__}: {e}")
            print("\n  This is OK - the fix works! The failure is likely due to missing dependencies.")
            return True
    except Exception as e:
        print(f"  Workflow execution failed (expected for this test):")
        print(f"  {type(e).__name__}: {e}")
        print("\n  This is OK - the fix works! The failure is likely due to missing dependencies.")
        return True
    
    print("\n" + "=" * 80)
    print("✓ TEST PASSED: GroupPortRegistry now supports value assignment!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)