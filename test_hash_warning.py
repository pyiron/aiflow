#!/usr/bin/env python
"""
Direct test of hashing to see when/why the warning appears
"""

import warnings
warnings.simplefilter("always")  # Show all warnings

from pyiron_nodes.atomistic.structure.container import GetStructureTable
from pyiron_nodes.dataframe import GetColumnFromDataFrame
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.calculator.ase import StaticEnergy
from pyiron_nodes.atomistic.engine.ase import GRACE
from core import Workflow
from core.groups import group_node
from pyiron_database.instance_database.node import node_inputs_to_jsongroup

# Create a GroupNode similar to the user's workflow
@group_node("energy")
def group_GRACE_StaticEnergy(structure):
    inner_wf = Workflow("group_GRACE_StaticEnergy")
    inner_wf.GRACE = GRACE()
    inner_wf.StaticEnergy = StaticEnergy(structure=structure, engine=inner_wf.GRACE.outputs.engine)
    return inner_wf.StaticEnergy

wf = Workflow("test_hash")

# Create structures
wf.Bulk = Bulk(name='Al', cubic=True)
wf.GetStructureTable = GetStructureTable(
    structure_container=[{'structure': wf.Bulk.outputs.structure}]
)

# Get column (this returns a list)
wf.GetColumnFromDataFrame = GetColumnFromDataFrame(
    df=wf.GetStructureTable.outputs.table,
    column_name='structure'
)

# Create iteration node with store=True to trigger storage
wf.group_GRACE_StaticEnergy = group_GRACE_StaticEnergy()
wf.IterToDataFrame = IterToDataFrame(
    node=wf.group_GRACE_StaticEnergy,
    input_label='structure',
    values=wf.GetColumnFromDataFrame.outputs.column,
    debug=False,
    store=True
)

print("=" * 80)
print("Examining IterToDataFrame.values port BEFORE hashing")
print("=" * 80)

values_port = wf.IterToDataFrame.inputs['values']
print(f"connected: {values_port.connected}")
print(f"_value type: {type(values_port._value)}")
print(f"_value is None: {values_port._value is None}")
print(f"has connections: {hasattr(values_port, 'connections')}")
if hasattr(values_port, 'connections'):
    print(f"connections: {values_port.connections}")

print("\n" + "=" * 80)
print("Now calling node_inputs_to_jsongroup directly")
print("=" * 80)

try:
    result = node_inputs_to_jsongroup(wf.IterToDataFrame)
    print(f"✓ node_inputs_to_jsongroup succeeded")
    print(f"  Result type: {type(result)}")
    print(f"  Result keys: {list(result.data.keys())}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("Done")
