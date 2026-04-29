#!/usr/bin/env python
"""
Test script to reproduce the storage warning for IterToDataFrame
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

# Create a GroupNode similar to the user's workflow
@group_node("energy")
def group_GRACE_StaticEnergy(structure):
    inner_wf = Workflow("group_GRACE_StaticEnergy")
    inner_wf.GRACE = GRACE()
    inner_wf.StaticEnergy = StaticEnergy(structure=structure, engine=inner_wf.GRACE.outputs.engine)
    return inner_wf.StaticEnergy

wf = Workflow("test_storage")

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
    store=True  # This should trigger storage
)

print("=" * 80)
print("Creating workflow without execution")
print("=" * 80)
print(f"Nodes: {list(wf._graph.nodes.keys())}")
print(f"Edges: {len(wf._graph.edges)}")

print("\n" + "=" * 80)
print("Serializing the workflow (this should NOT trigger the warning)")
print("=" * 80)

import json
try:
    my_str = json.dumps(wf._graph.__getstate__())
    print("✓ Serialization completed successfully")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("If you see a warning above, please copy it here")
print("=" * 80)