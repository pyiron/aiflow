#!/usr/bin/env python
"""
Debug script to reproduce the IterToDataFrame list warning
"""

from pyiron_nodes.atomistic.structure.container import GetStructureTable
from pyiron_nodes.dataframe import GetColumnFromDataFrame
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.calculator.ase import StaticEnergy
from pyiron_nodes.atomistic.engine.ase import GRACE
from core import Workflow
from core.groups import group_node
from core import Graph
import json

# Create a GroupNode similar to the user's workflow
@group_node("energy")
def group_GRACE_StaticEnergy(structure):
    inner_wf = Workflow("group_GRACE_StaticEnergy")
    inner_wf.GRACE = GRACE()
    inner_wf.StaticEnergy = StaticEnergy(structure=structure, engine=inner_wf.GRACE.outputs.engine)
    return inner_wf.StaticEnergy

wf = Workflow("test_iteration")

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

# Create iteration node
wf.group_GRACE_StaticEnergy = group_GRACE_StaticEnergy()
wf.IterToDataFrame = IterToDataFrame(
    node=wf.group_GRACE_StaticEnergy,
    input_label='structure',
    values=wf.GetColumnFromDataFrame.outputs.column,  # This will be a list
    debug=False,
    store=True
)

print("=" * 80)
print("Before execution - examining IterToDataFrame.values port")
print("=" * 80)

# Access the port correctly through .ports or[]
values_port = wf.IterToDataFrame.inputs['values']
print(f"Port: values")
print(f"  connected: {values_port.connected}")
print(f"  _value type: {type(values_port._value)}")
print(f"  _value is Port: {hasattr(values_port._value, 'node') and hasattr(values_port._value, 'label')}")
if hasattr(values_port, 'connections'):
    print(f"  connections: {values_port.connections}")

print("\n" + "=" * 80)
print("Running GetColumnFromDataFrame to get the list")
print("=" * 80)

wf.GetColumnFromDataFrame.run()

print("\n" + "=" * 80)
print("After GetColumnFromDataFrame execution - examining IterToDataFrame.values port")
print("=" * 80)

values_port = wf.IterToDataFrame.inputs['values']
print(f"Port: values")
print(f"  connected: {values_port.connected}")
print(f"  _value type: {type(values_port._value)}")
print(f"  _value is Port: {hasattr(values_port._value, 'node') and hasattr(values_port._value, 'label')}")
print(f"  value type: {type(values_port.value)}")

print("\n" + "=" * 80)
print("Now trying to serialize the workflow")
print("=" * 80)

try:
    my_str = json.dumps(wf._graph.__getstate__())
    print("✓ Serialization completed")
except Exception as e:
    print(f"✗ Error during serialization: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("Testing if get_hash triggers the warning")
print("=" * 80)

try:
    from pyiron_database.instance_database.node import get_hash
    h = get_hash(wf.IterToDataFrame)
    print(f"✓ Hash computed: {h[:16]}...")
except Exception as e:
    print(f"✗ Error computing hash: {e}")
    import traceback
    traceback.print_exc()