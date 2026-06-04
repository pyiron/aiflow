#!/usr/bin/env python
"""
Debug script to examine port state during serialization
"""

from pyiron_nodes.atomistic.structure.container import GetStructureTable
from pyiron_nodes.dataframe import GetColumnFromDataFrame
from core import Workflow
import json

# Simple workflow to test port connection
wf = Workflow("test_ports")

# Create a simple table with structures
from pyiron_nodes.atomistic.structure.build import Bulk
wf.Bulk = Bulk(name='Al', cubic=True)

# Get structure table (this creates a DataFrame)
wf.GetStructureTable = GetStructureTable(
    structure_container=[{'structure': wf.Bulk.outputs.structure}]
)

# Get column from DataFrame
wf.GetColumnFromDataFrame = GetColumnFromDataFrame(
    df=wf.GetStructureTable.outputs.table,
    column_name='structure'
)

print("=" * 80)
print("Examining port state for GetColumnFromDataFrame")
print("=" * 80)

values_port = wf.GetColumnFromDataFrame.inputs.df
print(f"Port: df")
print(f"  connected: {values_port.connected}")
print(f"  _value type: {type(values_port._value)}")
print(f"  _value is Port: {hasattr(values_port._value, 'node') and hasattr(values_port._value, 'label')}")
print(f"  has connections attribute: {hasattr(values_port, 'connections')}")
if hasattr(values_port, 'connections'):
    print(f"  connections length: {len(values_port.connections)} if hasattr else N/A")
print(f"  value type: {type(values_port.value)}")

print("\n" + "=" * 80)
print("Examining port state for GetStructureTable outputs")
print("=" * 80)

table_port = wf.GetStructureTable.outputs.table
print(f"Port: table (output)")
print(f"  connected: {table_port.connected}")
print(f"  _value type: {type(table_port._value)}")

print("\n" + "=" * 80)
print("Testing serialization to see if it triggers the warning")
print("=" * 80)

try:
    my_str = json.dumps(wf._graph.__getstate__())
    print("✓ Serialization completed without error")
    
    # Deserialize
    from core import Graph
    graph = Graph()
    graph.__setstate__(json.loads(my_str))
    print("✓ Deserialization completed")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()