#!/usr/bin/env python3
"""
Test that runs a deserialized graph and checks for warnings.
"""

import warnings
from pyiron_nodes.atomistic.calculator.ase import StaticEnergy
from pyiron_nodes.atomistic.engine.ase import GRACE
from pyiron_nodes.atomistic.structure.build import Bulk
from pyiron_nodes.atomistic.structure.container import AddPristine, CreateSubstitutional, CreateVacancy, GetStructureTable
from pyiron_nodes.atomistic.structure.transform import Repeat
from pyiron_nodes.atomistic.thermodynamics.defect_phases import AddDefectConcentrationColumns, AddElementCountColumns, ComputeChemicalPotentials, ComputeDefectFormationEnergy, PlotDefectFormationEnergy
from pyiron_nodes.controls import IterToDataFrame
from pyiron_nodes.dataframe import GetColumnFromDataFrame
from pyiron_nodes.math import Linspace
from core import Workflow
from core.groups import group_node
import json
from core import Graph

# ── Group node factories ─────────────────────────────

@group_node("table")
def CreateStructures(name, cubic=False, repeat_scalar=1, element="Mg"):
    inner_wf = Workflow("CreateStructures")
    inner_wf.Bulk = Bulk(name=name, cubic=cubic)
    inner_wf.Repeat = Repeat(structure=inner_wf.Bulk.outputs.structure, repeat_scalar=repeat_scalar)
    inner_wf.AddPristine = AddPristine(pristine_structure=inner_wf.Repeat.outputs.structure)
    inner_wf.CreateVacancy = CreateVacancy(structure_container=inner_wf.AddPristine.outputs.container)
    inner_wf.CreateVacancy_1 = CreateVacancy(structure_container=inner_wf.CreateVacancy.outputs.container, parent_defect_index=-1)
    inner_wf.CreateSubstitutional = CreateSubstitutional(element=element, structure_container=inner_wf.CreateVacancy_1.outputs.container)
    inner_wf.GetStructureTable = GetStructureTable(structure_container=inner_wf.CreateSubstitutional.outputs.container)
    return inner_wf.GetStructureTable

@group_node("energy")
def group_GRACE_StaticEnergy(structure):
    inner_wf = Workflow("group_GRACE_StaticEnergy")
    inner_wf.GRACE = GRACE()
    inner_wf.StaticEnergy = StaticEnergy(structure=structure, engine=inner_wf.GRACE.outputs.engine)
    return inner_wf.StaticEnergy

def main():
    print("=" * 80)
    print("Testing run of deserialized graph")
    print("=" * 80)
    
    # Create the workflow
    wf = Workflow("point_def_energies")
    wf.CreateStructures = CreateStructures(name='Al', cubic=True, repeat_scalar=3, element='Ni')
    wf.Linspace = Linspace(-10, 0, 50)
    wf.group_GRACE_StaticEnergy = group_GRACE_StaticEnergy(structure='NotData')
    wf.GetColumnFromDataFrame = GetColumnFromDataFrame(df=wf.CreateStructures.outputs.table, column_name='structure')
    wf.IterToDataFrame = IterToDataFrame(
        node=wf.group_GRACE_StaticEnergy, 
        input_label='structure', 
        values=wf.GetColumnFromDataFrame.outputs.column, 
        debug=True, 
        store=True
    )
    
    # Check port state before serialization
    print("\n--- Before serialization ---")
    itd = wf._graph.nodes.get("IterToDataFrame")
    if itd and "values" in itd.inputs:
        values_port = itd.inputs["values"]
        print(f"IterToDataFrame.inputs.values:")
        print(f"  connected: {values_port.connected}")
        print(f"  _value type: {type(values_port._value)}")
        print(f"  Has connections attr: {hasattr(values_port, 'connections')}")
        if hasattr(values_port, 'connections') and values_port.connections:
            print(f"  connections count: {len(values_port.connections)}")
    
    # Serialize
    print("\n--- Serializing ---")
    my_str = json.dumps(wf._graph.__getstate__())
    
    # Deserialize
    print("--- Deserializing ---")
    graph = Graph()
    graph.__setstate__(json.loads(my_str))
    
    # Check port state after deserialization
    print("\n--- After deserialization ---")
    itd = graph.nodes.get("IterToDataFrame")
    if itd and "values" in itd.inputs:
        values_port = itd.inputs["values"]
        print(f"IterToDataFrame.inputs.values:")
        print(f"  connected: {values_port.connected}")
        print(f"  _value type: {type(values_port._value)}")
        print(f"  Has connections attr: {hasattr(values_port, 'connections')}")
        if hasattr(values_port, 'connections') and values_port.connections:
            print(f"  connections count: {len(values_port.connections)}")
            conn = values_port.connections[0]
            print(f"  connection.owner type: {type(conn.owner)}")
            print(f"  connection.label: {conn.label}")
    
    # Catch warnings during run
    print("\n--- Running deserialized graph ---")
    warnings_caught = []
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        try:
            graph.run()
        except AttributeError as e:
            print(f"ERROR during run: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # Check for warnings
        for warning in w:
            warning_str = str(warning.message)
            if "Unexpected non-Node input value" in warning_str:
                warnings_caught.append(warning_str)
                print(f"\n⚠️  WARNING: {warning_str}")
    
    if warnings_caught:
        print("\n" + "=" * 80)
        print("FAILURE: Warning appeared when running deserialized graph!")
        print("=" * 80)
        return False
    else:
        print("\n" + "=" * 80)
        print("SUCCESS: No warnings when running deserialized graph!")
        print("=" * 80)
        return True

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)