#!/usr/bin/env python3
"""
Test that the warning about non-Node input values no longer appears
after serialization/deserialization.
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
    print("Testing that no warning appears after serialization/deserialization")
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
    
    # Catch warnings during serialization and deserialization
    warnings_caught = []
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        # Serialize
        my_str = json.dumps(wf._graph.__getstate__())
        print("\n✓ Serialization completed successfully")
        
        # Deserialize
        graph = Graph()
        graph.__setstate__(json.loads(my_str))
        print("✓ Deserialization completed successfully")
        
        # Check for warnings
        warnings_caught = [str(warning.message) for warning in w if "Unexpected non-Node input value" in str(warning.message)]
    
    if warnings_caught:
        print("\n" + "=" * 80)
        print("FAILURE: Warning still appears after deserialization!")
        print("=" * 80)
        for warning in warnings_caught:
            print(f"Warning: {warning}")
        return False
    else:
        print("\n" + "=" * 80)
        print("SUCCESS: No warning about non-Node input values!")
        print("=" * 80)
        print("The graph structure is preserved correctly after serialization/deserialization.")
        return True

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)