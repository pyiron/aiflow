# """
# Test to verify that the Relax function parameters (structure and engine) 
# are correctly displayed in the GUI without input boxes, since they have
# NonPrimitive data types.
# """
# from typing import Literal
# from dataclasses import dataclass
# from aiflow.gui.gui import gui_data, _is_primitive_type, type_to_str


# # Mock types similar to the actual Relax function
# @dataclass
# class Atoms:
#     """Mock Atoms class (non-primitive)."""
#     symbol: str = "Fe"


# @dataclass
# class Engine:
#     """Mock Engine class (non-primitive)."""
#     name: str = "VASP"


# @dataclass
# class GenericOptimizerSettings:
#     """Mock GenericOptimizerSettings (non-primitive)."""
#     max_steps: int = 100


# def Relax(
#     structure: Atoms,
#     engine,
#     opt_parameters: GenericOptimizerSettings = GenericOptimizerSettings(),
#     opt_mode: Literal["volume", "full"] = "volume",
#     store: bool = False
# ) -> Atoms:
#     """Mock Relax function - structure and engine should not show input boxes."""
#     return structure


# def test_relax_function_parameters_gui_display():
#     """
#     Test that Relax function parameters are correctly classified.
    
#     Expected behavior:
#     - structure: NonPrimitive (Atoms type)
#     - engine: NonPrimitive (type class)
#     - opt_parameters: NonPrimitive (GenericOptimizerSettings type)
#     - opt_mode: "Literal['volume', 'full']" (gets special dropdown UI)
#     - store: "bool" (primitive type)
#     """
#     from aiflow.core.node import as_function_node
#     from aiflow.core.graph import Graph
    
#     # Convert Relax function to a node class using as_function_node
#     RelaxNode = as_function_node(Relax)
    
#     # Create an instance of the node
#     node = RelaxNode()
    
#     # Create graph and add node
#     graph = Graph()
#     graph.add_node(node)
    
#     # Get GUI data for the node
#     gui_datum = gui_data(node, key="Relax")
    
#     # Check each parameter's type
#     param_names = gui_datum.target_labels
#     param_types = gui_datum.target_types
    
#     print("\n=== Relax Function Parameters ===")
#     for name, ptype in zip(param_names, param_types):
#         print(f"  {name}: {ptype}")
    
#     # Verify structure parameter
#     if "structure" in param_names:
#         idx = param_names.index("structure")
#         # structure type should be "NonPrimitive"
#         assert param_types[idx] == "NonPrimitive", \
#             f"structure should be NonPrimitive but got '{param_types[idx]}'"
#         print("\n✓ structure parameter is correctly marked as NonPrimitive")
    
#     # Verify engine parameter
#     if "engine" in param_names:
#         idx = param_names.index("engine")
#         # engine type should be "NonPrimitive" (type class)
#         assert param_types[idx] == "NonPrimitive", \
#             f"engine should be NonPrimitive but got '{param_types[idx]}'"
#         print("✓ engine parameter is correctly marked as NonPrimitive")
    
#     # Verify opt_parameters parameter
#     if "opt_parameters" in param_names:
#         idx = param_names.index("opt_parameters")
#         # opt_parameters type should be "NonPrimitive"
#         assert param_types[idx] == "NonPrimitive", \
#             f"opt_parameters should be NonPrimitive but got '{param_types[idx]}'"
#         print("✓ opt_parameters parameter is correctly marked as NonPrimitive")
    
#     # Verify opt_mode parameter (Literal type)
#     if "opt_mode" in param_names:
#         idx = param_names.index("opt_mode")
#         # opt_mode type should be the Literal string (gets special dropdown)
#         assert param_types[idx].startswith("Literal"), \
#             f"opt_mode should be Literal but got '{param_types[idx]}'"
#         print(f"✓ opt_mode parameter is correctly marked as {param_types[idx]}")
    
#     # Verify store parameter
#     if "store" in param_names:
#         idx = param_names.index("store")
#         # store type should be "bool"
#         assert param_types[idx] == "bool", \
#             f"store should be bool but got '{param_types[idx]}'"
#         print("✓ store parameter is correctly marked as bool")
    
#     print("\nAll Relax function parameters are correctly classified!")


# def test_type_detection_helpers():
#     """
#     Test the type detection helper functions with Relax-like types.
#     """
#     print("\n=== Testing Type Detection Helpers ===")
    
#     # Test type_to_str with various types
#     print("\ntype_to_str results:")
#     print(f"  Atoms: '{type_to_str(Atoms)}'")
#     print(f"  Engine: '{type_to_str(Engine)}'")
#     print(f"  GenericOptimizerSettings: '{type_to_str(GenericOptimizerSettings)}'")
#     print(f"  Literal: '{type_to_str(Literal['volume', 'full'])}'")
#     print(f"  bool: '{type_to_str(bool)}'")
    
#     # Test _is_primitive_type
#     print("\n_is_primitive_type results:")
#     atoms_type = type_to_str(Atoms)
#     engine_type = type_to_str(Engine)
#     opt_params_type = type_to_str(GenericOptimizerSettings)
#     literal_type = type_to_str(Literal["volume", "full"])
#     bool_type = type_to_str(bool)
    
#     print(f"  Atoms ({atoms_type}): {_is_primitive_type(atoms_type)}")
#     print(f"  Engine ({engine_type}): {_is_primitive_type(engine_type)}")
#     print(f"  GenericOptimizerSettings ({opt_params_type}): {_is_primitive_type(opt_params_type)}")
#     print(f"  Literal ({literal_type}): {_is_primitive_type(literal_type)}")
#     print(f"  bool ({bool_type}): {_is_primitive_type(bool_type)}")
    
#     # Verify the results
#     assert _is_primitive_type(atoms_type) == False, "Atoms should be non-primitive"
#     assert _is_primitive_type(engine_type) == False, "Engine should be non-primitive"
#     assert _is_primitive_type(opt_params_type) == False, "GenericOptimizerSettings should be non-primitive"
#     assert _is_primitive_type(literal_type) == True, "Literal should be primitive (special handling)"
#     assert _is_primitive_type(bool_type) == True, "bool should be primitive"
    
#     print("\n✓ All type detection helpers work correctly!")


# if __name__ == "__main__":
#     test_relax_function_parameters_gui_display()
#     test_type_detection_helpers()
#     print("\n=== All tests passed! ===")