# #!/usr/bin/env python3
# """
# Test script to verify the ELK formatter fix for group nodes.
# This script tests that child nodes of expanded groups have their parentId set correctly.
# """

# import sys
# import os

# # Add paths to import modules
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'pyiron_core/src'))
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'pyironflow/src'))

# try:
#     from core import Graph, GroupNode, Node
#     from core.node import as_node_function
#     from pyironflow.gui_utilities import _nodes_to_gui
    
#     @as_node_function("c")
#     def add(a: int, b: int = 0) -> int:
#         """Add two numbers"""
#         return a + b
    
#     @as_node_function("c")
#     def multiply(a: int, b: int = 1) -> int:
#         """Multiply two numbers"""
#         return a * b
    
#     # Create a graph
#     g = Graph()
    
#     # Add top-level nodes
#     n1 = add(label="input_node")
#     n2 = multiply(label="output_node")
#     g += n1
#     g += n2
    
#     # Create a subgraph for the group
#     subg = Graph()
#     sub_n1 = add(label="child1")
#     sub_n2 = multiply(label="child2")
#     sub_n3 = add(label="child3")
#     subg += sub_n1
#     subg += sub_n2
#     subg += sub_n3
    
#     # Add subgraph edges
#     subg += (subn1.outputs.data, subn2.inputs.a)
#     subg += (subn2.outputs.data, subn3.inputs.a)
    
#     # Create a group node and expand it
#     group = GroupNode(label="my_group", subgraph=subg)
#     group.expanded = True  # This is key - expanded groups should show children
#     g += group
    
#     # Convert to GUI format
#     gui_nodes = _nodes_to_gui(g)
    
#     print("=" * 60)
#     print("Testing ELK Formatter Fix for Group Nodes")
#     print("=" * 60)
#     print(f"\nTotal nodes in GUI: {len(gui_nodes)}")
#     print("\nNode list:")
#     for node in gui_nodes:
#         parent_id = node.get('parentId')
#         print(f"  - {node['id']:15} parentId: {parent_id if parent_id else 'None':15}")
    
#     # Verify the fix
#     print("\n" + "=" * 60)
#     print("Verification:")
#     print("=" * 60)
    
#     group_node = None
#     child_nodes = []
    
#     for node in gui_nodes:
#         if node['id'] == 'my_group':
#             group_node = node
#         elif node['id'] in ['child1', 'child2', 'child3']:
#             child_nodes.append(node)
    
#     success = True
    
#     # Check 1: Group node exists
#     if group_node:
#         print("✓ Group node 'my_group' found")
#     else:
#         print("✗ Group node 'my_group' NOT found")
#         success = False
    
#     # Check 2: All child nodes exist
#     expected_children = {'child1', 'child2', 'child3'}
#     found_children = {node['id'] for node in child_nodes}
#     if found_children == expected_children:
#         print(f"✓ All child nodes found: {expected_children}")
#     else:
#         print(f"✗ Child nodes mismatch. Expected: {expected_children}, Found: {found_children}")
#         success = False
    
#     # Check 3: Child nodes have correct parentId
#     for child in child_nodes:
#         parent = child.get('parentId')
#         if parent == 'my_group':
#             print(f"✓ Child '{child['id']}' has correct parentId: '{parent}'")
#         else:
#             print(f"✗ Child '{child['id']}' has incorrect parentId: '{parent}' (expected 'my_group')")
#             success = False
    
#     # Check 4: Child nodes have extent set to 'parent'
#     for child in child_nodes:
#         extent = child.get('extent')
#         if extent == 'parent':
#             print(f"✓ Child '{child['id']}' has extent: '{extent}'")
#         else:
#             print(f"✗ Child '{child['id']}' has incorrect extent: '{extent}' (expected 'parent')")
#             success = False
    
#     print("\n" + "=" * 60)
#     if success:
#         print("✓✓✓ ALL CHECKS PASSED! The fix works correctly. ✓✓✓")
#     else:
#         print("✗✗✗ SOME CHECKS FAILED! ✗✗✗")
#     print("=" * 60)
    
#     sys.exit(0 if success else 1)
    
# except Exception as e:
#     print(f"\n✗ Error during test: {e}")
#     import traceback
#     traceback.print_exc()
#     sys.exit(1)