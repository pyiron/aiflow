"""
Test script to verify the search fix in treeview.py

This script tests that:
1. When searching for a function/dataclass name, the matching child nodes are shown
2. Clicking a child node during search doesn't append all module children
3. Clicking a module during non-filtered mode still expands to show all children
"""

import tempfile
import shutil
from pathlib import Path


def create_test_module(path: Path, name: str, content: str):
    """Create a temporary Python module with the given content."""
    module_path = path / f"{name}.py"
    with open(module_path, "w") as f:
        f.write(content)
    return module_path


def test_search_nodes():
    """Test that filtered search shows matching children correctly."""
    from pyironflow.treeview import TreeView
    
    # Create a temporary directory with test modules
    temp_dir = tempfile.mkdtemp()
    test_path = Path(temp_dir)
    
    try:
        # Create test module with multiple functions
        module_content = '''
from core import as_function_node

@as_function_node
def my_function():
    """First matching function"""
    pass

@as_function_node
def my_other_function():
    """Second matching function"""
    pass

@as_function_node
def unrelated_function():
    """Non-matching function"""
    pass
'''
        create_test_module(test_path, "test_module", module_content)
        
        # Create TreeView instance
        log_widget = None  # We'll just use print for simplicity
        tree = TreeView(root_path=test_path, log=log_widget, show_toolbar=False)
        
        # Test 1: Search for "my_function"
        print("\n=== Test 1: Search for 'my_function' ===")
        tree._filter = "my_function"
        tree._build_tree()
        
        # Check that the module is in the tree
        module_nodes = [n for n in tree.gui.nodes if n.name == "test_module"]
        assert len(module_nodes) == 1, "Module should be in filtered tree"
        module_node = module_nodes[0]
        
        # Check that matching children are shown
        children_names = [n.name for n in module_node.nodes]
        print(f"Module children: {children_names}")
        
        assert "my_function" in children_names, "Matching function should be shown"
        assert "my_other_function" not in children_names, "Non-matching function should NOT be shown"
        assert "unrelated_function" not in children_names, "Unrelated function should NOT be shown"
        
        print("✓ Test 1 passed: Matching children are shown correctly")
        
        # Test 2: Search for "my_"
        print("\n=== Test 2: Search for 'my_' ===")
        tree._filter = "my_"
        tree._build_tree()
        
        module_nodes = [n for n in tree.gui.nodes if n.name == "test_module"]
        assert len(module_nodes) == 1
        module_node = module_nodes[0]
        
        children_names = [n.name for n in module_node.nodes]
        print(f"Module children: {children_names}")
        
        assert "my_function" in children_names, "First matching function should be shown"
        assert "my_other_function" in children_names, "Second matching function should be shown"
        assert "unrelated_function" not in children_names, "Unrelated function should NOT be shown"
        
        print("✓ Test 2 passed: Multiple matching children are shown correctly")
        
        # Test 3: No filter - should not show children initially
        print("\n=== Test 3: No filter ===")
        tree._filter = ""
        tree._build_tree()
        
        module_nodes = [n for n in tree.gui.nodes if n.name == "test_module"]
        assert len(module_nodes) == 1
        module_node = module_nodes[0]
        
        children_names = [n.name for n in module_node.nodes]
        print(f"Module children (no filter): {children_names}")
        
        assert len(children_names) == 0, "Module should not have children without expansion"
        
        # Test 4: Click module without filter - should expand to show all children
        print("\n=== Test 4: Click module without filter ===")
        # Simulate clicking the module
        tree.add_module_nodes(module_node, module_node.path)
        
        children_names = [n.name for n in module_node.nodes]
        print(f"Module children after expansion: {children_names}")
        
        assert len(children_names) == 3, "All functions should be shown after expansion"
        assert "my_function" in children_names
        assert "my_other_function" in children_names
        assert "unrelated_function" in children_names
        
        print("✓ Test 4 passed: Expansion works correctly in non-filtered mode")
        
        # Test 5: With filter, clicking module should NOT expand
        print("\n=== Test 5: Click module with filter (should not expand) ===")
        tree._filter = "my_"
        tree._build_tree()
        
        module_nodes = [n for n in tree.gui.nodes if n.name == "test_module"]
        module_node = module_nodes[0]
        
        initial_child_count = len(module_node.nodes)
        print(f"Initial child count: {initial_child_count}")
        
        # Simulate handle_click event (this should NOT expand in filtered mode)
        event = {"owner": module_node}
        tree.handle_click(event)
        
        final_child_count = len(module_node.nodes)
        print(f"Final child count: {final_child_count}")
        
        assert final_child_count == initial_child_count, \
            "Module should NOT expand when clicked during filter"
        
        print("✓ Test 5 passed: Module doesn't expand when clicked during filter")
        
        print("\n" + "="*50)
        print("ALL TESTS PASSED!")
        print("="*50)
        
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    test_search_nodes()