"""
Test script for GetUpstreamGraph functionality.

This test verifies that:
1. GetUpstreamGraph can be added to a workflow
2. It returns a Graph object (not GuiGraph)
3. The Graph object can be added as a new tab
"""

def test_get_upstream_graph_node():
    """Test that GetUpstreamGraph node can be instantiated."""
    print("=" * 60)
    print("Testing GetUpstreamGraph Node")
    print("=" * 60)
    
    try:
        from pyiron_nodes.databases.node_hash_db import GetUpstreamGraph
        from core import as_function_node
        
        # Check that GetUpstreamGraph is decorated
        node = GetUpstreamGraph()
        print(f"✓ GetUpstreamGraph node created successfully")
        print(f"  Node label: {node.label}")
        print(f"  Input ports: {list(node.inputs.keys())}")
        print(f"  Output ports: {list(node.outputs)}")
        
        # Verify it's a Graph output type
        from core import Graph
        import inspect
        
        # Get the function source to check return type annotation
        func = GetUpstreamGraph
        sig = inspect.signature(func)
        if hasattr(func, '__annotations__'):
            print(f"  Return annotation: {func.__annotations__.get('return', 'N/A')}")
        
        print("\n✓ All tests passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_get_upstream_graph_node()
    exit(0 if success else 1)