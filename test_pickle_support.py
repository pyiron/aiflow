"""Test script to verify pickle support for function nodes."""

import pickle
from core.workflow import Workflow

# Define a simple function node
from core.node import as_node_function

@as_node_function(output_label="result")
def square(x: float) -> float:
    """Square a number."""
    result = x ** 2
    return result

@as_node_function(output_label="result")
def add(a: float, b: float) -> float:
    """Add two numbers."""
    result = a + b
    return result

# Create a workflow
wf = Workflow("test_workflow")
wf.input = add(a=3, b=4)
wf.result = square(x=wf.input)

print("Workflow created successfully")
print(f"Input node: {wf.input}")
print(f"Result node: {wf.result}")

# Test 1: Check that __getstate__ still works (JSON serialization)
print("\n=== Test 1: JSON serialization via __getstate__ ===")
state = wf.__getstate__()
print(f"State type: {type(state)}")
print(f"State keys: {state.keys()}")

# Test 2: Check that pickle.dumps now works
print("\n=== Test 2: Pickle serialization ===")
try:
    pickled = pickle.dumps(wf.input)
    print(f"✓ Pickle successful! Bytes size: {len(pickled)}")
    
    # Test 3: Unpickle and verify
    print("\n=== Test 3: Pickle deserialization ===")
    unpickled_node = pickle.loads(pickled)
    print(f"✓ Unpickle successful!")
    print(f"Unpickled node label: {unpickled_node.label}")
    print(f"Unpickled node inputs: {list(unpickled_node.inputs.ports.keys())}")
    
    # Execute the unpickled node
    result = unpickled_node.run()
    print(f"Execution result: {result}")
    print(f"Expected: 7.0")
    print(f"Match: {result == 7.0}")
    
except Exception as e:
    print(f"✗ Pickle failed: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Pickle the entire workflow
print("\n=== Test 4: Pickle entire workflow ===")
try:
    pickled_wf = pickle.dumps(wf)
    print(f"✓ Workflow pickled successfully! Bytes size: {len(pickled_wf)}")
    
    unpickled_wf = pickle.loads(pickled_wf)
    print(f"✓ Workflow unpickled successfully!")
    
    # Run the unpickled workflow
    wf_result = unpickled_wf.run()
    print(f"Workflow execution result: {wf_result}")
    print(f"Expected: 49.0 (square of 7)")
    print(f"Match: {wf_result == 49.0}")
    
except Exception as e:
    print(f"✗ Workflow pickle failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== All tests completed ===")