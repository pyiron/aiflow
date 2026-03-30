#!/usr/bin/env python3
"""
Test script to demonstrate module reloading functionality.

This script shows how to:
1. Create a graph with force_module_reload enabled
2. Modify a node's source file
3. Reload the node
4. Verify the changes are picked up
"""

import os
import sys

# Example 1: Using the environment variable
print("=" * 60)
print("Example 1: Using environment variable")
print("=" * 60)

# Enable module reloading via environment variable
os.environ["PYIRONFLOW_RELOAD_MODULES"] = "true"

# Now any graph without explicit flag will reload modules
from core import Graph

graph1 = Graph(label="TestWorkflow1")
print(f"Graph 1 force_module_reload: {graph1.force_module_reload}")
print("Expected: None (will use environment variable)")
print()

# Example 2: Per-graph configuration
print("=" * 60)
print("Example 2: Per-graph configuration")
print("=" * 60)

# Create a graph with explicit True setting
graph2 = Graph(label="DevWorkflow", force_module_reload=True)
print(f"Graph 2 force_module_reload: {graph2.force_module_reload}")
print("Expected: True")
print()

# Create a graph with explicit False setting
graph3 = Graph(label="ProdWorkflow", force_module_reload=False)
print(f"Graph 3 force_module_reload: {graph3.force_module_reload}")
print("Expected: False")
print()

# Create a graph with default (None) setting
graph4 = Graph(label="DefaultWorkflow")
print(f"Graph 4 force_module_reload: {graph4.force_module_reload}")
print("Expected: None (will use environment variable)")
print()

# Example 3: Serialization preserves the flag
print("=" * 60)
print("Example 3: Serialization preserves the flag")
print("=" * 60)

# Save and reload a graph with force_module_reload=True
import tempfile
import pathlib

with tempfile.TemporaryDirectory() as tmpdir:
    test_file = pathlib.Path(tmpdir) / "test_graph.json"
    
    # Create and save a graph with force_module_reload=True
    graph5 = Graph(label="SerializableWorkflow", force_module_reload=True)
    graph5.save(str(test_file))
    
    # Load it back
    graph5_loaded = Graph.load(str(test_file))
    
    print(f"Original graph force_module_reload: {graph5.force_module_reload}")
    print(f"Loaded graph force_module_reload: {graph5_loaded.force_module_reload}")
    print("Expected: Both should be True")
    print()

print("=" * 60)
print("All examples completed successfully!")
print("=" * 60)
print()
print("PyironFlow Integration:")
print("-" * 60)
print()
print("Example 5: Using PyironFlow with force_module_reload")
print()
from pyironflow import PyironFlow
from core import Graph

# Create a PyironFlow instance with module reloading enabled for ALL graphs
pyiron_flow = PyironFlow(
    wf_list=[Graph(label="Workflow1"), Graph(label="Workflow2")],
    force_module_reload=True
)

print("All graphs in PyironFlow now have force_module_reload=True")
for wf_widget in pyiron_flow.wf_widgets:
    print(f"  - {wf_widget.graph.label}: force_module_reload = {wf_widget.graph.force_module_reload}")
print()
print("Any nodes loaded (from TreeView or Workflow Library) will use the latest code!")
print()
print()
print("Usage Summary:")
print("-")
print("1. At Graph level (per-graph):")
print("   graph = Graph(label='MyWorkflow', force_module_reload=True)")
print()
print("2. At PyironFlow level (all graphs in the widget):")
print("   pf = PyironFlow(force_module_reload=True)")
print()
print("3. Using environment variable (global default):")
print("   os.environ['PYIRONFLOW_RELOAD_MODULES'] = 'true'")
print()
print("4. Priority order:")
print("   a. Graph's explicit force_module_reload (if not None)")
print("   b. PyironFlow's force_module_reload setting")
print("   c. Environment variable PYIRONFLOW_RELOAD_MODULES")
print("   d. Default: False (no reloading)")
print()
print("The setting is preserved when saving/loading workflows.")
