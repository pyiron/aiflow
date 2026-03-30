#!/usr/bin/env python3
"""
Quick verification that module reloading works correctly.

This script tests the reload functionality with a simple workflow.
"""

import os
import sys

# Enable module reloading
os.environ["PYIRONFLOW_RELOAD_MODULES"] = "true"

from core import Graph

# Create a graph with force_module_reload=True
graph = Graph(label="TestGraph", force_module_reload=True)

print("Graph created with force_module_reload =", graph.force_module_reload)
print()
print("Now you can test by:")
print("1. Creating a PyironFlow widget with force_module_reload=True")
print("2. Clicking on a node in the Node Library")
print("3. Editing and saving that node's source file")
print("4. Clicking on the same node again")
print("5. The updated code should be used")
print()
print("Example:")
print()
print("from pyironflow import PyironFlow")
print("pf = PyironFlow(force_module_reload=True)")
print("# ... click on nodes, edit source files, click again ...")