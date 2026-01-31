# Shim module to expose the custom node function under the original import name
# This file makes `as_function_node` resolve to the implementation defined in `pyironflow.nodes`.

from core.node import as_node_function as as_function_node
