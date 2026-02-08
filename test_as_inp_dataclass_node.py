import sys, os
sys.path.append(os.getcwd())

from core import as_inp_dataclass_node

@as_inp_dataclass_node
class GridParams:
    """Parameters for creating a computational grid"""
    x_min: float = 0.0
    x_max: float = 10.0
    nx: int = 100
    ny: int = 100

# Instantiate node and set some inputs
node = GridParams()
node.inputs.x_min.value = 1.0
node.inputs.nx.value = 200
result = node.run()
print("Result:", result)
