"""Fixture: constructs fine, but the node raises during ``wf.run()`` — fails tier 3."""

from aiflow.core import Workflow, as_function_node


@as_function_node("grid")
def Grid(x_min: float = 0.0, x_max: float = 1.0, num_points: int = 3):
    import numpy as np

    return np.linspace(x_min, x_max, num_points)


@as_function_node("boom")
def Explode(values=None):
    raise RuntimeError("deliberate failure inside the node body")


wf = Workflow("bench_runtime_error")
wf.grid = Grid(x_min=0.0, x_max=1.0, num_points=3)
wf.boom = Explode(values=wf.grid)
