"""Fixture: imports cleanly but leaves no module-level ``wf`` — fails tier 2."""

from aiflow.core import Workflow, as_function_node


@as_function_node("grid")
def Grid(x_min: float = 0.0, x_max: float = 1.0, num_points: int = 3):
    import numpy as np

    return np.linspace(x_min, x_max, num_points)


not_called_wf = Workflow("bench_no_wf")
not_called_wf.grid = Grid(x_min=0.0, x_max=1.0, num_points=3)
