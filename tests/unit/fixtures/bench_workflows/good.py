"""Fixture: a workflow that passes all four tiers of the validation ladder."""

from aiflow.core import Workflow, as_function_node


@as_function_node("grid")
def Grid(x_min: float = 0.0, x_max: float = 1.0, num_points: int = 5):
    import numpy as np

    return np.linspace(x_min, x_max, num_points)


@as_function_node("total")
def SumUp(values=None):
    import numpy as np

    return float(np.sum(values))


wf = Workflow("bench_good")
wf.grid = Grid(x_min=0.0, x_max=1.0, num_points=5)
wf.total = SumUp(values=wf.grid)
