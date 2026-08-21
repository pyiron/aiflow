"""Fixture: a workflow that passes all four tiers of the validation ladder."""

from core import Workflow, as_function_node
from pyiron_nodes.math_utils import Linspace


@as_function_node("total")
def SumUp(values=None):
    import numpy as np

    return float(np.sum(values))


wf = Workflow("bench_good")
wf.grid = Linspace(x_min=0.0, x_max=1.0, num_points=5)
wf.total = SumUp(values=wf.grid)
