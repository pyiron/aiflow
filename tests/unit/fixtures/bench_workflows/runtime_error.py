"""Fixture: constructs fine, but the node raises during ``wf.run()`` — fails tier 3."""

from core import Workflow, as_function_node
from pyiron_nodes.math_utils import Linspace


@as_function_node("boom")
def Explode(values=None):
    raise RuntimeError("deliberate failure inside the node body")


wf = Workflow("bench_runtime_error")
wf.grid = Linspace(x_min=0.0, x_max=1.0, num_points=3)
wf.boom = Explode(values=wf.grid)
