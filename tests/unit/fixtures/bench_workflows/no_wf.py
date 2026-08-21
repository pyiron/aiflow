"""Fixture: imports cleanly but leaves no module-level ``wf`` — fails tier 2."""

from core import Workflow
from pyiron_nodes.math_utils import Linspace

not_called_wf = Workflow("bench_no_wf")
not_called_wf.grid = Linspace(x_min=0.0, x_max=1.0, num_points=3)
