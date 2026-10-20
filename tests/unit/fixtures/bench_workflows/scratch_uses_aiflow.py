"""Fixture: a from-scratch solution that smuggles the framework back in.

Tier 2 of the scratch ladder must reject this statically, before the file is
ever imported — the whole point of the arm is that the framework is absent.
"""

from pyiron_nodes.math_utils import Linspace

from aiflow.core import Workflow


def main() -> dict:
    wf = Workflow("sneaky")
    wf.grid = Linspace(x_min=0.0, x_max=1.0, num_points=5)
    wf.run()
    return {"barrier_eV": 0.5}
