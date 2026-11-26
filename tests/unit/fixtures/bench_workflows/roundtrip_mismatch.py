"""Fixture: a workflow whose result changes from one run to the next."""

from aiflow.core import Workflow, as_function_node


@as_function_node("value")
def Fresh(seed: int = 0) -> float:
    import random

    return random.random()


@as_function_node("doubled")
def Double(x: float = 0.0) -> float:
    return 2 * x


wf = Workflow("bench_mismatch")
wf.fresh = Fresh()
wf.double = Double(x=wf.fresh)
