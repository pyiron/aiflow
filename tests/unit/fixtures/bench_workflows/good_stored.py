"""Fixture: a workflow whose sink is stored, so the round trip restores it."""

from aiflow.core import Workflow, as_function_node


@as_function_node("total")
def Total(x: float = 0.0, y: float = 0.0) -> float:
    return x + y


@as_function_node("doubled")
def Double(x: float = 0.0, store=False) -> float:
    return 2 * x


wf = Workflow("bench_stored")
wf.total = Total(x=1.0, y=2.0)
wf.double = Double(x=wf.total, store=True)
