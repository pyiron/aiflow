"""Fixture: never finishes — the validator child must be killed on timeout."""

from aiflow.core import Workflow, as_function_node


@as_function_node("never")
def SpinForever(seconds: float = 1e9):
    import time

    time.sleep(seconds)
    return True


wf = Workflow("bench_hangs")
wf.spin = SpinForever()
