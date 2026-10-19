"""Fixture: a workflow that runs fine but answers with nonsense.

The node labelled ``barrier_eV`` carries the result the task asked for, so the
``plausible`` tier can find it — and reject it, because a migration barrier of
4000 eV is not physics, it is a unit error.
"""

from aiflow.core import Workflow, as_function_node


@as_function_node("barrier_eV")
def Barrier(scale: float = 1.0):
    return 4000.0 * scale


wf = Workflow("bench_implausible")
wf.barrier_eV = Barrier(scale=1.0)
