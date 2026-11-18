"""Control flow and sweeps: ``Branch``, ``WhileLoop``, ``Map``, ``Sweep``, ``Reduce``.

These are higher-order nodes: they receive other nodes through ``Node``-typed
ports (``self`` edges) and run them on demand.  Nothing here needs a
third-party package.  The engine that runs a template once per value, with
per-cell storage and cluster recovery, is :mod:`aiflow.core.sweep`.
"""

from aiflow.core import Node, as_function_node
from aiflow.core.sweep import cell_records, run_fold, run_sweep, run_until


@as_function_node
def WhileLoop(step: Node, loop_variable: str = "x", max_steps: int = 100):
    """Run ``step`` repeatedly, feeding its result back, until it says it is done.

    ``step`` has an input port named ``loop_variable``, whose value on the
    template is the start, and two outputs, in this order: the next value of the
    loop variable and a boolean that ends the loop.  The loop variable can be
    anything ``step`` accepts and returns: a number, a structure, a dataclass.

    Returns the value from the step that ended the loop and how many steps ran.
    Raises when ``max_steps`` steps did not end it.  With ``store=True`` on the
    template every step is stored as its own row, linked to this loop.
    """
    x, n_steps = run_until(step, loop_variable, max_steps)
    return x, n_steps


@as_function_node
def Branch(condition: bool, then_node: Node, else_node: Node):
    """Lazy conditional: execute exactly one of two template nodes.

    A higher-order control-flow primitive. ``then_node`` and ``else_node`` are
    delivered as whole node objects (``Node``-typed ports, i.e. ``self``-edges),
    so neither is executed by the enclosing graph up front. Only the branch
    selected by ``condition`` is pulled — computing just that node and its
    upstream dependencies — so the unused branch (and any expensive computation
    behind it) never runs. The outer graph gains only two ``self``-edges and
    stays a valid DAG.

    Parameters
    ----------
    condition : bool
        Selects ``then_node`` when truthy, otherwise ``else_node``.
    then_node : Node
        Template computation returned when ``condition`` is truthy.
    else_node : Node
        Template computation returned otherwise.

    Returns
    -------
    Any
        The result of pulling the selected node (same shape its own
        ``run``/``pull`` would return).
    """
    selected = then_node if condition else else_node
    result = selected.pull()
    return result


@as_function_node
def Map(node: Node, input_label: str, values: list, executor: object = None) -> list:
    """Run ``node`` once per entry of ``values`` and collect its results in a list.

    Each entry is set on the port named ``input_label``; the results come back
    in the order of ``values``.  Several ports are swept together by giving
    ``input_label`` as a comma-separated list (``"x, y"``) and making every
    entry a tuple with one item per label, or a dict keyed by label.  A failing
    cell raises.

    With an ``executor`` the cells run in parallel on it.  ``store=True`` on the
    template stores every cell as its own row, linked to this sweep; on a
    cluster executor the cells are check-pointed regardless and can be
    collected after a crash.
    """
    results, _, _ = run_sweep(node, input_label, values, executor=executor)
    return results


@as_function_node
def Sweep(node: Node, input_label: str, values: list, executor: object = None) -> list:
    """Run ``node`` once per entry of ``values`` and return one record per cell.

    Takes the same inputs as ``Map``, but a failing cell does not stop the
    sweep.  Each record is a flat dict, in the order of ``values``: a key per
    swept label, a key per output of ``node`` and ``"error"``, the message of a
    failed cell (whose outputs are ``None``) or ``None``.  A swept label that is
    also an output is keyed ``input_<label>``.  ``pandas.DataFrame(records)``
    turns them into a table.
    """
    outputs, inputs, errors = run_sweep(
        node, input_label, values, collect_errors=True, executor=executor
    )
    records = cell_records(node, input_label, outputs, inputs, errors)
    return records


@as_function_node
def Reduce(node: Node, input_label: str, values: list, initial):
    """Fold ``values`` into one result with ``node``, one value after another.

    ``input_label`` names two ports of ``node``, ``"acc, x"``: the first gets the
    result so far (``initial`` for the first cell), the second the next value,
    and the node's output is the new result.  With ``store=True`` on the
    template every step is stored as its own row, linked to this sweep.
    """
    result = run_fold(node, input_label, values, initial)
    return result
