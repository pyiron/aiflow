"""Nodes of a module with ``from __future__ import annotations``.

The saved documents in ``tests/unit/core/data/graph_documents_v1`` name them, so
they must keep their names, signatures and bodies.
"""

from __future__ import annotations

from aiflow.core import Node
from aiflow.core.node import as_function_node


@as_function_node("results")
def EvaluateAt(calculator: Node, x_values: list):
    """Higher-order node: pull *calculator* for every value in *x_values*."""
    results = []
    for x in x_values:
        calculator.inputs.x.value = x
        results.append(calculator.pull())
    return results
