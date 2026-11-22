"""A group nested in a group restores even when its factory is not importable.

A ``@group_node`` defined in a script (not an importable module) is saved under
a type string like ``<run_path>.inner``.  Restoring the enclosing group used to
rebuild the inner one as a plain ``Node`` and then fail on its internal edges
with ``'Node' object has no attribute 'subgraph'``.
"""

import json

from aiflow.core import Workflow, group_node
from aiflow.core.node import GroupNode
from fixtures.nodes import Add, Mul


def _build_outer():
    @group_node("out")
    def inner(x, y):
        wf = Workflow("inner")
        wf.mul = Mul(x=x, y=y)
        wf.add = Add(x=wf.mul.outputs.result, y=1.0)
        return wf.add

    @group_node("out")
    def outer(x, y):
        wf = Workflow("outer")
        wf.inner = inner(x=x, y=y)
        return wf.inner

    return outer(x=2.0, y=3.0)


def test_nested_group_state_roundtrip_keeps_inner_subgraph():
    state = json.loads(json.dumps(_build_outer().__getstate__(), default=str))

    restored = object.__new__(GroupNode)
    restored.__setstate__(state)

    inner = restored.subgraph.nodes["inner"]
    assert isinstance(inner, GroupNode)
    assert set(inner.subgraph.nodes) == {"mul", "add"}
    assert any((e.source, e.target) == ("mul", "add") for e in inner.subgraph.edges)
