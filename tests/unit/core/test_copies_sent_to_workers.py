"""Copies sent to workers keep non-primitive input values.

The rule: copying or pickling a node, group or workflow to hand it to a worker
or a sweep cell gives back an equivalent object.  Saving it (JSON, the
database, hashes) may still leave non-primitive values out, and must not change.

Every object here sums to 6.0, so the tests compare the *run result* of the
copy, never port internals.

Note: groups get their value with ``g.inputs[...].value = ...`` after
construction.  ``TotalGroup(data=np.arange(4.0))`` raises in
``groups._record_scalar_input_ports`` (``port._value == value`` on an array);
that is a separate issue, and this is a temporary measure until it is fixed.
"""

import copy
import json
import os
import pathlib
import pickle

import cloudpickle
import numpy as np
import pandas as pd
import pytest

import aiflow
from aiflow.core import Workflow
from aiflow.core.node import set_reserved_port
from fixtures.nodes import (
    ArrayConstTotalGroup,
    FrameConstTotalGroup,
    NestedTotalGroup,
    PassOn,
    Total,
    TotalGroup,
)

EXPECTED = 6.0


# ── Values the save format drops ──────────────────────────────────────────────


def _array():
    return np.arange(4.0)


def _frame():
    return pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]})


VALUES = [pytest.param(_array, id="array"), pytest.param(_frame, id="frame")]


# ── Objects holding such a value ──────────────────────────────────────────────


def _function_node(value):
    return Total(data=value)


def _group(value):
    group = TotalGroup()
    group.inputs["data"].value = value  # temporary, see the module docstring
    return group


def _group_with_constant(value):
    # The constant is fixed in the factory body; pick the one of this type.
    return (
        ArrayConstTotalGroup()
        if isinstance(value, np.ndarray)
        else FrameConstTotalGroup()
    )


def _nested_group(value):
    group = NestedTotalGroup()
    group.subgraph.nodes["inner"].inputs["data"].value = value
    return group


def _in_workflow(build):
    def _build(value):
        wf = Workflow("holder")
        wf.node = build(value)
        return wf

    _build.__name__ = f"workflow_of{build.__name__}"
    return _build


_BUILDERS = [_function_node, _group, _group_with_constant, _nested_group]
OBJECTS = [pytest.param(b, id=b.__name__.lstrip("_")) for b in _BUILDERS] + [
    pytest.param(_in_workflow(b), id=f"workflow-{b.__name__.lstrip('_')}")
    for b in _BUILDERS
]


def _result(obj):
    """Run *obj* and return its ``total``."""
    if isinstance(obj, Workflow):
        obj.run()
        return obj.node.outputs["total"].value
    return obj.run()


# ── Transports ────────────────────────────────────────────────────────────────


def _pickle(obj):
    return pickle.loads(pickle.dumps(obj))


def _cloudpickle(obj):
    return cloudpickle.loads(cloudpickle.dumps(obj))


def _deepcopy(obj):
    return copy.deepcopy(obj)


COPIES = [
    pytest.param(_pickle, id="pickle"),
    pytest.param(_cloudpickle, id="cloudpickle"),
    pytest.param(_deepcopy, id="deepcopy"),
]


@pytest.fixture
def worker_env(monkeypatch):
    """Let an executorlib worker import this checkout and the fixtures."""
    paths = [
        str(pathlib.Path(aiflow.__file__).resolve().parents[1]),
        str(pathlib.Path(__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH", ""),
    ]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))


def _run_on_executor(obj):
    from executorlib import SingleNodeExecutor

    target = obj.node if isinstance(obj, Workflow) else obj
    with SingleNodeExecutor() as exe:
        set_reserved_port(target, "executor", exe)
        return _result(obj)


# ── The rule ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("make_value", VALUES)
@pytest.mark.parametrize("build", OBJECTS)
@pytest.mark.parametrize("transport", COPIES)
def test_copies_sent_to_workers_keep_non_primitive_inputs(transport, build, make_value):
    assert _result(transport(build(make_value()))) == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("make_value", VALUES)
@pytest.mark.parametrize("build", OBJECTS)
def test_objects_run_on_an_executor_keep_non_primitive_inputs(
    worker_env, build, make_value
):
    assert _run_on_executor(build(make_value())) == EXPECTED


@pytest.mark.parametrize("make_value", VALUES)
@pytest.mark.parametrize("transport", COPIES)
def test_a_group_fed_from_outside_carries_the_upstream_value(transport, make_value):
    # The sweep-template case: the group is sent away on its own, without
    # the edge and the upstream node that fed its surface port.
    wf = Workflow("outer")
    wf.source = PassOn(data=make_value())
    wf.group = TotalGroup(data=wf.source)
    wf.run()
    assert transport(wf.group).run() == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("make_value", VALUES)
def test_a_group_fed_from_outside_runs_on_an_executor(worker_env, make_value):
    from executorlib import SingleNodeExecutor

    wf = Workflow("outer")
    wf.source = PassOn(data=make_value())
    wf.group = TotalGroup(data=wf.source)
    with SingleNodeExecutor() as exe:
        set_reserved_port(wf.group, "executor", exe)
        wf.run()
    assert wf.group.outputs["total"].value == EXPECTED


@pytest.mark.parametrize("transport", COPIES)
def test_a_copied_workflow_keeps_one_object_per_node(transport):
    wf = _in_workflow(_group)(_array())
    copied = transport(wf)
    assert copied.node is copied._graph.nodes["node"]
    assert copied.groups["node"] is copied.node
    assert copied.node._workflow is copied


# ── The save format is not touched ────────────────────────────────────────────


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict()
    return str(obj)


def _saved(obj, tmp_path) -> str:
    """What saving *obj* writes: the JSON file of a workflow, else its state."""
    if isinstance(obj, Workflow):
        path = tmp_path / "saved.json"
        obj._graph.save(str(path))
        return path.read_text()
    return json.dumps(obj.__getstate__(), sort_keys=True, default=_json_default)


def _hashes(obj) -> list[str]:
    from aiflow.database import get_hash

    nodes = obj._graph.nodes.values() if isinstance(obj, Workflow) else [obj]
    return [get_hash(node) for node in nodes]


@pytest.mark.parametrize("make_value", VALUES)
@pytest.mark.parametrize("build", OBJECTS)
@pytest.mark.parametrize("transport", COPIES)
def test_a_copy_saves_like_the_original(tmp_path, transport, build, make_value):
    original = build(make_value())
    saved = _saved(original, tmp_path)
    assert _saved(transport(original), tmp_path) == saved
    assert "_transport_overlay" not in saved


# Arrays only: get_hash cannot hash a node holding a DataFrame input at all
# (``v.value != v.default`` in node_inputs_to_jsongroup), copy or not — a
# separate issue.
@pytest.mark.parametrize("build", OBJECTS)
@pytest.mark.parametrize("transport", COPIES)
def test_a_copy_hashes_like_the_original(transport, build):
    original = build(_array())
    hashes = _hashes(original)
    assert _hashes(transport(original)) == hashes
