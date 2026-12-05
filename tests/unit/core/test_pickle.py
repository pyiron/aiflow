"""
tests/unit/core/test_pickle.py
──────────────────────────────
Round-trip pickle tests for Node subclasses and WorkflowGroup.

Covers:
- FunctionNode (created with @as_function_node)
- GroupNode    (created with Graph.group_nodes)
- WorkflowGroup (created with @group_node factory)
- Nested WorkflowGroup (WorkflowGroup inside a Workflow)
- Port value preservation across pickle round-trips
- Subgraph structure preservation
- Boundary metadata preservation
"""

from __future__ import annotations

import copy
import os
import pickle
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cloudpickle
import pytest

import aiflow
from aiflow.core import Workflow, get_hash
from aiflow.core.edge import Edge
from aiflow.core.graph import Graph
from aiflow.core.groups import WorkflowGroup
from aiflow.core.node import GroupNode, as_function_node

# Shared picklable node definitions — must be at module level in their
# source file so that _reconstruct_function_node can import them by
# dotted path (e.g. "fixtures.nodes.Add").
from fixtures import nodes as fixtures_nodes
from fixtures.nodes import (
    Add,
    AddGroup,
    BakedEchoGroup,
    ContainerDefaults,
    Echo,
    EchoGroup,
    FloatZeroDefault,
    Greet,
    Mul,
    MulAddGroup,
    NestedEchoGroup,
    Square,
    Toggle,
    ZeroDefault,
    make_value,
    same_value,
)

# =========================================================================== #
#  Helpers                                                                      #
# =========================================================================== #


def pickle_roundtrip(obj):
    """Pickle and unpickle *obj*, returning the reconstructed object."""
    return pickle.loads(pickle.dumps(obj))


# =========================================================================== #
#  FunctionNode                                                                 #
# =========================================================================== #


class TestFunctionNodePickle:
    def test_basic_roundtrip(self):
        node = Add(x=3.0, y=4.0)
        restored = pickle_roundtrip(node)
        assert restored.label == node.label

    def test_input_port_values_preserved(self):
        node = Add(x=3.0, y=4.0)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["x"]._value == 3.0
        assert restored.inputs.ports["y"]._value == 4.0

    def test_output_port_names_preserved(self):
        node = Add(x=1.0, y=2.0)
        restored = pickle_roundtrip(node)
        assert "result" in restored.outputs.ports

    def test_execution_after_roundtrip(self):
        node = Add(x=10.0, y=5.0)
        restored = pickle_roundtrip(node)
        result = restored.run()
        assert result == 15.0

    def test_default_values_preserved(self):
        node = Add()  # uses defaults x=0.0, y=0.0
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["x"].default == 0.0
        assert restored.inputs.ports["y"].default == 0.0

    def test_non_default_values_preserved(self):
        node = Add(x=99.0)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["x"]._value == 99.0
        assert restored.inputs.ports["y"]._value == 0.0

    def test_label_preserved(self):
        node = Add(x=1.0, y=2.0)
        node.label = "my_add_node"
        restored = pickle_roundtrip(node)
        assert restored.label == "my_add_node"

    def test_multiple_roundtrips(self):
        node = Add(x=7.0, y=3.0)
        for _ in range(3):
            node = pickle_roundtrip(node)
        assert node.run() == 10.0

    def test_port_ready_state_preserved(self):
        node = Add(x=5.0, y=2.0)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["x"].ready is True
        assert restored.inputs.ports["y"].ready is True

    def test_string_input_preserved(self):
        node = Greet(name="alice")
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["name"]._value == "alice"
        assert restored.run() == "hello alice"

    def test_bool_input_preserved(self):
        node = Toggle(flag=True)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["flag"]._value is True

    def test_int_input_preserved(self):
        node = Square(n=7)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["n"]._value == 7
        assert restored.run() == 49


# =========================================================================== #
#  GroupNode (created via Graph.group_nodes)                                   #
# =========================================================================== #


class TestGroupNodePickle:
    def _make_graph_with_group(self):
        graph = Graph()
        a = Add(x=2.0, y=3.0)
        a.label = "A"
        b = Mul(x=1.0, y=1.0)
        b.label = "B"
        graph.add_node(a)
        graph.add_node(b)
        graph.add_edge(Edge("A", "result", "B", "x"))
        group_node_ = graph.group_nodes(["A", "B"], group_name="MyGroup")
        return graph, group_node_

    def test_basic_roundtrip(self):
        _, gn = self._make_graph_with_group()
        restored = pickle_roundtrip(gn)
        assert restored.label == "MyGroup"

    def test_subgraph_nodes_preserved(self):
        _, gn = self._make_graph_with_group()
        restored = pickle_roundtrip(gn)
        assert isinstance(restored, GroupNode)
        assert hasattr(restored, "subgraph")
        assert "A" in restored.subgraph.nodes
        assert "B" in restored.subgraph.nodes

    def test_subgraph_edges_preserved(self):
        _, gn = self._make_graph_with_group()
        restored = pickle_roundtrip(gn)
        assert len(restored.subgraph.edges) == 1
        edge = restored.subgraph.edges[0]
        assert edge.source == "A"
        assert edge.sourceHandle == "result"
        assert edge.target == "B"
        assert edge.targetHandle == "x"

    def test_boundary_metadata_preserved(self):
        _, gn = self._make_graph_with_group()
        restored = pickle_roundtrip(gn)
        assert hasattr(restored, "_input_boundaries")
        assert hasattr(restored, "_output_boundaries")

    def test_input_port_values_preserved(self):
        _, gn = self._make_graph_with_group()
        restored = pickle_roundtrip(gn)
        # x=2.0 was set on node A and exposed as a group input
        exposed_inputs = {
            bp.internal_node_label: bp.internal_port_name
            for bp in restored._input_boundaries.values()
        }
        assert "A" in exposed_inputs or len(restored.inputs.ports) > 0


# =========================================================================== #
#  WorkflowGroup                                                                #
# =========================================================================== #


class TestWorkflowGroupPickle:
    def test_basic_roundtrip(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert restored.label == "AddGroup"

    def test_is_workflowgroup_after_roundtrip(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert isinstance(restored, WorkflowGroup)

    def test_is_groupnode_after_roundtrip(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert isinstance(restored, GroupNode)

    def test_subgraph_exists_after_roundtrip(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert hasattr(restored, "subgraph")

    def test_subgraph_nodes_preserved(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert len(restored.subgraph.nodes) == 1
        assert "add" in restored.subgraph.nodes

    def test_input_ports_exist(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert "x" in restored.inputs.ports
        assert "y" in restored.inputs.ports

    def test_input_port_values_preserved(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert restored.inputs.ports["x"]._value == 5.0
        assert restored.inputs.ports["y"]._value == 3.0

    def test_output_ports_exist(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert "sum" in restored.outputs.ports

    def test_boundary_metadata_preserved(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert hasattr(restored, "_input_boundaries")
        assert hasattr(restored, "_output_boundaries")
        assert hasattr(restored, "_exposed_input_map")
        assert hasattr(restored, "_exposed_output_map")

    def test_input_boundaries_correct(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        # x and y should be in input boundaries or exposed input map
        all_inputs = set(restored._input_boundaries) | set(restored._exposed_input_map)
        assert "x" in all_inputs
        assert "y" in all_inputs

    def test_output_boundaries_correct(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        all_outputs = set(restored._output_boundaries) | set(
            restored._exposed_output_map
        )
        assert "sum" in all_outputs

    def test_execution_after_roundtrip(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        result = restored.run()
        assert result == 8.0

    def test_default_values_used_when_no_input_given(self):
        wg = AddGroup()  # x=0.0, y=0.0 defaults
        restored = pickle_roundtrip(wg)
        result = restored.run()
        assert result == 0.0

    def test_registry_aliases_rebound(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        # input_aliases should have x and y aliases
        assert "x" in restored.input_aliases._aliases
        assert "y" in restored.input_aliases._aliases

    def test_output_aliases_aliases_rebound(self):
        wg = AddGroup(x=5.0, y=3.0)
        restored = pickle_roundtrip(wg)
        assert "sum" in restored.output_aliases._aliases

    def test_multiple_outputs_preserved(self):
        wg = MulAddGroup(x=3.0, y=4.0, z=1.0)
        restored = pickle_roundtrip(wg)
        assert "product" in restored.outputs.ports
        assert "total" in restored.outputs.ports

    def test_multiple_outputs_execution(self):
        wg = MulAddGroup(x=3.0, y=4.0, z=1.0)
        restored = pickle_roundtrip(wg)
        # product = 3*4 = 12, total = 12+1 = 13
        restored.inputs.ports["x"]._value = 3.0
        restored.inputs.ports["y"]._value = 4.0
        restored.inputs.ports["z"]._value = 1.0
        restored.inputs.ports["x"].ready = True
        restored.inputs.ports["y"].ready = True
        restored.inputs.ports["z"].ready = True
        restored.run()
        assert restored.outputs.ports["product"]._value == 12.0
        assert restored.outputs.ports["total"]._value == 13.0

    def test_multiple_roundtrips(self):
        wg = AddGroup(x=2.0, y=8.0)
        for _ in range(3):
            wg = pickle_roundtrip(wg)
        assert wg.run() == 10.0

    def test_parent_preserved(self):
        wg = AddGroup(x=1.0, y=2.0)
        wg.parent = "some_parent"
        restored = pickle_roundtrip(wg)
        assert restored.parent == "some_parent"

    def test_expanded_flag_preserved(self):
        wg = AddGroup(x=1.0, y=2.0)
        wg.expanded = True
        restored = pickle_roundtrip(wg)
        assert restored.expanded is True

    def test_child_parent_refs_updated(self):
        wg = AddGroup(x=1.0, y=2.0)
        restored = pickle_roundtrip(wg)
        for child in restored.subgraph.nodes.values():
            # parent should be the group label (string) or the group node
            parent = child.parent
            if isinstance(parent, str):
                assert parent == restored.label
            else:
                assert parent is restored or parent is None


# =========================================================================== #
#  WorkflowGroup embedded in a Workflow                                         #
# =========================================================================== #


class TestWorkflowGroupInWorkflowPickle:
    def test_workflow_with_workflowgroup_roundtrip(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        restored_grp = pickle_roundtrip(wf.grp)
        assert restored_grp.label == "grp"

    def test_workflow_graph_with_workflowgroup_roundtrip(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        # Pickle the graph
        graph = wf._graph
        restored = pickle_roundtrip(graph)
        assert "grp" in restored.nodes

    def test_workflowgroup_in_graph_has_subgraph(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        graph = wf._graph
        restored = pickle_roundtrip(graph)
        grp_node = restored.nodes["grp"]
        assert hasattr(grp_node, "subgraph")
        assert "add" in grp_node.subgraph.nodes

    def test_downstream_edge_preserved(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        wf.mul = Mul(x=wf.grp.outputs.sum, y=2.0)
        graph = wf._graph
        restored = pickle_roundtrip(graph)
        edge_sources = [e.source for e in restored.edges]
        assert "grp" in edge_sources

    def test_execution_after_workflow_graph_roundtrip(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        wf.mul = Mul(x=wf.grp.outputs.sum, y=2.0)
        graph = wf._graph
        restored = pickle_roundtrip(graph)
        result = restored.run()
        # (5 + 3) * 2 = 16
        assert result["mul"] == {"result": 16.0}


# =========================================================================== #
#  Edge cases and error conditions                                              #
# =========================================================================== #


class TestPickleEdgeCases:
    def test_workflowgroup_with_none_input(self):
        wg = AddGroup(x=None, y=3.0)
        restored = pickle_roundtrip(wg)
        assert restored.inputs.ports["x"]._value is None

    def test_workflowgroup_label_mismatch_after_workflow_assignment(self):
        """
        When a WorkflowGroup is assigned to a Workflow, its label is updated
        to match the attribute name.  The pickle round-trip should preserve
        the updated label.
        """
        wf = Workflow("test")
        wf.my_group = AddGroup(x=1.0, y=2.0)
        restored = pickle_roundtrip(wf.my_group)
        assert restored.label == "my_group"

    def test_node_setstate_guard_with_new(self):
        """
        Node.__setstate__ must not raise AttributeError when called on an
        object created via __new__ (inputs/outputs not yet initialised).
        """
        node = Add.__new__(Add)
        state = {
            "label": "test",
            "expanded": False,
            "inputs": {"x": {"value": 1.0}},
        }
        # Should not raise
        node.__setstate__(state)
        assert node.label == "test"

    def test_pickle_protocol_2(self):
        """Older pickle protocol should also work."""
        wg = AddGroup(x=5.0, y=3.0)
        data = pickle.dumps(wg, protocol=2)
        restored = pickle.loads(data)
        assert restored.label == "AddGroup"
        assert restored.run() == 8.0

    def test_pickle_protocol_highest(self):
        wg = AddGroup(x=5.0, y=3.0)
        data = pickle.dumps(wg, protocol=pickle.HIGHEST_PROTOCOL)
        restored = pickle.loads(data)
        assert restored.run() == 8.0

    def test_copy_deepcopy_consistent_with_pickle(self):
        """
        copy.deepcopy should produce the same observable state as pickle
        round-trip (both must call __init__ or equivalent).
        """
        import copy

        wg = AddGroup(x=5.0, y=3.0)
        pickled = pickle_roundtrip(wg)
        deepcopied = copy.deepcopy(wg)
        assert pickled.run() == deepcopied.run()
        assert list(pickled.inputs.ports.keys()) == list(deepcopied.inputs.ports.keys())


# ---------------------------------------------------------------------------
# Array-valued ports
#
# Serialisation asks "does this port still hold its default?".  A bare
# `value != default` returns an element-wise array for numpy values, and
# bool() of that raises ValueError.  numpy broadcasts against *any* default —
# None, 0, "x" alike — so this has to be handled on the comparison, not by
# constraining defaults.
# ---------------------------------------------------------------------------

import copy as _copy
import dataclasses as _dataclasses

import numpy as np

from aiflow.core.node import as_inp_dataclass_node, as_out_dataclass_node


@as_function_node("arr")
def MakeArray(n: int = 3):
    arr = np.arange(n, dtype=float)
    return arr


@as_function_node("total")
def SumArray(arr=None):
    total = float(np.sum(arr))
    return total


@as_inp_dataclass_node
@_dataclasses.dataclass
class ArrayConfig:
    weights: object = None
    scale: float = 1.0


@as_out_dataclass_node
@_dataclasses.dataclass
class ArrayResult:
    forces: object = None
    energy: float = 0.0


def test_getstate_with_array_valued_input():
    """Node.__getstate__ must not raise for an array-valued port."""
    node = SumArray(arr=np.arange(4, dtype=float))
    assert node.__getstate__()["label"] == node.label


def test_deepcopy_with_array_valued_input_function_node():
    clone = _copy.deepcopy(SumArray(arr=np.arange(4, dtype=float)))
    assert np.array_equal(clone.inputs["arr"].value, np.arange(4, dtype=float))


def test_deepcopy_with_array_valued_input_inp_dataclass_node():
    clone = _copy.deepcopy(ArrayConfig(weights=np.arange(3, dtype=float), scale=2.0))
    assert np.array_equal(clone.inputs["weights"].value, np.arange(3, dtype=float))
    assert clone.inputs["scale"].value == 2.0


def test_deepcopy_with_array_valued_input_out_dataclass_node():
    instance = ArrayResult._original_dataclass(
        forces=np.arange(3, dtype=float), energy=-1.5
    )
    clone = _copy.deepcopy(ArrayResult(instance))
    assert set(clone.outputs.ports) == {"forces", "energy"}
    assert np.array_equal(clone.inputs["input"].value.forces, np.arange(3, dtype=float))


def test_connected_array_port_survives_getstate_and_deepcopy():
    """After wf.run() a connected port holds a real ndarray."""
    wf = Workflow("array_roundtrip")
    wf.mk = MakeArray(n=4)
    wf.sm = SumArray(arr=wf.mk)
    wf.run()

    assert isinstance(wf.sm.inputs["arr"].value, np.ndarray)
    wf.sm.__getstate__()
    _copy.deepcopy(wf.sm)


# =========================================================================== #
#  A copy that reaches a worker is equivalent to the original                  #
# =========================================================================== #

VALUE_KINDS = [
    "ndarray",
    "dataframe",
    "list",
    "dict",
    "tuple",
    "np_int",
    "object",
    "primitive",
]
COPY_ROUTES = {
    "pickle": pickle_roundtrip,
    "cloudpickle": lambda o: pickle.loads(cloudpickle.dumps(o)),
    "deepcopy": copy.deepcopy,
}


def _group(how: str, kind: str):
    """A group holding a value of *kind*: on its surface, in its body, at depth."""
    if how == "baked":
        return BakedEchoGroup(kind=kind)
    value = make_value(kind)
    if how == "surface":
        group = EchoGroup()
        group.inputs["value"].value = value
    elif how == "nested":
        group = NestedEchoGroup()
        group.subgraph.nodes["inner"].inputs["value"].value = value
    elif how == "group_nodes":
        graph = Graph()
        node = Echo()
        node.label = "N"
        graph.add_node(node)
        group = graph.group_nodes(["N"], group_name="G")
        group.subgraph.nodes["N"].inputs["value"].value = value
    return group


@pytest.mark.parametrize("route", COPY_ROUTES)
@pytest.mark.parametrize("kind", VALUE_KINDS)
@pytest.mark.parametrize("how", ["surface", "baked", "nested", "group_nodes"])
class TestCopyOfAGroupIsEquivalent:
    def test_copy_runs_like_the_original(self, how, kind, route):
        """A copy of a group that reaches a worker computes what the original
        does, whatever type its input values have and wherever they sit."""
        expected = _group(how, kind).run()
        got = COPY_ROUTES[route](_group(how, kind)).run()
        assert same_value(got, expected)

    def test_copy_of_a_run_group_keeps_its_outputs(self, how, kind, route):
        """A group's ready outputs keep their values across a copy."""
        group = _group(how, kind)
        group.run()
        restored = COPY_ROUTES[route](group)
        assert restored.outputs["echoed"].ready
        assert same_value(restored.outputs["echoed"].value, make_value(kind))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["ndarray", "object", "list"])
@pytest.mark.parametrize("how", ["surface", "baked"])
def test_group_template_swept_on_a_process_pool_sees_its_inputs(how, kind):
    """A group used as a sweep template on a process pool runs on the worker
    with the inputs it has here."""
    from aiflow.core import run_sweep

    with ProcessPoolExecutor(2) as pool:
        results, _, _ = run_sweep(_group(how, kind), "k", [1.0, 2.0], executor=pool)
    assert len(results) == 2
    assert all(same_value(r, make_value(kind)) for r in results)


@pytest.mark.parametrize("route", COPY_ROUTES)
@pytest.mark.parametrize("kind", VALUE_KINDS)
def test_copy_of_a_graph_keeps_the_input_values_of_its_nodes(kind, route):
    """A graph that reaches a worker carries every node input as it is here."""
    graph = Graph()
    node = Echo()
    node.label = "N"
    node.inputs["value"].value = make_value(kind)
    graph.add_node(node)
    restored = COPY_ROUTES[route](graph)
    assert same_value(restored.nodes["N"].inputs["value"].value, make_value(kind))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["ndarray", "object", "list"])
@pytest.mark.parametrize("how", ["surface", "baked"])
def test_graph_run_on_a_process_pool_sees_group_inputs(how, kind):
    """A workflow with a group, run on a process pool, computes what it does
    in process."""
    wf = Workflow("w")
    wf.g = _group(how, kind)
    in_process = wf.run()
    wf = Workflow("w")
    wf.g = _group(how, kind)
    with ProcessPoolExecutor(1) as pool:
        on_pool = wf.run(executor=pool)
    assert same_value(on_pool["g"]["echoed"], in_process["g"]["echoed"])


# --------------------------------------------------------------------------- #
#  The same rule for every kind of object a worker can be sent                 #
# --------------------------------------------------------------------------- #


def _object(what: str, kind: str):
    """An object that holds a value of *kind*; ``wf_*`` wraps one in a Workflow."""
    if what.startswith("wf_"):
        wf = Workflow("w")
        wf.n = _object(what[3:], kind)
        return wf
    if what == "function":
        node = Echo()
        node.inputs["value"].value = make_value(kind)
        return node
    return _group(what, kind)


def _echoed(what: str, result):
    """The value an object computed: a node or group returns it, a Workflow
    returns ``{label: {port: value}}``."""
    return result["n"]["echoed"] if what.startswith("wf_") else result


OBJECTS = ["function", "surface", "baked", "nested", "group_nodes"]


@pytest.mark.parametrize("route", COPY_ROUTES)
@pytest.mark.parametrize("kind", ["ndarray", "dataframe"])
@pytest.mark.parametrize("what", OBJECTS + [f"wf_{o}" for o in OBJECTS])
def test_a_copy_of_any_object_computes_what_the_original_does(what, kind, route):
    """Nodes, groups at any depth and workflows holding them: an array or a
    DataFrame survives every route."""
    copy_ = COPY_ROUTES[route](_object(what, kind))
    assert same_value(_echoed(what, copy_.run()), make_value(kind))


@pytest.mark.parametrize("route", COPY_ROUTES)
@pytest.mark.parametrize("kind", ["ndarray", "object", "primitive"])
def test_a_group_port_fed_from_outside_arrives_with_the_upstream_value(kind, route):
    """The sweep-template case: the group's input comes from a node outside it,
    and a copy of the group alone still runs with that node's output."""
    wf = Workflow("w")
    wf.src = Echo(value=make_value(kind))
    wf.g = EchoGroup(value=wf.src)
    wf.run()
    assert same_value(COPY_ROUTES[route](wf.g).run(), make_value(kind))


@pytest.mark.parametrize("route", ["pickle", "cloudpickle"])
class TestAnUnpicklableValueFailsWhereTheCopyIsMade:
    """A copy sent to a worker raises, naming node and port, rather than carry
    the value as ``None``.  (An in-process deepcopy is not a transport.)"""

    def test_in_a_group_surface_port(self, route):
        group = EchoGroup()
        group.label = "G"
        group.inputs["value"].value = threading.Lock()
        with pytest.raises(TypeError, match=r"'G'.*'value'"):
            COPY_ROUTES[route](group)

    def test_in_a_node_of_a_graph(self, route):
        graph = Graph()
        node = Echo()
        node.label = "N"
        node.inputs["value"].value = threading.Lock()
        graph.add_node(node)
        with pytest.raises(TypeError, match=r"'N'.*'value'"):
            COPY_ROUTES[route](graph)

    def test_in_a_node_of_a_group(self, route):
        group = _group("nested", "primitive")
        group.subgraph.nodes["inner"].subgraph.nodes["echo"].inputs[
            "value"
        ].value = threading.Lock()
        with pytest.raises(TypeError, match=r"'echo'.*'value'"):
            COPY_ROUTES[route](group)


class Handle:
    """A stand-in for a live resource: picklable only by accident, never wanted."""


@pytest.mark.parametrize("port", ["store", "executor"])
class TestRunContextPortValuesStayHome:
    """A copy sent to a worker leaves the values of ``store`` and ``executor``
    behind (a live executor cannot be pickled, and a worker must not resubmit);
    a copy that stays in process keeps them."""

    @staticmethod
    def _held(port, how):
        group = _group(how, "primitive")
        group.inputs.add(port, None, None, Handle())
        return group

    @pytest.mark.parametrize("how", ["surface", "nested"])
    @pytest.mark.parametrize("route", ["pickle", "cloudpickle"])
    def test_they_do_not_travel_to_a_worker(self, port, route, how):
        restored = COPY_ROUTES[route](self._held(port, how))
        assert restored.inputs[port].value is None
        assert not restored.inputs[port].ready
        assert restored.run() == 3  # and the copy still runs

    @pytest.mark.parametrize("how", ["surface", "nested"])
    @pytest.mark.parametrize("route", ["deepcopy", "copy"])
    def test_in_process_copies_keep_them(self, port, route, how):
        group = self._held(port, how)
        restored = group.copy() if route == "copy" else copy.deepcopy(group)
        assert isinstance(restored.inputs[port].value, Handle)


@pytest.mark.parametrize("route", COPY_ROUTES)
def test_debug_travels_to_a_worker(route):
    group = EchoGroup()
    group.inputs.add("debug", bool, False, True)
    assert COPY_ROUTES[route](group).inputs["debug"].value is True


class TestGroupNodeCopy:
    def test_a_copy_is_the_same_group_under_a_new_label(self):
        """It keeps the factory metadata and therefore the hash (``@group_node``
        is a factory; ``copy`` an instance method that never goes back to it)."""
        group = AddGroup(x=1.0, y=2.0)
        copy_ = group.copy("other")
        assert copy_.label == "other"
        assert all(n.parent == "other" for n in copy_.subgraph.nodes.values())
        assert copy_._module_path == group._module_path
        assert copy_._factory_name == group._factory_name
        assert copy_.run() == group.run()

    @pytest.mark.parametrize("how", ["copy", "deepcopy"])
    def test_an_in_process_copy_is_independent(self, how):
        group = EchoGroup()
        group.inputs["value"].value = [1, 2]
        copy_ = group.copy() if how == "copy" else copy.deepcopy(group)
        copy_.inputs["value"].value.append(3)
        assert group.inputs["value"].value == [1, 2]

    @pytest.mark.parametrize("how", ["baked", "nested"])
    def test_a_deepcopy_does_not_share_values_at_depth(self, how):
        group = _group(how, "list")
        nodes = copy.deepcopy(group).subgraph.nodes
        port = (nodes["echo"] if how == "baked" else nodes["inner"]).inputs["value"]
        port.value.append(99)
        assert group.run() == [1, 2, 3]


@pytest.mark.parametrize("route", [*COPY_ROUTES, "copy"])
@pytest.mark.parametrize("how", ["surface", "baked", "nested", "group_nodes"])
def test_a_copy_of_a_group_hashes_like_the_original(how, route):
    """The cache key of a group run on an executor is its hash: factory
    metadata and module path survive every kind of copy."""
    group = _group(how, "primitive")
    copy_ = group.copy() if route == "copy" else COPY_ROUTES[route](group)
    assert get_hash(copy_) == get_hash(group)


@pytest.mark.parametrize("route", COPY_ROUTES)
class TestAWorkflowKeepsOneObjectPerNode:
    """After a copy, ``wf.<label>`` is the graph's node: an input set through the
    attribute is seen by the next run, and the original is unchanged."""

    def _wf(self):
        wf = Workflow("w")
        wf.a = Add(x=1.0, y=2.0)
        return wf

    def test_the_attribute_is_the_graphs_node(self, route):
        restored = COPY_ROUTES[route](self._wf())
        assert restored.a is restored.graph.nodes["a"]

    def test_an_input_set_through_the_attribute_is_run(self, route):
        wf = self._wf()
        restored = COPY_ROUTES[route](wf)
        restored.a.inputs["x"].value = 10.0
        assert restored.run()["a"]["result"] == 12.0
        assert wf.run()["a"]["result"] == 3.0

    def test_a_group_in_it_keeps_its_values(self, route):
        wf = Workflow("w")
        wf.g = _group("surface", "ndarray")
        restored = COPY_ROUTES[route](wf)
        assert restored.g is restored.graph.nodes["g"]
        assert same_value(restored.run()["g"]["echoed"], make_value("ndarray"))


@pytest.mark.slow
@pytest.mark.parametrize("how", ["surface", "baked", "nested"])
@pytest.mark.parametrize("kind", ["ndarray", "object"])
def test_a_group_run_on_an_executorlib_executor_sees_its_inputs(
    how, kind, tmp_path, monkeypatch
):
    """``GroupNode.execute`` ships its subgraph to a real executorlib executor
    (a separate worker process) and gets the outputs back."""
    from executorlib import SingleNodeExecutor

    # The worker is a fresh interpreter: it must find the aiflow under test and
    # import the fixtures by name.
    paths = [
        str(Path(aiflow.__file__).parent.parent),
        str(Path(fixtures_nodes.__file__).parent.parent),
        os.environ.get("PYTHONPATH", ""),
    ]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
    with SingleNodeExecutor(cache_directory=str(tmp_path)) as executor:
        group = _group(how, kind)
        group.inputs.add("executor", None, None, executor)
        result = group.run()
    assert same_value(result, make_value(kind))


class TestACopyOfAGraphKeepsItsWiringAndOutputs:
    """Edges between nodes are re-wired on the receiving side, and the ready
    outputs of every node (``None`` included) keep their values."""

    @staticmethod
    def _graph():
        wf = Workflow("w")
        wf.a = Echo(value=make_value("ndarray"))
        wf.b = Echo(value=wf.a)
        wf.c = Echo(value=None)
        return wf.graph

    @pytest.mark.parametrize("route", COPY_ROUTES)
    @pytest.mark.parametrize("ran", [False, True])
    def test_it_runs_like_the_original(self, route, ran):
        graph = self._graph()
        if ran:
            graph.run()
        restored = COPY_ROUTES[route](graph)
        assert restored.nodes["b"].inputs["value"].connected
        results = restored.run()
        assert same_value(results["b"]["echoed"], make_value("ndarray"))


@pytest.mark.parametrize("route", COPY_ROUTES)
def test_a_group_output_that_is_ready_with_none_stays_ready(route):
    """``ready`` and a value of ``None`` are independent: a computed ``None`` is
    not an unset output."""
    group = EchoGroup()
    group.run()
    restored = COPY_ROUTES[route](group)
    assert restored.outputs["echoed"].ready
    assert restored.outputs["echoed"].value is None


@pytest.mark.parametrize("route", COPY_ROUTES)
def test_an_edge_of_a_graph_reaches_its_own_node_when_a_group_reuses_the_label(route):
    """A node inside a group may carry the same label as one at the top level;
    the edges of the top level still wire the top-level nodes."""
    wf = Workflow("w")
    wf.echo = Echo(value=make_value("ndarray"))  # same label as the node in EchoGroup
    wf.g = EchoGroup(value="from-group")
    wf.out = Echo(value=wf.echo)
    restored = COPY_ROUTES[route](wf.graph)
    wired = restored.nodes["out"].inputs["value"]._value
    assert wired is restored.nodes["echo"].outputs["echoed"]
    results = restored.run()
    assert same_value(results["out"]["echoed"], make_value("ndarray"))
    assert results["g"]["echoed"] == "from-group"


def test_copying_a_group_whose_node_cannot_rebuild_its_ports_fails_loudly():
    """A node class with ports built in __init__ and no __reduce__ loses them in a
    copy; ``GroupNode.copy`` says so instead of returning a corrupt group."""
    from aiflow.core.node import Node

    class Plain(Node):
        def __init__(self, label=""):
            super().__init__(label)
            self.inputs.add("x", float, 0.0)

    graph = Graph()
    node = Plain("p")
    graph.add_node(node)
    group = GroupNode("G", graph)
    with pytest.raises(RuntimeError, match="lost ports"):
        group.copy()


# =========================================================================== #
#  A value that equals a port's default is not the default                    #
# =========================================================================== #

# Each case: node factory, input name, a value that compares equal to the port's
# default (or is the default itself, or another value: the controls) and is not.
EQUAL_TO_THE_DEFAULT = {
    "default": (ZeroDefault, "x", 0),
    "other": (ZeroDefault, "x", 5),
    "bool": (ZeroDefault, "x", False),
    "float": (ZeroDefault, "x", 0.0),
    "negative_zero": (FloatZeroDefault, "x", -0.0),
    "np_int": (ZeroDefault, "x", np.int64(0)),
    "np_float": (ZeroDefault, "x", np.float64(0.0)),
    "size1_array": (ZeroDefault, "x", np.array([0])),
    "list_of_bool": (ContainerDefaults, "items", [False]),
    "list_of_float": (ContainerDefaults, "items", [0.0]),
    "dict_of_bool": (ContainerDefaults, "mapping", {"a": True}),
    "dict_of_float": (ContainerDefaults, "mapping", {"a": 1.0}),
    "nested_list_of_bool": (ContainerDefaults, "nested", [[False]]),
    "tuple_holding_dict_of_float": (ContainerDefaults, "pair", ({"a": 1.0},)),
    # ``==`` against the default raises for this one: it differs, and must copy.
    "multi_element_array": (ZeroDefault, "x", np.array([0, 1])),
}


def _identical(a, b) -> bool:
    """The same value of the same type, down to the sign of a zero."""
    return type(a) is type(b) and repr(a) == repr(b)


@pytest.mark.parametrize("route", COPY_ROUTES)
@pytest.mark.parametrize("case", EQUAL_TO_THE_DEFAULT)
def test_a_copy_keeps_a_value_that_equals_the_default(case, route):
    """Only a value that *is* the default is rebuilt from the default: a copy
    carries ``False``, ``0.0``, ``-0.0``, numpy values and containers of them
    as they are, and so keeps the node's hash (the cache key)."""
    from aiflow.core import get_hash

    factory, name, value = EQUAL_TO_THE_DEFAULT[case]
    node = factory()
    node.inputs[name].value = value
    restored = COPY_ROUTES[route](node)
    assert _identical(restored.inputs[name].value, value)
    assert get_hash(restored) == get_hash(node)
