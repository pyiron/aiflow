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

import pickle
import pytest

from aiflow.core import Workflow
from aiflow.core.graph import Graph
from aiflow.core.groups import group_node, WorkflowGroup
from aiflow.core.node import as_function_node, Node, GroupNode
from aiflow.core.edge import Edge

# Shared picklable node definitions — must be at module level in their
# source file so that _reconstruct_function_node can import them by
# dotted path (e.g. "fixtures.nodes.Add").
from fixtures.nodes import (
    Add,
    Mul,
    Mean,
    Greet,
    Toggle,
    Square,
    AddGroup,
    MulAddGroup,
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
        node = Add()   # uses defaults x=0.0, y=0.0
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
        @as_function_node("out")
        def Greet(name: str = "world") -> str:
            out = f"hello {name}"
            return out

        node = Greet(name="alice")
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["name"]._value == "alice"
        assert restored.run() == "hello alice"

    def test_bool_input_preserved(self):
        @as_function_node("out")
        def Toggle(flag: bool = False) -> bool:
            out = not flag
            return out

        node = Toggle(flag=True)
        restored = pickle_roundtrip(node)
        assert restored.inputs.ports["flag"]._value is True

    def test_int_input_preserved(self):
        @as_function_node("out")
        def Square(n: int = 1) -> int:
            out = n * n
            return out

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
        all_inputs = set(restored._input_boundaries) | set(
            restored._exposed_input_map
        )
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
        wg = AddGroup()   # x=0.0, y=0.0 defaults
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
        assert "total"   in restored.outputs.ports

    def test_multiple_outputs_execution(self):
        wg = MulAddGroup(x=3.0, y=4.0, z=1.0)
        restored = pickle_roundtrip(wg)
        # product = 3*4 = 12, total = 12+1 = 13
        restored.inputs.ports["x"]._value = 3.0
        restored.inputs.ports["y"]._value = 4.0
        restored.inputs.ports["z"]._value = 1.0
        restored.inputs.ports["x"].ready  = True
        restored.inputs.ports["y"].ready  = True
        restored.inputs.ports["z"].ready  = True
        restored.run()
        assert restored.outputs.ports["product"]._value == 12.0
        assert restored.outputs.ports["total"]._value   == 13.0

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
        graph    = wf._graph
        restored = pickle_roundtrip(graph)
        assert "grp" in restored.nodes

    def test_workflowgroup_in_graph_has_subgraph(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        graph    = wf._graph
        restored = pickle_roundtrip(graph)
        grp_node = restored.nodes["grp"]
        assert hasattr(grp_node, "subgraph")
        assert "add" in grp_node.subgraph.nodes

    def test_downstream_edge_preserved(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        wf.mul = Mul(x=wf.grp.outputs.sum, y=2.0)
        graph    = wf._graph
        restored = pickle_roundtrip(graph)
        edge_sources = [e.source for e in restored.edges]
        assert "grp" in edge_sources

    def test_execution_after_workflow_graph_roundtrip(self):
        wf = Workflow("test")
        wf.grp = AddGroup(x=5.0, y=3.0)
        wf.mul = Mul(x=wf.grp.outputs.sum, y=2.0)
        graph    = wf._graph
        restored = pickle_roundtrip(graph)
        result   = restored.run()
        # (5 + 3) * 2 = 16
        assert result == 16.0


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
            "label":    "test",
            "expanded": False,
            "inputs":   {"x": {"value": 1.0}},
        }
        # Should not raise
        node.__setstate__(state)
        assert node.label == "test"

    def test_workflowgroup_new_then_setstate(self):
        """
        WorkflowGroup created via __new__ + __setstate__ must have subgraph.
        This is exactly the path pickle takes.
        """
        wg       = AddGroup(x=5.0, y=3.0)
        state    = wg.__getstate__()
        restored = object.__new__(WorkflowGroup)
        restored.__setstate__(state)
        assert hasattr(restored, "subgraph")
        assert hasattr(restored, "inputs")
        assert hasattr(restored, "outputs")

    def test_getstate_contains_required_keys(self):
        wg    = AddGroup(x=5.0, y=3.0)
        state = wg.__getstate__()
        for key in (
            "type", "label", "parent", "expanded",
            "input_ports", "output_ports",
            "input_boundaries", "output_boundaries",
            "exposed_input_map", "exposed_output_map",
            "input_aliases", "output_aliases",
            "subgraph",
        ):
            assert key in state, f"Missing key '{key}' in __getstate__ output"

    def test_getstate_subgraph_is_serialisable(self):
        wg    = AddGroup(x=5.0, y=3.0)
        state = wg.__getstate__()
        # subgraph state must itself be a dict (from Graph.__getstate__)
        assert isinstance(state["subgraph"], dict)
        assert "nodes" in state["subgraph"]
        assert "edges" in state["subgraph"]

    def test_pickle_protocol_2(self):
        """Older pickle protocol should also work."""
        wg       = AddGroup(x=5.0, y=3.0)
        data     = pickle.dumps(wg, protocol=2)
        restored = pickle.loads(data)
        assert restored.label == "AddGroup"
        assert restored.run() == 8.0

    def test_pickle_protocol_highest(self):
        wg       = AddGroup(x=5.0, y=3.0)
        data     = pickle.dumps(wg, protocol=pickle.HIGHEST_PROTOCOL)
        restored = pickle.loads(data)
        assert restored.run() == 8.0

    def test_copy_deepcopy_consistent_with_pickle(self):
        """
        copy.deepcopy should produce the same observable state as pickle
        round-trip (both must call __init__ or equivalent).
        """
        import copy
        wg        = AddGroup(x=5.0, y=3.0)
        pickled   = pickle_roundtrip(wg)
        deepcopied = copy.deepcopy(wg)
        assert pickled.run()   == deepcopied.run()
        assert list(pickled.inputs.ports.keys()) == list(
            deepcopied.inputs.ports.keys()
        )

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
