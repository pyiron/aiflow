"""
tests/unit/core/test_portlist_groups.py
───────────────────────────────────────
``PortList`` boundary support on :class:`GroupNode`.

A ``PortList`` parameter of a ``@group_node`` factory becomes a hidden surface
declaration whose child ports mirror the inner node's dynamic ports.  The
surface list is an independent *copy* of the inner one — sharing it would make
an add/remove on either side silently corrupt the other — kept in step by
``GroupNode._sync_port_list_boundary``.

Covers:
- surface port layout and per-instance isolation of the inner class default
- label overrides and deferred child-value kwargs on the factory call
- ``Graph`` add / rename / remove mirroring onto the inner node
- copy, pickle, JSON and decorator-style code-generation round trips
"""

from __future__ import annotations

import json
import pickle

import pytest

from aiflow.core import Workflow
from aiflow.core.graph import Graph
from aiflow.core.ports import get_port_list, is_port_list_port
from fixtures.nodes import CombineGroup, JoinValues


def _surface(group):
    return list(group.inputs.ports)


def _visible(group):
    return [n for n, p in group.inputs.ports.items() if not is_port_list_port(p)]


def _inner(group):
    return list(group.subgraph.nodes["combine"].inputs.ports)


def _inner_labels(group):
    inner = group.subgraph.nodes["combine"]
    return list(get_port_list(inner.inputs.ports["items"]).labels)


@pytest.fixture
def wf():
    """A workflow holding one ``CombineGroup`` with both children valued."""
    w = Workflow("wf")
    w.g = CombineGroup(inputs_list=["a", "b"], a=1, b=2)
    return w


# ═══════════════════════════════════════════════════════════════════════
#  Construction
# ═══════════════════════════════════════════════════════════════════════


def test_a_group_of_graph_nodes_exposes_the_dynamic_ports_only():
    """As ordinary inputs; the declaration stays on the node inside."""
    w = Workflow("wf")
    w.j = JoinValues(items={"c": 1, "d": 2})
    group = w.graph.group_nodes(["j"], group_name="G", expose_all_inputs=True)
    assert {"c", "d"} <= set(_visible(group))
    assert _visible(group) == _surface(group)


class TestGroupPortListConstruction:
    def test_declaration_is_hidden_and_children_are_visible(self):
        w = Workflow("w")
        w.g = CombineGroup()
        assert _surface(w.g) == ["inputs_list", "a", "b"]
        assert _visible(w.g) == ["a", "b"]

    def test_children_point_back_at_the_surface_declaration(self):
        w = Workflow("w")
        w.g = CombineGroup()
        parents = {n: p._portlist_parent for n, p in w.g.inputs.ports.items()}
        assert parents == {"inputs_list": None, "a": "inputs_list", "b": "inputs_list"}

    def test_inner_node_gets_the_same_dynamic_ports(self):
        w = Workflow("w")
        w.g = CombineGroup()
        assert _inner(w.g) == ["items", "a", "b"]

    def test_surface_and_inner_lists_are_not_the_same_object(self):
        w = Workflow("w")
        w.g = CombineGroup()
        surface = get_port_list(w.g.inputs.ports["inputs_list"])
        assert surface is not get_port_list(
            w.g.subgraph.nodes["combine"].inputs.ports["items"]
        )

    def test_labels_can_be_overridden_on_the_factory_call(self):
        w = Workflow("w")
        w.g = CombineGroup(inputs_list=["p", "q", "r"])
        assert _visible(w.g) == ["p", "q", "r"]
        assert _inner_labels(w.g) == ["p", "q", "r"]

    def test_the_inner_class_declaration_is_left_alone(self):
        w = Workflow("w")
        w.g = CombineGroup(inputs_list=["p", "q", "r"])
        fresh = JoinValues()
        assert list(fresh.inputs.ports) == ["items", "a", "b"]

    def test_child_values_can_be_passed_as_kwargs(self):
        w = Workflow("w")
        w.g = CombineGroup(inputs_list=["x", "y"], x=1, y=2)
        assert _surface(w.g) == ["inputs_list", "x", "y"]
        assert w.run()["g"]["result"] == ["x=1", "y=2"]

    def test_an_unknown_kwarg_still_raises(self):
        with pytest.raises(ValueError, match="Unknown input alias"):
            w = Workflow("w")
            w.g = CombineGroup(inputs_list=["x"], nope=1)

    def test_factory_inputs_record_the_labels_not_the_declaration(self):
        w = Workflow("w")
        w.g = CombineGroup(inputs_list=["x", "y"], x=1, y=2)
        assert w.g._factory_inputs["inputs_list"] == ["x", "y"]

    def test_two_groups_do_not_share_ports(self):
        w = Workflow("w")
        w.g1 = CombineGroup(inputs_list=["a", "b"])
        w.g2 = CombineGroup(inputs_list=["m", "n", "o"])
        assert _visible(w.g1) == ["a", "b"]
        assert _visible(w.g2) == ["m", "n", "o"]


# ═══════════════════════════════════════════════════════════════════════
#  Graph-level mutation, mirrored onto the inner node
# ═══════════════════════════════════════════════════════════════════════


class TestGroupPortListMutation:
    def test_add_creates_the_port_on_both_sides(self, wf):
        added = wf._graph.add_port_list_port("g", "inputs_list")
        assert added == "inputs_list_1"
        assert _surface(wf.g) == ["inputs_list", "a", "b", "inputs_list_1"]
        assert _inner(wf.g) == ["items", "a", "b", "inputs_list_1"]
        assert _inner_labels(wf.g) == ["a", "b", "inputs_list_1"]

    def test_an_added_port_reaches_the_function_body(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 9
        assert wf.run()["g"]["result"] == ["a=1", "b=2", "inputs_list_1=9"]

    def test_rename_rewrites_both_sides(self, wf):
        wf._graph.rename_port("g", "a", "alpha")
        assert _visible(wf.g) == ["alpha", "b"]
        assert _inner(wf.g) == ["items", "alpha", "b"]
        assert _inner_labels(wf.g) == ["alpha", "b"]

    def test_rename_keeps_the_value(self, wf):
        wf._graph.rename_port("g", "a", "alpha")
        assert wf.g.inputs["alpha"].value == 1
        assert wf.run()["g"]["result"] == ["alpha=1", "b=2"]

    def test_rename_preserves_position(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        wf._graph.rename_port("g", "b", "beta")
        assert _visible(wf.g) == ["a", "beta", "inputs_list_1"]

    def test_remove_drops_the_port_on_both_sides(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        wf._graph.remove_port_list_port("g", "inputs_list_1")
        assert _surface(wf.g) == ["inputs_list", "a", "b"]
        assert _inner(wf.g) == ["items", "a", "b"]
        assert _inner_labels(wf.g) == ["a", "b"]

    def test_remove_drops_the_boundary_records(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        wf._graph.remove_port_list_port("g", "inputs_list_1")
        assert "inputs_list_1" not in wf.g._exposed_input_map
        assert "inputs_list_1" not in wf.g._input_boundaries

    def test_running_does_not_make_the_two_lists_share_state(self, wf):
        # _sync_exposed_inputs forwards surface values inwards; forwarding the
        # declaration would alias the labels list and break the next mutation.
        wf.run()
        wf._graph.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 3
        assert wf.run()["g"]["result"] == ["a=1", "b=2", "inputs_list_1=3"]
        wf._graph.remove_port_list_port("g", "inputs_list_1")
        assert wf.run()["g"]["result"] == ["a=1", "b=2"]

    def test_a_full_add_rename_remove_cycle_stays_consistent(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 9
        g.rename_port("g", "a", "alpha")
        assert wf.run()["g"]["result"] == ["alpha=1", "b=2", "inputs_list_1=9"]
        g.remove_port_list_port("g", "inputs_list_1")
        assert wf.run()["g"]["result"] == ["alpha=1", "b=2"]
        assert _surface(wf.g) == ["inputs_list", "alpha", "b"]
        assert _inner(wf.g) == ["items", "alpha", "b"]


# ═══════════════════════════════════════════════════════════════════════
#  Persistence
# ═══════════════════════════════════════════════════════════════════════


class TestGroupPortListPersistence:
    def test_copy_keeps_the_dynamic_ports(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        clone = wf.g.copy()
        assert _surface(clone) == ["inputs_list", "a", "b", "inputs_list_1"]

    def test_pickle_round_trip(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        wf._graph.rename_port("g", "a", "alpha")
        restored = pickle.loads(pickle.dumps(wf.g))
        assert _surface(restored) == ["inputs_list", "alpha", "b", "inputs_list_1"]
        assert restored.inputs["alpha"].value == 1

    def test_json_state_round_trip(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 9
        g.rename_port("g", "a", "alpha")

        restored = Graph.from_dict(json.loads(json.dumps(g.to_dict())))
        node = restored.nodes["g"]
        assert _surface(node) == ["inputs_list", "alpha", "b", "inputs_list_1"]
        assert _inner(node) == ["items", "alpha", "b", "inputs_list_1"]
        assert restored.run()["g"]["result"] == ["alpha=1", "b=2", "inputs_list_1=9"]

    def test_json_round_trip_drops_a_removed_port(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        g.remove_port_list_port("g", "inputs_list_1")

        restored = Graph.from_dict(json.loads(json.dumps(g.to_dict())))
        assert _surface(restored.nodes["g"]) == ["inputs_list", "a", "b"]

    def test_a_printed_group_keeps_renamed_and_added_port_list_ports(self, wf):
        # As if notebook-defined, so the group is written out rather than imported.
        wf.g._factory_module = "__main__"
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 9
        g.rename_port("g", "a", "alpha")
        expected = wf.run()

        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        code = graph_to_workflow_code(g)

        namespace: dict = {}
        exec(code, namespace)
        rebuilt = namespace["wf"]
        assert _visible(rebuilt.g) == ["alpha", "b", "inputs_list_1"]
        assert rebuilt.run() == expected


# ═══════════════════════════════════════════════════════════════════════
#  Expanding and collapsing
# ═══════════════════════════════════════════════════════════════════════


class TestExpandAndCollapse:
    def test_collapsing_keeps_the_dynamic_ports(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        wf.g.inputs["inputs_list_1"].value = 9
        g.expand("g")
        g.collapse("g")
        assert _surface(g.nodes["g"]) == ["inputs_list", "a", "b", "inputs_list_1"]
        assert g.run()["g"]["result"] == ["a=1", "b=2", "inputs_list_1=9"]
