"""
tests/unit/core/test_portlist.py
────────────────────────────────
Tests for variable-arity input ports declared with ``PortList``.

A ``PortList`` parameter becomes a *hidden* parent port carrying the child
labels; the labels themselves become the visible input ports.  Inside the
function body the parameter arrives as an ordered ``dict[label -> value]``.

Covers:
- the ``PortList`` value object (copy, equality, next_label, to/from_dict)
- ``PortCollection`` mutation primitives and in-place child ordering
- port creation from a signature, including the mixed-signature canonical case
- per-instance isolation of the shared signature default
- execution semantics (ordered dict, no kwarg splatting, readiness)
- name-collision rejection
- pickle and Graph round-trips
"""

from __future__ import annotations

import json
import pickle

import pytest

from core import PortList, Workflow
from core.graph import Graph
from core.node import Node, as_function_node
from core.ports import PortCollection, NotData, get_port_list, is_port_list_port

from fixtures.nodes import Combine, JoinValues, TwoPortLists


# ═══════════════════════════════════════════════════════════════════════
#  The PortList value object
# ═══════════════════════════════════════════════════════════════════════


class TestPortListObject:
    def test_copy_is_independent(self):
        original = PortList(["a", "b"])
        clone = original.copy()

        clone.labels.append("c")

        assert original.labels == ["a", "b"]
        assert clone.labels == ["a", "b", "c"]

    def test_copy_preserves_metadata(self):
        original = PortList(["a"], item_type=int, prefix="item", required=False)
        clone = original.copy()

        assert clone.item_type is int
        assert clone.prefix == "item"
        assert clone.required is False

    def test_equality_compares_labels_and_metadata(self):
        assert PortList(["a", "b"]) == PortList(["a", "b"])
        assert PortList(["a", "b"]) != PortList(["a", "c"])
        assert PortList(["a"], item_type=int) != PortList(["a"], item_type=str)
        assert PortList(["a"]) != "not a portlist"

    def test_next_label_skips_the_whole_taken_set(self):
        pl = PortList(["items_1"])

        # items_1 is taken by the portlist itself, items_2 by an unrelated
        # static port — the first free index is 3.
        assert pl.next_label({"items_1", "items_2"}, "items") == "items_3"

    def test_next_label_uses_prefix_when_given(self):
        pl = PortList([], prefix="operand")
        assert pl.next_label(set(), "items") == "operand_1"

    def test_next_label_reuses_a_gap(self):
        # Removing a middle port and adding again returns the freed label.
        pl = PortList(["items_1", "items_3"])
        assert pl.next_label({"items_1", "items_3"}, "items") == "items_2"

    def test_dict_roundtrip_with_builtin_item_type(self):
        pl = PortList(["a", "b"], item_type=int, prefix="p", required=False)
        restored = PortList.from_dict(pl.to_dict())

        assert restored == pl
        assert restored.item_type is int

    def test_dict_roundtrip_with_non_builtin_item_type(self):
        pl = PortList(["a"], item_type=Graph)
        restored = PortList.from_dict(pl.to_dict())

        assert restored.item_type is Graph

    def test_dict_roundtrip_without_item_type(self):
        pl = PortList(["a", "b"])
        restored = PortList.from_dict(pl.to_dict())

        assert restored.item_type is None
        assert restored.labels == ["a", "b"]

    def test_container_protocol(self):
        pl = PortList(["a", "b"])

        assert len(pl) == 2
        assert list(pl) == ["a", "b"]
        assert "a" in pl
        assert "z" not in pl

    def test_is_unhashable(self):
        # Mutable labels list — hashing would be a footgun.
        with pytest.raises(TypeError):
            hash(PortList(["a"]))


# ═══════════════════════════════════════════════════════════════════════
#  PortCollection mutation primitives
# ═══════════════════════════════════════════════════════════════════════


def _collection_with_portlist(labels=("a", "b")) -> PortCollection:
    """A bare PortCollection holding ``items`` (a PortList) then ``sep``."""
    node = Node("n")
    inputs = node.inputs
    inputs.add("items", port_type=PortList, default=PortList(list(labels)),
               has_explicit_default=True)
    inputs.ports["items"]._value = PortList(list(labels))
    inputs.set_port_list("items", list(labels))
    inputs.add("sep", default=",", has_explicit_default=True)
    inputs._reorder_port_list("items")
    return inputs


class TestPortCollectionPrimitives:
    def test_children_sit_between_parent_and_later_ports(self):
        inputs = _collection_with_portlist()
        assert list(inputs.ports) == ["items", "a", "b", "sep"]

    def test_set_port_list_is_idempotent(self):
        inputs = _collection_with_portlist()
        before = list(inputs.ports)

        inputs.set_port_list("items", ["a", "b"])

        assert list(inputs.ports) == before

    def test_set_port_list_adds_and_drops(self):
        inputs = _collection_with_portlist()

        inputs.set_port_list("items", ["b", "c"])

        assert list(inputs.ports) == ["items", "b", "c", "sep"]
        assert get_port_list(inputs.ports["items"]).labels == ["b", "c"]

    def test_add_port_list_port_lands_before_later_static_ports(self):
        inputs = _collection_with_portlist()

        new_label = inputs.add_port_list_port("items")

        assert new_label == "items_1"
        assert list(inputs.ports) == ["items", "a", "b", "items_1", "sep"]

    def test_add_port_list_port_marks_the_back_pointer(self):
        inputs = _collection_with_portlist()
        label = inputs.add_port_list_port("items")

        assert inputs.ports[label]._portlist_parent == "items"
        assert inputs.ports["sep"]._portlist_parent is None

    def test_added_required_child_is_not_ready(self):
        inputs = _collection_with_portlist()
        label = inputs.add_port_list_port("items")

        assert inputs.ports[label]._value is NotData
        assert inputs.ports[label].ready is False

    def test_remove_port_list_port(self):
        inputs = _collection_with_portlist()

        inputs.remove_port_list_port("items", "a")

        assert list(inputs.ports) == ["items", "b", "sep"]
        assert get_port_list(inputs.ports["items"]).labels == ["b"]

    def test_rename_preserves_position(self):
        inputs = _collection_with_portlist(("a", "b", "c"))

        inputs.rename_port_list_port("items", "b", "middle")

        assert list(inputs.ports) == ["items", "a", "middle", "c", "sep"]
        assert get_port_list(inputs.ports["items"]).labels == ["a", "middle", "c"]

    def test_rename_carries_the_value_over(self):
        inputs = _collection_with_portlist()
        inputs.ports["a"].value = 42

        inputs.rename_port_list_port("items", "a", "alpha")

        assert inputs.ports["alpha"].value == 42

    @pytest.mark.parametrize("bad", ["sep", "items", "store", "executor", "debug"])
    def test_add_rejects_taken_names(self, bad):
        inputs = _collection_with_portlist()

        with pytest.raises(ValueError):
            inputs.add_port_list_port("items", bad)

    @pytest.mark.parametrize("shadowed", ["items", "keys", "values", "add", "ports",
                                          "node", "label"])
    def test_add_rejects_names_that_shadow_portcollection_members(self, shadowed):
        # PortCollection.__getattr__ only fires when normal attribute lookup
        # fails, so a port called "keys" would be unreachable as inputs.keys.
        inputs = _collection_with_portlist()

        with pytest.raises(ValueError):
            inputs.add_port_list_port("items", shadowed)

    def test_rename_rejects_a_taken_name(self):
        inputs = _collection_with_portlist()

        with pytest.raises(ValueError):
            inputs.rename_port_list_port("items", "a", "sep")


# ═══════════════════════════════════════════════════════════════════════
#  Port creation from a signature
# ═══════════════════════════════════════════════════════════════════════


def _visible(node) -> list[str]:
    """Input labels the GUI shows — every port except PortList declarations."""
    return [n for n, p in node.inputs.ports.items() if not is_port_list_port(p)]


class TestSetupPorts:
    def test_declared_labels_become_visible_ports(self):
        node = Combine()

        assert _visible(node) == ["c", "a", "b", "d"]

    def test_parent_stays_a_real_port_next_to_its_children(self):
        # The declaration is a real Port so that everything iterating
        # inputs.ports keeps working; it is hidden at the GUI layer only.
        node = Combine()

        assert list(node.inputs.ports) == ["c", "inputs_list", "a", "b", "d"]
        assert is_port_list_port(node.inputs.ports["inputs_list"]) is True
        assert is_port_list_port(node.inputs.ports["a"]) is False

    def test_children_are_ordinary_unready_ports(self):
        node = Combine()

        assert node.inputs.ports["a"]._value is NotData
        assert node.inputs.ports["a"].ready is False

    def test_static_defaults_are_untouched(self):
        node = Combine()

        assert node.inputs.ports["d"].value == "test"
        assert node.inputs.ports["c"]._value is NotData

    def test_two_portlists_stay_contiguous(self):
        node = TwoPortLists()

        labels = list(node.inputs.ports)
        # left group, then right group, each next to its declaration point.
        assert labels.index("l1") < labels.index("l2") < labels.index("r1")
        assert labels.index("r1") < labels.index("r2")


class TestMutableDefaultIsolation:
    """The single most likely regression: signature defaults are shared."""

    def test_two_instances_do_not_share_the_portlist(self):
        n1, n2 = Combine(), Combine()

        assert get_port_list(n1.inputs.ports["inputs_list"]) is not get_port_list(
            n2.inputs.ports["inputs_list"]
        )

    def test_adding_a_port_does_not_leak_to_a_sibling(self):
        n1, n2 = Combine(), Combine()

        n1.inputs.add_port_list_port("inputs_list")

        assert _visible(n2) == ["c", "a", "b", "d"]

    def test_adding_a_port_does_not_leak_to_a_later_instance(self):
        n1 = Combine()
        n1.inputs.add_port_list_port("inputs_list")

        n2 = Combine()

        assert _visible(n2) == ["c", "a", "b", "d"]


class TestCanonicalExample:
    """The mixed signature ``Combine(c, inputs_list=PortList([...]), d=...)``."""

    def test_plus_button_inserts_in_place_not_at_the_end(self):
        node = Combine()

        node.inputs.add_port_list_port("inputs_list")

        assert _visible(node) == ["c", "a", "b", "inputs_list_1", "d"]

    def test_positional_construction(self):
        node = Combine("x", ["a", "b", "c2"], "test2")

        assert node.inputs.ports["c"].value == "x"
        assert node.inputs.ports["d"].value == "test2"
        assert _visible(node) == ["c", "a", "b", "c2", "d"]

    def test_labels_kwarg_replaces_the_declaration(self):
        node = Combine(inputs_list=["x", "y", "z"])

        assert _visible(node) == ["c", "x", "y", "z", "d"]

    def test_dict_kwarg_sets_labels_and_values(self):
        node = Combine(inputs_list={"x": 1, "y": 2})

        assert _visible(node) == ["c", "x", "y", "d"]
        assert node.inputs.ports["x"].value == 1
        assert node.inputs.ports["y"].value == 2

    def test_portlist_kwarg_replaces_the_whole_declaration(self):
        node = Combine(inputs_list=PortList(["p", "q"], required=False))

        assert _visible(node) == ["c", "p", "q", "d"]
        assert node.inputs.ports["p"].ready is True

    def test_child_kwargs_assign_values(self):
        node = Combine(a=1, b=2)

        assert node.inputs.ports["a"].value == 1
        assert node.inputs.ports["b"].value == 2

    def test_declaration_and_child_kwargs_in_either_order(self):
        # Generated code emits all-keyword calls, so kwarg order must not
        # matter: the declaration is always applied before child values.
        forward = Combine(inputs_list=["x", "y"], x=1)
        backward = Combine(x=1, inputs_list=["x", "y"])

        assert forward.inputs.ports["x"].value == 1
        assert backward.inputs.ports["x"].value == 1

    def test_connecting_the_declaration_raises(self):
        wf = Workflow("wf")
        wf.src = JoinValues(items=["only"])

        with pytest.raises(ValueError, match="PortList"):
            Combine(inputs_list=wf.src)


class TestCollisionRejection:
    def test_declared_label_colliding_with_an_earlier_parameter(self):
        with pytest.raises(ValueError, match="c"):

            @as_function_node("result")
            def Bad(c: str, items: PortList = PortList(["c"])) -> list:
                return list(items.values())

            Bad()

    def test_declared_label_colliding_with_a_later_parameter(self):
        # Parameters are processed in signature order, so a collision with a
        # parameter that has not been seen yet must still be caught.
        with pytest.raises(ValueError, match="d"):

            @as_function_node("result")
            def Bad(items: PortList = PortList(["d"]), d: str = "x") -> list:
                return list(items.values())

            Bad()

    def test_renaming_onto_a_static_port_raises(self):
        node = Combine()

        with pytest.raises(ValueError):
            node.inputs.rename_port_list_port("inputs_list", "a", "d")


# ═══════════════════════════════════════════════════════════════════════
#  Execution
# ═══════════════════════════════════════════════════════════════════════


class TestExecution:
    def test_ordered_dict_reaches_the_body(self):
        node = JoinValues(items={"first": 1, "second": 2, "third": 3})

        assert node.run() == ["first=1", "second=2", "third=3"]

    def test_order_follows_labels_not_assignment_order(self):
        node = JoinValues(items=["a", "b", "c"])
        node.inputs.ports["c"].value = 3
        node.inputs.ports["a"].value = 1
        node.inputs.ports["b"].value = 2

        assert node.run() == ["a=1", "b=2", "c=3"]

    def test_children_are_not_splatted_as_kwargs(self):
        # If a child leaked into the kwargs splat, self.func would raise
        # TypeError: unexpected keyword argument.
        node = Combine(c="head", inputs_list={"a": 1, "b": 2})

        assert node.run() == [1, 2]

    def test_empty_portlist_yields_an_empty_dict(self):
        node = JoinValues(items=[])

        assert node.run() == []

    def test_unwired_required_child_raises(self):
        node = JoinValues(items=["a", "b"])
        node.inputs.ports["a"].value = 1
        # b left unset

        with pytest.raises(ValueError, match="'b' is not ready"):
            node.run()

    def test_optional_child_arrives_as_none(self):
        node = JoinValues(items=PortList(["a", "b"], required=False))
        node.inputs.ports["a"].value = 1

        assert node.run() == ["a=1", "b=None"]

    def test_added_port_participates(self):
        node = JoinValues(items=["a"])
        new_label = node.inputs.add_port_list_port("items")
        node.inputs.ports["a"].value = 1
        node.inputs.ports[new_label].value = 2

        assert node.run() == ["a=1", f"{new_label}=2"]

    def test_wired_upstream_value_flows_through(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 7})
        wf.down = Combine(c="head", inputs_list=["a"], a=wf.up)
        wf.run()

        assert wf.down.outputs.result.value == [["x=7"]]

    def test_static_and_dynamic_ports_coexist(self):
        node = Combine(c="head", inputs_list={"a": "A", "b": "B"}, d="tail")

        assert node.run() == ["A", "B"]


# ═══════════════════════════════════════════════════════════════════════
#  Graph-level operations
# ═══════════════════════════════════════════════════════════════════════


class TestGraphOperations:
    def test_edge_to_the_declaration_is_rejected(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a"])

        from core.edge import Edge

        with pytest.raises(ValueError, match="PortList declaration"):
            wf._graph.add_edge(
                Edge(source="up", sourceHandle="result",
                     target="down", targetHandle="items")
            )

    def test_remove_drops_port_edges_and_label(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a", "b"], a=wf.up)

        assert any(e.targetHandle == "a" for e in wf._graph.edges)

        wf._graph.remove_port_list_port("down", "a")

        assert "a" not in wf.down.inputs.ports
        assert not any(e.targetHandle == "a" for e in wf._graph.edges)
        assert get_port_list(wf.down.inputs.ports["items"]).labels == ["b"]

    def test_add_via_graph(self):
        wf = Workflow("wf")
        wf.down = JoinValues(items=["a"])

        label = wf._graph.add_port_list_port("down", "items")

        assert label in wf.down.inputs.ports
        assert get_port_list(wf.down.inputs.ports["items"]).labels == ["a", label]

    def test_rename_rewrites_the_edge_handle(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a", "b"], a=wf.up)

        wf._graph.rename_port("down", "a", "alpha")

        assert "alpha" in wf.down.inputs.ports
        assert "a" not in wf.down.inputs.ports
        handles = {e.targetHandle for e in wf._graph.edges}
        assert "alpha" in handles and "a" not in handles

    def test_rename_preserves_position(self):
        wf = Workflow("wf")
        wf.down = JoinValues(items=["a", "b", "c"])

        wf._graph.rename_port("down", "b", "middle")

        assert list(wf.down.inputs.ports) == ["items", "a", "middle", "c"]


# ═══════════════════════════════════════════════════════════════════════
#  Persistence
# ═══════════════════════════════════════════════════════════════════════


class TestPickle:
    def test_declared_only_roundtrip(self):
        node = JoinValues(items=["a", "b"])

        restored = pickle.loads(pickle.dumps(node))

        assert list(restored.inputs.ports) == ["items", "a", "b"]

    def test_added_port_survives(self):
        node = JoinValues(items=["a"])
        node.inputs.add_port_list_port("items")

        restored = pickle.loads(pickle.dumps(node))

        assert get_port_list(restored.inputs.ports["items"]).labels == ["a", "items_1"]

    def test_renamed_port_survives(self):
        node = JoinValues(items=["a", "b"])
        node.inputs.rename_port_list_port("items", "b", "beta")

        restored = pickle.loads(pickle.dumps(node))

        assert list(restored.inputs.ports) == ["items", "a", "beta"]

    def test_values_survive(self):
        node = JoinValues(items={"a": 1, "b": 2})

        restored = pickle.loads(pickle.dumps(node))

        assert restored.run() == ["a=1", "b=2"]

    def test_mixed_signature_roundtrip(self):
        node = Combine(c="head", inputs_list={"a": 1, "b": 2}, d="tail")

        restored = pickle.loads(pickle.dumps(node))

        assert _visible(restored) == ["c", "a", "b", "d"]
        assert restored.run() == [1, 2]


class TestGraphSerialisation:
    def _roundtrip(self, wf: Workflow) -> Graph:
        state = wf._graph.__getstate__()
        g = Graph.__new__(Graph)
        g.__setstate__(json.loads(json.dumps(state)))
        return g

    def test_labels_and_values_survive(self):
        wf = Workflow("wf")
        wf.down = JoinValues(items={"a": 1, "b": 2})

        g = self._roundtrip(wf)
        node = g.nodes["down"]

        assert list(node.inputs.ports) == ["items", "a", "b"]
        assert node.run() == ["a=1", "b=2"]

    def test_item_type_and_required_survive(self):
        wf = Workflow("wf")
        wf.down = JoinValues(items=PortList(["a"], item_type=int, required=False))

        g = self._roundtrip(wf)
        pl = get_port_list(g.nodes["down"].inputs.ports["items"])

        assert pl.item_type is int
        assert pl.required is False

    def test_edges_to_children_survive(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a", "b"], a=wf.up, b=2)

        g = self._roundtrip(wf)

        assert any(e.target == "down" and e.targetHandle == "a" for e in g.edges)

    def test_legacy_edge_targeting_the_declaration_is_migrated(self):
        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a"])
        state = json.loads(json.dumps(wf._graph.__getstate__()))

        # Simulate a legacy / hand-edited file wiring the declaration itself.
        state["edges"].append(
            {"source": "up", "sourceHandle": "result",
             "target": "down", "targetHandle": "items"}
        )

        g = Graph.__new__(Graph)
        with pytest.warns(UserWarning, match="PortList declaration"):
            g.__setstate__(state)

        handles = {e.targetHandle for e in g.edges if e.target == "down"}
        assert "items" not in handles
        assert handles  # redirected to a fresh child, not dropped

        from pyironflow.gui_utilities import validate_gui_consistency

        assert validate_gui_consistency(g) == []
