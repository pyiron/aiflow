"""
tests/unit/core/test_portlist_commands.py
─────────────────────────────────────────
Tests for the GUI commands that mutate variable-arity (``PortList``) ports.

Drives ``PyironFlowWidget.dispatch_command`` end to end for:

- ``add_portlist_port:<parent>``
- ``remove_portlist_port:<child>``
- ``renamePort`` (JSON payload)

and checks the ``GuiData`` the canvas receives afterwards.  The widget is built
with ``__new__`` + manual attribute injection (same approach as
test_flow_widget_save_path.py) so no Jupyter widget stack is needed.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock

from aiflow.core import Workflow
from aiflow.core.ports import get_port_list
from aiflow.gui.flow_widget import PyironFlowWidget
from aiflow.gui.gui_utilities import gui_data, _get_node_height

from fixtures.nodes import Combine, JoinValues


def _make_widget(graph) -> PyironFlowWidget:
    """A widget wired to *graph* with everything else stubbed out."""
    w = PyironFlowWidget.__new__(PyironFlowWidget)
    w.graph = graph
    w.workflow_path = "/tmp"
    w._loaded_from_path = None
    w.db = None
    w.flow_widget = MagicMock()
    w.main_widget = None
    w._selected_nodes = []
    w._add_log_entry = MagicMock()
    w._refresh_tree_data = MagicMock()
    w.update_gui = MagicMock()
    return w


def _send(widget: PyironFlowWidget, command: str, payload: str = "") -> None:
    """Deliver a command the way the JS side does."""
    widget.dispatch_command(command, payload)


# =========================================================================== #
#  add_portlist_port                                                            #
# =========================================================================== #


class TestAddPortListPort(unittest.TestCase):

    def setUp(self):
        self.wf = Workflow("wf")
        self.wf.j = JoinValues(items=["a", "b"])
        self.widget = _make_widget(self.wf._graph)

    def test_appends_an_auto_named_port(self):
        _send(self.widget, "add_portlist_port:items", "j")

        self.assertIn("items_1", self.wf.j.inputs.ports)
        self.assertEqual(
            get_port_list(self.wf.j.inputs.ports["items"]).labels,
            ["a", "b", "items_1"],
        )

    def test_new_port_sits_next_to_its_siblings(self):
        _send(self.widget, "add_portlist_port:items", "j")

        self.assertEqual(
            list(self.wf.j.inputs.ports), ["items", "a", "b", "items_1"]
        )

    def test_pushes_the_canvas_update(self):
        _send(self.widget, "add_portlist_port:items", "j")

        self.widget.update_gui.assert_called()

    def test_repeated_clicks_keep_counting_up(self):
        _send(self.widget, "add_portlist_port:items", "j")
        _send(self.widget, "add_portlist_port:items", "j")

        self.assertEqual(
            get_port_list(self.wf.j.inputs.ports["items"]).labels,
            ["a", "b", "items_1", "items_2"],
        )

    def test_unknown_node_is_logged_not_raised(self):
        _send(self.widget, "add_portlist_port:items", "nosuchnode")

        self.widget._add_log_entry.assert_called()
        level = self.widget._add_log_entry.call_args[0][0]
        self.assertIn(level, ("warning", "error"))

    def test_unknown_parent_is_logged_not_raised(self):
        _send(self.widget, "add_portlist_port:nosuchparent", "j")

        self.widget._add_log_entry.assert_called()

    def test_works_for_a_node_inside_a_group(self):
        wf = Workflow("wf")
        wf.j = JoinValues(items=["a", "b"])
        wf.k = JoinValues(items=["c"], c=wf.j)
        wf._graph.group_nodes(["j", "k"])
        widget = _make_widget(wf._graph)
        group = next(iter(wf._graph.nodes.values()))
        inner = group.subgraph.nodes["j"]

        _send(widget, "add_portlist_port:items", "j")

        self.assertIn("items_1", inner.inputs.ports)


# =========================================================================== #
#  remove_portlist_port                                                         #
# =========================================================================== #


class TestRemovePortListPort(unittest.TestCase):

    def setUp(self):
        self.wf = Workflow("wf")
        self.wf.up = JoinValues(items={"x": 1})
        self.wf.j = JoinValues(items=["a", "b"], a=self.wf.up, b=2)
        self.widget = _make_widget(self.wf._graph)

    def test_removes_the_port_and_the_label(self):
        _send(self.widget, "remove_portlist_port:b", "j")

        self.assertNotIn("b", self.wf.j.inputs.ports)
        self.assertEqual(
            get_port_list(self.wf.j.inputs.ports["items"]).labels, ["a"]
        )

    def test_removes_the_incoming_edge(self):
        _send(self.widget, "remove_portlist_port:a", "j")

        self.assertFalse(
            any(e.target == "j" and e.targetHandle == "a"
                for e in self.wf._graph.edges)
        )

    def test_refuses_to_remove_a_static_port(self):
        wf = Workflow("wf")
        wf.c = Combine(c="head")
        widget = _make_widget(wf._graph)

        _send(widget, "remove_portlist_port:d", "c")

        self.assertIn("d", wf.c.inputs.ports)
        widget._add_log_entry.assert_called()

    def test_refuses_to_remove_the_declaration_itself(self):
        _send(self.widget, "remove_portlist_port:items", "j")

        self.assertIn("items", self.wf.j.inputs.ports)
        self.widget._add_log_entry.assert_called()


# =========================================================================== #
#  renamePort                                                                   #
# =========================================================================== #


class TestRenamePort(unittest.TestCase):

    def setUp(self):
        self.wf = Workflow("wf")
        self.wf.up = JoinValues(items={"x": 1})
        self.wf.j = JoinValues(items=["a", "b"], a=self.wf.up)
        self.widget = _make_widget(self.wf._graph)

    def _rename(self, old: str, new: str) -> None:
        _send(
            self.widget,
            "renamePort",
            json.dumps({"label": "j", "oldPort": old, "newPort": new}),
        )

    def test_renames_and_keeps_position(self):
        self._rename("a", "alpha")

        self.assertEqual(list(self.wf.j.inputs.ports), ["items", "alpha", "b"])

    def test_rewrites_the_edge_handle(self):
        self._rename("a", "alpha")

        handles = {e.targetHandle for e in self.wf._graph.edges if e.target == "j"}
        self.assertEqual(handles, {"alpha"})

    def test_carries_the_value_over(self):
        self.wf.j.inputs["b"].value = 7

        self._rename("b", "beta")

        self.assertEqual(self.wf.j.inputs["beta"].value, 7)

    def test_collision_is_rejected(self):
        self._rename("a", "b")

        self.assertIn("a", self.wf.j.inputs.ports)
        self.widget._add_log_entry.assert_called()

    def test_renaming_onto_the_declaration_is_rejected(self):
        self._rename("a", "items")

        self.assertIn("a", self.wf.j.inputs.ports)

    def test_no_op_rename_is_harmless(self):
        self._rename("a", "a")

        self.assertEqual(list(self.wf.j.inputs.ports), ["items", "a", "b"])

    def test_malformed_payload_is_logged_not_raised(self):
        _send(self.widget, "renamePort", "not json")

        self.widget._add_log_entry.assert_called()


# =========================================================================== #
#  GuiData the canvas receives                                                  #
# =========================================================================== #


class TestGuiData(unittest.TestCase):

    def test_declaration_is_absent_from_target_labels(self):
        node = JoinValues(items=["a", "b"])

        data = gui_data(node, key="j")

        self.assertEqual(data.target_labels, ["a", "b"])
        self.assertEqual(data.portlist_names, ["items"])

    def test_target_portlist_is_parallel_to_target_labels(self):
        node = Combine(c="head")

        data = gui_data(node, key="c")

        self.assertEqual(data.target_labels, ["c", "a", "b", "d"])
        self.assertEqual(
            data.target_portlist, [None, "inputs_list", "inputs_list", None]
        )

    def test_all_parallel_arrays_have_equal_length(self):
        node = Combine(c="head")

        data = gui_data(node, key="c")

        n = len(data.target_labels)
        for name in ("target_values", "target_types", "target_connected",
                     "target_portlist"):
            self.assertEqual(len(getattr(data, name)), n, name)

    def test_children_appear_in_declared_order(self):
        node = JoinValues(items=["z", "y", "x"])

        data = gui_data(node, key="j")

        self.assertEqual(data.target_labels, ["z", "y", "x"])

    def test_added_port_appears_in_target_labels(self):
        node = JoinValues(items=["a"])
        node.inputs.add_port_list_port("items")

        data = gui_data(node, key="j")

        self.assertEqual(data.target_labels, ["a", "items_1"])

    def test_node_with_no_portlist_reports_empty_metadata(self):
        from fixtures.nodes import Add

        data = gui_data(Add(x=1.0, y=2.0), key="add")

        self.assertEqual(data.portlist_names, [])
        self.assertEqual(data.target_portlist, [None] * len(data.target_labels))

    def test_height_counts_visible_rows_only(self):
        # 2 visible inputs, 1 output → 32 + 24*2 + 8.  Counting the hidden
        # declaration would leave an empty row at the bottom.
        node = JoinValues(items=["a", "b"])

        self.assertEqual(_get_node_height(node), 32 + 24 * 2 + 8)

    def test_validation_stays_green_for_a_fully_wired_portlist_node(self):
        from aiflow.gui.gui_utilities import validate_gui_consistency

        wf = Workflow("wf")
        wf.up = JoinValues(items={"x": 1})
        wf.j = JoinValues(items=["a", "b"], a=wf.up, b=2)
        wf.j.inputs.add_port_list_port("items")

        self.assertEqual(validate_gui_consistency(wf._graph), [])


if __name__ == "__main__":
    unittest.main()
