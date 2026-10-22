"""A node dropped from the catalog appears where it was dropped.

The drop position travels with the push that draws the new node, keyed by the
label the node actually got — which differs from the dropped name when that
name is already taken.
"""

import json

import pytest


@pytest.fixture
def widget(chain_widget):
    return chain_widget


def drop(widget, name: str, x: float, y: float) -> None:
    payload = {"name": name, "import_path": f"fixtures.nodes.{name}", "x": x, "y": y}
    widget.dispatch_command("dropNode", json.dumps(payload))


def canvas_nodes(widget) -> dict[str, dict]:
    return {n["id"]: n for n in json.loads(widget.flow_widget.mydata)["nodes"]}


def test_a_dropped_node_is_drawn_at_the_drop_position(widget):
    drop(widget, "Add", 300, 200)

    node = canvas_nodes(widget)["Add"]
    assert node["position"] == {"x": 300, "y": 200}
    assert node["_use_drop_position"]


def test_a_renamed_drop_is_drawn_at_its_own_drop_position(widget):
    drop(widget, "Add", 300, 200)
    drop(widget, "Add", 500, 400)

    nodes = canvas_nodes(widget)
    assert nodes["Add_1"]["position"] == {"x": 500, "y": 400}
    assert nodes["Add_1"]["_use_drop_position"]
    assert not nodes["Add"].get("_use_drop_position")


def test_a_drop_position_is_used_only_once(widget):
    drop(widget, "Add", 300, 200)
    widget.update_gui(sleep_time=0)

    assert not canvas_nodes(widget)["Add"].get("_use_drop_position")


def test_a_pasted_node_is_drawn_next_to_its_source(widget):
    payload = json.dumps({"nodes": [{"id": "a", "x": 100, "y": 50}]})
    widget.dispatch_command("copyNodes", payload)
    widget.dispatch_command("pasteNodes", payload)

    node = canvas_nodes(widget)["a_1"]
    assert node["position"] == {"x": 160, "y": 110}
    assert node["_use_drop_position"]
