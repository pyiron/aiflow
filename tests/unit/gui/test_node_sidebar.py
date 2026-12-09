"""The sidebar's Nodes section and search are served by the local node index.

Expanding a module lists its nodes from the index (``aiflow.discovery.index``),
not from an ``ast`` scan of the source, and saving a node from the editor
updates the listing and the search.
"""

import json
import textwrap

# --------------------------------------------------------------------------- #
#  The widget                                                                   #
# --------------------------------------------------------------------------- #


def _tree(widget) -> list:
    return json.loads(widget.flow_widget.tree_data or "[]")


def _find(nodes, path):
    for node in nodes:
        if node.get("path") == path:
            return node
        found = _find(node.get("children", []), path)
        if found:
            return found
    return None


def _results(widget):
    return next((n for n in _tree(widget) if n.get("path") == "remote::results"), None)


def test_expanding_a_module_lists_its_nodes_from_the_index(widget, package):
    path = str(package / "ops.py")

    widget._dispatch_command("get_module_functions", path)

    functions = _find(_tree(widget), path)["functions"]
    assert [f["importPath"] for f in functions] == [
        f"{package.name}.ops.Multiply",
        f"{package.name}.ops.Negate",
        f"{package.name}.ops.Settings",
    ]


def test_saving_a_node_updates_the_listing(widget, package, ops_source):
    path = package / "ops.py"
    code = ops_source + textwrap.dedent(
        """

        @as_function_node
        def Square(x: float = 1.0):
            squared = x * x
            return squared
        """
    )

    widget._dispatch_command(
        "saveNodeSource", json.dumps({"code": code, "file_path": str(path)})
    )

    names = [f["name"] for f in _find(_tree(widget), str(path))["functions"]]
    assert "Square" in names
    assert [n.python_import for n in widget._node_index().search_nodes("square")] == [
        f"{package.name}.ops.Square"
    ]
