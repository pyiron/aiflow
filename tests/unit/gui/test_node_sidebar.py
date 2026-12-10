"""The sidebar's Nodes section and node editor go through ``NodeDiscovery``.

- The section lists what discovery finds: one entry per library, its modules
  nested by package, and a module's nodes when it is expanded.
- Only the ``custom_nodes`` package is writable.  The editor and the file
  actions write through discovery's writers; the GUI's own part is mapping the
  sidebar's file paths to module names, and refusing whatever is not in the
  custom package.
"""

import json
import sys
import textwrap
from pathlib import Path

import pytest

from aiflow.discovery import get_discovery

NODE = textwrap.dedent(
    """
    from aiflow.core import as_function_node


    @as_function_node
    def Halve(x: float = 1.0):
        halved = x / 2
        return halved
    """
)


def _tree(widget) -> list:
    return json.loads(widget.flow_widget.tree_data or "[]")


def _nodes_section(widget) -> dict:
    return next(n for n in _tree(widget) if n.get("section") == "nodes")


def _walk(nodes):
    for node in nodes:
        yield node
        yield from _walk(node.get("children") or [])


def _find(nodes, path):
    return next((n for n in _walk(nodes) if n.get("path") == path), None)


def _errors(widget) -> list:
    return [
        e["message"]
        for e in json.loads(widget.flow_widget.log_data or "[]")
        if e["level"] == "error"
    ]


def _files_with_folders(entry, folders=()):
    """``(file entry, [names of the folders between entry and it])`` pairs."""
    for child in entry.get("children") or []:
        if child["type"] == "file":
            yield child, list(folders)
        else:
            yield from _files_with_folders(child, (*folders, child["name"]))


def _files(root) -> dict:
    """Every file below *root* with its content, to compare before and after."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


# --------------------------------------------------------------------------- #
#  The section shows what discovery finds                                      #
# --------------------------------------------------------------------------- #


def test_the_nodes_section_lists_the_libraries_modules_and_nodes_discovery_finds(
    library_widget,
):
    widget, _ = library_widget
    discovery = get_discovery()
    libraries = _nodes_section(widget)["children"]

    assert [(e["name"], e["writable"]) for e in libraries] == [
        (lib.name, lib.writable) for lib in discovery.libraries()
    ]
    for library, entry in zip(discovery.libraries(), libraries):
        files = list(_files_with_folders(entry))
        assert sorted(f["module"] for f, _ in files) == discovery.modules(library.name)
        # Writable exactly where the library is.
        assert {n["writable"] for n in _walk([entry])} == {library.writable}
        for file, folders in files:
            # Nested by package: the folders above a module are its packages.
            *packages, name = file["module"][len(library.name) + 1 :].split(".")
            assert (folders, file["name"]) == (packages, f"{name}.py")
            assert file["path"] == str(library.root.joinpath(*packages, f"{name}.py"))
            widget._dispatch_command("get_module_functions", file["path"])
            rows = _find(_tree(widget), file["path"])["functions"]
            assert [
                (r["name"], r["importPath"], r["nodeType"], r.get("atlasId", ""))
                for r in rows
            ] == [
                (
                    e.name,
                    e.import_path,
                    {"dataclass": "class"}.get(e.kind, e.kind),
                    e.atlas_id if e.kind != "error" else "",
                )
                for e in discovery.nodes(file["module"])
            ]


def test_expanding_a_module_lists_its_nodes(widget, node_package):
    path = str(node_package / "ops.py")

    widget._dispatch_command("get_module_functions", path)

    functions = _find(_tree(widget), path)["functions"]
    assert [(f["importPath"], f["nodeType"], f["decorator"]) for f in functions] == [
        (f"{node_package.name}.ops.Multiply", "function", "as_function_node"),
        (f"{node_package.name}.ops.Negate", "function", "as_function_node"),
        (f"{node_package.name}.ops.Settings", "class", ""),
    ]
    assert all(f["atlasId"] for f in functions)


def test_a_module_that_cannot_be_imported_lists_an_error(widget, node_package):
    path = str(node_package / "broken.py")

    widget._dispatch_command("get_module_functions", path)

    (row,) = _find(_tree(widget), path)["functions"]
    assert row["nodeType"] == "error" and "a_module_that_does_not_exist" in row["error"]


def test_without_a_custom_package_the_section_says_how_to_make_one(
    library_widget, configure_discovery
):
    widget, _ = library_widget
    configure_discovery(widget)

    section = _nodes_section(widget)

    assert not any(n.get("writable") for n in _walk([section]))
    (hint,) = [n for n in section["children"] if n.get("nodeType") == "hint"]
    assert "custom_nodes" in hint["name"]
    assert "create_custom_package" in hint["errorMessage"]
    assert "pip install -e" in hint["errorMessage"]


# --------------------------------------------------------------------------- #
#  Writes go into the custom package only                                      #
# --------------------------------------------------------------------------- #


def test_saving_a_node_updates_the_listing_and_search(widget, node_package, ops_source):
    path = node_package / "ops.py"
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

    assert path.read_text() == code
    # Imported afresh under its module name, and under no other.
    assert hasattr(sys.modules[f"{node_package.name}.ops"], "Square")
    assert "ops" not in sys.modules
    names = [f["name"] for f in _find(_tree(widget), str(path))["functions"]]
    assert "Square" in names
    assert [e.import_path for e in get_discovery().search("square")] == [
        f"{node_package.name}.ops.Square"
    ]


def test_a_new_node_without_a_folder_is_saved_in_the_custom_package(
    widget, node_package
):
    widget._dispatch_command(
        "saveNodeSource",
        json.dumps(
            {"code": NODE, "file_path": "fresh/halving.py", "node_name": "Halve"}
        ),
    )

    assert (node_package / "fresh" / "halving.py").read_text() == NODE
    assert _find(_tree(widget), str(node_package / "fresh" / "halving.py"))


def test_file_actions_create_rename_and_delete_in_the_custom_package(
    widget, node_package
):
    root = str(node_package)

    widget._dispatch_command(
        "createNodeDirectory", json.dumps({"parent_path": root, "name": "fits"})
    )
    widget._dispatch_command(
        "createNodeModule",
        json.dumps({"dir_path": str(node_package / "fits"), "name": "linear.py"}),
    )
    assert (node_package / "fits" / "__init__.py").is_file()
    assert _find(_tree(widget), str(node_package / "fits" / "linear.py"))

    widget._dispatch_command(
        "renameTreeItem",
        json.dumps(
            {"old_path": str(node_package / "fits" / "linear.py"), "new_name": "line"}
        ),
    )
    assert (node_package / "fits" / "line.py").is_file()
    assert not (node_package / "fits" / "linear.py").exists()

    widget._dispatch_command(
        "deleteNodeFromFile",
        json.dumps({"file_path": str(node_package / "ops.py"), "node_name": "Negate"}),
    )
    assert "def Negate" not in (node_package / "ops.py").read_text()
    rows = _find(_tree(widget), str(node_package / "ops.py"))["functions"]
    assert [r["name"] for r in rows] == ["Multiply", "Settings"]

    widget._dispatch_command(
        "deleteTreeItem", json.dumps({"path": str(node_package / "fits")})
    )
    assert not (node_package / "fits").exists()
    assert _find(_tree(widget), str(node_package / "fits")) is None
    assert _errors(widget) == []


def _refused_commands(installed, node_package):
    """Every write the sidebar or editor can ask for, aimed outside the custom
    package: at an installed library, and through ``..`` out of the custom
    package."""
    module = installed / "ops.py"
    escape = node_package / ".." / "escaped.py"
    sibling = node_package.parent / f"{node_package.name}_x" / "evil.py"
    return {
        "save beside the custom package, under a name it prefixes": (
            "saveNodeSource",
            {"code": NODE, "file_path": str(sibling)},
        ),
        "save into an installed library": (
            "saveNodeSource",
            {"code": NODE, "file_path": str(module)},
        ),
        "save escaping the custom package": (
            "saveNodeSource",
            {"code": NODE, "file_path": str(escape)},
        ),
        "save a relative path escaping it": (
            "saveNodeSource",
            {"code": NODE, "file_path": "../escaped.py"},
        ),
        "delete a node of an installed library": (
            "deleteNodeFromFile",
            {"file_path": str(module), "node_name": "Double"},
        ),
        "delete an installed module": ("deleteTreeItem", {"path": str(module)}),
        "delete an installed package": (
            "deleteTreeItem",
            {"path": str(installed / "sub")},
        ),
        "rename an installed module": (
            "renameTreeItem",
            {"old_path": str(module), "new_name": "renamed"},
        ),
        "new folder in an installed library": (
            "createNodeDirectory",
            {"parent_path": str(installed), "name": "extra"},
        ),
        "new module in an installed library": (
            "createNodeModule",
            {"dir_path": str(installed), "name": "extra"},
        ),
        "delete the custom package itself": (
            "deleteTreeItem",
            {"path": str(node_package)},
        ),
        "save a file that is no module": (
            "saveNodeSource",
            {"code": NODE, "file_path": str(node_package / "notes.txt")},
        ),
        "rename a module to a dotted name": (
            "renameTreeItem",
            {"old_path": str(node_package / "ops.py"), "new_name": "a.b"},
        ),
        "new module with a dotted name": (
            "createNodeModule",
            {"dir_path": str(node_package), "name": "x.y"},
        ),
        "new folder with a dotted name": (
            "createNodeDirectory",
            {"parent_path": str(node_package), "name": "x.y"},
        ),
    }


@pytest.mark.parametrize("case", list(_refused_commands(Path("/lib"), Path("/own"))))
def test_a_write_outside_the_custom_package_is_refused_and_writes_nothing(
    library_widget, node_package, tmp_path, case
):
    widget, names = library_widget
    installed = tmp_path / "site" / names[0]
    (node_package.parent / f"{node_package.name}_x").mkdir()
    command, payload = _refused_commands(installed, node_package)[case]
    before = _files(tmp_path)

    widget._dispatch_command(command, json.dumps(payload))

    assert _files(tmp_path) == before
    assert any(
        "refused" in m or "not in the custom_nodes" in m for m in _errors(widget)
    )


@pytest.mark.parametrize("command", ["editModuleFile", "newNodeInFile"])
def test_the_editor_opens_only_custom_modules_and_workflows_editable(
    library_widget, node_package, tmp_path, command
):
    widget, names = library_widget
    workflow = tmp_path / "wf" / "flow.py"
    workflow.write_text("from aiflow.core import Workflow\n")

    def read_only(path) -> bool:
        widget._dispatch_command(command, json.dumps({"file_path": str(path)}))
        (part,) = json.loads(widget.flow_widget.output_mime)
        return part["metadata"]["read_only"]

    stray = tmp_path / "stray.py"
    stray.write_text(NODE)

    assert read_only(tmp_path / "site" / names[0] / "ops.py") is True
    assert read_only(node_package / ".." / "site" / names[0] / "ops.py") is True
    assert read_only(stray) is True  # in no library at all
    assert read_only(node_package / "ops.py") is False
    assert read_only(workflow) is False
