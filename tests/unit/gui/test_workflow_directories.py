"""Creating, renaming and deleting folders inside the workflow roots.

The sidebar used to offer one folder command, ``createNodeDirectory``, on every
directory it thought was editable.  That command is confined to the custom
nodes package and scaffolds an ``__init__.py``, so pressing 📁 on a workflow folder was
refused outright — and would have written a package marker into a directory
that is not a package had it not been.  ``createWorkflowDirectory`` is the
workflow half: a plain ``mkdir`` inside the configured workflow roots.

Every command here is fenced by ``_allowed_workflow_roots()``, because the paths
arrive from the frontend and a path is the whole argument.
"""

import json
import pathlib

import pytest

from aiflow.core import Workflow
from aiflow.database.settings import DatabaseSettings
from fixtures.nodes import Add


@pytest.fixture
def widget(tmp_path):
    """A widget whose workflow root is ``tmp_path/wf`` plus one extra root."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    wf_root = tmp_path / "wf"
    wf_root.mkdir()
    extra = tmp_path / "shared_workflows"
    extra.mkdir()
    nodes = tmp_path / "nodes"
    nodes.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        extra_workflow_paths=[extra],
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )
    return w


def _roots(widget):
    return (
        pathlib.Path(widget.workflow_path),
        widget.extra_workflow_paths[0],
        # A folder beside the workflow root that is no workflow root.
        pathlib.Path(widget.workflow_path).parent / "nodes",
    )


def _errors(widget) -> str:
    return " ".join(
        e["message"]
        for e in json.loads(widget.flow_widget.log_data or "[]")
        if e["level"] == "error"
    )


# --------------------------------------------------------------------------- #
#  _allowed_workflow_roots                                                      #
# --------------------------------------------------------------------------- #


def test_allowed_roots_are_workflow_path_plus_extras(widget):
    wf_root, extra, nodes = _roots(widget)
    allowed = widget._allowed_workflow_roots()

    assert wf_root.resolve() in allowed
    assert extra.resolve() in allowed
    # The nodes tree is a separate section with its own command; letting a
    # workflow command reach it is what "add subdirectory" must not do.
    assert nodes.resolve() not in allowed


def test_allowed_roots_are_resolved(widget):
    assert all(p == p.resolve() for p in widget._allowed_workflow_roots())


# --------------------------------------------------------------------------- #
#  createWorkflowDirectory                                                      #
# --------------------------------------------------------------------------- #


def test_creates_a_subdirectory_without_an_init_file(widget):
    wf_root, _, _ = _roots(widget)

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(wf_root), "name": "project_a"}),
    )

    new_dir = wf_root / "project_a"
    assert new_dir.is_dir()
    # A workflow folder is a plain directory.  An __init__.py here would make
    # it look like an importable package to everything that walks the tree.
    assert not (new_dir / "__init__.py").exists()


def test_creates_a_subdirectory_inside_an_extra_root(widget):
    _, extra, _ = _roots(widget)

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(extra), "name": "team"}),
    )

    assert (extra / "team").is_dir()


def test_creates_nested_subdirectories(widget):
    wf_root, _, _ = _roots(widget)
    (wf_root / "a").mkdir()

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(wf_root / "a"), "name": "b"}),
    )

    assert (wf_root / "a" / "b").is_dir()


def test_refuses_a_parent_outside_the_workflow_roots(widget, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(outside), "name": "sneaky"}),
    )

    assert not (outside / "sneaky").exists()
    assert "outside the workflow roots" in _errors(widget)


def test_refuses_to_escape_a_root_by_traversal(widget, tmp_path):
    wf_root, _, _ = _roots(widget)

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(wf_root / ".." / ".."), "name": "sneaky"}),
    )

    assert not (tmp_path.parent / "sneaky").exists()
    assert "outside the workflow roots" in _errors(widget)


def test_refuses_an_empty_name(widget):
    wf_root, _, _ = _roots(widget)
    before = set(wf_root.iterdir())

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(wf_root), "name": "   "}),
    )

    assert set(wf_root.iterdir()) == before


def test_existing_directory_is_not_an_error(widget):
    wf_root, _, _ = _roots(widget)
    (wf_root / "project_a").mkdir()
    (wf_root / "project_a" / "Flow.py").write_text("# keep me\n")

    widget._dispatch_command(
        "createWorkflowDirectory",
        json.dumps({"parent_path": str(wf_root), "name": "project_a"}),
    )

    # exist_ok, and emphatically not a wipe-and-recreate.
    assert (wf_root / "project_a" / "Flow.py").read_text() == "# keep me\n"
    assert "createWorkflowDirectory" not in _errors(widget)


# --------------------------------------------------------------------------- #
#  deleteTreeItem / renameTreeItem on workflow folders                          #
# --------------------------------------------------------------------------- #


def test_deletes_a_workflow_subdirectory(widget):
    wf_root, _, _ = _roots(widget)
    target = wf_root / "project_a"
    target.mkdir()
    (target / "Flow.py").write_text("")

    widget._dispatch_command("deleteTreeItem", json.dumps({"path": str(target)}))

    assert not target.exists()


def test_deletes_a_subdirectory_of_an_extra_root(widget):
    _, extra, _ = _roots(widget)
    target = extra / "team"
    target.mkdir()

    widget._dispatch_command("deleteTreeItem", json.dumps({"path": str(target)}))

    assert not target.exists()


def test_refuses_to_delete_outside_the_allowed_roots(widget, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    widget._dispatch_command("deleteTreeItem", json.dumps({"path": str(outside)}))

    assert outside.exists()
    assert "refused" in _errors(widget)


def test_renames_a_workflow_subdirectory(widget):
    wf_root, _, _ = _roots(widget)
    (wf_root / "old_name").mkdir()

    widget._dispatch_command(
        "renameTreeItem",
        json.dumps({"old_path": str(wf_root / "old_name"), "new_name": "new_name"}),
    )

    assert (wf_root / "new_name").is_dir()
    assert not (wf_root / "old_name").exists()


# --------------------------------------------------------------------------- #
#  The tree sections the frontend keys its actions off                          #
# --------------------------------------------------------------------------- #


def test_tree_sections_are_marked_for_the_sidebar(widget):
    """Each top-level section says which kind it is.

    The sidebar used to guess from the name, which made every extra workflow
    root — named after its own directory — look like a node package.
    """
    widget._refresh_tree_data()
    tree = json.loads(widget.flow_widget.tree_data)

    sections = {n["name"]: n.get("section") for n in tree}
    assert sections["Workflows"] == "workflow"
    assert sections["shared_workflows"] == "workflow"
    assert sections["Nodes"] == "nodes"


# --------------------------------------------------------------------------- #
#  The Save directory survives — or does not survive — a settings change        #
# --------------------------------------------------------------------------- #


def test_a_save_root_orphaned_by_a_settings_change_is_dropped(widget, tmp_path):
    """Removing a root from the settings must not leave Save pointed into it."""
    from unittest.mock import patch

    from aiflow.gui.gui import PyironFlow
    from aiflow.gui.settings_manager import ControlSettings

    _, extra, _ = _roots(widget)
    widget._save_root = extra.resolve()

    gui = PyironFlow.__new__(PyironFlow)
    gui.debug = False
    gui.force_module_reload = None
    gui.workflow_path = str(widget.workflow_path)
    gui.extra_workflow_paths = [str(extra)]
    gui.recording_enabled = True
    gui.database_config = DatabaseSettings()
    gui.db = None
    gui.wf_widgets = [widget]
    gui.active_tab_index = 0

    with patch("aiflow.gui.gui.save_settings"):
        gui.update_settings(
            ControlSettings(
                workflow_path=str(widget.workflow_path),
                extra_workflow_paths=[],
            )
        )

    assert widget._save_root is None


def test_a_save_root_still_inside_the_roots_is_kept(widget):
    from unittest.mock import patch

    from aiflow.gui.gui import PyironFlow
    from aiflow.gui.settings_manager import ControlSettings

    wf_root, extra, _ = _roots(widget)
    sub = wf_root / "project_a"
    sub.mkdir()
    widget._save_root = sub.resolve()

    gui = PyironFlow.__new__(PyironFlow)
    gui.debug = False
    gui.force_module_reload = None
    gui.workflow_path = str(wf_root)
    gui.extra_workflow_paths = [str(extra)]
    gui.recording_enabled = True
    gui.database_config = DatabaseSettings()
    gui.db = None
    gui.wf_widgets = [widget]
    gui.active_tab_index = 0

    with patch("aiflow.gui.gui.save_settings"):
        gui.update_settings(
            ControlSettings(
                workflow_path=str(wf_root),
                extra_workflow_paths=[str(extra)],
            )
        )

    assert widget._save_root == sub.resolve()


# --------------------------------------------------------------------------- #
#  The assistant saves where Save does                                         #
# --------------------------------------------------------------------------- #


def _pick_extra_root(widget, extra):
    widget.dispatch_command("setSaveRoot", json.dumps({"path": str(extra)}))


def _load_from_extra_root(widget, extra):
    widget.graph.save_as_code(extra / "elsewhere.py")
    widget.dispatch_command("loadWorkflow", str(extra / "elsewhere.py"))


@pytest.mark.parametrize(
    "point_save_at_extra",
    [_pick_extra_root, _load_from_extra_root],
    ids=["picked-save-root", "loaded-from-there"],
)
def test_the_assistant_saves_where_save_does_and_asks_before_overwriting_there(
    widget, point_save_at_extra
):
    """``save_path`` is where Save writes, so the assistant's overwrite question
    is about the file it would really replace."""
    from aiflow.ai.graph_tools import GraphToolContext
    from contracts.assistant_host import call_and_answer

    wf_root, extra, _ = _roots(widget)
    point_save_at_extra(widget, extra)

    assert widget.save_path("flow").parent.resolve() == extra.resolve()
    written = widget.save("flow")
    assert written == widget.save_path("flow")
    assert not (wf_root / "flow.py").exists()

    ctx = GraphToolContext(widget, confirm=widget.request_confirmation)
    result, asked = call_and_answer(ctx, "save_workflow", {"name": "flow"}, False)
    assert asked, result


def test_the_assistant_loads_from_every_workflow_root_and_from_nowhere_else(widget):
    """The names ``list_saved_workflows`` gives load, wherever its roots are;
    a name pointing out of them does not."""
    _, extra, beside = _roots(widget)
    beside.mkdir(exist_ok=True)
    widget.graph.save_as_code(extra / "in_extra.py")
    widget.graph.save_as_code(beside / "beside.py")
    before = widget.graph

    widget.load("beside")
    widget.load(str(beside / "beside.py"))
    assert widget.graph is before

    widget.load("in_extra")
    assert widget.graph is not before
