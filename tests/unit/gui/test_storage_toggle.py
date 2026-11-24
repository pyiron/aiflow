"""The toolbar's storage indicator: per graph, and honest about the database.

The button used to be a red "REC" disc driven by ``ControlSettings.recording_enabled``.
Two things were wrong with that.  It claimed results were being recorded even
with no database attached, when nothing was being stored anywhere; and it read
one global flag although ``Graph._recording_enabled`` — the attribute
``aiflow.core.executor`` actually consults before writing a result — is per graph.
Toggling it also wrote the whole settings object back, saving the config file
on every click and forcing every other tab to match.

``app_state`` therefore carries both halves: ``storage.connected`` (is there a
database at all) and ``tabs[i].recording`` (is this graph storing).
"""

import json

import pytest

from aiflow.core import Workflow
from aiflow.database.settings import DatabaseSettings
from fixtures.nodes import Add


@pytest.fixture
def widget(tmp_path):
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    nodes = tmp_path / "nodes"
    nodes.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(nodes),
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


def _state(widget) -> dict:
    return json.loads(widget.flow_widget.app_state or "{}")


# --------------------------------------------------------------------------- #
#  The storage block                                                            #
# --------------------------------------------------------------------------- #


def test_no_database_reports_not_connected(widget):
    widget._push_app_state()
    assert _state(widget)["storage"]["connected"] is False


def test_an_attached_database_reports_connected(widget):
    widget.db = object()
    widget._push_app_state()
    assert _state(widget)["storage"]["connected"] is True


def test_the_label_names_the_target(widget):
    """The tooltip has to say *where* results go, or "ON" means nothing."""

    class _Main:
        database_config = DatabaseSettings(
            type="postgresql",
            host="db.example.org",
            port=5433,
            database="pyiron",
            user="someone",
            table_name="test_nodes",
        )
        wf_widgets = []
        active_tab_index = 0

    main = _Main()
    main.wf_widgets = [widget]
    widget.main_widget = main
    widget.db = object()

    widget._push_app_state()

    label = _state(widget)["storage"]["label"]
    assert "postgresql" in label
    assert "someone@db.example.org:5433" in label
    assert "pyiron" in label
    assert "test_nodes" in label


def test_recording_on_with_no_database_is_still_not_connected(widget):
    """Recording on and storing results are different claims — conflating them
    is what the old red REC dot did."""
    widget.graph._recording_enabled = True
    widget.db = None

    widget._push_app_state()

    state = _state(widget)
    assert state["tabs"][0]["recording"] is True
    assert state["storage"]["connected"] is False


# --------------------------------------------------------------------------- #
#  toggleRecording                                                              #
# --------------------------------------------------------------------------- #


def test_toggle_flips_the_graph_flag(widget):
    widget.graph._recording_enabled = True

    widget._dispatch_command("toggleRecording", "")
    assert widget.graph._recording_enabled is False

    widget._dispatch_command("toggleRecording", "")
    assert widget.graph._recording_enabled is True


def test_toggle_is_reflected_in_app_state(widget):
    widget.graph._recording_enabled = True

    widget._dispatch_command("toggleRecording", "")

    assert _state(widget)["tabs"][0]["recording"] is False


def test_toggle_does_not_write_the_config_file(widget, monkeypatch):
    """A per-graph switch is not a setting.  It used to round-trip through
    updateSettings, which saved the config file on every click."""
    import aiflow.gui.gui as gui_module

    saved = []
    monkeypatch.setattr(gui_module, "save_settings", lambda s: saved.append(s))

    widget._dispatch_command("toggleRecording", "")

    assert saved == []


def test_toggle_leaves_other_tabs_alone(widget, tmp_path):
    """Two tabs, one switched off: the other must keep storing."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    wf2 = Workflow("other")
    wf2.a = Add(x=1, y=2)
    second = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(tmp_path / "nodes"),
        wf=wf2,
        flow_widget=ReactFlowWidget(),
    )

    class _Main:
        active_tab_index = 0
        database_config = DatabaseSettings()

        def _broadcast_app_state(self):
            for w in self.wf_widgets:
                w._push_app_state()

    main = _Main()
    main.wf_widgets = [widget, second]
    widget.main_widget = main
    second.main_widget = main
    widget.graph._recording_enabled = True
    second.graph._recording_enabled = True

    widget._dispatch_command("toggleRecording", "")

    assert widget.graph._recording_enabled is False
    assert second.graph._recording_enabled is True
    # Both tabs are described in every push, so the label the button shows
    # follows whichever tab is active.
    tabs = _state(second)["tabs"]
    assert [t["recording"] for t in tabs] == [False, True]


def test_toggle_is_logged_with_the_graph_it_applies_to(widget):
    widget.graph._recording_enabled = True

    widget._dispatch_command("toggleRecording", "")

    messages = [e["message"] for e in json.loads(widget.flow_widget.log_data or "[]")]
    assert any("Storage OFF" in m and widget.graph.label in m for m in messages)


# --------------------------------------------------------------------------- #
#  The switch is stored in the workflow                                         #
# --------------------------------------------------------------------------- #
#
# Saving used to drop it and every load re-seeded the graph from
# ``Settings → recording_enabled``, so a workflow switched off came back on the
# next time it was opened.  The generated source now carries
# ``wf.storage_enabled``, and the settings value applies only to graphs that
# express no preference of their own.


class _MainOn:
    """A main widget whose *default* is storage on."""

    recording_enabled = True
    database_config = DatabaseSettings()
    active_tab_index = 0

    def __init__(self, widgets):
        self.wf_widgets = widgets

    def _broadcast_app_state(self):
        for w in self.wf_widgets:
            w._push_app_state()


def _with_main(widget, default_on=True):
    main = _MainOn([widget])
    main.recording_enabled = default_on
    widget.main_widget = main
    return widget


def test_save_writes_the_switch_into_the_file(widget, tmp_path):
    _with_main(widget)
    widget.graph._recording_enabled = False

    widget._dispatch_command("saveFlow", "")

    assert "wf.storage_enabled = False" in (tmp_path / "chain.py").read_text()


def test_a_workflow_saved_off_loads_off(widget, tmp_path):
    """The whole point: the settings default must not override what the file
    says."""
    _with_main(widget, default_on=True)
    widget.graph._recording_enabled = False
    widget._dispatch_command("saveFlow", "")

    widget.graph._recording_enabled = True  # as if a fresh session started
    widget._dispatch_command("loadWorkflow", "chain")

    assert widget.graph._recording_enabled is False


def test_a_workflow_saved_on_loads_on(widget, tmp_path):
    _with_main(widget, default_on=False)
    widget.graph._recording_enabled = True
    widget._dispatch_command("saveFlow", "")

    widget.graph._recording_enabled = False
    widget._dispatch_command("loadWorkflow", "chain")

    assert widget.graph._recording_enabled is True


def test_restore_flow_honours_the_stored_switch(widget, tmp_path):
    _with_main(widget, default_on=True)
    widget.graph._recording_enabled = False
    widget._dispatch_command("saveFlow", "")

    widget.graph._recording_enabled = True
    widget._dispatch_command("restoreFlow", "")

    assert widget.graph._recording_enabled is False


def test_a_workflow_without_a_stored_switch_takes_the_setting(widget, tmp_path):
    """Files written before this existed — and hand-written ones — keep
    following Settings."""
    (tmp_path / "plain.py").write_text(
        "from aiflow.core import Workflow\n"
        "from fixtures.nodes import Add\n"
        "\n"
        'wf = Workflow("plain")\n'
        "wf.a = Add(x=1, y=2)\n"
    )
    _with_main(widget, default_on=False)

    widget._dispatch_command("loadWorkflow", "plain")

    assert widget.graph._recording_enabled is False


def test_opening_a_file_in_a_new_tab_honours_the_stored_switch(widget, tmp_path):
    _with_main(widget, default_on=True)
    widget.graph._recording_enabled = False
    widget._dispatch_command("saveFlow", "")

    opened = {}
    widget._open_graph_in_new_tab = lambda g: opened.setdefault("graph", g)
    widget._dispatch_command("open_workflow_file", str(tmp_path / "chain.py"))

    assert opened["graph"]._recording_enabled is False


def test_applying_edited_source_does_not_reset_the_switch(widget):
    """Apply re-executes the source, which carries the switch; re-seeding from
    Settings here would flip storage behind an unrelated edit."""
    _with_main(widget, default_on=True)
    widget.graph._recording_enabled = False
    code = (
        "from aiflow.core import Workflow\n"
        "from fixtures.nodes import Add\n"
        "\n"
        'wf = Workflow("chain")\n'
        "wf.storage_enabled = False\n"
        "wf.a = Add(x=1, y=3)\n"
    )

    widget._dispatch_command("applyWorkflowCode", code)

    assert widget.graph._recording_enabled is False


def test_a_new_graph_still_starts_from_the_setting(widget, tmp_path):
    """The settings value keeps its job: the default for graphs that carry no
    preference of their own."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    class _MainOff:
        recording_enabled = False
        database_config = DatabaseSettings()
        active_tab_index = 0
        wf_widgets = []

    wf = Workflow("fresh")
    wf.a = Add(x=1, y=2)
    fresh = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(tmp_path / "nodes"),
        wf=wf,
        flow_widget=ReactFlowWidget(),
        main_widget=_MainOff(),
    )

    assert fresh.graph._recording_enabled is False
