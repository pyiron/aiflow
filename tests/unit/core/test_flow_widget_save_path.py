"""
tests/unit/core/test_flow_widget_save_path.py
──────────────────────────────────────────────
Unit tests for save-path tracking in PyironFlowWidget.

When a workflow is loaded from an extra workflow directory the subsequent Save
should write the file back to that same directory, not the default workflow_path.

Tests are written against the *private interface* of PyironFlowWidget
(_cmd_save_flow, _cmd_load_workflow, _cmd_clear_flow) using __new__ +
manual attribute injection to avoid requiring the full Jupyter widget stack.

Covers:
- _loaded_from_path is None after fresh instantiation
- _cmd_load_workflow sets _loaded_from_path to the loaded file's path
- _cmd_load_workflow does not update _loaded_from_path on failure
- _cmd_save_flow targets _loaded_from_path.parent when set
- _cmd_save_flow falls back to workflow_path when _loaded_from_path is None
- _cmd_save_flow respects the current graph.label for the filename
- _cmd_clear_flow resets _loaded_from_path to None

The tab bar also carries a Save-directory dropdown (_save_root).  A root picked
there is a deliberate act, where _loaded_from_path is only a side effect of
opening a file, so it outranks it — the second half of this file pins that.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from unittest.mock import MagicMock, patch, call

from aiflow.gui.flow_widget import PyironFlowWidget


# =========================================================================== #
#  Helpers                                                                      #
# =========================================================================== #


def _make_widget(
    workflow_path: str = "/base/wf",
    loaded_from: str | None = None,
    graph_label: str = "MyFlow",
) -> PyironFlowWidget:
    """Return a PyironFlowWidget instance without invoking __init__.

    Only the attributes accessed by the methods under test are populated.
    """
    w = PyironFlowWidget.__new__(PyironFlowWidget)
    w.workflow_path = workflow_path
    w._loaded_from_path = pathlib.Path(loaded_from) if loaded_from else None
    # Session-only Save target picked from the tab bar's root dropdown; None
    # means "nothing picked", which is the state every existing test assumes.
    w._save_root = None
    w.extra_workflow_paths = []
    w.db = None
    w._push_app_state = MagicMock()

    # Minimal graph mock
    graph = MagicMock()
    graph.label = graph_label
    w.graph = graph

    # Widget dependencies that the save/load/clear methods touch
    w.flow_widget = MagicMock()
    w.main_widget = None
    w._force_reload = MagicMock(return_value=False)

    # Silence logging and tree refresh
    w._add_log_entry = MagicMock()
    w._refresh_tree_data = MagicMock()
    w.update_gui = MagicMock()

    return w


# =========================================================================== #
#  Initial state                                                                #
# =========================================================================== #


class TestLoadedFromPathInitialState(unittest.TestCase):
    def test_loaded_from_path_is_none_after_fresh_widget(self):
        w = _make_widget()
        self.assertIsNone(w._loaded_from_path)


# =========================================================================== #
#  _cmd_load_workflow                                                           #
# =========================================================================== #


class TestCmdLoadWorkflow(unittest.TestCase):
    def test_sets_loaded_from_path_on_success(self, tmp_path=None):
        w = _make_widget()

        # Create a real temporary file so the `is_file()` check passes
        import tempfile, os

        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as f:
            file_path = pathlib.Path(f.name)

        try:
            fake_graph = MagicMock()
            fake_graph._db = None
            with patch(
                "aiflow.gui.flow_widget.backend_api.load_workflow",
                return_value=fake_graph,
            ):
                w._cmd_load_workflow(str(file_path))

            self.assertEqual(w._loaded_from_path, file_path)
        finally:
            os.unlink(file_path)

    def test_does_not_update_loaded_from_path_on_missing_file(self):
        w = _make_widget()
        original = w._loaded_from_path  # None

        w._cmd_load_workflow("/nonexistent/path/missing.py")

        self.assertEqual(w._loaded_from_path, original)

    def test_does_not_update_loaded_from_path_on_exception(self):
        w = _make_widget()
        original = w._loaded_from_path

        import tempfile, os

        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as f:
            file_path = pathlib.Path(f.name)

        try:
            with patch(
                "aiflow.gui.flow_widget.backend_api.load_workflow",
                side_effect=RuntimeError("parse error"),
            ):
                w._cmd_load_workflow(str(file_path))

            self.assertEqual(w._loaded_from_path, original)
        finally:
            os.unlink(file_path)


# =========================================================================== #
#  _cmd_save_flow                                                               #
# =========================================================================== #


class TestCmdSaveFlow(unittest.TestCase):
    def test_saves_to_workflow_path_when_loaded_from_path_is_none(self):
        w = _make_widget(
            workflow_path="/base/wf", loaded_from=None, graph_label="MyFlow"
        )
        w._cmd_save_flow()

        expected = pathlib.Path("/base/wf") / "MyFlow.py"
        w.graph.save_as_code.assert_called_once_with(expected)

    def test_saves_to_loaded_from_parent_when_set(self):
        w = _make_widget(
            workflow_path="/base/wf",
            loaded_from="/extra/wfs/MyFlow.py",
            graph_label="MyFlow",
        )
        w._cmd_save_flow()

        expected = pathlib.Path("/extra/wfs") / "MyFlow.py"
        w.graph.save_as_code.assert_called_once_with(expected)

    def test_uses_current_graph_label_for_filename(self):
        # If the workflow was renamed after loading, the new name takes effect
        # but the directory comes from _loaded_from_path.
        w = _make_widget(
            workflow_path="/base/wf",
            loaded_from="/extra/wfs/OldName.py",
            graph_label="NewName",
        )
        w._cmd_save_flow()

        expected = pathlib.Path("/extra/wfs") / "NewName.py"
        w.graph.save_as_code.assert_called_once_with(expected)

    def test_save_exception_is_logged_not_raised(self):
        w = _make_widget(workflow_path="/base/wf")
        w.graph.save_as_code.side_effect = OSError("disk full")

        # Must not raise
        w._cmd_save_flow()

        # Error must be logged
        log_calls = [str(c) for c in w._add_log_entry.call_args_list]
        self.assertTrue(any("error" in s for s in log_calls))

    def test_tree_refreshed_on_success(self):
        w = _make_widget(workflow_path="/base/wf")
        w._cmd_save_flow()
        w._refresh_tree_data.assert_called_once()

    def test_tree_not_refreshed_on_failure(self):
        w = _make_widget(workflow_path="/base/wf")
        w.graph.save_as_code.side_effect = OSError("disk full")
        w._cmd_save_flow()
        w._refresh_tree_data.assert_not_called()


# =========================================================================== #
#  _cmd_clear_flow                                                              #
# =========================================================================== #


class TestCmdClearFlow(unittest.TestCase):
    def test_clear_resets_loaded_from_path(self):
        w = _make_widget(loaded_from="/extra/wfs/SomeFlow.py")
        self.assertIsNotNone(w._loaded_from_path)

        from aiflow.core import Graph as _Graph

        with patch(
            "aiflow.gui.flow_widget.Graph", return_value=MagicMock(label="Workflow")
        ):
            w._cmd_clear_flow()

        self.assertIsNone(w._loaded_from_path)

    def test_clear_then_save_targets_workflow_path(self):
        w = _make_widget(
            workflow_path="/base/wf",
            loaded_from="/extra/wfs/SomeFlow.py",
            graph_label="SomeFlow",
        )

        with patch("aiflow.gui.flow_widget.Graph") as mock_graph_cls:
            new_graph = MagicMock()
            new_graph.label = "SomeFlow"
            mock_graph_cls.return_value = new_graph
            w._cmd_clear_flow()

        w._cmd_save_flow()

        expected = pathlib.Path("/base/wf") / "SomeFlow.py"
        w.graph.save_as_code.assert_called_once_with(expected)


# =========================================================================== #
#  _save_root — the Save-directory dropdown                                     #
# =========================================================================== #


class TestSaveRootPrecedence(unittest.TestCase):
    """A picked root outranks both the load directory and workflow_path."""

    def test_save_root_wins_over_workflow_path(self):
        w = _make_widget(workflow_path="/base/wf", graph_label="MyFlow")
        w._save_root = pathlib.Path("/base/wf/sub")

        w._cmd_save_flow()

        w.graph.save_as_code.assert_called_once_with(
            pathlib.Path("/base/wf/sub") / "MyFlow.py"
        )

    def test_save_root_wins_over_loaded_from_path(self):
        # Opening a file is incidental; picking a root is deliberate, so the
        # pick must not be silently ignored on the next Save.
        w = _make_widget(
            workflow_path="/base/wf",
            loaded_from="/extra/wfs/MyFlow.py",
            graph_label="MyFlow",
        )
        w._save_root = pathlib.Path("/base/wf/sub")

        w._cmd_save_flow()

        w.graph.save_as_code.assert_called_once_with(
            pathlib.Path("/base/wf/sub") / "MyFlow.py"
        )

    def test_save_directory_falls_back_in_order(self):
        w = _make_widget(workflow_path="/base/wf")
        self.assertEqual(w._save_directory(), pathlib.Path("/base/wf"))

        w._loaded_from_path = pathlib.Path("/extra/wfs/MyFlow.py")
        self.assertEqual(w._save_directory(), pathlib.Path("/extra/wfs"))

        w._save_root = pathlib.Path("/picked")
        self.assertEqual(w._save_directory(), pathlib.Path("/picked"))


class TestCmdSetSaveRoot(unittest.TestCase):
    def test_accepts_a_directory_inside_the_workflow_root(self, tmp_path=None):
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            sub = pathlib.Path(base) / "project_a"
            sub.mkdir()
            w = _make_widget(workflow_path=base)

            w._cmd_set_save_root(json.dumps({"path": str(sub)}))

            self.assertEqual(w._save_root, sub.resolve())
            w._push_app_state.assert_called_once()

    def test_accepts_a_bare_path_payload(self):
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            w = _make_widget(workflow_path=base)
            w._cmd_set_save_root(base)
            self.assertEqual(w._save_root, pathlib.Path(base).resolve())

    def test_accepts_a_directory_inside_an_extra_root(self):
        import tempfile

        with (
            tempfile.TemporaryDirectory() as base,
            tempfile.TemporaryDirectory() as extra,
        ):
            sub = pathlib.Path(extra) / "shared"
            sub.mkdir()
            w = _make_widget(workflow_path=base)
            w.extra_workflow_paths = [pathlib.Path(extra)]

            w._cmd_set_save_root(json.dumps({"path": str(sub)}))

            self.assertEqual(w._save_root, sub.resolve())

    def test_refuses_a_directory_outside_every_root(self):
        import tempfile

        with (
            tempfile.TemporaryDirectory() as base,
            tempfile.TemporaryDirectory() as other,
        ):
            w = _make_widget(workflow_path=base)

            w._cmd_set_save_root(json.dumps({"path": other}))

            self.assertIsNone(w._save_root)
            logged = " ".join(str(c) for c in w._add_log_entry.call_args_list)
            self.assertIn("error", logged)
            self.assertIn("outside the workflow roots", logged)

    def test_refuses_a_path_that_is_not_a_directory(self):
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            f = pathlib.Path(base) / "MyFlow.py"
            f.write_text("")
            w = _make_widget(workflow_path=base)

            w._cmd_set_save_root(json.dumps({"path": str(f)}))

            self.assertIsNone(w._save_root)

    def test_clears_loaded_from_path(self):
        # Otherwise _save_directory would still prefer nothing — but Load
        # would keep searching the old directory first, which contradicts the
        # root the user just pointed at.
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            w = _make_widget(workflow_path=base, loaded_from="/extra/wfs/MyFlow.py")

            w._cmd_set_save_root(json.dumps({"path": base}))

            self.assertIsNone(w._loaded_from_path)


class TestRestoreFlowSearchOrder(unittest.TestCase):
    def test_save_root_is_searched_first(self):
        import tempfile

        with tempfile.TemporaryDirectory() as base:
            root = pathlib.Path(base)
            picked = root / "picked"
            picked.mkdir()
            # Same label present in both directories: only the search order
            # decides which one is restored.
            (root / "MyFlow.py").write_text("")
            (picked / "MyFlow.py").write_text("")

            w = _make_widget(workflow_path=str(root), graph_label="MyFlow")
            w._save_root = picked
            w.main_widget = MagicMock(recording_enabled=True)

            loaded = MagicMock()
            with patch(
                "aiflow.gui.flow_widget.backend_api.load_workflow",
                return_value=loaded,
            ) as load:
                w._show_workflow_description = MagicMock()
                w._cmd_restore_flow()

            self.assertEqual(load.call_args[0][0], picked / "MyFlow.py")
