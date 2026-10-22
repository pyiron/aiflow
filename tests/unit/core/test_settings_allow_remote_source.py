"""
tests/unit/core/test_settings_allow_remote_source.py
=====================================================
Tests for the ``allow_remote_source_exec`` opt-in setting and its enforcement
in ``PyironFlowWidget._cmd_drop_node``.

All tests use ``__new__`` + manual attribute injection so they run without the
full Jupyter widget stack (same pattern as test_flow_widget_save_path.py).
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from aiflow.gui.flow_widget import PyironFlowWidget
from aiflow.gui.settings_manager import ControlSettings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_SOURCE = """
@as_function_node
def MyNode(x: float):
    out = x * 2
    return out
"""

# The create_node_from_source function is imported inside _cmd_drop_node as:
#   from aiflow.core.node import create_node_from_source
# so we patch it at its definition site.
_PATCH_TARGET = "aiflow.core.node.create_node_from_source"


def _make_widget(allow_remote_source_exec: bool = False) -> PyironFlowWidget:
    """Return a minimal PyironFlowWidget without invoking __init__."""
    w = PyironFlowWidget.__new__(PyironFlowWidget)
    w.main_widget = MagicMock()
    w.main_widget.allow_remote_source_exec = allow_remote_source_exec
    w.graph = MagicMock()
    w.workflow_path = "/tmp/wf"
    w.db = None
    w._add_log_entry = MagicMock()
    w._set_mime_output = MagicMock()
    w.update_gui = MagicMock()
    w.add_node = MagicMock()
    return w


def _payload(*, name="MyNode", source="", import_path="", x=10, y=10) -> str:
    return json.dumps(
        {"name": name, "source": source, "import_path": import_path, "x": x, "y": y}
    )


# ---------------------------------------------------------------------------
# ControlSettings: allow_remote_source_exec field
# ---------------------------------------------------------------------------


class TestControlSettingsAllowRemoteSourceExec(unittest.TestCase):
    """ControlSettings correctly handles allow_remote_source_exec."""

    def test_default_is_false(self):
        s = ControlSettings()
        self.assertFalse(s.allow_remote_source_exec)

    def test_to_dict_includes_field(self):
        s = ControlSettings(allow_remote_source_exec=True)
        d = s.to_dict()
        self.assertIn("allow_remote_source_exec", d)
        self.assertTrue(d["allow_remote_source_exec"])

    def test_from_dict_reads_field(self):
        d = {"allow_remote_source_exec": True}
        s = ControlSettings.from_dict(d)
        self.assertTrue(s.allow_remote_source_exec)

    def test_from_dict_defaults_to_false_when_missing(self):
        s = ControlSettings.from_dict({})
        self.assertFalse(s.allow_remote_source_exec)

    def test_roundtrip_false(self):
        s = ControlSettings(allow_remote_source_exec=False)
        s2 = ControlSettings.from_dict(s.to_dict())
        self.assertFalse(s2.allow_remote_source_exec)

    def test_roundtrip_true(self):
        s = ControlSettings(allow_remote_source_exec=True)
        s2 = ControlSettings.from_dict(s.to_dict())
        self.assertTrue(s2.allow_remote_source_exec)


# ---------------------------------------------------------------------------
# _cmd_drop_node: source exec is blocked by default
# ---------------------------------------------------------------------------


class TestCmdDropNodeSourceGuard(unittest.TestCase):
    """_cmd_drop_node respects allow_remote_source_exec."""

    # ---- source blocked when setting is False --------------------------------

    def test_source_not_executed_when_disabled(self):
        """Source code must NOT be exec'd when allow_remote_source_exec is False."""
        w = _make_widget(allow_remote_source_exec=False)

        with patch(_PATCH_TARGET) as mock_exec:
            w._cmd_drop_node(
                _payload(name="MyNode", source=_VALID_SOURCE, import_path="")
            )
            mock_exec.assert_not_called()

    def test_source_disabled_falls_back_to_import(self):
        """When source exec is disabled but import_path exists, import is used."""
        w = _make_widget(allow_remote_source_exec=False)

        with patch(_PATCH_TARGET) as mock_exec:
            w._cmd_drop_node(
                _payload(
                    name="MyNode", source=_VALID_SOURCE, import_path="some.pkg.MyNode"
                )
            )
            mock_exec.assert_not_called()

        w.add_node.assert_called_once_with(
            "some.pkg.MyNode:MyNode", "MyNode", position={"x": 10.0, "y": 10.0}
        )

    def test_source_disabled_no_import_logs_error(self):
        """When source exec is disabled and no import_path, an error is logged."""
        w = _make_widget(allow_remote_source_exec=False)

        w._cmd_drop_node(_payload(name="MyNode", source=_VALID_SOURCE, import_path=""))

        # Collect all error messages
        error_calls = [
            call.args[1]
            for call in w._add_log_entry.call_args_list
            if call.args[0] == "error"
        ]
        self.assertTrue(error_calls, "Expected at least one error log entry")
        combined = " ".join(error_calls)
        self.assertIn("allow_remote_source_exec", combined)

    # ---- source allowed when setting is True ---------------------------------

    def test_source_executed_when_enabled(self):
        """Source code IS exec'd when allow_remote_source_exec is True."""
        w = _make_widget(allow_remote_source_exec=True)

        fake_node = MagicMock()
        fake_node.label = "MyNode"

        with patch(_PATCH_TARGET, return_value=(fake_node, None)) as mock_exec:
            w._cmd_drop_node(
                _payload(name="MyNode", source=_VALID_SOURCE, import_path="")
            )
            mock_exec.assert_called_once()

        w.graph.add_node.assert_called_once_with(fake_node)
        w.update_gui.assert_called_once()

    def test_source_enabled_falls_back_to_import_on_exec_failure(self):
        """When source exec is enabled but fails, import path is used as fallback."""
        w = _make_widget(allow_remote_source_exec=True)

        with patch(
            _PATCH_TARGET,
            return_value=(None, "SyntaxError: bad source"),
        ):
            w._cmd_drop_node(
                _payload(
                    name="MyNode",
                    source="this is not valid python !!!",
                    import_path="some.pkg.MyNode",
                )
            )

        w.add_node.assert_called_once_with(
            "some.pkg.MyNode:MyNode", "MyNode", position={"x": 10.0, "y": 10.0}
        )


if __name__ == "__main__":
    unittest.main()
