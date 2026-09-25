"""
tests/unit/pyironflow/test_settings_panel.py
============================================
Covers the settings panel's backend half: the expanded ``ControlSettings`` /
``DatabaseConfig``, the keyring-with-env-fallback credential store, the
directory browser behind the path pickers, and the propagation of extra
workflow paths and a database through ``PyironFlow.update_settings``.

The two things these tests exist to keep true:

* **No secret is ever serialised.**  ``DatabaseConfig`` has no password field
  at all and ``settings_data`` carries only presence and origin, so a config
  file or a saved notebook cannot end up holding one.
* **``updateSettings`` reaches the widget.**  It used to be intercepted in
  ``PyironFlow._on_commands_change`` and answered there, which skipped the
  sidebar refresh — changing a path left the tree on the old root.

Widgets are built with ``__new__`` + manual attribute injection so the tests
run without the Jupyter stack, the same pattern as
``test_settings_allow_remote_source.py``.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from unittest.mock import MagicMock, patch

from pyironflow import credentials
from pyironflow.flow_widget import PyironFlowWidget
from pyironflow.gui import PyironFlow
from pyironflow.settings_manager import (
    ControlSettings,
    DatabaseConfig,
    validate_settings,
)


# ---------------------------------------------------------------------------
# Settings serialisation
# ---------------------------------------------------------------------------


class TestControlSettingsRoundTrip(unittest.TestCase):
    def test_extra_workflow_paths_survive_a_round_trip(self):
        settings = ControlSettings(
            workflow_path="/tmp/wf",
            extra_workflow_paths=["/tmp/a", "/tmp/b"],
        )
        restored = ControlSettings.from_dict(settings.to_dict())
        self.assertEqual(restored.extra_workflow_paths, ["/tmp/a", "/tmp/b"])

    def test_extra_workflow_paths_tolerate_junk(self):
        """Config files are hand-edited and outlive the code that wrote them."""
        restored = ControlSettings.from_dict(
            {"extra_workflow_paths": ["/tmp/a", None, 7, "  ", "/tmp/a", "/tmp/b"]}
        )
        # Non-strings dropped, blanks dropped, duplicates collapsed, order kept.
        self.assertEqual(restored.extra_workflow_paths, ["/tmp/a", "/tmp/b"])

    def test_a_bare_string_becomes_a_one_element_list(self):
        restored = ControlSettings.from_dict({"extra_workflow_paths": "/tmp/a"})
        self.assertEqual(restored.extra_workflow_paths, ["/tmp/a"])

    def test_missing_key_gives_an_empty_list_not_none(self):
        restored = ControlSettings.from_dict({})
        self.assertEqual(restored.extra_workflow_paths, [])


class TestDatabaseConfig(unittest.TestCase):
    def _full(self) -> DatabaseConfig:
        return DatabaseConfig(
            type="postgresql",
            host="db.example.org",
            port=5433,
            database="pyiron",
            user="alice",
            table_name="nodes",
            storage_path="/tmp/store",
        )

    def test_to_dict_carries_no_password(self):
        # The dataclass has no password field; this asserts nothing sneaks one
        # in later, because to_dict() is what lands in the config file.
        as_dict = self._full().to_dict()
        for key in as_dict:
            self.assertNotIn("password", key.lower())
        self.assertNotIn("password", json.dumps(as_dict).lower())

    def test_round_trip(self):
        cfg = self._full()
        self.assertEqual(DatabaseConfig.from_dict(cfg.to_dict()), cfg)

    def test_from_dict_tolerates_the_old_three_field_shape(self):
        cfg = DatabaseConfig.from_dict({"type": "postgresql", "host": "h", "port": 1})
        self.assertEqual(cfg.host, "h")
        self.assertEqual(cfg.port, 1)
        self.assertEqual(cfg.table_name, "nodes")  # default filled in
        self.assertIsNone(cfg.database)

    def test_unknown_type_falls_back_to_none(self):
        cfg = DatabaseConfig.from_dict({"type": "mysql", "host": "h"})
        self.assertEqual(cfg.type, "none")
        self.assertFalse(cfg.enabled)

    def test_unparsable_port_falls_back_to_the_default(self):
        cfg = DatabaseConfig.from_dict({"type": "postgresql", "port": "not a number"})
        self.assertEqual(cfg.port, 5432)

    def test_from_dict_of_nothing_is_none(self):
        self.assertIsNone(DatabaseConfig.from_dict(None))
        self.assertIsNone(DatabaseConfig.from_dict({}))

    def test_secret_key_distinguishes_two_connections(self):
        a = self._full()
        b = DatabaseConfig.from_dict({**a.to_dict(), "database": "other"})
        # Keyed by the whole identity, so switching databases cannot silently
        # reuse the other one's password.
        self.assertNotEqual(a.secret_key(), b.secret_key())


class TestValidation(unittest.TestCase):
    def test_a_missing_extra_path_is_warned_about_by_name(self):
        _, warnings_list = validate_settings(
            ControlSettings(extra_workflow_paths=["/definitely/not/here"])
        )
        self.assertTrue(
            any("/definitely/not/here" in w for w in warnings_list), warnings_list
        )

    def test_an_incomplete_database_is_warned_about(self):
        _, warnings_list = validate_settings(
            ControlSettings(database=DatabaseConfig(type="postgresql", host="h"))
        )
        self.assertTrue(warnings_list)


# ---------------------------------------------------------------------------
# Credentials: keyring → environment → nothing
# ---------------------------------------------------------------------------


class _FakeKeyring:
    """Just enough of the keyring API, with a switch for a broken backend."""

    def __init__(self, store=None, raises=False):
        self.store = store or {}
        self.raises = raises

    def get_password(self, service, username):
        if self.raises:
            raise RuntimeError("no credential store")
        return self.store.get((service, username))

    def set_password(self, service, username, value):
        if self.raises:
            raise RuntimeError("no credential store")
        self.store[(service, username)] = value

    def delete_password(self, service, username):
        if self.raises:
            raise RuntimeError("no credential store")
        del self.store[(service, username)]  # raises KeyError when absent

    def get_keyring(self):
        return self


class TestCredentialResolution(unittest.TestCase):
    def _with(self, keyring_obj, env):
        return (
            patch.object(credentials, "_keyring", return_value=keyring_obj),
            patch.dict("os.environ", env, clear=True),
        )

    def test_keyring_wins_over_the_environment(self):
        kr = _FakeKeyring({("openai", "api_key"): "from-keyring"})
        p1, p2 = self._with(kr, {"OPENAI_API_KEY": "from-env"})
        with p1, p2:
            value, source = credentials.get_slot("openai_api_key")
        self.assertEqual(value, "from-keyring")
        self.assertEqual(source, "keyring")

    def test_environment_answers_when_the_keyring_is_empty(self):
        p1, p2 = self._with(_FakeKeyring(), {"OPENAI_API_KEY": "from-env"})
        with p1, p2:
            value, source = credentials.get_slot("openai_api_key")
        self.assertEqual(value, "from-env")
        self.assertEqual(source, "env:OPENAI_API_KEY")

    def test_nothing_anywhere_is_reported_as_none(self):
        p1, p2 = self._with(_FakeKeyring(), {})
        with p1, p2:
            value, source = credentials.get_slot("openai_api_key")
        self.assertIsNone(value)
        self.assertEqual(source, "none")

    def test_a_whitespace_only_entry_counts_as_absent(self):
        """A cleared field must not read back as a key made of spaces."""
        kr = _FakeKeyring({("openai", "api_key"): "   "})
        p1, p2 = self._with(kr, {})
        with p1, p2:
            value, source = credentials.get_slot("openai_api_key")
        self.assertIsNone(value)
        self.assertEqual(source, "none")

    def test_a_raising_keyring_degrades_to_the_environment(self):
        """A machine with no credential store must still open the panel."""
        p1, p2 = self._with(
            _FakeKeyring(raises=True), {"ANTHROPIC_API_KEY": "from-env"}
        )
        with p1, p2:
            value, source = credentials.get_slot("anthropic_api_key")
        self.assertEqual(value, "from-env")
        self.assertEqual(source, "env:ANTHROPIC_API_KEY")

    def test_status_reports_presence_and_origin_but_no_value(self):
        kr = _FakeKeyring({("openai", "api_key"): "sk-secret"})
        p1, p2 = self._with(kr, {})
        with p1, p2, patch.object(credentials, "keyring_available", return_value=True):
            status = credentials.slot_status("openai_api_key")
        self.assertEqual(status, {"present": True, "source": "keyring", "writable": True})
        self.assertNotIn("sk-secret", json.dumps(status))

    def test_an_unknown_slot_is_refused_rather_than_used_as_a_service(self):
        self.assertEqual(credentials.get_slot("../../etc/passwd"), (None, "none"))
        self.assertFalse(credentials.set_slot("../../etc/passwd", "x"))

    def test_deleting_an_absent_entry_still_reports_success(self):
        """The caller asked for the slot to end up empty, and it is."""
        with patch.object(credentials, "_keyring", return_value=_FakeKeyring()):
            self.assertTrue(credentials.clear_slot("openai_api_key"))

    def test_the_db_password_is_keyed_by_the_connection(self):
        kr = _FakeKeyring()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        with patch.object(credentials, "_keyring", return_value=kr), patch.object(
            credentials, "keyring_available", return_value=True
        ), patch.dict("os.environ", {}, clear=True):
            credentials.set_db_password(cfg.secret_key(), "pw")
            self.assertEqual(credentials.get_db_password(cfg.secret_key())[0], "pw")
            # A different database is a different secret.
            other = DatabaseConfig.from_dict({**cfg.to_dict(), "database": "other"})
            self.assertIsNone(credentials.get_db_password(other.secret_key())[0])

    def test_pgpassword_is_the_db_fallback(self):
        with patch.object(
            credentials, "_keyring", return_value=_FakeKeyring()
        ), patch.dict("os.environ", {"PGPASSWORD": "env-pw"}, clear=True):
            value, source = credentials.get_db_password("u@h:5432/d")
        self.assertEqual(value, "env-pw")
        self.assertEqual(source, "env:PGPASSWORD")


# ---------------------------------------------------------------------------
# Directory browser
# ---------------------------------------------------------------------------


def _browse_widget() -> PyironFlowWidget:
    w = PyironFlowWidget.__new__(PyironFlowWidget)
    w.flow_widget = MagicMock()
    w._add_log_entry = MagicMock()
    return w


def _browse(widget, **request) -> dict:
    widget._cmd_browse_dir(json.dumps(request))
    return json.loads(widget.flow_widget.browse_data)


class TestBrowseDir(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name).resolve()
        (self.root / "beta").mkdir()
        (self.root / "Alpha").mkdir()
        (self.root / "a_file.py").write_text("x = 1")
        self.addCleanup(self._tmp.cleanup)

    def test_lists_only_directories_sorted_case_insensitively(self):
        result = _browse(_browse_widget(), field="nodes_path", path=str(self.root))
        self.assertEqual([d["name"] for d in result["dirs"]], ["Alpha", "beta"])
        self.assertEqual(result["field"], "nodes_path")
        self.assertEqual(result["path"], str(self.root))
        self.assertEqual(result["error"], "")

    def test_the_parent_is_offered_so_the_user_can_go_up(self):
        result = _browse(_browse_widget(), field="f", path=str(self.root / "beta"))
        self.assertEqual(result["parent"], str(self.root))

    def test_a_file_browses_its_directory(self):
        """Path fields often point at a module rather than its folder."""
        result = _browse(_browse_widget(), field="f", path=str(self.root / "a_file.py"))
        self.assertEqual(result["path"], str(self.root))

    def test_a_missing_path_falls_back_to_home_and_says_so(self):
        result = _browse(_browse_widget(), field="f", path=str(self.root / "nope"))
        self.assertEqual(result["path"], str(pathlib.Path.home().resolve()))
        self.assertIn("does not exist", result["error"])

    def test_an_empty_path_opens_at_home(self):
        result = _browse(_browse_widget(), field="f", path="")
        self.assertEqual(result["path"], str(pathlib.Path.home().resolve()))

    def test_a_tilde_is_expanded(self):
        result = _browse(_browse_widget(), field="f", path="~")
        self.assertEqual(result["path"], str(pathlib.Path.home().resolve()))

    def test_a_failure_still_answers_the_field_that_asked(self):
        widget = _browse_widget()
        with patch(
            "pyironflow.backend_api.get_file_tree", side_effect=OSError("boom")
        ):
            result = _browse(widget, field="nodes_path", path=str(self.root))
        self.assertEqual(result["field"], "nodes_path")
        self.assertIn("boom", result["error"])
        self.assertEqual(result["dirs"], [])


# ---------------------------------------------------------------------------
# settings_data never carries a secret
# ---------------------------------------------------------------------------


class TestSettingsPush(unittest.TestCase):
    def _widget(self, settings: ControlSettings) -> PyironFlowWidget:
        w = PyironFlowWidget.__new__(PyironFlowWidget)
        w.flow_widget = MagicMock()
        w._add_log_entry = MagicMock()
        w.main_widget = MagicMock()
        w.main_widget.get_settings.return_value = settings
        return w

    def test_the_push_carries_presence_and_origin_only(self):
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        widget = self._widget(ControlSettings(database=cfg))
        with patch(
            "pyironflow.credentials.db_password_status",
            return_value={"present": True, "source": "keyring", "writable": True},
        ):
            widget._cmd_get_settings()
        payload = json.loads(widget.flow_widget.settings_data)
        self.assertEqual(payload["database_password"]["source"], "keyring")
        self.assertTrue(payload["database_password"]["present"])
        self.assertNotIn("password", json.dumps(payload["database"]).lower())

    def test_no_database_means_no_password(self):
        widget = self._widget(ControlSettings(database=None))
        widget._cmd_get_settings()
        payload = json.loads(widget.flow_widget.settings_data)
        self.assertEqual(
            payload["database_password"], {"present": False, "source": "none"}
        )


class TestDatabaseDefaults(unittest.TestCase):
    """The form's starting values for an unconfigured database."""

    def test_the_os_account_is_offered_for_user_and_database(self):
        """The one field the browser cannot guess, and the usual local setup."""
        with patch("getpass.getuser", return_value="alice"):
            defaults = PyironFlowWidget._db_defaults()
        self.assertEqual(defaults["user"], "alice")
        self.assertEqual(defaults["database"], "alice")
        self.assertEqual(defaults["host"], "localhost")
        self.assertEqual(defaults["port"], 5432)

    def test_an_unnameable_account_is_not_an_error(self):
        """getuser() raises when there is no passwd entry and no env var."""
        with patch("getpass.getuser", side_effect=KeyError("no such user")):
            self.assertEqual(PyironFlowWidget._db_defaults()["user"], "")


# ---------------------------------------------------------------------------
# The database password command
# ---------------------------------------------------------------------------


class TestSetDbPassword(unittest.TestCase):
    """``db_password`` is addressed like a credential slot but is not one.

    Its keyring username is the connection identity, so the request has to
    carry the config it belongs to — which is why it cannot go through
    ``credentials.SLOTS`` the way the API keys do.
    """

    def _widget(self, live_cfg=None) -> PyironFlowWidget:
        w = PyironFlowWidget.__new__(PyironFlowWidget)
        w.flow_widget = MagicMock()
        w._add_log_entry = MagicMock()
        # Keep the real keyring out of it: the re-push of settings_data only
        # needs *a* presence dict, and reading the machine's keychain would
        # make the result depend on the developer's environment.
        w._db_password_status = MagicMock(return_value={"present": True, "source": "keyring"})
        w.main_widget = MagicMock()
        w.main_widget.database_config = live_cfg
        w.main_widget.get_settings.return_value = ControlSettings(database=live_cfg)
        w.main_widget._apply_database_config.return_value = (True, "connected")
        return w

    def _cfg(self, **overrides) -> DatabaseConfig:
        return DatabaseConfig.from_dict(
            {
                "type": "postgresql",
                "host": "h",
                "port": 5432,
                "database": "d",
                "user": "u",
                **overrides,
            }
        )

    def _request(self, cfg, value="pw") -> str:
        return json.dumps(
            {"slot": "db_password", "value": value, "database": cfg.to_dict()}
        )

    def test_the_password_is_stored_under_the_connection_identity(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch(
            "pyironflow.credentials.set_db_password", return_value=True
        ) as store:
            widget._cmd_set_credential(self._request(cfg))
        store.assert_called_once_with(cfg.secret_key(), "pw")

    def test_the_command_channel_is_cleared_so_the_value_does_not_persist(self):
        """`commands` is synced and can be saved with the notebook."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("pyironflow.credentials.set_db_password", return_value=True):
            widget._cmd_set_credential(self._request(cfg))
        self.assertEqual(widget.flow_widget.commands, "")

    def test_no_secret_reaches_the_status_payload(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("pyironflow.credentials.set_db_password", return_value=True):
            widget._cmd_set_credential(self._request(cfg, value="hunter2"))
        self.assertNotIn("hunter2", widget.flow_widget.settings_status)
        self.assertNotIn("hunter2", widget.flow_widget.settings_data)

    def test_a_password_only_change_reconnects(self):
        """update_settings compares configs, and the password is not in one."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("pyironflow.credentials.set_db_password", return_value=True):
            widget._cmd_set_credential(self._request(cfg))
        widget.main_widget._apply_database_config.assert_called_once_with(cfg)

    def test_a_config_change_leaves_the_reconnect_to_update_settings(self):
        """Otherwise the old config would be tried with the new password."""
        widget = self._widget(self._cfg(host="old-host"))
        with patch("pyironflow.credentials.set_db_password", return_value=True):
            widget._cmd_set_credential(self._request(self._cfg(host="new-host")))
        widget.main_widget._apply_database_config.assert_not_called()

    def test_an_unconfigured_database_is_refused(self):
        widget = self._widget(None)
        with patch("pyironflow.credentials.set_db_password") as store:
            widget._cmd_set_credential(
                json.dumps({"slot": "db_password", "value": "pw", "database": None})
            )
        store.assert_not_called()
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "error")

    def test_no_keyring_backend_says_so_instead_of_claiming_success(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("pyironflow.credentials.set_db_password", return_value=False):
            widget._cmd_set_credential(self._request(cfg))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "error")
        self.assertIn("PGPASSWORD", status["message"])

    def test_clearing_goes_through_the_same_connection_identity(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("pyironflow.credentials.clear_db_password") as clear:
            widget._cmd_clear_credential(
                json.dumps({"slot": "db_password", "database": cfg.to_dict()})
            )
        clear.assert_called_once_with(cfg.secret_key())


class TestSetApiKey(unittest.TestCase):
    def _widget(self) -> PyironFlowWidget:
        w = PyironFlowWidget.__new__(PyironFlowWidget)
        w.flow_widget = MagicMock()
        w._add_log_entry = MagicMock()
        w.main_widget = MagicMock()
        # The full credential picture reads the real keyring; the tests below
        # are about what the *action* reports, so stub the picture out.
        w._push_credential_status = MagicMock()
        return w

    def test_an_api_key_never_reaches_the_status_payload(self):
        widget = self._widget()
        with patch("pyironflow.credentials.set_slot", return_value=True):
            widget._cmd_set_credential(
                json.dumps({"slot": "openai_api_key", "value": "sk-secret"})
            )
        self.assertNotIn("sk-secret", widget.flow_widget.settings_status)
        self.assertEqual(widget.flow_widget.commands, "")

    def test_an_unknown_slot_is_refused(self):
        widget = self._widget()
        with patch("pyironflow.credentials.set_slot") as store:
            widget._cmd_set_credential(
                json.dumps({"slot": "../../etc/passwd", "value": "x"})
            )
        store.assert_not_called()
        self.assertEqual(json.loads(widget.flow_widget.settings_status)["status"], "error")

    def test_clearing_warns_when_the_environment_still_supplies_the_key(self):
        """Removing it from the keyring does not unset an env var."""
        widget = self._widget()
        with patch("pyironflow.credentials.clear_slot", return_value=True), patch(
            "pyironflow.credentials.slot_status",
            return_value={
                "present": True,
                "source": "env:OPENAI_API_KEY",
                "writable": True,
            },
        ):
            widget._cmd_clear_credential(json.dumps({"slot": "openai_api_key"}))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "warning")
        self.assertIn("OPENAI_API_KEY", status["message"])


# ---------------------------------------------------------------------------
# Propagation through PyironFlow.update_settings
# ---------------------------------------------------------------------------


def _fake_gui(tabs: int = 2) -> PyironFlow:
    gui = PyironFlow.__new__(PyironFlow)
    gui.debug = False
    gui.force_module_reload = None
    gui.hash_nodes = False
    gui.workflow_path = ""
    gui.nodes_path = ""
    gui.extra_workflow_paths = []
    gui.allow_remote_source_exec = False
    gui.recording_enabled = True
    gui.database_config = None
    gui.db = None
    gui.wf_widgets = []
    for _ in range(tabs):
        widget = MagicMock()
        widget.graph = MagicMock()
        gui.wf_widgets.append(widget)
    return gui


class TestUpdateSettingsPropagation(unittest.TestCase):
    def test_extra_paths_reach_every_tab_as_path_objects(self):
        gui = _fake_gui()
        settings = ControlSettings(extra_workflow_paths=["/tmp/a", "/tmp/b"])
        with patch("pyironflow.gui.save_settings"):
            gui.update_settings(settings)
        self.assertEqual(gui.extra_workflow_paths, ["/tmp/a", "/tmp/b"])
        for widget in gui.wf_widgets:
            # PyironFlowWidget keeps these as Path objects, not strings — a
            # list of str here reads as working and then fails on the first
            # `/` join in the sidebar tree builder.
            self.assertEqual(
                widget.extra_workflow_paths,
                [pathlib.Path("/tmp/a"), pathlib.Path("/tmp/b")],
            )

    def test_a_connected_database_is_attached_to_every_tab(self):
        gui = _fake_gui()
        fake_db = object()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        with patch("pyironflow.gui.save_settings"), patch(
            "pyironflow.database_connect.connect", return_value=fake_db
        ), patch("pyironflow.credentials.get_db_password", return_value=("pw", "keyring")):
            ok, _ = gui.update_settings(ControlSettings(database=cfg))
        self.assertTrue(ok)
        self.assertIs(gui.db, fake_db)
        for widget in gui.wf_widgets:
            self.assertIs(widget.db, fake_db)
            self.assertIs(widget.graph._db, fake_db)

    def test_a_failed_connect_keeps_the_previous_database(self):
        """A typo in the host must not silently detach a working connection."""
        from pyironflow.database_connect import DatabaseConnectError

        gui = _fake_gui()
        previous = object()
        gui.db = previous
        for widget in gui.wf_widgets:
            widget.db = previous
        cfg = DatabaseConfig(
            type="postgresql", host="typo", port=5432, database="d", user="u"
        )
        with patch("pyironflow.gui.save_settings"), patch(
            "pyironflow.database_connect.connect",
            side_effect=DatabaseConnectError("host not found"),
        ), patch("pyironflow.credentials.get_db_password", return_value=(None, "none")):
            ok, message = gui.update_settings(ControlSettings(database=cfg))
        self.assertFalse(ok)
        self.assertIn("host not found", message)
        self.assertIs(gui.db, previous)
        for widget in gui.wf_widgets:
            self.assertIs(widget.db, previous)

    def test_an_unchanged_database_is_not_reconnected(self):
        """init() touches the server on every call, so re-saving must be cheap."""
        gui = _fake_gui()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        gui.database_config = cfg
        connect = MagicMock()
        with patch("pyironflow.gui.save_settings"), patch(
            "pyironflow.database_connect.connect", connect
        ):
            gui.update_settings(
                ControlSettings(database=DatabaseConfig.from_dict(cfg.to_dict()))
            )
        connect.assert_not_called()

    def test_selecting_no_database_detaches_it(self):
        gui = _fake_gui()
        gui.db = object()
        gui.database_config = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        with patch("pyironflow.gui.save_settings"):
            ok, _ = gui.update_settings(ControlSettings(database=None))
        self.assertTrue(ok)
        self.assertIsNone(gui.db)
        for widget in gui.wf_widgets:
            self.assertIsNone(widget.db)
            self.assertIsNone(widget.graph._db)


# ---------------------------------------------------------------------------
# Command routing (regression)
# ---------------------------------------------------------------------------


class TestSettingsCommandRouting(unittest.TestCase):
    """``getSettings`` / ``updateSettings`` must reach ``dispatch_command``.

    ``PyironFlow._on_commands_change`` used to answer both itself and return,
    so ``_cmd_update_settings`` never ran — and with it neither the sidebar
    refresh nor the canvas redraw. Changing a path in Settings then left the
    tree pointing at the old root until the kernel was restarted.
    """

    def _gui_with_observer(self) -> PyironFlow:
        gui = PyironFlow.__new__(PyironFlow)
        gui.wf_widgets = [MagicMock()]
        gui.active_tab_index = 0
        gui._shared_flow_widget = MagicMock()
        return gui

    def _dispatched(self, command: str, payload: str) -> tuple[str, str]:
        gui = self._gui_with_observer()
        gui._on_commands_change({"new": f"{command}: {payload} - 1700000000"})
        widget = gui.wf_widgets[0]
        widget.dispatch_command.assert_called_once()
        return widget.dispatch_command.call_args[0][:2]

    def test_update_settings_is_dispatched_not_intercepted(self):
        command, payload = self._dispatched("updateSettings", '{"debug": true}')
        self.assertEqual(command, "updateSettings")
        self.assertEqual(payload, '{"debug": true}')

    def test_get_settings_is_dispatched_not_intercepted(self):
        command, _ = self._dispatched("getSettings", "")
        self.assertEqual(command, "getSettings")


if __name__ == "__main__":
    unittest.main()
