"""
tests/unit/gui/test_settings_panel.py
============================================
Covers the settings panel's backend half: the expanded ``ControlSettings`` /
``DatabaseConfig``, the keyring-with-env-fallback credential store, the
directory browser behind the path pickers, and the propagation of extra
workflow paths and a database through ``PyironFlow.update_settings``.

The two things these tests exist to keep true:

* **No secret is ever serialised where it does not belong.**  ``DatabaseConfig``
  has no password field at all and ``settings_data`` carries only presence and
  origin, so a saved notebook cannot end up holding one.  On a machine with no
  usable keyring the config file *does* hold the password — in its own
  ``secrets`` section, at mode ``0600`` — and the tests below pin both the
  separation and the mode.
* **``updateSettings`` reaches the widget.**  It used to be intercepted in
  ``PyironFlow._on_commands_change`` and answered there, which skipped the
  sidebar refresh — changing a path left the tree on the old root.

Widgets are built with ``__new__`` + manual attribute injection so the tests
run without the Jupyter stack, the same pattern as
``test_settings_allow_remote_source.py``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import stat
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

import pytest

from aiflow.ai import llm_settings
from aiflow.ai import settings as ai_settings
from aiflow.ai.settings import AssistantConfig
from aiflow.core import secrets as core_secrets
from aiflow.core import settings as core_settings
from aiflow.gui import credentials, node_catalog_client, settings_manager
from aiflow.gui.flow_widget import PyironFlowWidget
from aiflow.gui.gui import PyironFlow
from aiflow.gui.gui_config import GUILayout
from aiflow.gui.settings_manager import (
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

    def test_the_default_settings_can_be_saved(self):
        """The default workflow path is a ``Path``; stored as-is it made
        ``json.dump`` fail halfway, leaving a truncated config file behind."""
        settings_manager.save_section("AI", {"model": "m"})
        self.assertTrue(
            settings_manager.save_settings(settings_manager.get_default_settings())
        )
        data = json.loads(core_settings.config_path().read_text())
        self.assertEqual(data["AI"], {"model": "m"})
        self.assertIsInstance(data["gui"]["workflow_path"], str)


class TestNodeCatalogUrl(unittest.TestCase):
    """The catalog URL replaces setting SIM_ATLAS_API_URL by hand."""

    def test_it_survives_a_round_trip(self):
        settings = ControlSettings(node_catalog_url="https://host/api/v1")
        restored = ControlSettings.from_dict(settings.to_dict())
        self.assertEqual(restored.node_catalog_url, "https://host/api/v1")

    def test_a_config_written_before_the_field_existed_reads_as_empty(self):
        self.assertEqual(ControlSettings.from_dict({}).node_catalog_url, "")

    def test_a_trailing_slash_is_stripped(self):
        """The client builds "<base>/search"; a kept slash gives "//search"."""
        restored = ControlSettings.from_dict(
            {"node_catalog_url": "  https://host/api/v1/  "}
        )
        self.assertEqual(restored.node_catalog_url, "https://host/api/v1")

    def test_a_url_with_no_scheme_is_warned_about(self):
        _, warnings_list = validate_settings(
            ControlSettings(node_catalog_url="host/api/v1")
        )
        self.assertTrue(any("http://" in w for w in warnings_list))

    def test_a_url_with_no_version_prefix_is_warned_about(self):
        # The mistake that makes every search come back empty instead of
        # failing, because the base is what endpoints are formed relative to.
        _, warnings_list = validate_settings(
            ControlSettings(node_catalog_url="https://host")
        )
        self.assertTrue(any("version" in w for w in warnings_list))

    def test_a_well_formed_url_is_not_warned_about(self):
        _, warnings_list = validate_settings(
            ControlSettings(node_catalog_url="https://host/api/v1")
        )
        self.assertEqual(warnings_list, [])

    def test_no_url_is_not_warned_about(self):
        _, warnings_list = validate_settings(ControlSettings())
        self.assertEqual(warnings_list, [])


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
# Saved settings survive a restart, and saving one never loses another
# ---------------------------------------------------------------------------
#
# Each setting is saved the way the panel saves it and read back the way its
# consumer reads it, from a fresh object, so these tests hold however the config
# file is laid out.


@pytest.fixture
def db_passwords() -> list:
    """The password of every database connection attempted, in order."""
    return []


@pytest.fixture
def restart(monkeypatch, register_node_libraries, db_passwords):
    """``restart()`` is a fresh ``PyironFlow()`` reading what was saved.

    No database server is reachable (a configured database is recorded but not
    attached; the password tried is appended to ``db_passwords``), and what
    ``PyironFlow`` changes in ``os.environ`` and ``sys.path`` is undone
    afterwards.
    """
    from aiflow.gui import database_connect

    def no_server(cfg, password):
        db_passwords.append(password)
        raise database_connect.DatabaseConnectError("no database server in tests")

    register_node_libraries()
    monkeypatch.setattr(database_connect, "connect", no_server)
    monkeypatch.setattr(sys, "path", list(sys.path))
    with patch.dict(os.environ):
        yield PyironFlow


def _send(gui: PyironFlow, command: str, payload: str = "") -> None:
    """Send *command* the way the frontend does, through the shared widget."""
    gui._shared_flow_widget.commands = f"{command}: {payload} - {time.time_ns()}"


_CONTROL_FIELDS = (
    "debug",
    "force_module_reload",
    "workflow_path",
    "nodes_path",
    "extra_workflow_paths",
    "allow_remote_source_exec",
    "recording_enabled",
    "node_catalog_url",
)


def _save_control(gui, values: dict) -> None:
    gui.update_settings(dataclasses.replace(gui.get_settings(), **values))


def _read_control(gui) -> dict:
    settings = gui.get_settings()
    return {name: getattr(settings, name) for name in _CONTROL_FIELDS}


def _save_database(gui, cfg: DatabaseConfig) -> None:
    gui.update_settings(dataclasses.replace(gui.get_settings(), database=cfg))


def _read_database(gui) -> DatabaseConfig | None:
    return gui.get_settings().database


def _save_layout(gui, layout: GUILayout) -> None:
    """The panel has no control for it: the user edits ``gui.layout`` by hand."""
    section = core_settings.load_section("gui")
    core_settings.save_section("gui", {**section, "layout": dataclasses.asdict(layout)})


def _read_layout(gui) -> GUILayout:
    return gui.gui_layout


def _save_assistant(gui, config: AssistantConfig) -> None:
    _send(gui, "ai_set_config", json.dumps(config.to_dict()))


def _read_assistant(gui) -> AssistantConfig:
    return ai_settings.load_config()


def _save_endpoint(gui, url: str) -> None:
    _send(gui, "set_ai_endpoint", json.dumps({"openai_base_url": url}))


def _read_endpoint(gui) -> str:
    """The configured endpoint, ``""`` when the default is used."""
    url = ai_settings.get_api_base()
    return "" if url == ai_settings.DEFAULT_API_BASE else url


def _save_secret(gui, value: str | None) -> None:
    """Store a key in the panel (no keyring here), or clear it for ``None``."""
    if value is None:
        _send(gui, "clear_credential", json.dumps({"slot": "openai_api_key"}))
    else:
        _SECRETS[0].store(gui, value)


def _read_secret(gui) -> str | None:
    return credentials.get_slot("openai_api_key")[0]


#: How each setting is saved (from the panel) and read back (by its consumer).
_SETTINGS = {
    "control": (_save_control, _read_control),
    "database": (_save_database, _read_database),
    "layout": (_save_layout, _read_layout),
    "assistant": (_save_assistant, _read_assistant),
    "endpoint": (_save_endpoint, _read_endpoint),
    "secret": (_save_secret, _read_secret),
}


def _control(tmp: pathlib.Path, **changes) -> dict:
    """Every control field, with explicit paths and *changes* on top."""
    return {
        "debug": False,
        "force_module_reload": None,
        "workflow_path": str(tmp / "wf"),
        "nodes_path": str(tmp / "nodes"),
        "extra_workflow_paths": [],
        "allow_remote_source_exec": False,
        "recording_enabled": True,
        "node_catalog_url": "",
        **changes,
    }


#: Non-default values for each setting, as ``(id, make(tmp_path))``.
_VALUES = {
    "control": [
        ("debug", lambda t: _control(t, debug=True)),
        ("reload-forced", lambda t: _control(t, force_module_reload=True)),
        ("reload-off", lambda t: _control(t, force_module_reload=False)),
        (
            "paths",
            lambda t: _control(
                t,
                workflow_path=str(t / "other_wf"),
                nodes_path=str(t / "other_nodes"),
                extra_workflow_paths=[str(t / "extra_a"), str(t / "extra_b")],
            ),
        ),
        ("remote-exec", lambda t: _control(t, allow_remote_source_exec=True)),
        ("recording-off", lambda t: _control(t, recording_enabled=False)),
        (
            "catalog",
            lambda t: _control(t, node_catalog_url="https://catalog.example/api/v1"),
        ),
    ],
    "database": [
        (
            "postgresql",
            lambda t: DatabaseConfig(
                type="postgresql",
                host="db.example.org",
                port=5433,
                database="pyiron",
                user="alice",
                table_name="results",
                storage_path=str(t / "db_storage"),
            ),
        ),
        (
            "postgresql-local",
            lambda t: DatabaseConfig(
                type="postgresql", host="localhost", database="bob", user="bob"
            ),
        ),
        ("none", lambda t: None),
    ],
    "layout": [
        ("custom", lambda t: GUILayout(1000, 600, 300)),
        ("tall", lambda t: GUILayout(flow_widget_height=1100)),
        ("default", lambda t: GUILayout()),
    ],
    "assistant": [
        (
            "openai",
            lambda t: AssistantConfig(
                backend="openai",
                model="gpt-4o-mini",
                mode="edit",
                verify="constructs",
                max_repairs=1,
                use_tools=False,
                exec_timeout_s=30,
                agent_timeout_s=60,
                max_budget_usd=0.5,
                optimize=False,
            ),
        ),
        ("claude-code", lambda t: AssistantConfig(model="opus", max_repairs=7)),
    ],
    "endpoint": [
        ("remote", lambda t: "https://llm.example.org/v1"),
        ("local", lambda t: "http://localhost:11434/v1"),
        ("reset", lambda t: ""),
    ],
    "secret": [
        ("one", lambda t: "sk-one"),
        ("other", lambda t: "sk-other"),
        ("cleared", lambda t: None),
    ],
}


@pytest.mark.parametrize(
    "setting, make",
    [
        pytest.param(setting, make, id=f"{setting}-{name}")
        for setting, values in _VALUES.items()
        for name, make in values
    ],
)
def test_a_saved_setting_reads_back_after_a_restart(setting, make, restart, tmp_path):
    save, read = _SETTINGS[setting]
    value = make(tmp_path)

    save(restart(), value)

    assert read(restart()) == value


def test_saving_one_setting_keeps_the_others(restart, tmp_path):
    """Every setting shares one file; a save must replace only its own part.

    Every setting is saved, then each of its other values in turn, including
    clearing it, and everything is read back after each save.
    """
    expected = {setting: values[0][1](tmp_path) for setting, values in _VALUES.items()}
    gui = restart()
    for setting, (save, _) in _SETTINGS.items():
        save(gui, expected[setting])

    for setting, (save, _) in _SETTINGS.items():
        for name, make in _VALUES[setting][1:]:
            expected[setting] = make(tmp_path)
            save(gui, expected[setting])

            after = restart()
            read_back = {s: read(after) for s, (_, read) in _SETTINGS.items()}
            assert read_back == expected, f"after saving {setting}-{name}"


# ---------------------------------------------------------------------------
# Default paths, and PyironFlow arguments over the saved settings
# ---------------------------------------------------------------------------


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    """An isolated config file, and ``sys.path`` restored afterwards:
    ``PyironFlow`` puts the parent of its ``nodes_path`` on it."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    return core_settings.config_path()


def _unchosen_paths(source) -> tuple[str, str]:
    """``(workflow_path, nodes_path)`` *source* settles on when the user chose
    neither.

    The GUI meets an unchosen path in two ways: no config file at all, or a
    saved one whose paths are empty.
    """
    if source == "get_default_settings":
        settings = settings_manager.get_default_settings()
        return settings.workflow_path, settings.nodes_path
    if source == "PyironFlow, paths saved empty":
        core_settings.save_section("gui", {"workflow_path": "", "nodes_path": ""})
    gui = PyironFlow()
    return gui.workflow_path, gui.nodes_path


SOURCES = [
    "get_default_settings",
    "PyironFlow, no gui section",
    "PyironFlow, paths saved empty",
]


@pytest.mark.parametrize("source", SOURCES)
def test_the_default_nodes_path_is_the_first_registered_library(
    source, config_path, tmp_path, register_node_libraries, configured_storage_root
):
    from aiflow.ai.node_library import NodeLibrary

    first, second = tmp_path / "first_nodes", tmp_path / "second_nodes"
    first.mkdir()
    second.mkdir()
    register_node_libraries(
        NodeLibrary(name="first_nodes", root=first),
        NodeLibrary(name="second_nodes", root=second),
    )

    workflow_path, nodes_path = _unchosen_paths(source)
    assert pathlib.Path(nodes_path) == first
    assert workflow_path == str(configured_storage_root.workflows)


@pytest.mark.parametrize("source", SOURCES)
def test_without_a_registered_library_both_default_paths_are_the_workflow_storage(
    source, config_path, register_node_libraries, configured_storage_root
):
    """As configured when the GUI starts, not when aiflow was imported."""
    register_node_libraries()

    expected = str(configured_storage_root.workflows)
    assert _unchosen_paths(source) == (expected, expected)


def test_a_chosen_nodes_path_wins_over_the_registered_library(
    config_path, tmp_path, register_node_libraries
):
    from aiflow.ai.node_library import NodeLibrary

    library, chosen = tmp_path / "lib_nodes", tmp_path / "chosen"
    library.mkdir()
    chosen.mkdir()
    register_node_libraries(NodeLibrary(name="lib_nodes", root=library))
    wf = str(tmp_path / "wf")

    assert PyironFlow(workflow_path=wf, nodes_path=str(chosen)).nodes_path == str(
        chosen
    )
    config_path.write_text(json.dumps({"gui": {"nodes_path": str(chosen)}}))
    assert PyironFlow(workflow_path=wf).nodes_path == str(chosen)


#: Each ``PyironFlow`` argument that has a saved setting, with two different
#: values for it, one of them falsy where the type has one.
_ARGUMENTS = {
    "debug": lambda t: (True, False),
    "force_module_reload": lambda t: (True, False),
    "workflow_path": lambda t: (str(t / "wf_a"), str(t / "wf_b")),
    "nodes_path": lambda t: (str(t / "nodes_a"), str(t / "nodes_b")),
    "extra_workflow_paths": lambda t: (
        [str(t / "extra_a"), str(t / "extra_b")],
        [],
    ),
    "gui_layout": lambda t: (GUILayout(1000, 600, 300), GUILayout(1400, 900, 500)),
}


def _save_argument(name: str, value) -> None:
    """Save *value* as the setting behind the argument *name*."""
    if name == "gui_layout":
        core_settings.save_section("gui", {"layout": dataclasses.asdict(value)})
    else:
        core_settings.save_section("gui", {name: value})


#: Where each argument takes effect: the open tab, or the shared canvas.
#: ``debug`` has no consumer beyond the GUI itself.
_APPLIED = {
    "debug": lambda gui: gui.debug,
    "force_module_reload": lambda gui: gui.wf_widgets[0].graph.force_module_reload,
    "workflow_path": lambda gui: str(gui.wf_widgets[0].workflow_path),
    "nodes_path": lambda gui: str(gui.wf_widgets[0].nodes_path),
    "extra_workflow_paths": lambda gui: [
        str(p) for p in gui.wf_widgets[0].extra_workflow_paths
    ],
    "gui_layout": lambda gui: gui._shared_flow_widget.layout.height,
}


def _used(gui, name: str) -> tuple:
    """What *gui* uses for the argument *name*: as reported, and as applied."""
    reported = (
        gui.gui_layout if name == "gui_layout" else getattr(gui.get_settings(), name)
    )
    return reported, _APPLIED[name](gui)


def _uses(name: str, value) -> tuple:
    """What :func:`_used` returns for a GUI using *value*."""
    if name == "gui_layout":
        return value, f"{value.flow_widget_height}px"
    return value, value


@pytest.mark.parametrize(
    "given", [False, True], ids=["argument-None", "argument-given"]
)
@pytest.mark.parametrize("saved_first", [True, False], ids=["saved-a", "saved-b"])
@pytest.mark.parametrize("name", _ARGUMENTS)
def test_a_given_argument_wins_over_the_saved_setting_and_none_uses_it(
    name, saved_first, given, restart, tmp_path
):
    """Including ``False``: ``PyironFlow(debug=False)`` turns a saved ``debug``
    off."""
    first, second = _ARGUMENTS[name](tmp_path)
    saved, other = (first, second) if saved_first else (second, first)
    _save_argument(name, saved)

    gui = restart(**{name: other if given else None})

    assert _used(gui, name) == _uses(name, other if given else saved)


#: Config files as older versions wrote them, and the control settings each
#: loads as (``None``: the defaults).  Old sections are ignored, not migrated.
_OLD_CONFIG_FILES = {
    "hash_nodes": lambda t: (
        {"gui": {**_control(t), "hash_nodes": True}},
        _control(t),
    ),
    "CONTROL_SETTINGS-and-GUI_LAYOUT": lambda t: (
        {
            "CONTROL_SETTINGS": _control(t, debug=True),
            "GUI_LAYOUT": {"flow_widget_height": 100},
        },
        None,
    ),
}


@pytest.mark.parametrize("version", _OLD_CONFIG_FILES)
def test_a_config_file_written_by_an_older_version_still_loads(
    version, restart, tmp_path
):
    content, expected = _OLD_CONFIG_FILES[version](tmp_path)
    core_settings.config_path().write_text(json.dumps(content))

    gui = restart()

    if expected is None:
        defaults = settings_manager.get_default_settings()
        expected = {name: getattr(defaults, name) for name in _CONTROL_FIELDS}
    assert _read_control(gui) == expected
    assert gui.gui_layout == GUILayout()


# ---------------------------------------------------------------------------
# Credentials: keyring → config file → session → environment → nothing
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
    def setUp(self):
        self.config_path = core_settings.config_path()
        credentials.clear_session_secrets()
        self.addCleanup(credentials.clear_session_secrets)

    def _with(self, keyring_obj, env):
        return (
            patch.object(core_secrets, "_keyring", return_value=keyring_obj),
            patch.dict("os.environ", env),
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
        with p1, p2, patch.object(core_secrets, "keyring_available", return_value=True):
            status = credentials.slot_status("openai_api_key")
        self.assertEqual(
            status, {"present": True, "source": "keyring", "writable": True}
        )
        self.assertNotIn("sk-secret", json.dumps(status))

    def test_an_unknown_slot_is_refused_rather_than_used_as_a_service(self):
        self.assertEqual(credentials.get_slot("../../etc/passwd"), (None, "none"))
        self.assertFalse(credentials.set_slot("../../etc/passwd", "x"))

    def test_deleting_an_absent_entry_still_reports_success(self):
        """The caller asked for the slot to end up empty, and it is."""
        with patch.object(core_secrets, "_keyring", return_value=_FakeKeyring()):
            self.assertTrue(credentials.clear_slot("openai_api_key"))

    def test_the_db_password_is_keyed_by_the_connection(self):
        kr = _FakeKeyring()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        with (
            patch.object(core_secrets, "_keyring", return_value=kr),
            patch.object(core_secrets, "keyring_available", return_value=True),
            patch.dict("os.environ", {}),
        ):
            credentials.set_db_password(cfg.secret_key(), "pw")
            self.assertEqual(credentials.get_db_password(cfg.secret_key())[0], "pw")
            # A different database is a different secret.
            other = DatabaseConfig.from_dict({**cfg.to_dict(), "database": "other"})
            self.assertIsNone(credentials.get_db_password(other.secret_key())[0])

    def _no_keyring(self):
        """Context managers for a machine with only keyring's ``fail`` backend."""
        return (
            patch.object(core_secrets, "_keyring", return_value=_FakeKeyring()),
            patch.object(core_secrets, "keyring_available", return_value=False),
            patch.dict("os.environ", {}),
        )

    def test_without_a_keyring_a_secret_goes_into_the_config_file(self):
        """A cluster login node has no credential store, only a fail backend.

        Losing the password there meant the panel could *test* a connection
        with what the user typed and then fail to *save* the same one, because
        the save path reads the password back instead of being handed it — and
        it was gone entirely after a kernel restart.
        """
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            self.assertEqual(credentials.set_db_password("u@h:5432/d", "pw"), "config")
            self.assertEqual(
                credentials.get_db_password("u@h:5432/d"), ("pw", "config")
            )
            # Still scoped to one connection, exactly like the keyring tier.
            self.assertIsNone(credentials.get_db_password("u@h:5432/other")[0])

    def test_a_config_stored_secret_survives_a_restart(self):
        """The point of the tier: nothing in this process holds the answer."""
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "pw")
            credentials.clear_session_secrets()  # as a kernel restart would
            self.assertEqual(
                credentials.get_db_password("u@h:5432/d"), ("pw", "config")
            )

    def test_the_config_file_is_readable_only_by_its_owner(self):
        """It is plain text on a shared filesystem; the mode is all there is."""
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "pw")
        self.assertEqual(
            stat.S_IMODE(self.config_path.stat().st_mode),
            0o600,
            "the config file now holds a password in plain text",
        )

    def test_the_password_is_not_mixed_into_the_ordinary_settings(self):
        """A user copying the gui section around must not carry a secret."""
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "hunter2")
        data = json.loads(self.config_path.read_text())
        self.assertNotIn("hunter2", json.dumps(data.get("gui", {})))
        self.assertIn("hunter2", json.dumps(data["secrets"]))

    def test_a_config_secret_can_be_cleared(self):
        """Otherwise a cleared password keeps working forever."""
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "pw")
            credentials.clear_db_password("u@h:5432/d")
            self.assertIsNone(credentials.get_db_password("u@h:5432/d")[0])

    def test_a_session_secret_can_be_cleared(self):
        """The last-resort tier, for when the config file cannot be written."""
        p1, p2, p3 = self._no_keyring()
        with (
            p1,
            p2,
            p3,
            patch.object(
                core_settings, "save_section", side_effect=OSError("read-only")
            ),
        ):
            self.assertEqual(credentials.set_db_password("u@h:5432/d", "pw"), "session")
            self.assertEqual(
                credentials.get_db_password("u@h:5432/d"), ("pw", "session")
            )
            credentials.clear_db_password("u@h:5432/d")
            self.assertIsNone(credentials.get_db_password("u@h:5432/d")[0])

    def test_the_keyring_still_wins_over_the_config_file(self):
        kr = _FakeKeyring({("aiflow-db", "u@h:5432/d"): "from-keyring"})
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "from-config")
        with (
            patch.object(core_secrets, "_keyring", return_value=kr),
            patch.object(core_secrets, "keyring_available", return_value=True),
            patch.dict("os.environ", {}),
        ):
            self.assertEqual(
                credentials.get_db_password("u@h:5432/d"), ("from-keyring", "keyring")
            )

    def test_storing_in_a_keyring_removes_a_plaintext_leftover(self):
        """A machine that grows a keyring must not leave the old copy lying about."""
        p1, p2, p3 = self._no_keyring()
        with p1, p2, p3:
            credentials.set_db_password("u@h:5432/d", "old")
        kr = _FakeKeyring()
        with (
            patch.object(core_secrets, "_keyring", return_value=kr),
            patch.object(core_secrets, "keyring_available", return_value=True),
            patch.dict("os.environ", {}),
        ):
            self.assertEqual(
                credentials.set_db_password("u@h:5432/d", "new"), "keyring"
            )
        self.assertEqual(json.loads(self.config_path.read_text())["secrets"], {})

    def test_the_config_file_wins_over_the_environment(self):
        """A password typed into the panel is more specific than PGPASSWORD."""
        p1, p2, _ = self._no_keyring()
        with p1, p2, patch.dict("os.environ", {}):
            credentials.set_db_password("u@h:5432/d", "typed")
        with p1, p2, patch.dict("os.environ", {"PGPASSWORD": "env-pw"}):
            self.assertEqual(
                credentials.get_db_password("u@h:5432/d"), ("typed", "config")
            )

    def test_pgpassword_is_the_db_fallback(self):
        with (
            patch.object(core_secrets, "_keyring", return_value=_FakeKeyring()),
            patch.dict("os.environ", {"PGPASSWORD": "env-pw"}),
        ):
            value, source = credentials.get_db_password("u@h:5432/d")
        self.assertEqual(value, "env-pw")
        self.assertEqual(source, "env:PGPASSWORD")


#: The database the password tests configure, and the keyring entry its
#: password lives under — the coordinates existing keyrings already hold.
_DB = DatabaseConfig(
    type="postgresql", host="db.example.org", port=5433, database="pyiron", user="alice"
)


@dataclasses.dataclass(frozen=True)
class _Secret:
    """One secret the panel manages, driven through the panel's commands."""

    slot: str
    keyring_entry: tuple[str, str]
    env_var: str

    def store(self, gui: PyironFlow, value: str) -> None:
        request = {"slot": self.slot, "value": value}
        if self.slot == "db_password":
            request["database"] = _DB.to_dict()
        _send(gui, "set_credential", json.dumps(request))

    def status(self, gui: PyironFlow) -> dict:
        """What the panel is told about the secret: presence and origin."""
        if self.slot == "db_password":
            _send(gui, "getSettings")
            return json.loads(gui._shared_flow_widget.settings_data)[
                "database_password"
            ]
        _send(gui, "get_credentials")
        return json.loads(gui._shared_flow_widget.settings_status)["slots"][self.slot]


_SECRETS = [
    _Secret("openai_api_key", ("openai", "api_key"), "OPENAI_API_KEY"),
    _Secret("anthropic_api_key", ("anthropic", "api_key"), "ANTHROPIC_API_KEY"),
    _Secret(
        "db_password", ("aiflow-db", "alice@db.example.org:5433/pyiron"), "PGPASSWORD"
    ),
]

#: Where a secret can come from, the one that wins first.
_TIERS = ("keyring", "config", "session", "env")


def _make_the_config_file_unwritable(request) -> None:
    """Leave the config file readable, but make every write to it fail."""
    if os.geteuid() == 0:
        pytest.skip("file permissions do not stop root")
    home = pathlib.Path.home()
    for path in (home / ".pyiron_aiflow_config.json", home):
        if path.exists():
            mode = path.stat().st_mode
            request.addfinalizer(lambda path=path, mode=mode: path.chmod(mode))
            path.chmod(mode & ~0o222)


# Filling the session tier makes the config file unwritable on purpose.
@pytest.mark.filterwarnings("ignore:Failed to save")
@pytest.mark.parametrize("tier", [*_TIERS, "none"])
@pytest.mark.parametrize("secret", _SECRETS, ids=lambda s: s.slot)
def test_the_panel_reports_the_first_tier_that_holds_a_secret(
    secret, tier, restart, monkeypatch, request, db_passwords
):
    """Keyring, then config file, then this session, then the environment.

    The tier under test is filled, and so is every tier after it, each with
    its own value; the panel must name the tier under test.  Every tier is
    filled the way a user fills it: the panel stores into the config file when
    there is no keyring and into the session when the file cannot be written.
    """
    import keyring.core

    filled = _TIERS[_TIERS.index(tier) :] if tier in _TIERS else ()
    gui = restart()
    if secret.slot == "db_password":
        _save_database(gui, _DB)

    if "config" in filled:
        secret.store(gui, "from-config")
    if "session" in filled:
        _make_the_config_file_unwritable(request)
        secret.store(gui, "from-session")
    if "env" in filled:
        monkeypatch.setenv(secret.env_var, "from-env")
    if "keyring" in filled:
        keyring_backend = _FakeKeyring({secret.keyring_entry: "from-keyring"})
        monkeypatch.setattr(keyring.core, "_keyring_backend", keyring_backend)

    status = secret.status(gui)

    expected = f"env:{secret.env_var}" if tier == "env" else tier
    assert (status["source"], status["present"]) == (expected, tier != "none")
    if secret.slot == "db_password":
        # And it is the password the GUI connects with.
        _save_database(gui, _DB)
        assert db_passwords[-1] == (None if tier == "none" else f"from-{tier}")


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
        with patch("aiflow.gui.flow_widget.get_file_tree", side_effect=OSError("boom")):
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
            "aiflow.gui.credentials.db_password_status",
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


class TestClaudeCliStatus(unittest.TestCase):
    """The panel must report the CLI the agent will actually start."""

    def _widget(self) -> PyironFlowWidget:
        w = PyironFlowWidget.__new__(PyironFlowWidget)
        w.flow_widget = MagicMock()
        w._add_log_entry = MagicMock()
        return w

    def test_the_panel_finds_a_cli_that_is_not_on_the_path(self):
        # A kernel's PATH is not the user's: shutil.which comes back empty
        # while claude_bin() still finds the binary the IDE extension ships,
        # and the panel used to report "not found" in exactly that case.
        widget = self._widget()
        with (
            patch("shutil.which", return_value=None),
            patch(
                "aiflow.ai.claude_cli.claude_bin",
                return_value="/somewhere/off/the/path/claude",
            ),
        ):
            widget._push_credential_status()
        payload = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(payload["claude_cli"], "/somewhere/off/the/path/claude")

    def test_a_genuinely_missing_cli_is_still_reported_as_missing(self):
        widget = self._widget()
        with patch("aiflow.ai.claude_cli.claude_bin", return_value=None):
            widget._push_credential_status()
        payload = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(payload["claude_cli"], "")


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
        w._db_password_status = MagicMock(
            return_value={"present": True, "source": "keyring"}
        )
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
            "aiflow.gui.credentials.set_db_password", return_value="keyring"
        ) as store:
            widget._cmd_set_credential(self._request(cfg))
        store.assert_called_once_with(cfg.secret_key(), "pw")

    def test_the_command_channel_is_cleared_so_the_value_does_not_persist(self):
        """`commands` is synced and can be saved with the notebook."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_set_credential(self._request(cfg))
        self.assertEqual(widget.flow_widget.commands, "")

    def test_no_secret_reaches_the_status_payload(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_set_credential(self._request(cfg, value="hunter2"))
        self.assertNotIn("hunter2", widget.flow_widget.settings_status)
        self.assertNotIn("hunter2", widget.flow_widget.settings_data)

    def test_a_password_only_change_reconnects(self):
        """update_settings compares configs, and the password is not in one."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_set_credential(self._request(cfg))
        widget.main_widget._apply_database_config.assert_called_once_with(cfg)

    def test_a_config_change_leaves_the_reconnect_to_update_settings(self):
        """Otherwise the old config would be tried with the new password."""
        widget = self._widget(self._cfg(host="old-host"))
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_set_credential(self._request(self._cfg(host="new-host")))
        widget.main_widget._apply_database_config.assert_not_called()

    def test_an_unconfigured_database_is_refused(self):
        widget = self._widget(None)
        with patch("aiflow.gui.credentials.set_db_password") as store:
            widget._cmd_set_credential(
                json.dumps({"slot": "db_password", "value": "pw", "database": None})
            )
        store.assert_not_called()
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "error")

    def test_no_keyring_backend_says_so_instead_of_claiming_success(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value=""):
            widget._cmd_set_credential(self._request(cfg))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "error")
        self.assertIn("PGPASSWORD", status["message"])

    def test_a_config_stored_password_says_it_is_plain_text(self):
        """It is durable but unencrypted; the panel must not just say "stored"."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value="config"):
            widget._cmd_set_credential(self._request(cfg))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "warning")
        self.assertIn("plain text", status["message"])
        self.assertIn("0600", status["message"])
        widget.main_widget._apply_database_config.assert_called_once_with(cfg)

    def test_a_session_only_password_still_connects_but_says_it_will_not_last(self):
        """The headless case: no keyring, so the panel must not claim "stored"."""
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.set_db_password", return_value="session"):
            widget._cmd_set_credential(self._request(cfg))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "warning")
        self.assertIn("this session only", status["message"])
        self.assertIn("PGPASSWORD", status["message"])
        # The whole point is that the connection is attempted anyway.
        widget.main_widget._apply_database_config.assert_called_once_with(cfg)

    def test_clearing_goes_through_the_same_connection_identity(self):
        cfg = self._cfg()
        widget = self._widget(cfg)
        with patch("aiflow.gui.credentials.clear_db_password") as clear:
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
        with patch("aiflow.gui.credentials.set_slot", return_value="keyring"):
            widget._cmd_set_credential(
                json.dumps({"slot": "openai_api_key", "value": "sk-secret"})
            )
        self.assertNotIn("sk-secret", widget.flow_widget.settings_status)
        self.assertEqual(widget.flow_widget.commands, "")

    def test_an_unknown_slot_is_refused(self):
        widget = self._widget()
        with patch("aiflow.gui.credentials.set_slot") as store:
            widget._cmd_set_credential(
                json.dumps({"slot": "../../etc/passwd", "value": "x"})
            )
        store.assert_not_called()
        self.assertEqual(
            json.loads(widget.flow_widget.settings_status)["status"], "error"
        )

    def test_clearing_warns_when_the_environment_still_supplies_the_key(self):
        """Removing it from the keyring does not unset an env var."""
        widget = self._widget()
        with (
            patch("aiflow.gui.credentials.clear_slot", return_value=True),
            patch(
                "aiflow.gui.credentials.slot_status",
                return_value={
                    "present": True,
                    "source": "env:OPENAI_API_KEY",
                    "writable": True,
                },
            ),
        ):
            widget._cmd_clear_credential(json.dumps({"slot": "openai_api_key"}))
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "warning")
        self.assertIn("OPENAI_API_KEY", status["message"])


@pytest.mark.parametrize(
    "secret, read_key",
    [
        pytest.param(_SECRETS[0], ai_settings.get_api_key, id="openai"),
        pytest.param(_SECRETS[1], ai_settings.get_anthropic_api_key, id="anthropic"),
        pytest.param(_SECRETS[0], llm_settings.get_api_key, id="llm_settings-openai"),
        pytest.param(
            _SECRETS[1],
            llm_settings.get_anthropic_api_key,
            id="llm_settings-anthropic",
        ),
    ],
)
def test_a_key_saved_in_the_panel_without_a_keyring(secret, read_key, restart):
    """Without a keyring the panel keeps the key in the config file, and the
    assistant finds it there."""
    gui = restart()
    secret.store(gui, "sk-from-the-panel")
    assert secret.status(gui)["source"] == "config"

    assert read_key() == "sk-from-the-panel"


# ---------------------------------------------------------------------------
# Propagation through PyironFlow.update_settings
# ---------------------------------------------------------------------------


def _fake_gui(tabs: int = 2) -> PyironFlow:
    gui = PyironFlow.__new__(PyironFlow)
    gui.debug = False
    gui.force_module_reload = None
    gui.workflow_path = ""
    gui.nodes_path = ""
    gui.extra_workflow_paths = []
    gui.allow_remote_source_exec = False
    gui.recording_enabled = True
    gui.node_catalog_url = ""
    gui.database_config = None
    gui.db = None
    gui.wf_widgets = []
    # update_settings re-pushes app_state at the end — the toolbar's storage
    # indicator and the Save-directory dropdown both read it — and that goes
    # through _active_widget.
    gui.active_tab_index = 0
    for _ in range(tabs):
        widget = MagicMock()
        widget.graph = MagicMock()
        gui.wf_widgets.append(widget)
    return gui


class TestUpdateSettingsPropagation(unittest.TestCase):
    def test_extra_paths_reach_every_tab_as_path_objects(self):
        gui = _fake_gui()
        settings = ControlSettings(extra_workflow_paths=["/tmp/a", "/tmp/b"])
        with patch("aiflow.gui.gui.save_settings"):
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
        with (
            patch("aiflow.gui.gui.save_settings"),
            patch("aiflow.gui.database_connect.connect", return_value=fake_db),
            patch(
                "aiflow.gui.credentials.get_db_password", return_value=("pw", "keyring")
            ),
        ):
            ok, _ = gui.update_settings(ControlSettings(database=cfg))
        self.assertTrue(ok)
        self.assertIs(gui.db, fake_db)
        for widget in gui.wf_widgets:
            self.assertIs(widget.db, fake_db)
            self.assertIs(widget.graph._db, fake_db)

    def test_a_failed_connect_keeps_the_previous_database(self):
        """A typo in the host must not silently detach a working connection."""
        from aiflow.gui.database_connect import DatabaseConnectError

        gui = _fake_gui()
        previous = object()
        gui.db = previous
        for widget in gui.wf_widgets:
            widget.db = previous
        cfg = DatabaseConfig(
            type="postgresql", host="typo", port=5432, database="d", user="u"
        )
        with (
            patch("aiflow.gui.gui.save_settings"),
            patch(
                "aiflow.gui.database_connect.connect",
                side_effect=DatabaseConnectError("host not found"),
            ),
            patch(
                "aiflow.gui.credentials.get_db_password", return_value=(None, "none")
            ),
        ):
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
        gui.db = object()  # already attached: there is nothing to retry
        connect = MagicMock()
        with (
            patch("aiflow.gui.gui.save_settings"),
            patch("aiflow.gui.database_connect.connect", connect),
        ):
            gui.update_settings(
                ControlSettings(database=DatabaseConfig.from_dict(cfg.to_dict()))
            )
        connect.assert_not_called()

    def test_saving_again_retries_a_database_that_never_attached(self):
        """The password usually arrives after the config, so Save must retry.

        Without this, a first Save that failed for want of a password left the
        config recorded but unattached, and every later Save saw "nothing
        changed" and did nothing — the panel kept saying no database.
        """
        gui = _fake_gui()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        gui.database_config = cfg
        gui.db = None
        fake_db = object()
        with (
            patch("aiflow.gui.gui.save_settings"),
            patch("aiflow.gui.database_connect.connect", return_value=fake_db),
            patch(
                "aiflow.gui.credentials.get_db_password", return_value=("pw", "session")
            ),
        ):
            ok, _ = gui.update_settings(
                ControlSettings(database=DatabaseConfig.from_dict(cfg.to_dict()))
            )
        self.assertTrue(ok)
        self.assertIs(gui.db, fake_db)

    def test_a_config_that_could_not_connect_is_still_saved(self):
        """What the user typed must survive, or the form comes back empty.

        Keeping the *connection* on failure is right; discarding the *config*
        is not — it used to write ``database: null`` to the config file, so a
        connection that failed once was gone after a restart.
        """
        from aiflow.gui.database_connect import DatabaseConnectError

        gui = _fake_gui()
        cfg = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        saved = []
        with (
            patch("aiflow.gui.gui.save_settings", side_effect=saved.append),
            patch(
                "aiflow.gui.database_connect.connect",
                side_effect=DatabaseConnectError("no password supplied"),
            ),
            patch(
                "aiflow.gui.credentials.get_db_password", return_value=(None, "none")
            ),
        ):
            ok, message = gui.update_settings(ControlSettings(database=cfg))

        self.assertFalse(ok)
        self.assertIn("no password supplied", message)
        self.assertIsNone(gui.db)  # the live connection is untouched
        self.assertEqual(saved[-1].database, cfg)  # but the form is written down

    def test_selecting_no_database_detaches_it(self):
        gui = _fake_gui()
        gui.db = object()
        gui.database_config = DatabaseConfig(
            type="postgresql", host="h", port=5432, database="d", user="u"
        )
        with patch("aiflow.gui.gui.save_settings"):
            ok, _ = gui.update_settings(ControlSettings(database=None))
        self.assertTrue(ok)
        self.assertIsNone(gui.db)
        for widget in gui.wf_widgets:
            self.assertIsNone(widget.db)
            self.assertIsNone(widget.graph._db)


# ---------------------------------------------------------------------------
# Command routing (regression)
# ---------------------------------------------------------------------------


#: Each catalog request: how it is made, the transport it goes through, and the
#: endpoint it reaches under the base URL.
_CATALOG_CALLS = {
    "search": (lambda: node_catalog_client.search("relax"), "_http_post", "/search"),
    "get_filter_options": (
        lambda: node_catalog_client.get_filter_options(),
        "_http_get",
        "/filter_options",
    ),
    "get_artifact": (
        lambda: node_catalog_client.get_artifact("a1"),
        "_http_get",
        "/artifacts/a1",
    ),
}


@pytest.mark.parametrize("call", _CATALOG_CALLS)
@pytest.mark.parametrize(
    "saved, env, expected",
    [
        ("https://saved/api/v1", "", "https://saved/api/v1"),
        ("", "https://env/api/v1", "https://env/api/v1"),
        ("https://saved/api/v1", "https://env/api/v1", "https://saved/api/v1"),
        ("", "", None),
    ],
    ids=["setting", "environment", "both", "neither"],
)
def test_the_catalog_url_is_read_from_the_settings_else_the_environment(
    saved, env, expected, call, restart, monkeypatch
):
    """Read where it is used: saving it takes effect at once, and the GUI
    never writes the environment."""
    if env:
        monkeypatch.setenv(node_catalog_client.ENV_VAR, env)
    environment = dict(os.environ)
    run, transport, endpoint = _CATALOG_CALLS[call]
    requested = []
    monkeypatch.setattr(
        node_catalog_client,
        transport,
        lambda url, *args, **kwargs: requested.append(url) or {},
    )

    _save_control(restart(), {"node_catalog_url": saved})
    run()
    restart()

    assert requested == ([expected + endpoint] if expected else [])
    assert dict(os.environ) == environment


@pytest.mark.parametrize("call", _CATALOG_CALLS)
def test_a_hand_edited_gui_section_still_gives_the_catalog_url(call, monkeypatch):
    """Junk in another entry of the section must not break catalog requests."""
    core_settings.save_section(
        "gui",
        {"node_catalog_url": " https://saved/api/v1/ ", "database": "junk"},
    )
    run, transport, endpoint = _CATALOG_CALLS[call]
    requested = []
    monkeypatch.setattr(
        node_catalog_client,
        transport,
        lambda url, *args, **kwargs: requested.append(url) or {},
    )

    run()

    assert requested == ["https://saved/api/v1" + endpoint]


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


# ---------------------------------------------------------------------------
# The password that travels with the save
# ---------------------------------------------------------------------------


class TestSavingWithAPassword(unittest.TestCase):
    """The Save button sends *one* command, and it carries the password.

    It used to send ``set_credential`` and then ``updateSettings``, both of
    which write the ``commands`` traitlet.  ipywidgets allows one widget sync
    message in flight and merges everything after that into a buffer keyed by
    attribute name, so the two collapsed into the last one whenever a message
    was still in flight — as one is right after "Test connection".  The
    password was the one dropped: the connection settings were saved without
    it, the reopened panel said "not set", and the database never attached.
    """

    def _widget(self) -> PyironFlowWidget:
        w = PyironFlowWidget.__new__(PyironFlowWidget)
        w.flow_widget = MagicMock()
        w.flow_widget.commands = "updateSettings: {...} - 1"
        w._add_log_entry = MagicMock()
        w._cmd_get_settings = MagicMock()
        w._refresh_tree_data = MagicMock()
        w.update_gui = MagicMock()
        w.main_widget = MagicMock()
        w.main_widget.update_settings.return_value = (True, "Connected to db.")
        return w

    def _cfg_dict(self) -> dict:
        return {
            "type": "postgresql",
            "host": "h",
            "port": 5432,
            "database": "d",
            "user": "u",
            "table_name": "nodes",
        }

    def _envelope(self, password="pw") -> str:
        settings = ControlSettings(database=DatabaseConfig.from_dict(self._cfg_dict()))
        return json.dumps({"settings": settings.to_dict(), "db_password": password})

    def test_a_password_sent_with_the_settings_is_stored(self):
        widget = self._widget()
        with patch(
            "aiflow.gui.credentials.set_db_password", return_value="keyring"
        ) as store:
            widget._cmd_update_settings(self._envelope())
        store.assert_called_once_with(
            DatabaseConfig.from_dict(self._cfg_dict()).secret_key(), "pw"
        )

    def test_the_password_is_stored_before_the_connection_is_attempted(self):
        """Otherwise the connect reads back the *previous* password."""
        order = []
        widget = self._widget()
        widget.main_widget.update_settings.side_effect = lambda s: (
            order.append("connect"),
            (True, "ok"),
        )[1]
        with patch(
            "aiflow.gui.credentials.set_db_password",
            side_effect=lambda *a: (order.append("store"), "keyring")[1],
        ):
            widget._cmd_update_settings(self._envelope())
        self.assertEqual(order, ["store", "connect"])

    def test_the_password_never_reaches_the_settings_object(self):
        """It must not end up in the gui section of the config."""
        widget = self._widget()
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_update_settings(self._envelope(password="hunter2"))
        saved = widget.main_widget.update_settings.call_args[0][0]
        self.assertNotIn("hunter2", json.dumps(saved.to_dict()))
        self.assertNotIn("hunter2", widget.flow_widget.settings_status)

    def test_the_command_channel_is_cleared_so_the_value_does_not_persist(self):
        """`commands` is synced and can be saved with the notebook."""
        widget = self._widget()
        with patch("aiflow.gui.credentials.set_db_password", return_value="keyring"):
            widget._cmd_update_settings(self._envelope())
        self.assertEqual(widget.flow_widget.commands, "")

    def test_a_plain_settings_payload_still_works(self):
        """Nothing else sends the envelope, and an older bundle sends neither."""
        widget = self._widget()
        with patch("aiflow.gui.credentials.set_db_password") as store:
            widget._cmd_update_settings(json.dumps(ControlSettings().to_dict()))
        store.assert_not_called()
        widget.main_widget.update_settings.assert_called_once()

    def test_a_password_stored_somewhere_exposed_is_reported_on_the_save(self):
        """The save says "Connected"; that must not hide where the key went."""
        widget = self._widget()
        with patch("aiflow.gui.credentials.set_db_password", return_value="config"):
            widget._cmd_update_settings(self._envelope())
        status = json.loads(widget.flow_widget.settings_status)
        self.assertEqual(status["status"], "warning")
        self.assertIn("Connected to db.", status["message"])
        self.assertIn("plain text", status["message"])

    def test_a_password_with_no_database_configured_is_dropped(self):
        widget = self._widget()
        payload = json.dumps(
            {"settings": ControlSettings().to_dict(), "db_password": "pw"}
        )
        with patch("aiflow.gui.credentials.set_db_password") as store:
            widget._cmd_update_settings(payload)
        store.assert_not_called()


# ---------------------------------------------------------------------------
# Attaching a database the user does not own
# ---------------------------------------------------------------------------


class _FakeDB:
    """Stand-in for ``PostgreSQLInstanceDatabase`` with a scriptable ``init``."""

    def __init__(self, init_error=None, pending=(), owner="pyiron_admin"):
        self._init_error = init_error
        self._pending = list(pending)
        self.engine = MagicMock()
        self.engine.connect.return_value.__enter__.return_value.execute.return_value.scalar.return_value = owner

    def init(self):
        if self._init_error is not None:
            raise self._init_error

    def migration_statements(self):
        return list(self._pending)


class TestConnectingToAForeignTable(unittest.TestCase):
    """The shared-table case: CRUD rights, no ownership.

    ``init()`` used to send ``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``
    unconditionally, and PostgreSQL checks ownership before ``IF NOT EXISTS``
    can make that a no-op — so the panel refused a table the notebook recipe
    happily used.  The migration is now skipped when nothing is missing; when
    one really is missing, the refusal has to be explained rather than dumped.
    """

    CFG = DatabaseConfig(
        type="postgresql",
        host="db.example",
        port=5433,
        database="pyiron",
        user="neugebau",
        table_name="test_nodes_cmmc",
    )

    def _connect(self, db):
        from aiflow.gui.database_connect import connect

        with patch("aiflow.database.PostgreSQLInstanceDatabase", return_value=db):
            return connect(self.CFG, "pw")

    def test_a_table_needing_no_migration_connects(self):
        db = _FakeDB()
        self.assertIs(self._connect(db), db)

    def test_a_refused_migration_names_the_owner_not_the_driver(self):
        from aiflow.gui.database_connect import DatabaseConnectError

        db = _FakeDB(
            init_error=Exception(
                "(psycopg2.errors.InsufficientPrivilege) must be owner of "
                "table test_nodes_cmmc\n[SQL: ALTER TABLE ...]"
            ),
            pending=[
                'ALTER TABLE "test_nodes_cmmc" ADD COLUMN IF NOT EXISTS "foo" TEXT'
            ],
        )
        with self.assertRaises(DatabaseConnectError) as caught:
            self._connect(db)
        message = str(caught.exception)
        self.assertIn("test_nodes_cmmc", message)
        self.assertIn("pyiron_admin", message)
        self.assertIn("neugebau", message)
        # The SQL the owner has to run, so the user can forward it verbatim.
        self.assertIn('ADD COLUMN IF NOT EXISTS "foo" TEXT;', message)
        self.assertNotIn("[SQL:", message)

    def test_an_unrelated_failure_keeps_its_own_message(self):
        from aiflow.gui.database_connect import DatabaseConnectError

        db = _FakeDB(init_error=Exception("could not translate host name"))
        with self.assertRaises(DatabaseConnectError) as caught:
            self._connect(db)
        self.assertEqual(str(caught.exception), "could not translate host name")

    def test_test_connection_reports_the_row_count(self):
        import sqlalchemy as sa

        from aiflow.gui.database_connect import test_connection

        db = _FakeDB()
        # A real Table: test_connection builds a select() against it, which a
        # MagicMock cannot stand in for.
        db.table = sa.Table(
            "test_nodes_cmmc",
            sa.MetaData(),
            sa.Column("hash", sa.String, primary_key=True),
        )
        db.engine.connect.return_value.__enter__.return_value.execute.return_value.scalar.return_value = 706
        with patch("aiflow.database.PostgreSQLInstanceDatabase", return_value=db):
            self.assertIn("706 row(s)", test_connection(self.CFG, "pw"))


# ---------------------------------------------------------------------------
# recording_enabled is a default, not a broadcast
# ---------------------------------------------------------------------------


class TestRecordingIsPerGraph(unittest.TestCase):
    """Storage is switched per graph from the toolbar; the setting only seeds
    new tabs.  ``update_settings`` used to push ``recording_enabled`` onto every
    open graph, so saving an unrelated setting — a path, a database — silently
    re-armed recording on a tab the user had switched off."""

    def test_saving_settings_leaves_open_tabs_alone(self):
        gui = _fake_gui()
        gui.wf_widgets[0].graph._recording_enabled = False
        gui.wf_widgets[1].graph._recording_enabled = True

        with patch("aiflow.gui.gui.save_settings"):
            gui.update_settings(
                ControlSettings(recording_enabled=True, workflow_path="/tmp/other")
            )

        self.assertFalse(gui.wf_widgets[0].graph._recording_enabled)
        self.assertTrue(gui.wf_widgets[1].graph._recording_enabled)

    def test_the_setting_is_still_the_default_for_new_tabs(self):
        gui = _fake_gui()
        with patch("aiflow.gui.gui.save_settings"):
            gui.update_settings(ControlSettings(recording_enabled=False))
        # What PyironFlowWidget reads off its main widget when it builds or
        # restores a graph.
        self.assertFalse(gui.recording_enabled)

    def test_the_indicator_is_refreshed_after_a_save(self):
        """The database and the workflow roots can both have changed, and the
        toolbar indicator and the Save-directory dropdown read both off
        app_state."""
        gui = _fake_gui()
        gui._broadcast_app_state = MagicMock()

        with patch("aiflow.gui.gui.save_settings"):
            gui.update_settings(ControlSettings(workflow_path="/tmp/other"))

        gui._broadcast_app_state.assert_called()


if __name__ == "__main__":
    unittest.main()
