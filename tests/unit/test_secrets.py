"""Every consumer of a secret resolves it the same way.

Order: keyring, then the config file, then this session, then the
environment.  The tests fill tiers the way a user does (storing with no
keyring lands in the config file; with an unwritable config file, in the
session) and read the secret back through each consumer.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from urllib.parse import unquote, urlsplit

import pytest

from aiflow.core import secrets, settings

from .fixtures.extras import needs_gui


def _keyring_core():
    """keyring's backend registry; a case that fills the keyring skips
    without keyring, which the ai extra installs."""
    return pytest.importorskip("keyring.core")


class _FakeKeyring:
    """A keyring backend that holds entries in a dict."""

    def __init__(self, entries=()):
        self.entries = dict(entries)

    def get_password(self, service, username):
        return self.entries.get((service, username))

    def set_password(self, service, username, value):
        self.entries[(service, username)] = value

    def delete_password(self, service, username):
        del self.entries[(service, username)]


OPENAI = secrets.SecretSlot("openai", "api_key", ("OPENAI_API_KEY",))
ANTHROPIC = secrets.SecretSlot("anthropic", "api_key", ("ANTHROPIC_API_KEY",))
DB = secrets.SecretSlot(
    "aiflow-db", "alice@db.example.org:5433/pyiron", ("PGPASSWORD",)
)

#: Where a secret can come from, the one that wins first.
TIERS = ("keyring", "config", "session", "env")


def _core(slot):
    return secrets.get(slot)[0]


def _gui(slot):
    """The tier a freshly opened settings panel reports, as the value filled in
    there: the panel is told where a secret is, never what it is.

    For the database password, the GUI must also connect with that value.
    """
    from aiflow.database.settings import DatabaseConnectError
    from aiflow.gui.gui import PyironFlow

    passwords = []

    def no_server(settings, password):
        passwords.append(password)
        raise DatabaseConnectError("no database server in tests")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("aiflow.database.settings.connect", no_server)
        mp.setattr(sys, "path", list(sys.path))
        widget = PyironFlow()._shared_flow_widget
        if slot is DB:
            widget.commands = f"getSettings:  - {time.time_ns()}"
            status = json.loads(widget.settings_data)["database_password"]
        else:
            widget.commands = f"get_credentials:  - {time.time_ns()}"
            name = {OPENAI: "openai_api_key", ANTHROPIC: "anthropic_api_key"}[slot]
            status = json.loads(widget.settings_status)["slots"][name]

    tier = status["source"].split(":")[0]
    reported = None if tier == "none" else f"from-{tier}"
    assert status["present"] == (reported is not None)
    if slot is DB:
        assert passwords == [reported]
    return reported


def _ai_get_api_key(slot):
    from aiflow.ai import settings

    return settings.get_api_key()


def _ai_get_anthropic_api_key(slot):
    from aiflow.ai import settings

    return settings.get_anthropic_api_key()


def _assistant_openai_client(slot):
    """The key the assistant hands the OpenAI client when it lists models."""
    openai = pytest.importorskip("openai")
    keys = []

    class _RecordingClient:
        def __init__(self, api_key=None, **kwargs):
            keys.append(api_key)
            self.models = self

        def list(self):
            return type("ModelList", (), {"data": []})()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(openai, "OpenAI", _RecordingClient)
        from aiflow.ai import workflow_assistant

        workflow_assistant.available_models("openai", refresh=True)
    return keys[0]


def _assistant_openai_chat(slot):
    """The key the assistant's OpenAI backend hands the client for a chat turn."""
    openai = pytest.importorskip("openai")
    keys = []

    class _RecordingClient:
        def __init__(self, api_key=None, **kwargs):
            keys.append(api_key)
            self.chat = self.completions = self

        def create(self, **kwargs):
            raise ConnectionError("not a real endpoint")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(openai, "OpenAI", _RecordingClient)
        from aiflow.ai.settings import AssistantConfig
        from aiflow.ai.workflow_assistant import make_backend

        backend = make_backend(
            AssistantConfig(backend="openai"), ctx=None, workdir=pathlib.Path()
        )
        assert "not a real endpoint" in backend.generate("add two numbers").error
    return keys[0]


def _claude_cli_child_env(slot):
    """``ANTHROPIC_API_KEY`` as the ``claude`` child process sees it."""
    from aiflow.ai import claude_cli

    return {**os.environ, **(claude_cli.agent_env() or {})}.get("ANTHROPIC_API_KEY")


def _database_connect_configured(slot):
    """The password in the URL ``connect_configured()`` opens the database with."""
    urls = []

    class _RecordingDB:
        def __init__(self, url, **kwargs):
            urls.append(url)

        def init(self):
            pass

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("aiflow.database.PostgreSQLInstanceDatabase", _RecordingDB)
        from aiflow.database import settings

        assert isinstance(settings.connect_configured(), _RecordingDB)
    return unquote(urlsplit(urls[0]).password or "") or None


def _configure_the_database():
    """Save settings whose password slot is ``DB``, before any tier is filled."""
    from aiflow.database import settings

    settings.save(
        settings.DatabaseSettings(
            type="postgresql",
            host="db.example.org",
            port=5433,
            database="pyiron",
            user="alice",
        )
    )


_database_connect_configured.configure = _configure_the_database


def _configure_the_gui():
    """The database, and the workflow directory the GUI would otherwise create
    when it opens (the session tier makes ``HOME`` read-only)."""
    from aiflow.core.settings import storage_paths

    _configure_the_database()
    storage_paths().workflows.mkdir(parents=True, exist_ok=True)


_gui.configure = _configure_the_gui


def _cases(consumer, slot, id, marks=()):
    """One param per tier, plus "none", for *consumer* reading *slot*."""
    return [
        pytest.param(consumer, slot, tier, id=f"{id}-{tier}", marks=marks)
        for tier in (*TIERS, "none")
    ]


CASES = [
    *_cases(_core, OPENAI, "core-openai"),
    *_cases(_core, ANTHROPIC, "core-anthropic"),
    *_cases(_core, DB, "core-db"),

    *_cases(_gui, OPENAI, "gui-openai", needs_gui),
    *_cases(_gui, ANTHROPIC, "gui-anthropic", needs_gui),
    *_cases(_gui, DB, "gui-db", needs_gui),

    *_cases(_ai_get_api_key, OPENAI, "ai.settings.get_api_key"),

    *_cases(_ai_get_anthropic_api_key, ANTHROPIC, "ai.settings.get_anthropic_api_key"),

    *_cases(_assistant_openai_client, OPENAI, "assistant-openai-client"),
    *_cases(_assistant_openai_chat, OPENAI, "assistant-openai-chat"),

    *_cases(_claude_cli_child_env, ANTHROPIC, "claude_cli-child-env"),

    *_cases(_database_connect_configured, DB, "database.connect_configured"),
]  # fmt: skip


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


def _fill(slot, tier, value, monkeypatch, request) -> None:
    """Put *value* into *tier* the way a user does: storing with no keyring
    lands in the config file, with an unwritable config file in the session."""
    if tier == "config":
        assert secrets.store(slot, value) == "config"
    elif tier == "session":
        _make_the_config_file_unwritable(request)
        assert secrets.store(slot, value) == "session"
    elif tier == "env":
        monkeypatch.setenv(slot.env_vars[0], value)
    else:
        fake = _FakeKeyring({(slot.service, slot.username): value})
        monkeypatch.setattr(_keyring_core(), "_keyring_backend", fake)


@pytest.mark.parametrize("consumer, slot, tier", CASES)
def test_every_consumer_sees_the_first_tier_that_holds_a_secret(
    consumer, slot, tier, monkeypatch, request, register_node_libraries
):
    """The tier under test is filled, and so is every tier after it, each with
    its own value; every consumer must see the value of the tier under test."""
    # No node library to load: the GUI would import it when it opens.
    register_node_libraries()
    # Settings a consumer needs besides the secret, saved while HOME is writable.
    getattr(consumer, "configure", lambda: None)()
    filled = TIERS[TIERS.index(tier) :] if tier in TIERS else ()
    # The keyring last: with one, storing would go there.
    for each in ("config", "session", "env", "keyring"):
        if each in filled:
            _fill(slot, each, f"from-{each}", monkeypatch, request)

    expected = None if tier == "none" else f"from-{tier}"
    assert consumer(slot) == expected
    assert secrets.get(slot)[1] == (
        f"env:{slot.env_vars[0]}" if tier == "env" else tier
    )


@pytest.mark.parametrize("tier", ["keyring", "config", "session"])
@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
def test_an_empty_secret_counts_as_absent(value, tier, monkeypatch, request):
    """A cleared field must not read back as a key made of spaces."""
    _fill(OPENAI, tier, value, monkeypatch, request)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")

    assert secrets.get(OPENAI) == ("from-env", "env:OPENAI_API_KEY")


class _BrokenKeyring:
    """A keyring backend whose every call fails, as on a machine without a
    credential store that is not keyring's own ``fail`` backend."""

    def get_password(self, service, username):
        raise RuntimeError("no credential store")

    set_password = delete_password = get_password


def test_a_broken_keyring_is_passed_over(monkeypatch):
    """The panel and the assistant must still work without a credential store."""
    monkeypatch.setattr(_keyring_core(), "_keyring_backend", _BrokenKeyring())
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert secrets.get(OPENAI) == ("from-env", "env:OPENAI_API_KEY")

    assert secrets.store(OPENAI, "typed") == "config"
    assert secrets.get(OPENAI) == ("typed", "config")
    assert secrets.clear(OPENAI)
    assert secrets.get(OPENAI) == ("from-env", "env:OPENAI_API_KEY")


@pytest.mark.parametrize("tier", TIERS)
def test_the_status_of_a_secret_says_where_it_is_but_not_what(
    tier, monkeypatch, request
):
    _fill(OPENAI, tier, "sk-secret", monkeypatch, request)

    status = secrets.status(OPENAI)

    assert (status["present"], status["source"]) == (True, secrets.get(OPENAI)[1])
    assert "sk-secret" not in json.dumps(status)


@pytest.mark.parametrize("tier", ["keyring", "config", "session", "none"])
def test_a_cleared_secret_is_gone_from_every_tier_it_could_be_stored_in(
    tier, monkeypatch, request
):
    """Otherwise a cleared password keeps working.  Clearing a secret that is
    not there succeeds: the slot ends up empty either way."""
    if tier != "none":
        _fill(DB, tier, "pw", monkeypatch, request)

    assert secrets.clear(DB) is True
    assert secrets.get(DB) == (None, "none")


@pytest.mark.parametrize("tier", ["config", "session"])
def test_storing_in_a_keyring_removes_the_copy_kept_without_one(
    tier, monkeypatch, request
):
    """A machine that gets a keyring must not keep the old copy lying about."""
    _fill(DB, tier, "old", monkeypatch, request)
    if tier == "session":
        # Writable again: the keyring arrives on a machine that works.
        for path in (pathlib.Path.home(), settings.config_path()):
            if path.exists():
                path.chmod(path.stat().st_mode | 0o200)
    keyring = _FakeKeyring()
    monkeypatch.setattr(_keyring_core(), "_keyring_backend", keyring)

    assert secrets.store(DB, "new") == "keyring"

    # Once the keyring entry is gone, nothing is left behind it.
    keyring.entries.clear()
    assert secrets.get(DB) == (None, "none")
    assert "old" not in json.dumps(settings.load_section("secrets"))
