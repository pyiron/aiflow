"""Every consumer of a secret resolves it the same way.

Order: keyring, then the config file, then this session, then the
environment.  The tests fill tiers the way a user does (storing with no
keyring lands in the config file; with an unwritable config file, in the
session) and read the secret back through each consumer.
"""

from __future__ import annotations

import os
import pathlib
from urllib.parse import unquote, urlsplit

import pytest

from aiflow.core import secrets

keyring_core = pytest.importorskip("keyring.core")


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
    from aiflow.gui import credentials

    if slot is DB:
        return credentials.get_db_password(slot.username)[0]
    name = {OPENAI: "openai_api_key", ANTHROPIC: "anthropic_api_key"}[slot]
    # What the panel shows must agree with the value it hands out.
    value, source = credentials.get_slot(name)
    assert credentials.slot_status(name)["source"] == source
    return value


def _ai_get_api_key(slot):
    from aiflow.ai import settings

    return settings.get_api_key()


def _ai_get_anthropic_api_key(slot):
    from aiflow.ai import settings

    return settings.get_anthropic_api_key()


def _llm_settings_get_api_key(slot):
    from aiflow.ai import llm_settings

    return llm_settings.get_api_key()


def _llm_settings_get_anthropic_api_key(slot):
    from aiflow.ai import llm_settings

    return llm_settings.get_anthropic_api_key()


def _llm_settings_api_key(slot):
    from aiflow.ai import llm_settings

    return llm_settings.API_KEY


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


def _cases(consumer, slot, id):
    """One param per tier, plus "none", for *consumer* reading *slot*."""
    return [
        pytest.param(consumer, slot, tier, id=f"{id}-{tier}")
        for tier in (*TIERS, "none")
    ]


CASES = [
    *_cases(_core, OPENAI, "core-openai"),
    *_cases(_core, ANTHROPIC, "core-anthropic"),
    *_cases(_core, DB, "core-db"),

    *_cases(_gui, OPENAI, "gui-openai"),
    *_cases(_gui, ANTHROPIC, "gui-anthropic"),
    *_cases(_gui, DB, "gui-db"),

    *_cases(_ai_get_api_key, OPENAI, "ai.settings.get_api_key"),

    *_cases(_ai_get_anthropic_api_key, ANTHROPIC, "ai.settings.get_anthropic_api_key"),

    *_cases(_llm_settings_get_api_key, OPENAI, "llm_settings.get_api_key"),
    *_cases(_llm_settings_get_anthropic_api_key, ANTHROPIC, "llm_settings.get_anthropic_api_key"),
    *_cases(_llm_settings_api_key, OPENAI, "llm_settings.API_KEY"),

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


@pytest.mark.parametrize("consumer, slot, tier", CASES)
def test_every_consumer_sees_the_first_tier_that_holds_a_secret(
    consumer, slot, tier, monkeypatch, request
):
    """The tier under test is filled, and so is every tier after it, each with
    its own value; every consumer must see the value of the tier under test."""
    # Settings a consumer needs besides the secret, saved while HOME is writable.
    getattr(consumer, "configure", lambda: None)()
    filled = TIERS[TIERS.index(tier) :] if tier in TIERS else ()
    if "config" in filled:
        assert secrets.store(slot, "from-config") == "config"
    if "session" in filled:
        _make_the_config_file_unwritable(request)
        assert secrets.store(slot, "from-session") == "session"
    if "env" in filled:
        monkeypatch.setenv(slot.env_vars[0], "from-env")
    if "keyring" in filled:
        fake = _FakeKeyring({(slot.service, slot.username): "from-keyring"})
        monkeypatch.setattr(keyring_core, "_keyring_backend", fake)

    expected = None if tier == "none" else f"from-{tier}"
    assert consumer(slot) == expected
    assert secrets.get(slot)[1] == (
        f"env:{slot.env_vars[0]}" if tier == "env" else tier
    )


def test_the_settings_panel_and_aiflow_ai_name_the_same_slots():
    """The panel keeps its own copy of the AI slots until #146 deletes it,
    together with this test."""
    from aiflow.ai import settings
    from aiflow.gui import credentials

    assert credentials.SLOTS == {
        name: (slot.service, slot.username, slot.env_vars)
        for name, slot in (
            ("openai_api_key", settings.OPENAI_API_KEY),
            ("anthropic_api_key", settings.ANTHROPIC_API_KEY),
        )
    }
