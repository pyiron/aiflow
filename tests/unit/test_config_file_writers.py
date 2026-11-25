"""Every package that writes the config file writes only its own section,
and never leaves the file readable by group or others.

These rules span the packages: each owner (``aiflow.core``, ``aiflow.database``,
``aiflow.ai``, ``aiflow.gui``, ``aiflow.core.secrets``) saves through
``aiflow.core.settings``.  An owner whose extra is not installed is left out.
"""

from __future__ import annotations

import json
import os
import stat

import pytest

from aiflow.core import secrets, settings

from .fixtures.extras import HAS_GUI, needs_gui

# ---------------------------------------------------------------------------
# Every code path that writes the config file, used by R2 (completeness) and R3
# ---------------------------------------------------------------------------


def _save_core_section():
    settings.save_section("core", {"root": "~/data"})


def _save_database():
    from aiflow.database import settings as database_settings

    database_settings.save(
        database_settings.DatabaseSettings(
            type="postgresql", host="h", database="d", user="u"
        )
    )


def _save_assistant_config():
    from aiflow.ai import settings as ai_settings

    ai_settings.save_config(ai_settings.AssistantConfig())


def _set_api_base():
    from aiflow.ai import settings as ai_settings

    ai_settings.set_api_base("https://example.invalid/v1")


def _save_gui_settings():
    from aiflow.gui import settings_manager

    assert settings_manager.save_settings(settings_manager.ControlSettings())


def _store_secret():
    # No keyring in tests, so this lands in the config file.
    assert secrets.store(secrets.SecretSlot("svc", "user"), "pw") == "config"


#: Every code path that writes the config file: each owner's save, with the
#: section that owner owns.
_WRITERS = {
    "core.save_section": ("core", _save_core_section),
    "database.save": ("database", _save_database),
    "ai.save_config": ("ai", _save_assistant_config),
    "ai.set_api_base": ("ai", _set_api_base),
    "gui.save_settings": ("gui", _save_gui_settings),
    "secrets.store": ("secrets", _store_secret),
}


def _installed_writers():
    """The writers whose package is installed: the GUI's needs its extra."""
    return [w for w in _WRITERS.values() if HAS_GUI or w[0] != "gui"]


def _writer_params():
    return [
        pytest.param(name, marks=needs_gui if section == "gui" else ())
        for name, (section, _) in _WRITERS.items()
    ]


def test_every_owner_saves_into_its_own_section_and_nowhere_else():
    """A key outside the owners' sections has no owner to read, migrate or
    remove it; that is how the old layout accumulated stray keys."""
    writers = _installed_writers()
    for _, writer in writers:
        writer()

    assert set(json.loads(settings.config_path().read_text())) == {
        section for section, _ in writers
    }


# ---------------------------------------------------------------------------
# R3: the config file is never readable by group or others
# ---------------------------------------------------------------------------


@pytest.fixture
def created_modes(monkeypatch):
    """``{inode: mode}`` of every file created through ``os.open``.

    The only way to see the mode a file had *while* it was written: afterwards
    only its final mode is left, and a file created group-readable and then
    tightened looks the same as one that never was.
    """
    created = {}
    real_open = os.open

    def recording_open(path, flags, mode=0o777, *args, **kwargs):
        fd = real_open(path, flags, mode, *args, **kwargs)
        if flags & os.O_CREAT:
            created[os.fstat(fd).st_ino] = mode
        return fd

    monkeypatch.setattr(os, "open", recording_open)
    return created


@pytest.mark.parametrize("existing", [False, True], ids=["create", "rewrite-0644"])
@pytest.mark.parametrize("writer", _writer_params())
def test_the_config_file_is_never_readable_by_others(writer, existing, created_modes):
    path = settings.config_path()
    if existing:
        path.write_text(json.dumps({"other": {"kept": True}}))
        path.chmod(0o644)

    _WRITERS[writer][1]()

    info = path.stat()
    assert stat.S_IMODE(info.st_mode) == 0o600
    # The file now in place was created at a mode closed to group and others.
    assert info.st_ino in created_modes, "the config file was not created by os.open"
    assert created_modes[info.st_ino] & 0o077 == 0
    if existing:
        assert settings.load_section("other") == {"kept": True}
