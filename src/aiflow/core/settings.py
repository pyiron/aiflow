"""The aiflow config file, ``~/.pyiron_aiflow_config.json``.

This module decides *how* settings are stored; each subpackage decides *what*
it stores, in a section of its own (``core``, ``database``, ``ai``, ``gui``,
``secrets``).  Nothing is read or written at import: :func:`config_path`,
:func:`load_section` and :func:`storage_paths` look at the file on every call,
so a change saved anywhere takes effect at the next use, without a restart.

Saving one section is a read-modify-write of the whole file.  It is locked
against other processes (``fcntl.flock`` on a sibling ``.lock`` file, where the
platform has ``fcntl``), and the new content goes into a temporary file that is
created at mode ``0600`` and then renamed over the old one.  So a save never
loses a section another process saved at the same moment, a crash never leaves
a half-written file, and the file, which may hold plaintext secrets (see
:mod:`aiflow.core.secrets`), is never readable by anybody else, not even
briefly.
"""

from __future__ import annotations

import contextlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

from aiflow.core.paths import expand_user_path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

#: Owner read and write, nothing for group or others.
_MODE = 0o600


def config_path() -> Path:
    """The config file in the current user's home directory."""
    return Path.home() / ".pyiron_aiflow_config.json"


def _read(path: Path) -> dict:
    """The whole file as a dict, ``{}`` when it does not exist or is empty.

    Raises ``OSError`` when it cannot be read, ``ValueError`` when it is not a
    JSON object.
    """
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("the top level is not a JSON object")
    return data


def load_section(name: str) -> dict:
    """The section *name*, ``{}`` when it is absent or not a dict.

    An unreadable or malformed file reads as empty, with a warning.
    """
    path = config_path()
    try:
        section = _read(path).get(name)
    except (OSError, ValueError) as exc:
        warnings.warn(f"Ignoring the settings in {path}: {exc}", stacklevel=2)
        return {}
    return section if isinstance(section, dict) else {}


@contextlib.contextmanager
def _locked(path: Path):
    """Hold an exclusive lock on *path*'s sibling ``.lock`` file."""
    if fcntl is None:  # pragma: no cover - Windows
        yield
        return
    fd = os.open(path.with_name(path.name + ".lock"), os.O_CREAT | os.O_RDWR, _MODE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(path: Path, text: str) -> None:
    """Replace *path* by a file holding *text*, created at mode ``0600``."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, _MODE)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_section(name: str, values: dict) -> None:
    """Replace the section *name* by *values*, leaving every other section alone.

    Raises ``OSError`` when the file cannot be written, and also when it exists
    but is not valid JSON: overwriting it would throw away every other section,
    which the user may be about to repair by hand.
    """
    # Written next to the file a symlink points to, so the link survives.
    path = config_path().resolve()
    with _locked(path):
        try:
            data = _read(path)
        except ValueError as exc:
            raise OSError(f"{path} is not a valid settings file: {exc}") from exc
        data[name] = values
        _write(path, json.dumps(data, indent=2))


@dataclass(frozen=True)
class StoragePaths:
    """Where aiflow keeps its data, as configured right now."""

    root: Path
    workflows: Path
    data: Path
    ai: Path


def storage_paths() -> StoragePaths:
    """The storage locations from the ``core`` section, resolved now.

    Each of ``root``, ``workflows``, ``data`` and ``ai`` is optional, and ``~``
    is expanded in each.  ``root`` defaults to ``~/pyiron_core_data``; an unset
    child lies under the configured root (``workflows``, ``.storage``,
    ``ai_storage``).  No directory is created: the code that writes into one
    creates it.
    """
    section = load_section("core")

    def resolve(key: str, default: Path) -> Path:
        value = section.get(key)
        if isinstance(value, str) and value.strip():
            return expand_user_path(value)
        return default

    root = resolve("root", Path.home() / "pyiron_core_data")
    return StoragePaths(
        root=root,
        workflows=resolve("workflows", root / "workflows"),
        data=resolve("data", root / ".storage"),
        ai=resolve("ai", root / "ai_storage"),
    )
