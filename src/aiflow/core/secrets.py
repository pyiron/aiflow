"""Secret lookup: the one place that resolves API keys and passwords.

A secret is named by a :class:`SecretSlot`, which the subpackage that uses it
declares; this module knows none of them.  Every consumer resolves a slot in
the same order, **keyring → config file → this session → environment**, and
learns which of those answered.

The keyring is always preferred.  The other tiers exist for machines with no
writable credential store, such as a headless cluster login node, where
``keyring`` resolves to its ``fail`` backend:

* **config file**: the ``secrets`` section of the config file, under the key
  ``"<service>/<username>"``, in plaintext.  :mod:`aiflow.core.settings` keeps
  the file at mode ``0600``; that is the whole of the protection.
* **session**: held in this process only, for when even the config file cannot
  be written; gone when the process ends.
* **environment**: the slot's ``env_vars``, read-only.

``keyring`` is an optional dependency, imported on first use.  Nothing here
raises for a missing or broken backend: a secret that cannot be read from the
keyring is looked up in the next tier.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from aiflow.core import settings

logger = logging.getLogger(__name__)

#: Section of the config file holding plaintext secrets.
_SECTION = "secrets"


@dataclass(frozen=True)
class SecretSlot:
    """One secret: its keyring coordinates and the variables that may hold it."""

    service: str
    username: str
    env_vars: tuple[str, ...] = ()


def _key(slot: SecretSlot) -> str:
    """The key *slot* is filed under in the config section."""
    return f"{slot.service}/{slot.username}"


#: Secrets held for this process only, keyed by ``(service, username)``.
_session: dict[tuple[str, str], str] = {}


def clear_session() -> None:
    """Forget every session-held secret.  Used by tests and by a full reset."""
    _session.clear()


def _keyring():
    """The ``keyring`` module, or ``None`` when it is unusable here."""
    try:
        import keyring

        return keyring
    except Exception as exc:  # pragma: no cover - depends on the machine
        logger.debug("keyring unavailable: %s", exc)
        return None


def keyring_available() -> bool:
    """Whether secrets can be *written* to a keyring on this machine."""
    kr = _keyring()
    if kr is None:
        return False
    try:
        backend = kr.get_keyring()
    except Exception as exc:  # pragma: no cover - depends on the machine
        logger.debug("keyring backend unavailable: %s", exc)
        return False
    # keyring's fail backend refuses every write; storing into it would only
    # ever report an error.
    return "fail" not in type(backend).__module__.lower()


def _present(value) -> bool:
    """An empty or whitespace-only value counts as absent."""
    return isinstance(value, str) and bool(value.strip())


def _write_config(slot: SecretSlot, value: str | None) -> bool:
    """Store (or, with *value* ``None``, remove) *slot* in the config file."""
    try:
        section = settings.load_section(_SECTION)
        if value is None:
            if _key(slot) not in section:
                return True
            del section[_key(slot)]
        else:
            section[_key(slot)] = value
        settings.save_section(_SECTION, section)
        return True
    except OSError as exc:
        logger.warning("Could not store %s in the config file: %s", _key(slot), exc)
        return False


def get(slot: SecretSlot) -> tuple[str | None, str]:
    """The secret and where it came from.

    Returns ``(value, source)`` where *source* is ``"keyring"``, ``"config"``,
    ``"session"``, ``"env:NAME"`` or ``"none"``.
    """
    kr = _keyring()
    if kr is not None:
        try:
            value = kr.get_password(slot.service, slot.username)
        except Exception as exc:
            logger.debug("keyring read failed for %s: %s", _key(slot), exc)
            value = None
        if _present(value):
            return value, "keyring"

    value = settings.load_section(_SECTION).get(_key(slot))
    if _present(value):
        return value, "config"

    # Ahead of the environment: something the user typed in is a more specific
    # answer than a process-wide variable.
    value = _session.get((slot.service, slot.username))
    if _present(value):
        return value, "session"

    for name in slot.env_vars:
        value = os.environ.get(name)
        if _present(value):
            return value, f"env:{name}"

    return None, "none"


def status(slot: SecretSlot) -> dict:
    """Presence and origin of a secret, never the secret itself.

    ``writable`` means "a *keyring* will take it": a caller uses it to warn
    that a stored secret would land in plaintext.
    """
    value, source = get(slot)
    return {
        "present": value is not None,
        "source": source,
        "writable": keyring_available(),
    }


def store(slot: SecretSlot, value: str) -> str:
    """Store *value* and report where it went.

    ``"keyring"`` for the system credential store, ``"config"`` when there is
    no keyring and it went into the config file in plaintext, ``"session"``
    when even that failed and it is held in this process only.
    """
    key = (slot.service, slot.username)
    kr = _keyring()
    if kr is not None and keyring_available():
        try:
            kr.set_password(slot.service, slot.username, value)
        except Exception as exc:
            logger.warning("Failed to store %s in the keyring: %s", _key(slot), exc)
        else:
            # A keyring copy supersedes a plaintext one left from when there
            # was no keyring; leaving it would keep a stale secret readable.
            _session.pop(key, None)
            _write_config(slot, None)
            return "keyring"

    if _write_config(slot, value):
        _session.pop(key, None)
        return "config"

    _session[key] = value
    return "session"


def clear(slot: SecretSlot) -> bool:
    """Remove a stored secret from every tier that can be written.

    ``True`` also when there was nothing to remove: the slot ends up empty.
    An environment variable cannot be cleared from here.
    """
    # Unconditionally, and before the keyring: leaving either copy behind would
    # make a cleared secret keep working.
    _session.pop((slot.service, slot.username), None)
    _write_config(slot, None)
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(slot.service, slot.username)
        except Exception as exc:
            # keyring raises PasswordDeleteError when the entry is not there.
            logger.debug("Nothing to delete in the keyring for %s: %s", _key(slot), exc)
    return True
