"""Secret storage for the settings panel — the one place that touches keyring.

Three kinds of secret reach the GUI: the instance database's password and the
API keys for the two AI engines.  None of them belong in
``~/.pyiron_aiflow_config.json``, which is plain JSON in the home directory and
is read by :mod:`pyironflow.settings_manager` for everything else.  They go to
the system keyring instead, with the environment as a read-only fallback so a
machine that has no usable keyring backend (headless Linux, a CI container) can
still supply credentials the way it always could.

Resolution order for a read is always **keyring → environment → nothing**, and
every function reports *which* of those answered.  That matters in the panel:
"stored in keyring" and "coming from OPENAI_API_KEY" behave differently when
the user clears the field, so the UI has to be able to say which one it is.

Nothing here ever raises for a missing or broken backend — ``keyring`` on a
machine with no credential store throws on the first call, and a settings panel
that cannot open because of that is worse than one that shows "env only".
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------
# A "slot" is the (service, username, env-var) triple identifying one secret.
# The AI slots deliberately reuse the keyring coordinates pyiron_ai already
# reads (``keyring.get_password("openai", "api_key")`` in node_store.py), so a
# user who set their key up before this panel existed does not have to do it
# again.

#: Keyring service for the instance database password.  The *username* is the
#: connection identity — see ``DatabaseConfig.secret_key()``.
DB_SERVICE = "aiflow-db"
DB_ENV_VARS = ("PGPASSWORD",)

OPENAI_SERVICE = "openai"
OPENAI_USERNAME = "api_key"
OPENAI_ENV_VARS = ("OPENAI_API_KEY",)

ANTHROPIC_SERVICE = "anthropic"
ANTHROPIC_USERNAME = "api_key"
ANTHROPIC_ENV_VARS = ("ANTHROPIC_API_KEY",)

#: Slot names the frontend may ask for, mapped to their coordinates.  Keeping
#: the mapping here means a command handler can validate the name it was sent
#: instead of trusting it as a keyring service.
SLOTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "openai_api_key": (OPENAI_SERVICE, OPENAI_USERNAME, OPENAI_ENV_VARS),
    "anthropic_api_key": (ANTHROPIC_SERVICE, ANTHROPIC_USERNAME, ANTHROPIC_ENV_VARS),
}


# ---------------------------------------------------------------------------
# Keyring access, guarded
# ---------------------------------------------------------------------------

def _keyring():
    """The ``keyring`` module, or ``None`` when it is unusable here."""
    try:
        import keyring

        return keyring
    except Exception as exc:  # pragma: no cover - depends on the machine
        logger.debug("keyring unavailable: %s", exc)
        return None


def keyring_available() -> bool:
    """Whether secrets can be *written* on this machine."""
    kr = _keyring()
    if kr is None:
        return False
    try:
        backend = kr.get_keyring()
    except Exception as exc:  # pragma: no cover - depends on the machine
        logger.debug("keyring backend unavailable: %s", exc)
        return False
    # keyring ships a null backend that accepts writes and forgets them; saving
    # into it would report success and lose the key.
    return "fail" not in type(backend).__module__.lower()


# ---------------------------------------------------------------------------
# Read / write / clear
# ---------------------------------------------------------------------------

def get_secret(
    service: str,
    username: str,
    env_vars: Iterable[str] = (),
) -> tuple[Optional[str], str]:
    """The secret and where it came from.

    Returns ``(value, source)`` where *source* is ``"keyring"``, ``"env:NAME"``
    or ``"none"``.  An empty or whitespace-only stored value counts as absent —
    a cleared field should not read back as a key made of spaces.
    """
    kr = _keyring()
    if kr is not None:
        try:
            value = kr.get_password(service, username)
        except Exception as exc:  # pragma: no cover - depends on the machine
            logger.debug("keyring read failed for %s/%s: %s", service, username, exc)
            value = None
        if value and value.strip():
            return value, "keyring"

    for name in env_vars:
        value = os.environ.get(name)
        if value and value.strip():
            return value, f"env:{name}"

    return None, "none"


def secret_status(
    service: str,
    username: str,
    env_vars: Iterable[str] = (),
) -> dict:
    """Presence and origin of a secret — never the secret itself.

    This is what gets pushed to the frontend.  The value stays in Python.
    """
    value, source = get_secret(service, username, env_vars)
    return {
        "present": value is not None,
        "source": source,
        "writable": keyring_available(),
    }


def set_secret(service: str, username: str, value: str) -> bool:
    """Store *value*; ``False`` when the keyring refused or is unusable."""
    kr = _keyring()
    if kr is None or not keyring_available():
        return False
    try:
        kr.set_password(service, username, value)
        return True
    except Exception as exc:
        logger.warning("Failed to store secret %s/%s: %s", service, username, exc)
        return False


def delete_secret(service: str, username: str) -> bool:
    """Remove a stored secret.

    ``True`` also when there was nothing to remove: the caller asked for the
    slot to end up empty, and it is.  An environment variable cannot be cleared
    from here — the panel says so rather than pretending otherwise.
    """
    kr = _keyring()
    if kr is None:
        return False
    try:
        kr.delete_password(service, username)
        return True
    except Exception as exc:
        # keyring raises PasswordDeleteError when the entry is not there.
        logger.debug("Nothing to delete for %s/%s (%s)", service, username, exc)
        return True


# ---------------------------------------------------------------------------
# Named slots
# ---------------------------------------------------------------------------

def get_slot(name: str) -> tuple[Optional[str], str]:
    """:func:`get_secret` for one of the named :data:`SLOTS`."""
    coords = SLOTS.get(name)
    if coords is None:
        return None, "none"
    return get_secret(*coords)


def slot_status(name: str) -> dict:
    """:func:`secret_status` for one of the named :data:`SLOTS`."""
    coords = SLOTS.get(name)
    if coords is None:
        return {"present": False, "source": "none", "writable": keyring_available()}
    return secret_status(*coords)


def set_slot(name: str, value: str) -> bool:
    """Store into one of the named :data:`SLOTS`."""
    coords = SLOTS.get(name)
    if coords is None:
        return False
    service, username, _ = coords
    return set_secret(service, username, value)


def clear_slot(name: str) -> bool:
    """Clear one of the named :data:`SLOTS`."""
    coords = SLOTS.get(name)
    if coords is None:
        return False
    service, username, _ = coords
    return delete_secret(service, username)


# ---------------------------------------------------------------------------
# Database password
# ---------------------------------------------------------------------------

def get_db_password(secret_key: str) -> tuple[Optional[str], str]:
    """The password for the connection identified by *secret_key*."""
    return get_secret(DB_SERVICE, secret_key, DB_ENV_VARS)


def db_password_status(secret_key: str) -> dict:
    """Presence and origin of a connection's password."""
    return secret_status(DB_SERVICE, secret_key, DB_ENV_VARS)


def set_db_password(secret_key: str, value: str) -> bool:
    """Store the password for the connection identified by *secret_key*."""
    return set_secret(DB_SERVICE, secret_key, value)


def clear_db_password(secret_key: str) -> bool:
    """Forget the password for the connection identified by *secret_key*."""
    return delete_secret(DB_SERVICE, secret_key)
