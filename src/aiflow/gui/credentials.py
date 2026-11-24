"""The settings panel's secrets, resolved through :mod:`aiflow.core.secrets`.

Three kinds of secret reach the GUI: the instance database's password and the
API keys for the two AI engines.  Where they are stored and in which order they
are looked up (keyring, config file, this session, environment) is
:mod:`aiflow.core.secrets`' business; this module names the GUI's slots and
keeps the functions the panel calls.
"""

from __future__ import annotations

from typing import Iterable

from aiflow.core import secrets
from aiflow.core.secrets import keyring_available

# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------
# A "slot" is the (service, username, env-var) triple identifying one secret.
# The AI slots deliberately reuse the keyring coordinates aiflow.ai already
# reads (``keyring.get_password("openai", "api_key")`` in aiflow.ai.llm_settings), so a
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


def clear_session_secrets() -> None:
    """Forget every session-held secret.  Used by tests and by a full reset."""
    secrets.clear_session()


def _slot(service: str, username: str, env_vars: Iterable[str] = ()):
    return secrets.SecretSlot(service, username, tuple(env_vars))


# ---------------------------------------------------------------------------
# Read / write / clear
# ---------------------------------------------------------------------------


def get_secret(
    service: str,
    username: str,
    env_vars: Iterable[str] = (),
) -> tuple[str | None, str]:
    """The secret and where it came from; see :func:`aiflow.core.secrets.get`."""
    return secrets.get(_slot(service, username, env_vars))


def secret_status(
    service: str,
    username: str,
    env_vars: Iterable[str] = (),
) -> dict:
    """Presence and origin of a secret; see :func:`aiflow.core.secrets.status`."""
    return secrets.status(_slot(service, username, env_vars))


def set_secret(service: str, username: str, value: str) -> str:
    """Store *value* and report where it went; see :func:`aiflow.core.secrets.store`."""
    return secrets.store(_slot(service, username), value)


def delete_secret(service: str, username: str) -> bool:
    """Remove a stored secret; see :func:`aiflow.core.secrets.clear`."""
    return secrets.clear(_slot(service, username))


# ---------------------------------------------------------------------------
# Named slots
# ---------------------------------------------------------------------------


def get_slot(name: str) -> tuple[str | None, str]:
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


def set_slot(name: str, value: str) -> str:
    """Store into one of the named :data:`SLOTS`; see :func:`set_secret`."""
    coords = SLOTS.get(name)
    if coords is None:
        return ""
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


def get_db_password(secret_key: str) -> tuple[str | None, str]:
    """The password for the connection identified by *secret_key*."""
    return get_secret(DB_SERVICE, secret_key, DB_ENV_VARS)


def db_password_status(secret_key: str) -> dict:
    """Presence and origin of a connection's password."""
    return secret_status(DB_SERVICE, secret_key, DB_ENV_VARS)


def set_db_password(secret_key: str, value: str) -> str:
    """Store the password for the connection identified by *secret_key*.

    Returns where it went — see :func:`set_secret`.
    """
    return set_secret(DB_SERVICE, secret_key, value)


def clear_db_password(secret_key: str) -> bool:
    """Forget the password for the connection identified by *secret_key*."""
    return delete_secret(DB_SERVICE, secret_key)
