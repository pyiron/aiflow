"""Secret storage for the settings panel — the one place that touches keyring.

Three kinds of secret reach the GUI: the instance database's password and the
API keys for the two AI engines.  They go to the system keyring, with the
environment as a read-only fallback so a machine that has no usable keyring
backend (headless Linux, a CI container) can still supply credentials the way
it always could.

Resolution order for a read is **keyring → config file → this session →
environment → nothing**, and every function reports *which* of those answered.
That matters in the panel: "stored in keyring" and "coming from
OPENAI_API_KEY" behave differently when the user clears the field, so the UI
has to be able to say which one it is.

The last three tiers exist for machines with no writable credential store — a
headless cluster login node, where ``keyring`` resolves to its ``fail``
backend.  Without them the panel could test a connection with the password the
user just typed and then fail to *save* the same connection, because the save
path can only read back what was stored.

**The config-file tier holds the secret in plaintext.**  ``keyring`` exists to
avoid exactly that, so it is always preferred and the file is only used when
there is no keyring to use.  The file is held at mode ``0600`` — owner read and
write, nothing for group or other — on every write, because a home directory on
a shared cluster filesystem is not private by default.  That is the whole of
the protection: anyone who can read the file, or a backup of it, has the
password.  The panel says where a secret lives so this is never a surprise.

The session tier is the last resort, for when even the config file cannot be
written.  It lives in this process and nowhere else, and is gone when the
kernel restarts.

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


#: Secrets held for this process only, keyed by ``(service, username)``.  Written
#: to solely when neither the keyring nor the config file will take them; see
#: the module docstring.
_SESSION_SECRETS: dict[tuple[str, str], str] = {}

#: Section of ``~/.pyiron_aiflow_config.json`` holding plaintext secrets.  Named
#: so that a user opening the file knows at a glance what is in it.
_CONFIG_SECTION = "SECRETS"


def clear_session_secrets() -> None:
    """Forget every session-held secret.  Used by tests and by a full reset."""
    _SESSION_SECRETS.clear()


def _config_key(service: str, username: str) -> str:
    """The flat key a secret is filed under in the config section."""
    return f"{service}/{username}"


def _read_config_secret(service: str, username: str) -> Optional[str]:
    """The plaintext secret stored in the config file, or ``None``."""
    try:
        from .settings_manager import load_section

        value = load_section(_CONFIG_SECTION).get(_config_key(service, username))
    except Exception as exc:  # pragma: no cover - unreadable config
        logger.debug("config secret read failed for %s/%s: %s", service, username, exc)
        return None
    return value if isinstance(value, str) else None


def _write_config_secret(service: str, username: str, value: Optional[str]) -> bool:
    """Store (or, with *value* ``None``, remove) a secret in the config file.

    The file is re-secured to ``0600`` by ``save_section`` on every write, so a
    config that existed before secrets were kept in it is tightened as soon as
    one is added.
    """
    try:
        from .settings_manager import load_section, save_section

        secrets = dict(load_section(_CONFIG_SECTION))
        key = _config_key(service, username)
        if value is None:
            secrets.pop(key, None)
        else:
            secrets[key] = value
        return save_section(_CONFIG_SECTION, secrets)
    except Exception as exc:
        logger.warning(
            "Could not store secret %s/%s in the config file: %s",
            service,
            username,
            exc,
        )
        return False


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

    Returns ``(value, source)`` where *source* is ``"keyring"``, ``"config"``,
    ``"session"``, ``"env:NAME"`` or ``"none"``.  An empty or whitespace-only
    stored value counts as absent — a cleared field should not read back as a
    key made of spaces.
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

    value = _read_config_secret(service, username)
    if value and value.strip():
        return value, "config"

    # Both ahead of the environment: something the user typed into the panel is
    # a more specific answer than a process-wide PGPASSWORD.
    value = _SESSION_SECRETS.get((service, username))
    if value and value.strip():
        return value, "session"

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

    ``writable`` means "a *keyring* will take it", not "it can be stored at
    all" — since the config-file tier exists, storing always succeeds on a
    normal machine.  The panel uses it to decide whether to warn that a saved
    secret lands in plaintext, so it has to stay keyring-specific.
    """
    value, source = get_secret(service, username, env_vars)
    return {
        "present": value is not None,
        "source": source,
        "writable": keyring_available(),
    }


def set_secret(service: str, username: str, value: str) -> str:
    """Store *value* and report where it went.

    Returns ``"keyring"`` when it was written to the system credential store,
    ``"config"`` when there is no keyring and it went into
    ``~/.pyiron_aiflow_config.json`` in plaintext at mode ``0600``, ``"session"``
    when even that failed and it is being held in memory for this kernel only,
    and ``""`` when it could not be kept at all.  All four are truthy/falsy in
    the same way the old boolean was, so ``if set_secret(...)`` still reads as
    "was it kept", but a caller that has to tell the user how durable — and how
    exposed — the answer is can look at the value.
    """
    kr = _keyring()
    if kr is not None and keyring_available():
        try:
            kr.set_password(service, username, value)
            _SESSION_SECRETS.pop((service, username), None)
            # A keyring copy supersedes anything left in the config file from
            # when there was no keyring; leaving it behind would keep a stale
            # password readable in plaintext forever.
            _write_config_secret(service, username, None)
            return "keyring"
        except Exception as exc:
            logger.warning("Failed to store secret %s/%s: %s", service, username, exc)

    # No keyring.  The config file is the durable alternative the user asked
    # for: a password typed into the panel survives a kernel restart, at the
    # cost of being stored in plaintext.
    if _write_config_secret(service, username, value):
        _SESSION_SECRETS.pop((service, username), None)
        return "config"

    # Not even the config file could be written (read-only home, full disk).
    # Keep it for this process so the panel can at least connect with what the
    # user typed, rather than testing a connection successfully and then
    # failing to save the very same one.
    _SESSION_SECRETS[(service, username)] = value
    return "session"


def delete_secret(service: str, username: str) -> bool:
    """Remove a stored secret.

    ``True`` also when there was nothing to remove: the caller asked for the
    slot to end up empty, and it is.  An environment variable cannot be cleared
    from here — the panel says so rather than pretending otherwise.
    """
    # Unconditionally, and before the keyring: the session and config copies are
    # what "clear this" can always honour, and leaving either behind would make
    # a cleared password keep working — until the kernel restarts, or forever.
    _SESSION_SECRETS.pop((service, username), None)
    _write_config_secret(service, username, None)
    kr = _keyring()
    if kr is None:
        return True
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


def get_db_password(secret_key: str) -> tuple[Optional[str], str]:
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
