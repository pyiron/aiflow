"""Credentials for the agent: what its environment needs, and whether there are any.

The agent authenticates the way Claude Code does: with an Anthropic key, a
provider setup (Bedrock, Vertex, Foundry) in environment variables, or the
CLI's own login.  An isolated session loads none of the user's settings, so
the provider variables of their ``settings.json`` are handed over here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from aiflow.ai import settings as ai_settings

#: Settings ``env`` entries that pick and authenticate the API provider and map
#: model aliases.  Nothing else from the operator's settings may reach the agent.
PROVIDER_ENV_PREFIXES = (
    "ANTHROPIC_",
    "CLAUDE_CODE_USE_",
    "AWS_",
    "CLOUD_ML_",
    "VERTEX_",
)

#: Environment variables that authenticate Claude Code by themselves.
CREDENTIAL_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
)


def _config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def settings_provider_env() -> dict[str, str]:
    """Provider variables from the ``env`` block of the user's Claude Code
    ``settings.json``; values already in ``os.environ`` win."""
    env = _json(_config_dir() / "settings.json").get("env")
    if not isinstance(env, dict):
        return {}
    return {
        k: str(v)
        for k, v in env.items()
        if k.startswith(PROVIDER_ENV_PREFIXES) and k not in os.environ
    }


def agent_env() -> dict[str, str]:
    """The environment variables the agent needs beyond ``os.environ``.

    The provider variables of the user's settings, and the Anthropic key that
    :func:`aiflow.ai.settings.get_anthropic_api_key` resolves, so a key stored
    in the keyring or the config file wins over an inherited
    ``ANTHROPIC_API_KEY``, as it does for every other consumer.
    """
    env = settings_provider_env()
    key = ai_settings.get_anthropic_api_key()
    if key and key != os.environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = key
    return env


def logged_in() -> bool:
    """Whether Claude Code has a login of its own: a credentials file (Linux,
    Windows) or an account in its state file (also where the login is kept in
    the macOS keychain)."""
    root = _config_dir()
    if (root / ".credentials.json").is_file():
        return True
    state = (
        root / ".claude.json"
        if os.environ.get("CLAUDE_CONFIG_DIR")
        else Path.home() / ".claude.json"
    )
    return bool(_json(state).get("oauthAccount"))


def credentials_found() -> bool:
    """Whether the agent will find credentials of any kind."""
    env = {**os.environ, **agent_env()}
    return (
        any(env.get(k) for k in CREDENTIAL_ENV)
        or any(
            k.startswith("CLAUDE_CODE_USE_")
            and env[k].lower() not in ("", "0", "false")
            for k in env
        )
        or logged_in()
    )
