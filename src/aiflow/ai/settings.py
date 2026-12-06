"""The assistant's settings and keys: the ``ai`` section of the config file.

The section holds the assistant's configuration and the OpenAI-compatible
endpoint that the ``deepagents`` harness sends ``openai:`` models to::

    "ai": {"assistant": {...AssistantConfig...}, "openai_base_url": "..."}

The API keys are secrets, resolved through :mod:`aiflow.core.secrets` (keyring,
then the config file, then this session, then the environment); this module
only declares their slots.  Everything is read on every call, so a value saved
from the GUI settings panel takes effect without a kernel restart.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from typing import Any

from aiflow.core import secrets, settings

logger = logging.getLogger(__name__)

#: The config-file section this module owns.
SECTION = "ai"

OPENAI_API_KEY = secrets.SecretSlot("openai", "api_key", ("OPENAI_API_KEY",))
ANTHROPIC_API_KEY = secrets.SecretSlot("anthropic", "api_key", ("ANTHROPIC_API_KEY",))

#: Endpoint used when neither the config file nor the environment names one.
DEFAULT_API_BASE = "https://chat-ai.academiccloud.de/v1"

#: The model the default endpoint serves, as the ``deepagents`` harness offers it.
DEFAULT_OPENAI_MODEL = "openai-gpt-oss-120b"

#: The harness the assistant runs on unless the settings name another.
DEFAULT_HARNESS = "claude"

#: What settings from before the harnesses call a harness (their ``backend``).
_BACKEND_NAMES = {"claude_code": "claude"}
MODES = ("create", "edit")
VERIFY_LEVELS = ("constructs", "executes")


@dataclass
class AssistantConfig:
    """Everything the user can change about how the assistant works."""

    #: The name of the harness to run on, see :func:`aiflow.ai.harness.get_harness`.
    harness: str = DEFAULT_HARNESS
    model: str = "sonnet"
    mode: str = "create"
    #: ``"executes"`` proves the workflow runs; ``"constructs"`` never runs it.
    verify: str = "executes"
    max_repairs: int = 3
    #: Let the model call graph tools instead of only writing code.
    use_tools: bool = True
    #: Seconds ``wf.run()`` gets during validation.
    exec_timeout_s: int = 300
    #: Seconds one LLM turn gets.
    agent_timeout_s: int = 900
    #: Spend cap per LLM turn, for harnesses that can price one.
    max_budget_usd: float = 2.0
    #: After a successful workflow, ask the model to fix C1/C2 layout violations.
    optimize: bool = True

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.verify not in VERIFY_LEVELS:
            raise ValueError(
                f"verify must be one of {VERIFY_LEVELS}, got {self.verify!r}"
            )
        self.max_repairs = max(0, int(self.max_repairs))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AssistantConfig":
        """Build a config from stored settings, ignoring keys we no longer have.

        Settings files outlive the code that wrote them, so an unknown or
        invalid field falls back to its default instead of refusing to load.
        A harness that is not installed falls back to the default one, and a
        model is kept only with the harness it was chosen for.
        """
        from aiflow.ai.harness import available_harnesses

        data = data or {}
        known = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in data.items() if k in known}
        chosen_for = data.get("harness", data.get("backend"))
        if not isinstance(chosen_for, str):
            chosen_for = None
        chosen_for = _BACKEND_NAMES.get(chosen_for, chosen_for)
        harness = clean.get("harness")
        if not isinstance(harness, str) or harness not in available_harnesses():
            clean.pop("harness", None)
        if chosen_for not in (None, clean.get("harness", DEFAULT_HARNESS)):
            clean.pop("model", None)
        for field_name, allowed in (
            ("mode", MODES),
            ("verify", VERIFY_LEVELS),
        ):
            if clean.get(field_name) not in allowed:
                clean.pop(field_name, None)
        try:
            return cls(**clean)
        except (ValueError, TypeError):
            return cls()


def _update_section(**values: Any) -> None:
    """Replace *values* in the section, keeping the rest of it."""
    section = settings.load_section(SECTION)
    section.update(values)
    settings.save_section(SECTION, section)


def load_config() -> AssistantConfig:
    """The user's saved assistant settings, or the defaults."""
    stored = settings.load_section(SECTION).get("assistant")
    return AssistantConfig.from_dict(stored if isinstance(stored, dict) else None)


def save_config(config: AssistantConfig) -> None:
    """Persist *config*; a read-only home directory is not worth failing over."""
    try:
        _update_section(assistant=config.to_dict())
    except OSError as exc:
        logger.warning("Could not save the assistant settings: %s", exc)


def get_api_key() -> str | None:
    """The OpenAI-compatible API key, or ``None``."""
    return secrets.get(OPENAI_API_KEY)[0]


def get_anthropic_api_key() -> str | None:
    """The Anthropic API key, or ``None``."""
    return secrets.get(ANTHROPIC_API_KEY)[0]


def get_api_base() -> str:
    """The OpenAI-compatible endpoint URL.

    Order: ``openai_base_url`` in this section (what the GUI settings panel
    writes), then ``OPENAI_API_BASE``, then :data:`DEFAULT_API_BASE`.
    """
    for url in (
        settings.load_section(SECTION).get("openai_base_url"),
        os.environ.get("OPENAI_API_BASE"),
    ):
        if isinstance(url, str) and url.strip():
            return url.strip()
    return DEFAULT_API_BASE


def set_api_base(url: str) -> None:
    """Save the endpoint; ``""`` resets it to the default.

    Raises ``OSError`` when the config file cannot be written.
    """
    _update_section(openai_base_url=url.strip())
