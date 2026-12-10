"""The ``discovery`` section of the aiflow config file.

Everything in it is opt-in: with an empty section only the installed plugins
are discovered, and no server is asked anything.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from aiflow.core import settings

__all__ = ["SECTION", "DiscoveryConfig"]

#: The config-file section this module reads and writes.
SECTION = "discovery"


def _strings(value) -> tuple[str, ...]:
    """The non-blank strings of *value*, stripped, in order, each once."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        return ()
    stripped = (item.strip() for item in value if isinstance(item, str))
    return tuple(dict.fromkeys(item for item in stripped if item))


@dataclass(frozen=True)
class DiscoveryConfig:
    """Which libraries and servers to use beyond the installed plugins."""

    #: Module names of further node libraries.
    libraries: tuple[str, ...] = ()
    #: sim-atlas base URLs, including the version prefix (``…/api/v1``).
    servers: tuple[str, ...] = ()
    #: Module name of the one package aiflow writes node modules into.
    custom_nodes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "libraries", _strings(self.libraries))
        # Without trailing slashes, so "<base>/search" never doubles one.
        servers = (url.rstrip("/") for url in _strings(self.servers))
        object.__setattr__(self, "servers", tuple(dict.fromkeys(filter(None, servers))))
        custom = self.custom_nodes
        object.__setattr__(
            self, "custom_nodes", custom.strip() if isinstance(custom, str) else ""
        )

    @classmethod
    def load(cls) -> DiscoveryConfig:
        """The saved section; a missing or malformed value reads as unset."""
        section = settings.load_section(SECTION)
        return cls(
            libraries=section.get("libraries", ()),
            servers=section.get("servers", ()),
            custom_nodes=section.get("custom_nodes", ""),
        )

    def save(self) -> None:
        """Replace the saved section by this configuration."""
        values = asdict(self)
        settings.save_section(
            SECTION,
            {key: list(v) if isinstance(v, tuple) else v for key, v in values.items()},
        )
