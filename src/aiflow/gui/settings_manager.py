"""Settings manager for PyironFlow control parameters.

This module handles loading, saving, and validating control settings such as
debug mode, module reload behavior, and path configurations.  They are the
GUI's own section of the config file, :data:`SECTION`, which they share with
the GUI layout (its ``layout`` entry, see :mod:`aiflow.gui.gui_config`).
"""

from __future__ import annotations

import logging
import pathlib
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aiflow.core import settings as settings_file
from aiflow.core.paths import expand_user_path
from aiflow.discovery import DiscoveryConfig
from aiflow.discovery.config import SECTION as DISCOVERY_SECTION

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aiflow.database.settings import DatabaseSettings

#: The section of the config file the GUI owns.
SECTION = "gui"


def _as_path_list(value) -> list[str]:
    """Coerce a stored value into a clean list of path strings.

    Settings files are edited by hand and outlive the code that wrote them, so
    a string where a list belongs, a ``None`` entry or a stray number must not
    take the whole config down with it.
    """
    if value is None:
        return []
    if isinstance(value, (str, pathlib.Path)):
        value = [value]
    if not isinstance(value, (list, tuple, set)):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, pathlib.Path):
            item = str(item)
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item and item not in out:
            out.append(item)
    return out


@dataclass
class ControlSettings:
    """Control parameter settings for PyironFlow.

    These settings control behavior across all workflow instances and are
    persisted to the configuration file.
    """

    debug: bool = False
    force_module_reload: bool | None = None
    workflow_path: str = ""
    extra_workflow_paths: list[str] = field(default_factory=list)
    """Additional directories shown as their own roots in the sidebar tree and
    searched when a workflow file is opened.  Equivalent to the
    ``extra_workflow_paths`` argument of :class:`~aiflow.gui.gui.PyironFlow`."""
    allow_remote_source_exec: bool = False
    """When True, dragging a catalog node onto the canvas is allowed to exec
    the remote source code it carries.  Defaults to False to prevent
    unintended remote code execution."""
    recording_enabled: bool = True
    """When False, nodes with store=True stop writing new entries to the
    database (and file storage). Existing stored results are still restored
    from cache as normal — this only stops new database entries, not reads
    of ones already there. Defaults to True (recording on)."""

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "debug": self.debug,
            "force_module_reload": self.force_module_reload,
            "workflow_path": self.workflow_path,
            "extra_workflow_paths": list(self.extra_workflow_paths),
            "allow_remote_source_exec": self.allow_remote_source_exec,
            "recording_enabled": self.recording_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ControlSettings":
        """Create from dictionary."""
        return cls(
            debug=data.get("debug", False),
            force_module_reload=data.get("force_module_reload"),
            workflow_path=data.get("workflow_path", ""),
            extra_workflow_paths=_as_path_list(data.get("extra_workflow_paths")),
            allow_remote_source_exec=data.get("allow_remote_source_exec", False),
            recording_enabled=data.get("recording_enabled", True),
        )


def default_workflow_path() -> str:
    """The workflow path of a user who chose none: the configured workflow
    storage (:func:`aiflow.core.settings.storage_paths`), resolved now."""
    return str(settings_file.storage_paths().workflows)


def _with_default_paths(settings: ControlSettings) -> ControlSettings:
    """*settings*, with the default workflow path if it was left empty."""
    settings.workflow_path = settings.workflow_path or default_workflow_path()
    return settings


#: The keys of the ``gui`` section that :func:`migrate_node_settings` replaces.
_OLD_NODE_KEYS = ("nodes_path", "node_catalog_url")


def migrate_node_settings() -> list[str]:
    """Move an old config's node settings to the ``discovery`` section, once.

    Before node discovery had its own section, the ``gui`` section held one
    node folder, ``nodes_path``, and one catalog server, ``node_catalog_url``.
    If either is there and no ``discovery`` section is, the server becomes
    the only entry of ``servers`` (an empty section counts as none), and a
    node folder that is an installed
    package (its name, found by ``importlib``, is that folder) becomes
    ``custom_nodes``.  A folder that is a registered plugin's root, or the
    default the GUI used to save (the workflow folder), is dropped silently;
    any other is dropped with a warning, returned for the GUI log.  The old
    keys leave the ``gui`` section either way, so a second run changes
    nothing.
    """
    gui = settings_file.load_section(SECTION)
    old = {key: gui.pop(key) for key in _OLD_NODE_KEYS if key in gui}
    if not old:
        return []
    messages = []
    if not settings_file.load_section(DISCOVERY_SECTION):
        url = str(old.get("node_catalog_url") or "").strip()
        folder = str(old.get("nodes_path") or "").strip()
        custom, message = _migrated_node_folder(folder, gui) if folder else ("", "")
        messages += [message] if message else []
        if url or custom:
            DiscoveryConfig(servers=(url,) if url else (), custom_nodes=custom).save()
    settings_file.save_section(SECTION, gui)
    return messages


def _migrated_node_folder(folder: str, gui: dict) -> tuple[str, str]:
    """``(custom_nodes, warning)`` for the old ``nodes_path`` *folder*."""
    import importlib.util

    from aiflow.discovery import NodeDiscovery

    path = expand_user_path(folder).resolve()
    # A dotted name would import its parent package to be looked up.
    named = path.name.isidentifier()
    defaults = {default_workflow_path(), str(gui.get("workflow_path") or "")}
    plugins = NodeDiscovery(DiscoveryConfig()).libraries()
    if any(expand_user_path(d).resolve() == path for d in defaults if d) or any(
        library.root.resolve() == path for library in plugins
    ):
        return "", ""
    try:
        spec = importlib.util.find_spec(path.name) if named else None
    except (ImportError, ValueError):
        spec = None
    locations = spec.submodule_search_locations if spec else None
    if locations and any(pathlib.Path(p).resolve() == path for p in locations):
        return path.name, ""
    return "", (
        f"Node folder `{folder}` is no longer used: install it as a package "
        "(`pip install -e`) and name it in Settings → Node libraries"
    )


def get_default_settings() -> ControlSettings:
    """The settings of a user who saved none."""
    return _with_default_paths(ControlSettings())


def validate_settings(
    settings: ControlSettings,
    database: DatabaseSettings | None = None,
    discovery: DiscoveryConfig | None = None,
) -> tuple[bool, list[str]]:
    """Validate settings and return (is_valid, warnings).

    Checks that paths are either empty strings or point to existing directories,
    and, given the *database* settings the panel saves with them, that they name
    everything a connection needs, and given the *discovery* settings, that
    each server URL is a base URL.
    Returns a tuple of (is_valid, list_of_warning_messages).
    """
    warnings_list = []

    # Validate workflow_path if provided
    if settings.workflow_path:
        wp = pathlib.Path(settings.workflow_path)
        if not wp.exists():
            warnings_list.append(
                f"workflow_path does not exist: {settings.workflow_path}"
            )
        elif not wp.is_dir():
            warnings_list.append(
                f"workflow_path is not a directory: {settings.workflow_path}"
            )

    # Each extra workflow root gets its own warning — a list of five paths with
    # one typo should say which one is wrong.
    for extra in settings.extra_workflow_paths:
        ep = expand_user_path(extra)
        if not ep.exists():
            warnings_list.append(f"extra workflow path does not exist: {extra}")
        elif not ep.is_dir():
            warnings_list.append(f"extra workflow path is not a directory: {extra}")

    # Database: only shape is checked here; whether the server answers is what
    # the panel's "Test connection" button is for.
    if database is not None and database.enabled:
        missing = [
            name
            for name in ("host", "database", "user")
            if not getattr(database, name, None)
        ]
        if missing:
            warnings_list.append(
                f"database config incomplete — missing: {', '.join(missing)}"
            )

    # Node servers: the two mistakes that produce a silent empty result rather
    # than an error, because the client builds "<base>/search" from each.
    for url in discovery.servers if discovery is not None else ():
        if not url.startswith(("http://", "https://")):
            warnings_list.append(
                f"node server URL should start with http:// or https://: {url}"
            )
        elif not re.search(r"/v\d+$", url):
            warnings_list.append(
                "node server URL usually ends with the API version, "
                f"e.g. {url}/api/v1 — got: {url}"
            )

    # Settings are considered valid even with warnings
    # (users may want to set paths that don't exist yet)
    return True, warnings_list


def load_settings() -> ControlSettings:
    """The saved settings, with defaults for whatever was not saved.

    An old config's node settings are migrated first
    (:func:`migrate_node_settings`).  A workflow path left empty gets
    :func:`default_workflow_path`, resolved now.
    """
    try:
        for message in migrate_node_settings():
            logging.warning(message)
    except Exception as e:
        warnings.warn(f"Failed to migrate the node settings: {e}")
    try:
        settings = ControlSettings.from_dict(settings_file.load_section(SECTION))
    except Exception as e:
        warnings.warn(f"Failed to load settings from config: {e}")
        return get_default_settings()

    # Validate but don't enforce; before the defaults are filled in, so only
    # what the user saved is warned about.
    _, warnings_list = validate_settings(settings)
    for warning in warnings_list:
        logging.warning(f"Settings validation: {warning}")
    return _with_default_paths(settings)


def save_settings(settings: ControlSettings) -> bool:
    """Save settings to the configuration file, keeping the saved layout.

    Returns True if successful, False otherwise.
    Errors are emitted as warnings rather than raised.
    """
    values = settings.to_dict()
    try:
        saved = settings_file.load_section(SECTION)
        if "layout" in saved:
            values["layout"] = saved["layout"]
        settings_file.save_section(SECTION, values)
        return True
    except Exception as e:
        warnings.warn(f"Failed to save '{SECTION}' to config: {e}")
        return False
