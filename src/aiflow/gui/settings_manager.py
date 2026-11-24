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
from dataclasses import asdict, dataclass, field

from aiflow.core import settings as settings_file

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


#: Database backends the settings panel can configure.  ``"none"`` (and the
#: legacy empty string) mean "no database" — nodes then keep their results in
#: memory only.
DATABASE_TYPES = ("none", "postgresql")


@dataclass
class DatabaseConfig:
    """Connection parameters for the instance database.

    The password is deliberately absent: it lives in the system keyring (see
    :mod:`aiflow.gui.credentials`), so this object never carries a secret.  On a
    machine with no usable keyring the password does land in the config file,
    but in its own ``secrets`` section rather than here — the connection
    parameters stay shareable, and the file is held at ``0600``.
    """

    type: str = "none"
    host: str | None = None
    port: int | None = 5432
    database: str | None = None
    user: str | None = None
    table_name: str = "nodes"
    storage_path: str | None = None

    @property
    def enabled(self) -> bool:
        """Whether this config asks for a database at all."""
        return self.type not in ("", "none")

    def to_dict(self) -> dict:
        """Convert to dictionary, omitting None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict | None) -> DatabaseConfig | None:
        """Create from dictionary, return None if empty or invalid.

        Tolerant of the older ``{type, host, port}`` shape this dataclass used
        to have, and of a config file written by a newer version: unknown keys
        are dropped rather than raising.
        """
        if not data:
            return None

        def _int_or_none(value) -> int | None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        db_type = str(data.get("type") or "none")
        if db_type not in DATABASE_TYPES:
            db_type = "none"
        port = _int_or_none(data.get("port"))
        return cls(
            type=db_type,
            host=data.get("host"),
            port=5432 if port is None else port,
            database=data.get("database"),
            user=data.get("user"),
            table_name=str(data.get("table_name") or "nodes"),
            storage_path=data.get("storage_path"),
        )

    def secret_key(self) -> str:
        """Keyring username under which this connection's password is stored.

        Keyed by the whole connection identity, so switching between two
        databases does not silently reuse the other one's password.
        """
        return f"{self.user or ''}@{self.host or ''}:{self.port or ''}/{self.database or ''}"


@dataclass
class ControlSettings:
    """Control parameter settings for PyironFlow.

    These settings control behavior across all workflow instances and are
    persisted to the configuration file.
    """

    debug: bool = False
    force_module_reload: bool | None = None
    workflow_path: str = ""
    nodes_path: str = ""
    extra_workflow_paths: list[str] = field(default_factory=list)
    """Additional directories shown as their own roots in the sidebar tree and
    searched when a workflow file is opened.  Equivalent to the
    ``extra_workflow_paths`` argument of :class:`~aiflow.gui.gui.PyironFlow`."""
    database: DatabaseConfig | None = None
    allow_remote_source_exec: bool = False
    """When True, dragging a catalog node onto the canvas is allowed to exec
    the remote source code it carries.  Defaults to False to prevent
    unintended remote code execution."""
    recording_enabled: bool = True
    """When False, nodes with store=True stop writing new entries to the
    database (and file storage). Existing stored results are still restored
    from cache as normal — this only stops new database entries, not reads
    of ones already there. Defaults to True (recording on)."""
    node_catalog_url: str = ""
    """Base URL of the Simulation Atlas node catalog, *including* the version
    prefix — e.g. ``https://host/api/v1``.  :mod:`aiflow.gui.node_catalog_client`
    reads it from the saved settings on every call; empty means it falls back
    to the ``SIM_ATLAS_API_URL`` environment variable, and with neither,
    searches come back empty instead of failing."""

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        result = {
            "debug": self.debug,
            "force_module_reload": self.force_module_reload,
            "workflow_path": self.workflow_path,
            "nodes_path": self.nodes_path,
            "extra_workflow_paths": list(self.extra_workflow_paths),
            "allow_remote_source_exec": self.allow_remote_source_exec,
            "recording_enabled": self.recording_enabled,
            "node_catalog_url": self.node_catalog_url,
        }
        if self.database:
            result["database"] = self.database.to_dict()
        else:
            result["database"] = None
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "ControlSettings":
        """Create from dictionary."""
        db_data = data.get("database")
        return cls(
            debug=data.get("debug", False),
            force_module_reload=data.get("force_module_reload"),
            workflow_path=data.get("workflow_path", ""),
            nodes_path=data.get("nodes_path", ""),
            extra_workflow_paths=_as_path_list(data.get("extra_workflow_paths")),
            database=DatabaseConfig.from_dict(db_data),
            allow_remote_source_exec=data.get("allow_remote_source_exec", False),
            recording_enabled=data.get("recording_enabled", True),
            node_catalog_url=catalog_url(data.get("node_catalog_url")),
        )


def catalog_url(value) -> str:
    """A saved ``node_catalog_url``, cleaned up; ``""`` for none.

    Trailing slashes are stripped here rather than at every use, so a URL
    pasted with one still forms "<base>/search" and not "<base>//search".
    """
    return str(value or "").strip().rstrip("/")


def default_nodes_path() -> str:
    """The source root of the first registered node library, or ``""``.

    Node libraries register under the ``aiflow.node_libraries`` entry point;
    aiflow never names one.
    """
    from aiflow.ai.node_library import registered_libraries

    libraries = registered_libraries()
    return str(libraries[0].root) if libraries else ""


def default_paths() -> tuple[str, str]:
    """``(workflow_path, nodes_path)`` for a user who chose neither.

    The workflow path is the configured workflow storage
    (:func:`aiflow.core.settings.storage_paths`), resolved now; the nodes path
    is the first registered node library, else the workflow storage too.
    """
    workflows = str(settings_file.storage_paths().workflows)
    return workflows, default_nodes_path() or workflows


def _with_default_paths(settings: ControlSettings) -> ControlSettings:
    """*settings*, with the default for each path left empty."""
    if not (settings.workflow_path and settings.nodes_path):
        workflow_path, nodes_path = default_paths()
        settings.workflow_path = settings.workflow_path or workflow_path
        settings.nodes_path = settings.nodes_path or nodes_path
    return settings


def get_default_settings() -> ControlSettings:
    """The settings of a user who saved none."""
    return _with_default_paths(ControlSettings())


def validate_settings(settings: ControlSettings) -> tuple[bool, list[str]]:
    """Validate settings and return (is_valid, warnings).

    Checks that paths are either empty strings or point to existing directories.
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

    # Validate nodes_path if provided
    if settings.nodes_path:
        np_ = pathlib.Path(settings.nodes_path)
        if not np_.exists():
            warnings_list.append(f"nodes_path does not exist: {settings.nodes_path}")
        elif not np_.is_dir():
            warnings_list.append(
                f"nodes_path is not a directory: {settings.nodes_path}"
            )

    # Each extra workflow root gets its own warning — a list of five paths with
    # one typo should say which one is wrong.
    for extra in settings.extra_workflow_paths:
        ep = pathlib.Path(extra).expanduser()
        if not ep.exists():
            warnings_list.append(f"extra workflow path does not exist: {extra}")
        elif not ep.is_dir():
            warnings_list.append(f"extra workflow path is not a directory: {extra}")

    # Database: only shape is checked here; whether the server answers is what
    # the panel's "Test connection" button is for.
    db = settings.database
    if db is not None and db.enabled:
        missing = [
            name for name in ("host", "database", "user") if not getattr(db, name, None)
        ]
        if missing:
            warnings_list.append(
                f"database config incomplete — missing: {', '.join(missing)}"
            )

    # Node catalog: the two mistakes that produce a silent empty result rather
    # than an error, because the client builds "<base>/search" from this.
    url = settings.node_catalog_url
    if url:
        if not url.startswith(("http://", "https://")):
            warnings_list.append(
                f"node catalog URL should start with http:// or https://: {url}"
            )
        elif not re.search(r"/v\d+$", url):
            warnings_list.append(
                "node catalog URL usually ends with the API version, "
                f"e.g. {url.rstrip('/')}/api/v1 — got: {url}"
            )

    # Settings are considered valid even with warnings
    # (users may want to set paths that don't exist yet)
    return True, warnings_list


def load_settings() -> ControlSettings:
    """The saved settings, with defaults for whatever was not saved.

    Paths left empty get :func:`default_paths`, resolved now.
    """
    try:
        settings = ControlSettings.from_dict(load_section(SECTION))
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
    saved = load_section(SECTION)
    if "layout" in saved:
        values["layout"] = saved["layout"]
    return save_section(SECTION, values)


def load_section(key: str) -> dict:
    """Read one section of the config file, ``{}`` when absent.

    See :func:`aiflow.core.settings.load_section`.
    """
    return settings_file.load_section(key)


def save_section(key: str, values: dict) -> bool:
    """Write one section of the config file, leaving the others alone.

    See :func:`aiflow.core.settings.save_section`; a failure is a warning here,
    and the result says whether the section was saved.
    """
    try:
        settings_file.save_section(key, values)
        return True
    except Exception as e:
        warnings.warn(f"Failed to save '{key}' to config: {e}")
        return False
