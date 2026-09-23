"""Settings manager for PyironFlow control parameters.

This module handles loading, saving, and validating control settings such as
debug mode, module reload behavior, and path configurations. Settings are
persisted to the configuration file in the user's home directory.
"""

from __future__ import annotations

import json
import logging
import pathlib
import warnings
from dataclasses import dataclass, asdict, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from core.config import paths


@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    type: str = ""
    host: Optional[str] = None
    port: Optional[int] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary, omitting None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}
    
    @classmethod
    def from_dict(cls, data: dict | None) -> Optional["DatabaseConfig"]:
        """Create from dictionary, return None if empty or invalid."""
        if not data:
            return None
        return cls(
            type=data.get("type", ""),
            host=data.get("host"),
            port=data.get("port")
        )


@dataclass
class ControlSettings:
    """Control parameter settings for PyironFlow.
    
    These settings control behavior across all workflow instances and are
    persisted to the configuration file.
    """
    debug: bool = False
    force_module_reload: bool | None = None
    hash_nodes: bool = False
    workflow_path: str = ""
    nodes_path: str = ""
    database: Optional[DatabaseConfig] = None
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
        result = {
            "debug": self.debug,
            "force_module_reload": self.force_module_reload,
            "hash_nodes": self.hash_nodes,
            "workflow_path": self.workflow_path,
            "nodes_path": self.nodes_path,
            "allow_remote_source_exec": self.allow_remote_source_exec,
            "recording_enabled": self.recording_enabled,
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
            hash_nodes=data.get("hash_nodes", False),
            workflow_path=data.get("workflow_path", ""),
            nodes_path=data.get("nodes_path", ""),
            database=DatabaseConfig.from_dict(db_data),
            allow_remote_source_exec=data.get("allow_remote_source_exec", False),
            recording_enabled=data.get("recording_enabled", True),
        )


def _get_config_path() -> pathlib.Path:
    """Return the path to the configuration file in the current home directory."""
    return pathlib.Path.home() / ".pyiron_aiflow_config.json"


def get_default_settings() -> ControlSettings:
    """Return default settings with sensible values.
    
    Default paths are determined from the core config if available,
    otherwise empty strings are used.
    """
    try:
        from core.config import paths
        workflow_path = paths.WORKFLOW_STORAGE
    except ImportError:
        workflow_path = ""
    
    try:
        import pyiron_nodes
        nodes_path = pyiron_nodes.__path__[0]
    except ImportError:
        nodes_path = ""
    
    return ControlSettings(
        debug=False,
        force_module_reload=None,
        hash_nodes=False,
        workflow_path=workflow_path,
        nodes_path=nodes_path,
        database=None
    )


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
            warnings_list.append(
                f"nodes_path does not exist: {settings.nodes_path}"
            )
        elif not np_.is_dir():
            warnings_list.append(
                f"nodes_path is not a directory: {settings.nodes_path}"
            )
    
    # Settings are considered valid even with warnings
    # (users may want to set paths that don't exist yet)
    return True, warnings_list


def load_settings() -> ControlSettings:
    """Load settings from the configuration file.
    
    If the configuration file does not exist or has no CONTROL_SETTINGS section,
    default settings are returned.
    """
    config_path = _get_config_path()
    if not config_path.is_file():
        return get_default_settings()
    
    try:
        with open(config_path) as f:
            data = json.load(f)
        
        if "CONTROL_SETTINGS" in data:
            settings_dict = data["CONTROL_SETTINGS"]
            settings = ControlSettings.from_dict(settings_dict)
            
            # Validate but don't enforce
            _, warnings_list = validate_settings(settings)
            for warning in warnings_list:
                logging.warning(f"Settings validation: {warning}")
            
            return settings
        else:
            return get_default_settings()
    except Exception as e:
        warnings.warn(f"Failed to load settings from config: {e}")
        return get_default_settings()


def save_settings(settings: ControlSettings) -> bool:
    """Save settings to the configuration file.
    
    Returns True if successful, False otherwise.
    Errors are emitted as warnings rather than raised.
    """
    try:
        config_path = _get_config_path()
        
        # Read existing config or create new
        if config_path.is_file():
            with open(config_path, "r") as f:
                data = json.load(f)
        else:
            data = {}
        
        # Update CONTROL_SETTINGS section
        data["CONTROL_SETTINGS"] = settings.to_dict()
        
        # Write back to file
        with open(config_path, "w") as f:
            json.dump(data, f, indent=2)
        
        return True
    except Exception as e:
        warnings.warn(f"Failed to save settings to config: {e}")
        return False


def load_section(key: str) -> dict:
    """Read one arbitrary section of the config file, ``{}`` when absent.

    The control panel has :func:`load_settings`; other panels (the AI
    assistant's engine and repair-budget choices, for instance) keep their own
    section in the same file rather than each inventing a config of its own.
    """
    config_path = _get_config_path()
    if not config_path.is_file():
        return {}
    try:
        with open(config_path) as f:
            data = json.load(f)
        section = data.get(key, {})
        return section if isinstance(section, dict) else {}
    except Exception as e:
        warnings.warn(f"Failed to read '{key}' from config: {e}")
        return {}


def save_section(key: str, values: dict) -> bool:
    """Write one section of the config file, leaving the others alone."""
    try:
        config_path = _get_config_path()
        data = {}
        if config_path.is_file():
            with open(config_path, "r") as f:
                data = json.load(f)
        data[key] = values
        with open(config_path, "w") as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        warnings.warn(f"Failed to save '{key}' to config: {e}")
        return False