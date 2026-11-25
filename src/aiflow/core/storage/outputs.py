"""Private: the HDF5 file a node's outputs are stored in, ``<dir>/<hash>.hdf5``."""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Iterable
from typing import TYPE_CHECKING

from aiflow.core.identity import get_hash
from aiflow.core.ports import NotData
from aiflow.core.settings import storage_paths

# A module reference: its HDF5 classes load h5py on first use.
from aiflow.core.storage import generic
from aiflow.core.storage.generic import JSONGroup
from aiflow.core.storage.reconstruction.util import (
    deserialize_obj,
    pickle_dump,
    pickle_load,
    serialize_obj,
)

if TYPE_CHECKING:
    from aiflow.core.node import Node

logger = logging.getLogger(__name__)


# =========================================================================== #
#  Exception Classes                                                           #
# =========================================================================== #


class StorageSkippedWarning(UserWarning, Exception):
    """
    Warning raised when node output storage is skipped.

    This occurs when output values cannot be pickled (e.g., contain
    non-picklable objects like file handles, database connections, etc.).
    When raised, no HDF5 file is written to disk.

    The exception is both a UserWarning (for silent catching) and an
    Exception (for explicit raising and testing).
    """

    pass


def store_node_outputs(
    node: Node,
    storage_path: str | pathlib.Path | None = None,
    verbose: bool = False,
    node_hash: str | None = None,
) -> str:
    """
    Store a node's outputs into an HDF5 file.

    Args:
        node (Node): The node whose outputs should be stored.
        storage_path (str | pathlib.Path | None): Path to storage directory;
            ``None`` means the configured data directory
            (:func:`aiflow.core.settings.storage_paths`) at the time of the call.
        verbose (bool): Print debug logging.

    Returns:
        str: The file path where the node's outputs are stored.

    Raises:
        ValueError: If any output of the node is NOT_DATA.
    """
    if node_hash is None:
        node_hash = get_hash(node)
    if storage_path is None:
        storage_path = storage_paths().data
    elif isinstance(storage_path, str):
        storage_path = pathlib.Path(storage_path)

    output_path = storage_path / f"{node_hash}.hdf5"

    storage_path.mkdir(parents=True, exist_ok=True)

    if verbose:
        logger.info(f"[HDF5] Storing outputs for '{node.label}' to {output_path}")
        print(f"  [HDF5] Storing: {node.label} → {output_path}")

    # Write to a temporary file first, then rename if successful
    # This ensures no partial file is left on disk if pickling fails
    temp_path = output_path.with_suffix(".tmp")

    try:
        with generic.HDF5Storage(str(temp_path), "w") as storage:
            for k, v in node.outputs.items():
                is_default_check = v.value == v.default
                if isinstance(is_default_check, Iterable):
                    if hasattr(is_default_check, "all"):
                        # special handling for pandas Dataframe needed
                        is_default_check_all = is_default_check.all()
                        if hasattr(is_default_check_all, "all"):
                            # special handling for pandas DataFrame (returns Series!)
                            is_default_check_all = is_default_check_all.all()
                        if is_default_check_all:
                            continue
                    elif all(is_default_check):
                        continue
                elif is_default_check:
                    continue

                if v.value is NotData:
                    raise ValueError(f"Output '{k}' has no value.")
                try:
                    storage[k] = pickle_dump(serialize_obj(v.value))
                    if verbose:
                        print(
                            f"    → Saved output: {k} (type: {type(v.value).__name__})"
                        )
                except Exception as e:
                    raise StorageSkippedWarning(
                        f"Failed to pickle output '{k}' of node '{node.label}': {e}. "
                        f"Fix: make output values picklable or set store=False"
                    ) from e

        # Rename temporary file to final path (atomic operation)
        temp_path.replace(output_path)

        if verbose:
            logger.info(f"[HDF5] Successfully stored outputs for '{node.label}'")
            print(f"  [HDF5] ✓ Stored: {node.label}")

        return str(output_path)
    except Exception:
        # If any error occurs, delete the temporary file
        if temp_path.exists():
            temp_path.unlink()
        raise


def restore_node_outputs(
    node: Node,
    storage_path: str | pathlib.Path | None = None,
    verbose: bool = False,
) -> bool:
    """
    Restore a node's outputs from a stored HDF5 file, given by node.hash.

    Args:
        node (Node): the node whose outputs should be restored.
        storage_path (str | pathlib.Path | None): Path to storage directory;
            ``None`` means the configured data directory
            (:func:`aiflow.core.settings.storage_paths`) at the time of the call.
        verbose (bool): Print debug logging.

    Returns:
        bool: True if the outputs were restored, False if not.
    """

    node_hash = get_hash(node)
    if storage_path is None:
        storage_path = storage_paths().data
    elif isinstance(storage_path, str):
        storage_path = pathlib.Path(storage_path)

    output_path = storage_path / f"{node_hash}.hdf5"

    if verbose:
        logger.info(f"[HDF5] Restoring outputs for '{node.label}' from {output_path}")
        print(f"  [HDF5] Restoring: {node.label} (hash: {node_hash[:16]}...)")

    # Check if file exists before attempting to open it
    if not output_path.exists():
        if verbose:
            logger.warning(f"[HDF5] File not found: {output_path}")
            print(f"  [HDF5] ✗ File not found: {node.label}")
        return False

    with generic.HDF5Storage(str(output_path), "r") as storage:
        for k, v in storage.items():
            loaded = pickle_load(v)
            result = deserialize_obj(loaded)
            if result is None:
                # deserialize_obj couldn't reconstruct the type (e.g. old files
                # that used asdict() for nested dataclasses, or an unrecognised
                # format).  Treat as a cache miss so the node re-executes and
                # overwrites the file with the correct format.
                if verbose:
                    logger.warning(
                        f"[HDF5] Could not deserialize output '{k}' for "
                        f"'{node.label}' — treating as cache miss."
                    )
                return False
            node.outputs[k]._value = result
            if verbose:
                print(
                    f"    → Restored output: {k} (type: {type(node.outputs[k].value).__name__})"
                )

    if verbose:
        logger.info(f"[HDF5] Successfully restored outputs for '{node.label}'")
        print(f"  [HDF5] ✓ Restored: {node.label}")

    return True


def node_outputs_to_dict(node: Node) -> JSONGroup:
    output = JSONGroup({})
    output.update({k: v.value for k, v in node.outputs.items()})
    return output
