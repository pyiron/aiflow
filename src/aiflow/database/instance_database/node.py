import dataclasses
import hashlib
import json
import pathlib
import traceback
import warnings
from collections.abc import Iterable
from typing import Any
import logging

from aiflow.database.generic_storage import HDF5Storage, JSONGroup
from aiflow.database.obj_reconstruction.util import (
    deserialize_obj,
    get_type,
    pickle_dump,
    pickle_load,
    recreate_obj,
    serialize_obj,
)
from aiflow.core.node import NotData, Node, GroupNode
from aiflow.core import Graph, Edge

from .InstanceDatabase import (
    InstanceDatabase,
    STATUS_INCOMPLETE,
    STATUS_PENDING,
    STATUS_SUBMITTED,
)

# Set up logger for this module
logger = logging.getLogger(__name__)

# The storage locations are defined in ``aiflow.core.config`` via the ``paths``
# dataclass.  Importing ``aiflow.core.gui`` introduces many heavy GUI‑related
# dependencies (IPython, ipywidgets, etc.) which may not be available in the
# test environment.  Previously we attempted to import ``aiflow.core.gui`` and fell
# back to a hard‑coded default when the import failed.  This caused the
# ``PYIRON_CORE_ROOT`` constant to be set to ``~/pyiron_data`` during the
# fallback, ignoring the configuration that the test deliberately patches via
# ``Path.home``.  As a result the test ``test_storage_directories_created``
# observed a mismatch between the expected temporary directory and the actual
# value from ``node_mod.PYIRON_CORE_ROOT``.

# To make the behaviour deterministic and respect the configuration file we
# import ``aiflow.core.config`` directly – it is lightweight and always available.
# ``aiflow.core.config`` already ensures that the paths are initialised on import and
# that the corresponding directories exist.  By using the ``paths`` object we
# guarantee that the same values are used throughout the library, regardless of
# whether the optional GUI layer is present.

from aiflow.core.config import paths as _cfg_paths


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


# ``PYIRON_CORE_ROOT`` and ``DATA_STORAGE`` are ``pathlib.Path`` objects in the
# ``paths`` dataclass, but the code later expects them to be ``pathlib.Path``
# instances, so we keep the type unchanged.
PYIRON_CORE_ROOT = _cfg_paths.PYIRON_CORE_ROOT
DATA_STORAGE = _cfg_paths.DATA_STORAGE

# Ensure that the storage directories exist (both when using the config and when falling back).
pathlib.Path(PYIRON_CORE_ROOT).mkdir(parents=True, exist_ok=True)
pathlib.Path(DATA_STORAGE).mkdir(parents=True, exist_ok=True)


def store_node_outputs(
    node: Node,
    storage_path: str | pathlib.Path = DATA_STORAGE,
    verbose: bool = False,
    node_hash: str | None = None,
) -> str:
    """
    Store a node's outputs into an HDF5 file.

    Args:
        node (Node): The node whose outputs should be stored.
        storage_path (str | pathlib.Path): Path to storage directory.
        verbose (bool): Print debug logging.

    Returns:
        str: The file path where the node's outputs are stored.

    Raises:
        ValueError: If any output of the node is NOT_DATA.
    """
    if node_hash is None:
        node_hash = get_hash(node)
    if isinstance(storage_path, str):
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
        with HDF5Storage(str(temp_path), "w") as storage:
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
    storage_path: str | pathlib.Path = DATA_STORAGE,
    verbose: bool = False,
) -> bool:
    """
    Restore a node's outputs from a stored HDF5 file, given by node.hash.

    Args:
        node (Node): the node whose outputs should be restored.
        storage_path (str | pathlib.Path): Path to storage directory.
        verbose (bool): Print debug logging.

    Returns:
        bool: True if the outputs were restored, False if not.
    """

    node_hash = get_hash(node)
    if isinstance(storage_path, str):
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

    with HDF5Storage(str(output_path), "r") as storage:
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


def _recreate_node_from_source(
    source: str, qualname: str
) -> "tuple[Node | None, str | None]":
    """Exec stored source code and return ``(node_instance, error_reason)``.

    Delegates to the shared :func:`aiflow.core.node.create_node_from_source` helper.

    On success ``error_reason`` is ``None``.  On failure ``node_instance`` is
    ``None`` and ``error_reason`` is a human-readable description of what went
    wrong, suitable for inclusion in a ``RuntimeError`` message.

    Used for nodes defined in ``__main__`` (e.g. Jupyter notebook cells) where
    the class cannot be imported in a new session.
    """
    from aiflow.core.node import create_node_from_source

    return create_node_from_source(source, qualname)


def recreate_node(
    module: str, qualname: str, version: str, init_args: dict[str, Any]
) -> Node:
    return recreate_obj(module, qualname, version, init_args)


def node_to_jsongroup(node: Node) -> JSONGroup:
    # Use _module_path if available (more accurate than get_type for decorated nodes)
    if hasattr(node, "_module_path"):
        module_path = node._module_path
        if "." in module_path:
            module, qualname = module_path.rsplit(".", 1)
        else:
            # _module_path without a dot means module was unknown at decoration
            # time (e.g. __main__ stripped). Treat as __main__ so the definition
            # field is written and restore can find the source.
            module, qualname = "__main__", module_path
    else:
        module, qualname, _ = get_type(node)

    # exec()'d classes (loaded from a .py workflow) have __module__=None, which
    # f-string formatting turns into the string "None".  Normalise both cases
    # to '__main__' so hashes are identical regardless of how the workflow was
    # loaded.
    if not module or module == "None":
        module = "__main__"

    _, _, version = get_type(node)

    inputs_jg = node_inputs_to_jsongroup(node)

    try:
        from aiflow.core.node import RESERVED_PORTS as _HASH_EXCLUDED_PORTS_ci
    except ImportError:
        _HASH_EXCLUDED_PORTS_ci = frozenset({"store", "executor", "debug"})
    # Hash-excluded ports must also be excluded from connected_inputs: they are
    # never written to the inputs JSON field and never reconnected on restore,
    # so including them would make the pre-store and post-restore hashes diverge.
    connected_inputs = [
        input.label
        for input in node.inputs
        if input.connected and input.label not in _HASH_EXCLUDED_PORTS_ci
    ]
    # Also include ports whose value was resolved to a hash reference via graph-edge
    # tracing (port.connected=False after pull(), but the graph has the edge).
    # A hash reference has the form "<64-char-hex>@<port>".
    for k, v in inputs_jg.data.items():
        if isinstance(v, str) and k not in connected_inputs:
            parts = v.rsplit("@", 1)
            if len(parts) == 2 and len(parts[0]) >= 40:
                connected_inputs.append(k)

    json_group = JSONGroup({})
    json_group.update(
        {
            "inputs": inputs_jg.data,
            "outputs": [o for o, _ in node.outputs.items()],
            "node": {
                "qualname": qualname,
                "module": module,
                "version": version,
                "connected_inputs": connected_inputs,
            },
        }
    )
    return json_group


def get_hash(
    obj_to_be_hashed: Node | JSONGroup, debug: bool = False, ext_logger=None
) -> str:
    """
    Calculate the hash of a given node or JSONGroup.

    Args:
        obj_to_be_hashed (Node | JSONGroup): the object whose hash should be calculated.
        debug (bool): Print the full JSON being hashed.

    Returns:
        str: the SHA-256 hash of the object.
    """
    node_jsongroup = (
        obj_to_be_hashed
        if isinstance(obj_to_be_hashed, JSONGroup)
        else node_to_jsongroup(obj_to_be_hashed)
    )
    jsonified_dict = json.dumps(node_jsongroup.data, sort_keys=True)

    if debug:
        obj_type = (
            "JSONGroup"
            if isinstance(obj_to_be_hashed, JSONGroup)
            else f"Node ({type(obj_to_be_hashed).__name__})"
        )
        print(f"  [HASH] Computing hash for {obj_type}")
        print(f"    JSON: {jsonified_dict}")
        if ext_logger is not None:
            ext_logger.info(f"[HASH] Computing hash for {obj_type}: {jsonified_dict}")

    hasher = hashlib.sha256()
    hasher.update(jsonified_dict.encode("utf-8"))
    hash_value = hasher.hexdigest()

    if debug:
        print(f"  [HASH] ✓ Hash: {hash_value[:16]}...")

    return hash_value


def get_hash_data(node: Node) -> dict:
    """Return the dict that is serialised and hashed for *node*.

    Use this for debugging when two nodes that should produce the same hash do
    not.  Compare the returned dicts to find which input port value differs::

        import json, pprint
        d1 = get_hash_data(node1)
        d2 = get_hash_data(node2)
        pprint.pprint(d1)
        pprint.pprint(d2)

    Returns:
        dict: the JSON-round-tripped data dict (all values are JSON-native).
    """
    jg = node_to_jsongroup(node)
    return json.loads(json.dumps(jg.data, sort_keys=True))


def _format_hash_diff(
    node1: Node, node2: Node, label1: str = "node1", label2: str = "node2"
) -> str:
    """Return a multi-line string describing every hash-data key that differs."""
    d1 = get_hash_data(node1)
    d2 = get_hash_data(node2)

    def _flat(d: dict, prefix: str = "") -> dict:
        out = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(_flat(v, key))
            else:
                out[key] = v
        return out

    f1 = _flat(d1)
    f2 = _flat(d2)
    all_keys = sorted(set(f1) | set(f2))

    diffs = [
        (k, f1.get(k, "<missing>"), f2.get(k, "<missing>"))
        for k in all_keys
        if f1.get(k) != f2.get(k)
    ]
    if not diffs:
        return "Hash data is identical — difference must be in metadata, not inputs."

    col = max(len(k) for k, *_ in diffs)
    lines = [f"  {'Key':<{col}}  {label1}  vs  {label2}", "  " + "-" * (col + 40)]
    for k, v1, v2 in diffs:
        s1 = repr(str(v1)[:80])
        s2 = repr(str(v2)[:80])
        lines.append(f"  {k:<{col}}  {s1}  !=  {s2}")
    return "\n".join(lines)


def diff_node_hashes(node1: Node, node2: Node) -> None:
    """Print a human-readable diff of the hash data for *node1* and *node2*.

    Highlights every key whose value differs between the two nodes so you can
    quickly identify the source of a hash mismatch.
    """
    print(_format_hash_diff(node1, node2))


def _stable_id_for_unserializable(raw: Any) -> str:
    """Return a stable string identifier for objects that cannot be pickled.

    Used when a port's ``_value`` is a non-serializable object (e.g.
    ``OutputEngine`` with ``_do_not_serialize=True``) that was injected into
    an inner node via ``GroupNode._forward_inputs()``.  The returned string
    is placed in the inputs dict so ``JSONGroup`` can handle it as a plain
    string rather than attempting ``__reduce_ex__``.

    Stability (same string across Python sessions) requires the object to
    expose either ``engine_id`` (preferred) or a meaningful ``__repr__``
    that doesn't include memory addresses.
    """
    module = getattr(type(raw), "__module__", "")
    qualname = getattr(type(raw), "__qualname__", type(raw).__name__)
    type_id = f"{module}.{qualname}" if module else qualname
    eid = getattr(raw, "engine_id", None)
    if eid is not None:
        return f"<unserializable:{type_id}:{eid}>"
    return f"<unserializable:{type_id}>"


def node_inputs_to_jsongroup(node: Node) -> JSONGroup:
    def resolve_connections(value: Any) -> Any:
        # Return the raw value if the port is not connected.
        if not value.connected:
            raw = value._value
            # Direct Node reference: hash it.
            if isinstance(raw, Node):
                return get_hash(raw) + "@self"
            # Check for a pre-computed source hash attached by GroupNode._sync_exposed_inputs.
            # This covers inputs forwarded through a GroupNode boundary (e.g. engine forwarded
            # from grace_engine → mu_mg.engine → inner.relaxed.engine) where no graph edge
            # exists inside the subgraph to trace back to the outer source node.
            _src_hash = getattr(value, "_source_hash", None)
            if _src_hash:
                return _src_hash
            # For all pre-resolved inputs, check the node's internal graph edges
            # first.  pull() resolves values but leaves port.connected=False on
            # copies, so we trace the graph to recover the source reference.
            # This covers both _do_not_serialize ports (engine) and regular node
            # inputs (opt_parameters) that were wired before the copy was made.
            graph = getattr(node, "_graph", None)
            if graph is not None:
                node_label = getattr(node, "label", None)
                port_label = getattr(value, "label", None)
                if node_label and port_label:
                    for edge in getattr(graph, "edges", []):
                        if (
                            edge.target == node_label
                            and edge.targetHandle == port_label
                        ):
                            src = graph.nodes.get(edge.source)
                            if src is not None:
                                return get_hash(src) + "@" + edge.sourceHandle
            # No matching graph edge: fall back.
            if getattr(raw, "_do_not_serialize", False):
                return _stable_id_for_unserializable(raw)
            return value.value
        # Standard connection: the port has a `connections` list populated by Graph.add_edge.
        if hasattr(value, "connections") and value.connections:
            conn = value.connections[0]
            return get_hash(conn.owner) + "@" + conn.label
        # Fallback for ports that were connected via a regular edge but
        # lost the `connections` attribute (e.g., after deserialization).
        # In this case `value._value` holds the source Port. Use its owner node
        # and its label to build the hash reference.
        if hasattr(value._value, "node") and hasattr(value._value, "label"):
            src_port = value._value
            # FIX: Check if src_port.node is actually a Node instance before hashing
            if isinstance(src_port.node, Node):
                return get_hash(src_port.node) + "@" + src_port.label
        # Self‑connection (sourceHandle == "self"): the port's internal `_value`
        # holds the source node itself. Treat the label as "self".
        # FIX: Check if value._value is actually a Node before hashing
        if isinstance(value._value, Node):
            return get_hash(value._value) + "@self"

        # FIX: For other cases (numpy arrays, dataframes, etc.),
        # don't try to hash the object directly. Instead return it as-is
        # and let JSON serialization handle it. If it's not JSON-serializable,
        # we'll catch that error and provide a better message.
        return value._value

    try:
        from aiflow.core.node import RESERVED_PORTS as _HASH_EXCLUDED_PORTS
    except ImportError:
        _HASH_EXCLUDED_PORTS = frozenset({"store", "executor", "debug"})

    output = {}
    for k, v in node.inputs.items():
        if k in _HASH_EXCLUDED_PORTS:
            continue

        # For connected inputs, always include (needed for dependency tracking)
        if v.connected:
            output[k] = resolve_connections(v)
        # For unconnected inputs, only include if value differs from default
        elif hasattr(v, "value") and hasattr(v, "default"):
            # FIX: Handle numpy arrays and other array-like objects properly
            # Comparing arrays with != returns an array of booleans, not a single boolean
            import numpy as np

            # Special handling for numpy arrays
            if isinstance(v.value, np.ndarray) or isinstance(v.default, np.ndarray):
                # For numpy arrays, we need to use np.array_equal for comparison
                if isinstance(v.value, np.ndarray) and isinstance(
                    v.default, np.ndarray
                ):
                    is_different = not np.array_equal(v.value, v.default)
                else:
                    # One is array, one is not => definitely different
                    is_different = True
            else:
                # Standard comparison for other types
                is_different = v.value != v.default

            # Handle special cases (None, empty collections, etc.)
            if (
                is_different
                or not hasattr(v, "_has_explicit_default")
                or v._has_explicit_default
            ):
                output[k] = resolve_connections(v)

    json_group = JSONGroup({})
    json_group.update(output)

    return json_group


def node_outputs_to_dict(node: Node) -> JSONGroup:
    output = JSONGroup({})
    output.update({k: v.value for k, v in node.outputs.items()})
    return output


def _provenance_for_port(node: "Node", port_name: str, val: Any) -> dict:
    """Return a JSON-safe provenance record for a non-primitive port value.

    Looks up the upstream source node via port connections to record its label
    and DB hash. Falls back gracefully when no source is found.
    """
    port = node.inputs.ports.get(port_name)
    src_label, src_hash, src_port = None, None, None

    if port is not None and hasattr(port, "connections") and port.connections:
        conn = port.connections[0]
        src_label = getattr(conn.owner, "label", None)
        src_port = conn.label
        try:
            src_hash = get_hash(conn.owner)
        except Exception:
            pass

    type_name = f"{type(val).__module__}.{type(val).__qualname__}"
    record: dict = {"type": type_name}
    if src_label:
        record["source_node"] = src_label
    if src_hash:
        record["source_hash"] = src_hash
    if src_port:
        record["source_port"] = src_port
    return record


def _write_node_data(
    db: InstanceDatabase, node_data: InstanceDatabase.NodeData
) -> None:
    """Insert *node_data*, overwriting a checkpoint row left by an earlier submit.

    ``create()`` is an ``INSERT ... ON CONFLICT DO NOTHING``: first write wins.
    That is the right rule between two finished runs of the same node — they are
    identical by construction, since the hash covers the inputs — but it is the
    wrong rule against a row in :data:`STATUS_INCOMPLETE`, which exists
    precisely because the run had *not* finished.  Without this the completion
    write would be silently dropped and the node would stay "submitted" (or
    "pending") forever, with its outputs on disk but no ``output_path``
    pointing at them.

    Backends whose ``update()`` is not implemented (Neo4j) keep the old
    behaviour: they never write checkpoint rows in the first place.
    """
    existing = None
    try:
        existing = db.read(node_data.hash)
    except Exception:
        # A read failure must not cost us the write; fall through to create().
        existing = None

    if existing is None or getattr(existing, "status", None) not in STATUS_INCOMPLETE:
        db.create(node_data)
        return

    fields = {f.name: getattr(node_data, f.name) for f in dataclasses.fields(node_data)}
    fields.pop("hash", None)
    try:
        db.update(node_data.hash, **fields)
    except NotImplementedError:
        db.create(node_data)


def store_node_in_database(
    db: InstanceDatabase,
    node: Node,
    store_outputs: bool = False,
    store_input_nodes_recursively: bool = False,
    storage_path: str | pathlib.Path = None,
    verbose: bool = False,
    node_hash: str | None = None,
    verify_roundtrip: bool = False,
    is_terminal: bool = False,
    status: str | None = None,
    executor_hash: str | None = None,
) -> str:
    """
    Store a node in a database.

    This function stores all the information that is required to restore a node from the
    database. This includes the node's class, its inputs, its connected inputs and its
    outputs.

    Args:
        db (InstanceDatabase): The database to store the node in.
        node (Node): The node to store.
        store_outputs (bool): Whether to store the outputs of the node as well.
        store_input_nodes_recursively (bool): Whether to store all the nodes that are
            connected to the inputs of the node recursively.
        storage_path (str | pathlib.Path, optional): Path for storing output files.
            If None, uses the global DATA_STORAGE.
        verbose (bool): Print debug logging.
        verify_roundtrip (bool): After storing, restore the node from the DB and
            recompute its hash.  Raises ``ValueError`` with a diff if the
            restored hash does not match the stored hash.  Use this to diagnose
            serialisation asymmetries that produce stale DB entries.
        status (str | None): Lifecycle marker for the row.  Pass
            :data:`~.InstanceDatabase.STATUS_SUBMITTED` to record a node that is
            about to block on a cluster executor; the default ``None`` means the
            row describes a finished run.  When a status is given and
            *store_input_nodes_recursively* is set, the upstream rows written
            alongside it are marked
            :data:`~.InstanceDatabase.STATUS_PENDING` — they belong to the same
            unfinished run but are not themselves queued.
        executor_hash (str | None): Hash of the executor node to record in the
            row's ``executor`` column.  Normally derived from the node's own
            wired ``executor`` port; a sweep cell has none — its executor sits
            on the sweep — so the sweep passes it here, which is what lets
            ``aiflow.core.remote_cache.cache_directory_for`` find the cell's result.

    Returns:
        str: The hash of the stored node.
    """
    if verbose:
        logger.info(f"[DB] Storing node '{node.label}' in database")

    if store_input_nodes_recursively:
        connected_nodes = []
        _graph = getattr(node, "_graph", None)
        _node_label = getattr(node, "label", None)
        for input in node.inputs.ports.values():
            if not input.connected:
                # For ports forwarded through a GroupNode boundary, _source_node
                # holds the outer source node (e.g. grace_engine).  Store it
                # recursively just like any other connected input.
                _src_node = getattr(input, "_source_node", None)
                if (
                    _src_node is not None
                    and isinstance(_src_node, Node)
                    and _src_node not in connected_nodes
                ):
                    connected_nodes.append(_src_node)
                if getattr(input, "_source_hash", None):
                    continue
                # For unconnected ports, check the internal graph edges.  After
                # pull() values are pre-resolved but port.connected stays False on
                # copies.  The graph edges record the original source for all such
                # ports (engine, opt_parameters, …).
                if _graph is not None:
                    for edge in getattr(_graph, "edges", []):
                        if (
                            edge.target == _node_label
                            and edge.targetHandle == input.label
                        ):
                            src = _graph.nodes.get(edge.source)
                            if (
                                src is not None
                                and isinstance(src, Node)
                                and src not in connected_nodes
                            ):
                                connected_nodes.append(src)
                continue

            # Check if this is a "self" connection (node-typed input)
            is_node_typed = input.type == "Node" or (
                isinstance(input.type, type) and issubclass(input.type, Node)
            )

            if is_node_typed:
                # Prefer connections[0].owner (set by add_edge) — it always
                # references the original source node, even after execution
                # overwrites _value with an ephemeral copy.
                if hasattr(input, "connections") and input.connections:
                    src_node = input.connections[0].owner
                elif hasattr(input._value, "label") and isinstance(input._value, Node):
                    src_node = input._value
                else:
                    src_node = None
                if src_node is not None and src_node not in connected_nodes:
                    connected_nodes.append(src_node)
            # Regular edge connection
            elif hasattr(input, "connections") and input.connections:
                connected_nodes.append(input.connections[0].owner)

        if verbose and connected_nodes:
            print(f"  [DB] Recursively storing {len(connected_nodes)} input nodes...")

        # An upstream node of a check-pointed node is not itself queued, and its
        # outputs were not stored either — but it must still be marked, or its
        # row is indistinguishable from a finished node with nothing to show,
        # and it can never be completed later (see _write_node_data).
        _upstream_status = STATUS_PENDING if status is not None else None

        _upstream_failures: list[str] = []
        for connected_node in connected_nodes:
            try:
                store_node_in_database(
                    db,
                    connected_node,
                    store_outputs=store_outputs,
                    store_input_nodes_recursively=store_input_nodes_recursively,
                    storage_path=storage_path,
                    verbose=verbose,
                    verify_roundtrip=verify_roundtrip,
                    status=_upstream_status,
                )
            except Exception as _e:
                _upstream_failures.append(
                    f"  '{getattr(connected_node, 'label', '?')}': "
                    f"{type(_e).__name__}: {_e}"
                )
        if _upstream_failures:
            warnings.warn(
                f"Partial upstream storage for '{node.label}' — "
                f"{len(_upstream_failures)} of {len(connected_nodes)} upstream "
                f"node(s) could not be stored:\n" + "\n".join(_upstream_failures),
                StorageSkippedWarning,
                stacklevel=2,
            )

    node_jsongroup = node_to_jsongroup(node)
    # Use caller-supplied hash when provided (e.g. the pre-execution hash captured
    # before a node mutated its input nodes during execution).  This ensures the
    # DB key matches the hash computed on the next run's lookup.
    if node_hash is None:
        node_hash = get_hash(node_jsongroup)
    node_dict = node_jsongroup.data
    output_path = None
    if store_outputs:
        if "store" in node.inputs.keys():
            if node.inputs.store.value:
                try:
                    output_path = store_node_outputs(
                        node,
                        storage_path=storage_path,
                        verbose=verbose,
                        node_hash=node_hash,
                    )
                except StorageSkippedWarning as e:
                    warnings.warn(
                        f"Output storage skipped for '{node.label}': {e}. "
                        "Node recorded in DB without output file.",
                        StorageSkippedWarning,
                        stacklevel=2,
                    )
    if hasattr(node, "_hash_parent"):
        node_dict["node"]["master_hash"] = node._hash_parent
    else:
        node_dict["node"]["master_hash"] = None
    if hasattr(node, "_start_time"):
        node_dict["node"]["start_time"] = node._start_time
    if hasattr(node, "_execution_time"):
        node_dict["node"]["execution_time"] = node._execution_time
    if hasattr(node, "_user"):
        node_dict["node"]["user"] = node._user

    # Collect reserved port values (e.g. store=True) so they survive graph
    # reconstruction.  These ports are intentionally excluded from the hash
    # (so store=True/False nodes share the same cache key), but they must be
    # persisted separately and restored on GetUpstreamGraph.
    try:
        from aiflow.core.node import RESERVED_PORTS as _RESERVED
    except ImportError:
        _RESERVED = frozenset({"store", "executor", "debug"})
    _reserved_vals: dict = {}
    _provenance_vals: dict = {}
    for k in _RESERVED:
        if k not in node.inputs:
            continue
        val = node.inputs[k].value
        if val == node.inputs[k].default:
            continue
        if isinstance(val, (bool, int, float, str, type(None))):
            _reserved_vals[k] = val
        else:
            # Non-primitive runtime resource (e.g. a SlurmClusterExecutor):
            # record provenance (type + source node hash) rather than the object.
            _provenance_vals[k] = _provenance_for_port(node, k, val)

    # Compute the executor column value: hash of the upstream node connected to
    # the executor port (e.g. the SlurmExecutor node), so the full executor
    # subgraph (including any AdvancedSettings nodes above it) is addressable
    # from this row via GetUpstreamGraph.
    _executor_port = node.inputs.ports.get("executor")
    if executor_hash is None and _executor_port is not None:
        _executor_connections = getattr(_executor_port, "connections", [])
        if _executor_connections:
            try:
                _src_owner = _executor_connections[0].owner
                # group_nodes() rewires cross-group edges via .append() (not
                # add_edge), so port.connections[0].owner stays as the internal
                # child node even when that child is now inside a GroupNode. Walk
                # the parent graph to detect this and substitute the GroupNode so
                # its hash is stored rather than the internal node's hash.
                _parent_graph = getattr(node, "_graph", None)
                if _parent_graph is not None:
                    for _candidate in _parent_graph.nodes.values():
                        _sub = getattr(_candidate, "subgraph", None)
                        if _sub is not None and _src_owner.label in getattr(
                            _sub, "nodes", {}
                        ):
                            _src_owner = _candidate
                            break
                executor_hash = get_hash(_src_owner)
            except Exception:
                pass

    definition = None
    if isinstance(node, GroupNode):
        defn_dict = node.__getstate__()
        if _reserved_vals:
            defn_dict["reserved_inputs"] = _reserved_vals
        if _provenance_vals:
            defn_dict["resource_provenance"] = _provenance_vals
        definition = json.dumps(defn_dict, default=str)
    elif getattr(node, "_source", None) and node_dict["node"]["module"] == "__main__":
        # Node defined in a notebook cell: source code is the only way to
        # reconstruct it in a later session.
        defn_dict = {"source": node._source, "qualname": node_dict["node"]["qualname"]}
        if _reserved_vals:
            defn_dict["reserved_inputs"] = _reserved_vals
        if _provenance_vals:
            defn_dict["resource_provenance"] = _provenance_vals
        definition = json.dumps(defn_dict)
    elif _reserved_vals or _provenance_vals:
        # Importable node (not __main__) but has non-default reserved ports.
        defn_dict = {}
        if _reserved_vals:
            defn_dict["reserved_inputs"] = _reserved_vals
        if _provenance_vals:
            defn_dict["resource_provenance"] = _provenance_vals
        definition = json.dumps(defn_dict)

    node_data = InstanceDatabase.NodeData(
        hash=node_hash,
        qualname=node_dict["node"]["qualname"],
        module=node_dict["node"]["module"],
        version=node_dict["node"]["version"],
        connected_inputs=node_dict["node"]["connected_inputs"],
        inputs=node_dict["inputs"],
        outputs=node_dict["outputs"],
        output_path=output_path,
        master_hash=node_dict["node"]["master_hash"],
        start_time=node_dict["node"].get("start_time", None),
        cpu_time=node_dict["node"].get("execution_time", None),
        executor=executor_hash,
        user=node_dict["node"].get("user", None),
        definition=definition,
        is_terminal=is_terminal,
        status=status,
    )
    _write_node_data(db, node_data)

    if verify_roundtrip:
        restored_node, _ = restore_node_from_database(db, node_hash)
        restored_hash = get_hash(restored_node)
        if restored_hash != node_hash:
            diff = _format_hash_diff(
                node, restored_node, label1="original", label2="restored"
            )
            raise ValueError(
                f"Roundtrip hash mismatch for '{node.label}':\n"
                f"  stored hash:   {node_hash}\n"
                f"  restored hash: {restored_hash}\n"
                f"Input diff (original → restored):\n{diff}"
            )
        if verbose:
            print(f"  [DB] ✓ Roundtrip OK for {node.label}")

    if verbose:
        outputs_text = "with outputs" if output_path else "metadata only"
        print(
            f"  [DB] ✓ Stored: {node.label} (hash: {node_hash[:16]}...) - {outputs_text}"
        )
        logger.info(
            f"[DB] Successfully stored node '{node.label}' ({node_hash[:16]}...)"
        )

    return node_hash


def restore_node_from_database(
    db: InstanceDatabase,
    node_hash: str,
    parent: Graph | None = None,
    verbose: bool = False,
    _seen: dict | None = None,
) -> Node:
    """
    Restore a node from the database.

    The node is reconstructed from the database by calling recreate_node and
    adding it to the given parent workflow. The node's inputs are then restored
    either by connecting them to other nodes in the workflow or by setting their
    values directly.

    Args:
        db (InstanceDatabase): The InstanceDatabase instance to read from.
        node_hash (str): The hash of the node to restore.
        parent (Graph | None): The workflow to add the restored node to.
        verbose (bool): Print debug logging.
        _seen (dict | None): Internal cache mapping hash → already-restored
            node, used to deduplicate nodes that are referenced by multiple
            downstream inputs.  Callers should not pass this; it is
            initialised automatically on the first call.

    Returns:
        Node: The restored node.

    Raises:
        RuntimeError: If the node with the given hash is not found in the database.
    """
    if _seen is None:
        _seen = {}

    # Deduplication: if this hash was already restored in this traversal,
    # reuse the existing node rather than creating a duplicate.
    if node_hash in _seen:
        existing = _seen[node_hash]
        if parent is not None and existing.label not in parent.nodes:
            parent.add_node(existing)
        return existing, parent

    if verbose:
        logger.info(f"[DB] Restoring node with hash {node_hash[:16]}... from database")

    # restore node
    db_result = db.read(node_hash)
    if db_result is None:
        raise RuntimeError(f"Node with hash {node_hash} not found in database.")

    if verbose:
        print(f"  [DB] Restoring: {db_result.qualname} (hash: {node_hash[:16]}...)")

    node = None
    if getattr(db_result, "definition", None):
        # Let JSON parse errors propagate — a corrupt definition field is a real
        # error, not something to silently skip.
        defn = json.loads(db_result.definition)

        if "source" in defn and db_result.module == "__main__":
            # FunctionNodeClass defined in a notebook: reconstruct from source.
            node, src_err = _recreate_node_from_source(
                defn["source"], db_result.qualname
            )
            if node is None:
                raise RuntimeError(
                    f"Could not recreate '{db_result.qualname}' (module='__main__') "
                    f"from stored source.\n"
                    f"Exec error: {src_err}\n"
                    f"The source is stored in the database; check the 'definition' "
                    f"field for node hash {node_hash[:16]}..."
                )
        elif "subgraph" in defn:
            # GroupNode: bypass WorkflowGroupFactory.__call__ (which rejects
            # the 'label' kwarg) and reconstruct directly from stored state.
            # __setstate__ is called below once the node is in the graph.
            try:
                node = object.__new__(GroupNode)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to allocate GroupNode skeleton for "
                    f"'{db_result.qualname}': {type(e).__name__}: {e}"
                ) from e

    if node is None:
        node = recreate_node(
            module=db_result.module,
            qualname=db_result.qualname,
            version=db_result.version,
            init_args={"label": db_result.qualname},
        )

    # Restore full GroupNode structure (subgraph, ports, boundaries) from
    # the JSON definition stored at write time via GroupNode.__getstate__().
    if isinstance(node, GroupNode) and getattr(db_result, "definition", None):
        node.__setstate__(json.loads(db_result.definition))

    if parent is None:
        parent = Graph()
        parent._db = db

    parent.add_node(node)

    # Register before recursing so diamond-shaped dependencies are handled.
    _seen[node_hash] = node

    # Restore reserved port values (e.g. store=True) that were excluded from the
    # hash inputs but saved in the definition field.
    if getattr(db_result, "definition", None):
        _defn = json.loads(db_result.definition)
        for k, v in _defn.get("reserved_inputs", {}).items():
            if k in node.inputs:
                setattr(node.inputs, k, v)

    restored_inputs = JSONGroup(db_result.inputs)
    # restore inputs
    for k, v in restored_inputs.items():
        if k in db_result.connected_inputs:
            input_hash, input_label = v.split("@")
            input_node, parent = restore_node_from_database(
                db, input_hash, parent, verbose, _seen
            )
            parent.add_edge(
                Edge(
                    target=node.label,
                    targetHandle=k,
                    source=input_node.label,
                    sourceHandle=input_label,
                )
            )
        else:
            port = node.inputs.ports.get(k)
            if port is None:
                # Use setattr since PortCollection doesn't support __setitem__
                setattr(node.inputs, k, v)
            else:
                # Deliberately not through the ``value`` setter: that coerces
                # for the benefit of typed-in input, and a row holding 300 in a
                # float port would come back as 300.0 and hash differently from
                # the row it was read out of.  What was stored is what the hash
                # was taken over, so it has to be restored byte-for-byte.
                port._value = v
            # Any input that was stored was included in the original hash (either
            # because is_different=True or _has_explicit_default=True).  Marking it
            # explicit here ensures the restored node's hash is computed identically.
            if port is not None:
                port._has_explicit_default = True

    # The stored inputs are the COMPLETE description of what differs from
    # default; any port not present was excluded because value == default.
    # A freshly recreated node, however, initialises required-but-unprovided
    # ports to the ``NotData`` sentinel rather than their default, which would
    # make ``value != default`` and pull the port back into the restored hash
    # (e.g. ``structure`` on a Relax template).  Reset such ports to their
    # default so the restored node hashes identically to the original.
    try:
        from aiflow.core.node import RESERVED_PORTS as _RESERVED
    except ImportError:
        _RESERVED = frozenset({"store", "executor", "debug"})
    for pk, port in node.inputs.ports.items():
        if pk in restored_inputs or pk in _RESERVED:
            continue
        if getattr(port, "_connected", False):
            continue
        port._value = port.default
        if hasattr(port, "_has_explicit_default"):
            port._has_explicit_default = False

    # Restore the executor branch. The executor port is excluded from
    # connected_inputs (reserved port), so it is not wired by the loop above.
    # The dedicated executor column holds the hash of the upstream executor node
    # (e.g. SlurmExecutor) — restore it recursively and wire it back.
    if getattr(db_result, "executor", None):
        try:
            executor_node, parent = restore_node_from_database(
                db, db_result.executor, parent, verbose, _seen
            )
            executor_out_ports = list(executor_node.outputs.ports.keys())
            if executor_out_ports:
                if "executor" not in node.inputs.ports:
                    node.inputs.add(
                        "executor",
                        port_type=object,
                        default=None,
                        value=None,
                        has_explicit_default=True,
                    )
                parent.add_edge(
                    Edge(
                        target=node.label,
                        targetHandle="executor",
                        source=executor_node.label,
                        sourceHandle=executor_out_ports[0],
                    )
                )
        except Exception as _exc:
            if verbose:
                print(f"  [DB] Warning: could not restore executor branch: {_exc}")

    if verbose:
        print(f"  [DB] ✓ Restored: {db_result.qualname}")
        logger.info(
            f"[DB] Successfully restored node '{db_result.qualname} ({node_hash[:16]}...)'"
        )

    return node, parent
