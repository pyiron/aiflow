# BSD 3-Clause License
# 
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

import hashlib
import json
import pathlib
import warnings
from collections.abc import Iterable
from typing import Any

from pyiron_database.generic_storage import HDF5Storage, JSONGroup
from pyiron_database.obj_reconstruction.util import (
    deserialize_obj,
    get_type,
    pickle_dump,
    pickle_load,
    recreate_obj,
    serialize_obj,
)
from core.node import NotData, Node, GroupNode
from core.ports import Port
from core import Graph, Edge

from .InstanceDatabase import InstanceDatabase

from core.config import paths as _cfg_paths

PYIRON_CORE_ROOT = _cfg_paths.PYIRON_CORE_ROOT
DATA_STORAGE     = _cfg_paths.DATA_STORAGE

pathlib.Path(PYIRON_CORE_ROOT).mkdir(parents=True, exist_ok=True)
pathlib.Path(DATA_STORAGE).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Storage warning helper
# ---------------------------------------------------------------------------

def _warn_skip_port(
    node_label: str,
    port_name:  str,
    value:      Any,
    stage:      str,
    exc:        Exception,
) -> None:
    """
    Emit a structured warning when a port value cannot be serialised or
    pickled during storage.

    Parameters
    ----------
    node_label : str
        Label of the node that owns the port.
    port_name : str
        Name of the output port that failed.
    value : Any
        The value that could not be stored.
    stage : str
        ``"serialise"`` or ``"pickle"`` — which step failed.
    exc : Exception
        The exception that was raised.
    """
    value_type   = type(value).__qualname__
    value_module = getattr(type(value), "__module__", "unknown")
    exc_str      = str(exc)

    # ── Detect the common h5io _UserObject case ───────────────────────
    is_userobj = (
        "_UserObject"                    in value_type
        or "_recreate_base_user_object"  in exc_str
        or "Can't get local object"      in exc_str
    )

    if is_userobj:
        hint = (
            "The value is an h5io '_UserObject' proxy — an object that "
            "was loaded from an HDF5 file and wrapped in a non-picklable "
            "local class.\n"
            "  Fix: call .copy() or reconstruct the object before "
            "passing it to a node with store=True, e.g.:\n"
            "    atoms.copy()   # for ASE Atoms\n"
            "    df.copy()      # for pandas DataFrame\n"
            "    list(array)    # for numpy arrays"
        )
    else:
        hint = (
            f"The value type '{value_module}.{value_type}' is not "
            "picklable.\n"
            "  Common causes:\n"
            "    - Local / lambda functions (defined inside another "
            "function)\n"
            "    - Objects loaded via h5io or similar lazy-loading "
            "libraries\n"
            "    - Open file handles or network connections\n"
            "    - C-extension objects without __reduce__ support\n"
            "  Fix: convert the output to a picklable type before "
            "returning it from the node, or set store=False."
        )

    warnings.warn(
        f"\nstore_node_outputs: skipping output port '{port_name}' of "
        f"node '{node_label}' — {stage} step failed.\n"
        f"  Value type : {value_module}.{value_type}\n"
        f"  Error      : {type(exc).__name__}: {exc}\n"
        f"  {hint}\n"
        f"  A None placeholder has been written to the store so that "
        f"other ports can still be restored.",
        stacklevel=3,
    )

class StorageSkippedWarning(UserWarning):
    """
    Raised (as a warning) when a node output port cannot be stored.

    Using a dedicated subclass allows callers (e.g. Node.run) to catch
    storage warnings specifically without swallowing all UserWarnings.
    """
    pass    


# ---------------------------------------------------------------------------
# store_node_outputs
# ---------------------------------------------------------------------------

def store_node_outputs(
    node: Node,
    storage_path: str | pathlib.Path = DATA_STORAGE,
) -> str:
    import pickle as _pickle

    node_hash = get_hash(node)
    if isinstance(storage_path, str):
        storage_path = pathlib.Path(storage_path)

    output_path = storage_path / f"{node_hash}.hdf5"
    storage_path.mkdir(parents=True, exist_ok=True)

    stored:  list[str] = []
    skipped: list[str] = []

    # ── Serialise all ports in memory BEFORE touching the filesystem ───
    # This ensures that either all ports are stored or no file is written.
    serialised_ports: dict[str, Any] = {}

    for k, v in node.outputs.items():

        # ── Skip ports whose value equals the default ──────────────────
        is_default_check = v.value == v.default
        if isinstance(is_default_check, Iterable):
            if hasattr(is_default_check, "all"):
                is_default_check_all = is_default_check.all()
                if hasattr(is_default_check_all, "all"):
                    is_default_check_all = is_default_check_all.all()
                if is_default_check_all:
                    skipped.append(k)
                    continue
            elif all(is_default_check):
                skipped.append(k)
                continue
        elif is_default_check:
            skipped.append(k)
            continue

        # ── Reject NotData ─────────────────────────────────────────────
        if v.value is NotData:
            raise ValueError(
                f"store_node_outputs: output port '{k}' of node "
                f"'{node.label}' holds NotData — the node has not "
                f"been executed yet."
            )

        value = v.value

        # ── Attempt serialisation ──────────────────────────────────────
        try:
            serialised = serialize_obj(value)
        except Exception as exc:
            msg = _build_skip_message(
                node_label=node.label,
                port_name=k,
                value=value,
                stage="serialise",
                exc=exc,
            )
            raise StorageSkippedWarning(msg) from exc

        # ── Attempt pickle encoding ────────────────────────────────────
        try:
            serialised_ports[k] = pickle_dump(serialised)
            stored.append(k)
        except Exception as exc:
            msg = _build_skip_message(
                node_label=node.label,
                port_name=k,
                value=value,
                stage="pickle",
                exc=exc,
            )
            raise StorageSkippedWarning(msg) from exc

    # ── Guard: nothing to store ────────────────────────────────────────
    storable = [k for k in node.outputs.keys() if k != "self"]
    if storable and not stored:
        raise ValueError(
            f"store_node_outputs: ALL output ports of node "
            f"'{node.label}' failed to pickle.\n"
            f"  Fix: ensure the node returns picklable values, or set "
            f"store=False on nodes whose outputs cannot be pickled."
        )

    # ── Write to disk only when ALL ports serialised successfully ──────
    # Opening the file here (after all serialisation succeeded) ensures
    # no partial file is left on disk when serialisation fails.
    with HDF5Storage(str(output_path), "w") as storage:
        for k, data in serialised_ports.items():
            storage[k] = data

    return str(output_path)


def _build_skip_message(
    node_label: str,
    port_name:  str,
    value:      Any,
    stage:      str,
    exc:        Exception,
) -> str:
    """
    Build a human-readable message for a storage skip event.

    Parameters
    ----------
    node_label : str
    port_name  : str
    value      : Any
    stage      : str   ``"serialise"`` or ``"pickle"``
    exc        : Exception

    Returns
    -------
    str
    """
    value_type   = type(value).__qualname__
    value_module = getattr(type(value), "__module__", "unknown")
    exc_str      = str(exc)

    is_userobj = (
        "_UserObject"                   in value_type
        or "_recreate_base_user_object" in exc_str
        or "Can't get local object"     in exc_str
    )

    import pandas as _pd
    is_dataframe = isinstance(value, _pd.DataFrame)

    if is_dataframe:
        # Identify which columns are non-picklable
        import pickle as _pickle
        bad_cols = []
        for col in value.columns:
            try:
                sample = value[col].dropna()
                if not sample.empty:
                    _pickle.dumps(sample.iloc[0])
            except Exception:
                bad_cols.append(col)

        if bad_cols:
            hint = (
                f"The DataFrame contains non-picklable column(s): "
                f"{bad_cols}.\n"
                f"  These columns likely contain objects loaded via "
                f"h5io (e.g. ASE Atoms wrapped in a _UserObject proxy) "
                f"that cannot be pickled.\n"
                f"  Fix: convert the objects to a picklable form before "
                f"they reach this node, e.g.:\n"
                f"    atoms.copy()  # unwraps h5io proxy → plain Atoms\n"
                f"  Or exclude the column from the DataFrame before "
                f"returning it."
            )
        else:
            hint = (
                f"The DataFrame could not be pickled.\n"
                f"  Error: {type(exc).__name__}: {exc}"
            )

    elif is_userobj:
        hint = (
            f"The value is an h5io '_UserObject' proxy — an object "
            f"loaded from HDF5 and wrapped in a non-picklable local "
            f"class.\n"
            f"  Fix: call .copy() to unwrap the proxy before passing "
            f"the value to a node with store=True:\n"
            f"    atoms.copy()   # ASE Atoms\n"
            f"    df.copy()      # pandas DataFrame\n"
            f"    list(array)    # numpy array"
        )
    else:
        hint = (
            f"The value type '{value_module}.{value_type}' is not "
            f"picklable.\n"
            f"  Common causes: local/lambda functions, h5io proxy "
            f"objects, open file handles, C-extension objects without "
            f"__reduce__.\n"
            f"  Fix: convert the output to a picklable type, or set "
            f"store=False."
        )

    return (
        f"store_node_outputs: cannot store output port '{port_name}' "
        f"of node '{node_label}' — {stage} failed.\n"
        f"  Value type : {value_module}.{value_type}\n"
        f"  Error      : {type(exc).__name__}: {exc}\n"
        f"  {hint}"
    )


# ---------------------------------------------------------------------------
# restore_node_outputs
# ---------------------------------------------------------------------------

def restore_node_outputs(
    node: Node,
    storage_path: str | pathlib.Path = DATA_STORAGE,
) -> bool:
    """
    Restore a node's outputs from a stored HDF5 file, given by node.hash.

    Args:
        node (Node): the node whose outputs should be restored.

    Returns:
        bool: True if the outputs were restored, False if not.
    """
    node_hash = get_hash(node)
    if isinstance(storage_path, str):
        storage_path = pathlib.Path(storage_path)

    output_path = storage_path / f"{node_hash}.hdf5"
    print(
        f"Restoring node outputs  {node_hash} {node.label} "
        f"{pathlib.Path(output_path).exists()}"
    )
    with HDF5Storage(str(output_path), "r") as storage:
        for k, v in storage.items():
            node.outputs[k]._value = deserialize_obj(
                node.outputs[k].type_hint(pickle_load(v))
            )
    return True


# ---------------------------------------------------------------------------
# recreate_node
# ---------------------------------------------------------------------------

def recreate_node(
    module: str,
    qualname: str,
    version: str,
    init_args: dict[str, Any],
) -> Node:
    return recreate_obj(module, qualname, version, init_args)


# ---------------------------------------------------------------------------
# node_to_jsongroup
# ---------------------------------------------------------------------------

def node_to_jsongroup(node: Node) -> JSONGroup:
    module, qualname, version = get_type(node)
    connected_inputs = [input.label for input in node.inputs if input.connected]
    json_group = JSONGroup({})
    json_group.update(
        {
            "inputs": node_inputs_to_jsongroup(node).data,
            "outputs": [o for o, _ in node.outputs.items()],
            "node": {
                "qualname": qualname,
                "module": module,
                "version": version,
                "connected_inputs": connected_inputs,
            },
        }
    )
    
    # NEW: Add group structure information for GroupNodes
    if isinstance(node, GroupNode):
        group_data = {
            "internal_node_hashes": [
                get_hash(n) for n in node.subgraph.nodes.values()
            ],
            "input_boundaries": {
                k: v.to_dict() 
                for k, v in getattr(node, "_input_boundaries", {}).items()
            },
            "output_boundaries": {
                k: v.to_dict() 
                for k, v in getattr(node, "_output_boundaries", {}).items()
            },
        }
        json_group["group_structure"] = group_data
    
    return json_group


# ---------------------------------------------------------------------------
# get_hash
# ---------------------------------------------------------------------------

def get_hash(obj_to_be_hashed: Node | JSONGroup) -> str:
    """
    Calculate the hash of a given node or JSONGroup.

    Args:
        obj_to_be_hashed (Node | JSONGroup): the object whose hash should
            be calculated.

    Returns:
        str: the SHA-256 hash of the object.
    """
    node_jsongroup = (
        obj_to_be_hashed
        if isinstance(obj_to_be_hashed, JSONGroup)
        else node_to_jsongroup(obj_to_be_hashed)
    )
    jsonified_dict = json.dumps(node_jsongroup.data, sort_keys=True)

    hasher = hashlib.sha256()
    hasher.update(jsonified_dict.encode("utf-8"))
    return hasher.hexdigest()


def get_hash_of_group_output(group_node: Node) -> str:
    """
    Get a representative hash for a WorkflowGroup by hashing its internal structure.
    
    This function treats a GroupNode/WorkflowGroup as a virtual boundary and computes
    a hash based on:
    - The group's input ports (using upstream node hashes for connected ports)
    - The hashes of all nodes in the subgraph
    - The group's output port mappings and boundary information
    
    This ensures any change to the internal structure or inputs propagates to the 
    group's hash, making the hash stable and deterministic for the same inputs and 
    internal structure.

    Args:
        group_node (Node): A GroupNode or WorkflowGroup instance.

    Returns:
        str: The SHA-256 hash of the group's internal structure and interface.
    """
    # Import GroupNode here to avoid circular imports
    from core.node import GroupNode
    
    if not isinstance(group_node, GroupNode):
        # If not a group, return the standard node hash
        return get_hash(group_node)
    
    # Guard: Ensure subgraph exists and has nodes
    if not hasattr(group_node, 'subgraph') or not hasattr(group_node.subgraph, 'nodes'):
        # Fall back to standard node hashing if subgraph is not properly initialized
        return get_hash(group_node)
    
    # Collect all internal node hashes
    internal_hashes = [
        get_hash(node) 
        for node in group_node.subgraph.nodes.values()
    ]
    
    # Sort hashes to ensure deterministic ordering
    internal_hashes_sorted = sorted(internal_hashes)
    
    # Collect input port information
    input_ports_data = {}
    for k, v in group_node.inputs.items():
        if v.connected:
            # For connected ports, use upstream node hash
            if hasattr(v, "connections") and v.connections:
                conn = v.connections[0]
                owner = conn.owner
                # Recursively get hash of upstream node
                if isinstance(owner, GroupNode):
                    input_ports_data[k] = get_hash_of_group_output(owner) + "@" + conn.label
                else:
                    input_ports_data[k] = get_hash(owner) + "@" + conn.label
            else:
                # Fallback for other connection patterns
                input_ports_data[k] = get_hash(v._value) + "@self"
        else:
            # For unconnected ports, use the value
            input_ports_data[k] = str(v.value)
    
    # Collect boundary port information
    input_boundaries = {
        name: bp.to_dict()
        for name, bp in getattr(group_node, "_input_boundaries", {}).items()
    }
    output_boundaries = {
        name: bp.to_dict()
        for name, bp in getattr(group_node, "_output_boundaries", {}).items()
    }
    
    # Collect exposed port mappings
    exposed_input_map = {
        k: list(v) 
        for k, v in getattr(group_node, "_exposed_input_map", {}).items()
    }
    exposed_output_map = {
        k: list(v)
        for k, v in getattr(group_node, "_exposed_output_map", {}).items()
    }
    
    # Create a stable representation
    group_data = {
        "label": group_node.label,
        "internal_hashes": internal_hashes_sorted,
        "input_ports": input_ports_data,
        "output_ports": [o for o, _ in group_node.outputs.items()],
        "input_boundaries": input_boundaries,
        "output_boundaries": output_boundaries,
        "exposed_input_map": exposed_input_map,
        "exposed_output_map": exposed_output_map,
    }
    
    jsonified = json.dumps(group_data, sort_keys=True)
    hasher = hashlib.sha256()
    hasher.update(jsonified.encode("utf-8"))
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# node_inputs_to_jsongroup
# ---------------------------------------------------------------------------

def node_inputs_to_jsongroup(node: Node) -> JSONGroup:
    # TODO: check for input labels that should not be hashed such as
    #       "store", "_db", etc.
    def resolve_connections(value: Any) -> Any:
        if not value.connected:
            # Check if the value is a Node (node edge) vs regular data (data edge)
            if isinstance(value._value, Node):
                # Direct node assignment during construction (node edge)
                if isinstance(value._value, GroupNode):
                    return get_hash_of_group_output(value._value) + "@" + "self"
                else:
                    return get_hash(value._value) + "@" + "self"
            return value.value  # Normal data value
        if hasattr(value, "connections") and value.connections:
            conn = value.connections[0]
            owner = conn.owner
            # Use node label + port label instead of recursive get_hash
            # This avoids the recursion issue where connected nodes might have
            # non-serializable inputs while still creating a unique identifier
            if isinstance(owner, GroupNode):
                # For GroupNodes, we still need to hash the output properly
                # because the exposed output port might vary
                return get_hash_of_group_output(owner) + "@" + conn.label
            else:
                # For regular nodes, use label instead of recursive get_hash
                # The label + port_label combination is unique enough for our purposes
                import hashlib as _hashlib
                identifier = f"{owner.label}:{conn.label}"
                hash_obj = _hashlib.sha256(identifier.encode('utf-8'))
                return hash_obj.hexdigest()
        # Check if _value is a Port reference (not actual data that was pulled)
        if isinstance(value._value, Port) and hasattr(value._value, "node") and hasattr(value._value, "label"):
            src_port = value._value
            # NEW: Handle GroupNode case for direct port references
            if isinstance(src_port.node, GroupNode):
                return get_hash_of_group_output(src_port.node) + "@" + src_port.label
            else:
                # Use label instead of recursive get_hash to avoid recursion
                import hashlib as _hashlib
                identifier = f"{src_port.node.label}:{src_port.label}"
                hash_obj = _hashlib.sha256(identifier.encode('utf-8'))
                return hash_obj.hexdigest()
        # Last resort: look up connection from graph edges
        # This handles the case where port._value contains actual data (post-execution)
        # but we still need to hash based on the connection
        if node._graph:
            for edge in node._graph.edges:
                if edge.target == node.label and edge.targetHandle == value.label:
                    src_label = edge.source
                    src_handle = edge.sourceHandle
                    src_node = node._graph.nodes.get(src_label)
                    if src_node:
                        if src_handle == "self":
                            # Node edge
                            if isinstance(src_node, GroupNode):
                                return get_hash_of_group_output(src_node) + "@" + "self"
                            else:
                                import hashlib as _hashlib
                                identifier = f"{src_node.label}:self"
                                hash_obj = _hashlib.sha256(identifier.encode('utf-8'))
                                return hash_obj.hexdigest()
                        else:
                            # Port edge
                            if isinstance(src_node, GroupNode):
                                return get_hash_of_group_output(src_node) + "@" + src_handle
                            else:
                                import hashlib as _hashlib
                                identifier = f"{src_node.label}:{src_handle}"
                                hash_obj = _hashlib.sha256(identifier.encode('utf-8'))
                                return hash_obj.hexdigest()
        # FIXED: Add type check before handling non-Node values
        if isinstance(value._value, Node):
            return get_hash(value._value) + "@self"
        else:
            # This case should never occur in a properly structured workflow.
            # Lists, arrays, dataframes, etc. should always be connected inputs
            # from upstream nodes, not direct (non-node) input values.
            # Log a warning to alert users to this unexpected situation.
            value_type = type(value._value).__qualname__
            value_module = getattr(type(value._value), "__module__", "unknown")
            warnings.warn(
                f"\nnode_inputs_to_jsongroup: Unexpected non-Node input value detected.\n"
                f"  Node label : {node.label}\n"
                f"  Value type : {value_module}.{value_type}\n"
                f"  This should not happen in a properly structured workflow.\n"
                f"  Complex data (lists, arrays, dataframes) should be connected from\n"
                f"  upstream nodes, not set as direct input values.\n"
                f"  Hashing the string representation as a fallback.",
                stacklevel=3,
            )
            # Fallback: hash the string representation
            import hashlib as _hashlib
            hash_obj = _hashlib.sha256(str(value._value).encode('utf-8'))
            return hash_obj.hexdigest() + "@self"

    output = {k: resolve_connections(v) for k, v in node.inputs.items()}
    json_group = JSONGroup({})
    json_group.update(output)
    return json_group


# ---------------------------------------------------------------------------
# node_outputs_to_dict
# ---------------------------------------------------------------------------

def node_outputs_to_dict(node: Node) -> JSONGroup:
    output = JSONGroup({})
    output.update({k: v.value for k, v in node.outputs.items()})
    return output


# ---------------------------------------------------------------------------
# store_node_in_database
# ---------------------------------------------------------------------------

def store_node_in_database(
    db: InstanceDatabase,
    node: Node,
    store_outputs: bool = False,
    store_input_nodes_recursively: bool = False,
) -> str:
    """
    Store a node in a database.

    This function stores all the information that is required to restore a
    node from the database. This includes the node's class, its inputs, its
    connected inputs and its outputs.

    Args:
        db (InstanceDatabase): The database to store the node in.
        node (Node): The node to store.
        store_outputs (bool): Whether to store the outputs of the node.
        store_input_nodes_recursively (bool): Whether to store all the nodes
            that are connected to the inputs of the node recursively.

    Returns:
        str: The hash of the stored node.
    """
    if store_input_nodes_recursively:
        connected_nodes = [
            input.connections[0].owner
            for input in node.inputs
            if input.connected and hasattr(input, "connections") and input.connections
        ]
        for connected_node in connected_nodes:
            store_node_in_database(
                db,
                connected_node,
                store_outputs=store_outputs,
                store_input_nodes_recursively=store_input_nodes_recursively,
            )

    node_jsongroup = node_to_jsongroup(node)
    node_hash      = get_hash(node_jsongroup)
    node_dict      = node_jsongroup.data
    output_path    = None

    if store_outputs:
        if "store" in node.inputs.keys():
            if node.inputs.store.value:
                output_path = store_node_outputs(node)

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
        user=node_dict["node"].get("user", None),
    )
    db.create(node_data)
    return node_hash


# ---------------------------------------------------------------------------
# restore_node_from_database
# ---------------------------------------------------------------------------

def restore_node_from_database(
    db: InstanceDatabase,
    node_hash: str,
    parent: Graph | None = None,
) -> Node:
    """
    Restore a node from the database.

    The node is reconstructed from the database by calling recreate_node and
    adding it to the given parent workflow. The node's inputs are then
    restored either by connecting them to other nodes in the workflow or by
    setting their values directly.

    Args:
        db (InstanceDatabase): The InstanceDatabase instance to read from.
        node_hash (str): The hash of the node to restore.
        parent (Graph | None): The workflow to add the restored node to.

    Returns:
        Node: The restored node.

    Raises:
        RuntimeError: If the node with the given hash is not found in the
            database.
    """
    db_result = db.read(node_hash)
    if db_result is None:
        raise RuntimeError(
            f"Node with hash {node_hash} not found in database."
        )

    def generate_random_string(length: int = 20) -> str:
        import random
        import string
        letters = string.ascii_letters + string.digits
        return "".join(random.choice(letters) for i in range(length))

    node = recreate_node(
        module=db_result.module,
        qualname=db_result.qualname,
        version=db_result.version,
        init_args={"label": db_result.qualname},
    )

    if parent is None:
        parent = Graph()

    parent += node

    restored_inputs = JSONGroup(db_result.inputs)
    for k, v in restored_inputs.items():
        if k in db_result.connected_inputs:
            input_hash, input_label = v.split("@")
            input_node, parent = restore_node_from_database(
                db, input_hash, parent
            )
            parent += Edge(
                target=node.label,
                targetHandle=k,
                source=input_node.label,
                sourceHandle=input_label,
            )
        else:
            node.inputs[k] = v

    return node, parent