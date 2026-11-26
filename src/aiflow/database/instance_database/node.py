import dataclasses
import json
import logging
import pathlib
import warnings
from typing import Any

from aiflow.core import Edge, Graph
from aiflow.core.identity import (
    _format_hash_diff,
    get_hash,
    node_to_jsongroup,
)
from aiflow.core.node import GroupNode, Node
from aiflow.core.result_store import (
    STATUS_INCOMPLETE,
    STATUS_OUTPUTS_SKIPPED,
    STATUS_PENDING,
    STATUS_SUBMITTED,
)
from aiflow.core.storage.generic import JSONGroup
from aiflow.core.storage.outputs import (
    StorageSkippedWarning,
    store_node_outputs,
)
from aiflow.core.storage.reconstruction.util import (
    recreate_obj,
)

from .PostgreSQLInstanceDatabase import NodeData, PostgreSQLInstanceDatabase

# Set up logger for this module
logger = logging.getLogger(__name__)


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


def _provenance_for_port(node: "Node", port_name: str, val: Any) -> dict:
    """Return a JSON-safe provenance record for a non-primitive port value.

    Looks up the upstream source node via the edge feeding the port to record its label
    and DB hash. Falls back gracefully when no source is found.
    """
    port = node.inputs.ports.get(port_name)
    src_label, src_hash, src_port = None, None, None

    source = port.source() if port is not None else None
    if source is not None:
        src_label = source[0].label
        src_port = source[1]
        try:
            src_hash = get_hash(source[0])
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


def _write_node_data(db: PostgreSQLInstanceDatabase, node_data: NodeData) -> None:
    """Insert *node_data*, overwriting a checkpoint row left by an earlier submit.

    ``create()`` is an ``INSERT ... ON CONFLICT DO NOTHING``: first write wins.
    That is the right rule between two finished runs of the same node — they are
    identical by construction, since the hash covers the inputs — but it is the
    wrong rule against a row in :data:`STATUS_INCOMPLETE`, which exists
    precisely because the run had *not* finished.  Without this the completion
    write would be silently dropped and the node would stay "submitted" (or
    "pending") forever, with its outputs on disk but no ``output_path``
    pointing at them.  The same holds for a finished row without outputs when
    the new row has them.
    """
    existing = None
    try:
        existing = db.read(node_data.hash)
    except Exception:
        # A read failure must not cost us the write; fall through to create().
        existing = None

    # A row without outputs is completed by a write that has them, too: a node
    # recorded without its outputs (store=False) and run again with store=True,
    # also when its outputs turned out to be unstorable.
    replaceable = getattr(existing, "status", None) in STATUS_INCOMPLETE or (
        getattr(existing, "output_path", None) is None
        and (
            node_data.output_path is not None
            or node_data.status == STATUS_OUTPUTS_SKIPPED
        )
    )
    if existing is None or not replaceable:
        db.create(node_data)
        return

    fields = {f.name: getattr(node_data, f.name) for f in dataclasses.fields(node_data)}
    fields.pop("hash", None)
    # A submitted row's link to its executor, and so to the queue job, outlives
    # the completion write of a node that names no executor itself (a sweep
    # cell).  It cannot tell that completion from one that ran locally.
    if fields["executor"] is None and existing.status == STATUS_SUBMITTED:
        fields.pop("executor")
    db.update(node_data.hash, **fields)


def store_node_in_database(
    db: PostgreSQLInstanceDatabase,
    node: Node,
    store_outputs: bool = False,
    store_input_nodes_recursively: bool = False,
    storage_path: str | pathlib.Path | None = None,
    verbose: bool = False,
    node_hash: str | None = None,
    verify_roundtrip: bool = False,
    is_terminal: bool = False,
    status: str | None = None,
    executor_hash: str | None = None,
    *,
    always_store_own_outputs: bool = False,
) -> str:
    """
    Store a node in a database.

    This function stores all the information that is required to restore a node from the
    database. This includes the node's class, its inputs, its connected inputs and its
    outputs.

    Args:
        db (PostgreSQLInstanceDatabase): The database to store the node in.
        node (Node): The node to store.
        store_outputs (bool): Whether to store the outputs of the node as well.
        store_input_nodes_recursively (bool): Whether to store all the nodes that are
            connected to the inputs of the node recursively.
        storage_path (str | pathlib.Path, optional): Path for storing output files.
            If None, uses the configured data directory.
        verbose (bool): Print debug logging.
        verify_roundtrip (bool): After storing, restore the node from the DB and
            recompute its hash.  Raises ``ValueError`` with a diff if the
            restored hash does not match the stored hash.  Use this to diagnose
            serialisation asymmetries that produce stale DB entries.
        status (str | None): Lifecycle marker for the row.  Pass
            :data:`~aiflow.core.result_store.STATUS_SUBMITTED` to record a node that is
            about to block on a cluster executor; the default ``None`` means the
            row describes a finished run.  When a status is given and
            *store_input_nodes_recursively* is set, the upstream rows written
            alongside it are marked
            :data:`~aiflow.core.result_store.STATUS_PENDING` — they belong to the same
            unfinished run but are not themselves queued.
        executor_hash (str | None): Hash of the executor node to record in the
            row's ``executor`` column.  Normally derived from the node's own
            wired ``executor`` port; a sweep cell has none — its executor sits
            on the sweep — so the sweep passes it here, which is what lets
            ``aiflow.core.remote_cache.cache_directory_for`` find the cell's result.
        always_store_own_outputs (bool): With *store_outputs*, store this node's
            outputs even if it has no ``store`` input set (a GroupNode has
            none).  Upstream nodes still store theirs only if theirs is set.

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
                # Prefer the edge's source — it always references the original
                # source node, even after execution overwrites _value with an
                # ephemeral copy.
                source = input.source()
                if source is not None:
                    src_node = source[0]
                elif isinstance(input._value, Node):
                    src_node = input._value
                else:
                    src_node = None
                if src_node is not None and src_node not in connected_nodes:
                    connected_nodes.append(src_node)
            # Regular edge connection
            elif (source := input.source()) is not None:
                connected_nodes.append(source[0])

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
    wants_outputs = always_store_own_outputs or (
        "store" in node.inputs.keys() and node.inputs.store.value
    )
    if store_outputs and wants_outputs:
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
            status = STATUS_OUTPUTS_SKIPPED
    node_dict["node"]["master_hash"] = node._hash_parent
    node_dict["node"]["start_time"] = node._start_time
    node_dict["node"]["execution_time"] = node._execution_time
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
        _executor_source = _executor_port.source()
        if _executor_source is not None:
            try:
                executor_hash = get_hash(_executor_source[0])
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

    node_data = NodeData(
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


def checkpoint_node_in_database(
    db: PostgreSQLInstanceDatabase,
    node: Node,
    node_hash: str,
    *,
    executor_hash: str | None = None,
) -> None:
    """Write the rows of a check-point: *node* submitted, its upstream pending.

    The rows carry no outputs; they let the workflow be rebuilt from the
    database if the client dies while *node* waits on an executor.  See
    :meth:`aiflow.core.CheckpointStore.mark_submitted`.
    """
    store_node_in_database(
        db,
        node,
        store_outputs=False,
        store_input_nodes_recursively=True,
        node_hash=node_hash,
        status=STATUS_SUBMITTED,
        executor_hash=executor_hash,
    )


def restore_node_from_database(
    db: PostgreSQLInstanceDatabase,
    node_hash: str,
    parent: Graph | None = None,
    verbose: bool = False,
    _seen: dict | None = None,
) -> tuple[Node, Graph]:
    """
    Restore a node from the database.

    The node is reconstructed from the database by calling recreate_node and
    adding it to the given parent workflow. The node's inputs are then restored
    either by connecting them to other nodes in the workflow or by setting their
    values directly.

    Args:
        db (PostgreSQLInstanceDatabase): The database to read from.
        node_hash (str): The hash of the node to restore.
        parent (Graph | None): The workflow to add the restored node to.
        verbose (bool): Print debug logging.
        _seen (dict | None): Internal cache mapping hash → already-restored
            node, used to deduplicate nodes that are referenced by multiple
            downstream inputs.  Callers should not pass this; it is
            initialised automatically on the first call.

    Returns:
        tuple[Node, Graph]: The restored node and the graph it was added to.

    Raises:
        RuntimeError: If the node with the given hash is not found in the database.
    """
    if _seen is None:
        _seen = {}
    if parent is None:
        # A re-run of the rebuilt graph restores from and stores into *db*.
        parent = Graph(store=db)

    # Deduplication: if this hash was already restored in this traversal,
    # reuse the existing node rather than creating a duplicate.
    if node_hash in _seen:
        existing = _seen[node_hash]
        if existing.label not in parent.nodes:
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
