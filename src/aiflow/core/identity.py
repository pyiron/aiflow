"""Private: a node's identity, the hash of its definition and inputs.

The hash keys cached results, provenance (``Node.run_info.parent_hash``), port identity at
group boundaries (``_source_hash``), queue and recovery keys and sweep cells.
Use :func:`aiflow.core.get_hash`, and :func:`format_hash_diff` to explain why
two nodes hash differently; the rest of this module is private.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

# A module reference, not ``from .node import Node``: aiflow.core.node imports
# this module, so either may be imported first.
from aiflow.core import node as _node
from aiflow.core.ports import Port, values_equal
from aiflow.core.storage.generic import JSONGroup
from aiflow.core.storage.reconstruction.util import get_type

if TYPE_CHECKING:
    from aiflow.core.node import Node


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


def format_hash_diff(
    node1: Node, node2: Node, label1: str = "node1", label2: str = "node2"
) -> str:
    """A table of every hash-data key whose value differs between *node1* and
    *node2*, with columns headed *label1* and *label2*."""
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
    print(format_hash_diff(node1, node2))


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
            if isinstance(raw, _node.Node):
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
        # Standard connection: the edge that feeds the port.
        source = value.source()
        if source is not None:
            return get_hash(source[0]) + "@" + source[1]
        # Fallback for connected ports whose edge is not in their node's graph.
        # In this case `value._value` holds the source Port. Use its owner node
        # and its label to build the hash reference.
        if isinstance(value._value, Port):
            src_port = value._value
            # FIX: Check if src_port.node is actually a Node instance before hashing
            if isinstance(src_port.node, _node.Node):
                return get_hash(src_port.node) + "@" + src_port.label
        # Self‑connection (sourceHandle == "self"): the port's internal `_value`
        # holds the source node itself. Treat the label as "self".
        # FIX: Check if value._value is actually a Node before hashing
        if isinstance(value._value, _node.Node):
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
        else:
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
                is_different = not values_equal(v.value, v.default)

            # Handle special cases (None, empty collections, etc.)
            if is_different or v._has_explicit_default:
                output[k] = resolve_connections(v)

    json_group = JSONGroup({})
    json_group.update(output)

    return json_group
