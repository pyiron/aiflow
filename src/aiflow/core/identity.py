"""Private: a node's identity, the hash of its definition and inputs.

The hash keys cached results, provenance (``Node.run_info.parent_hash``), port identity at
group boundaries (``_source_hash``), queue and recovery keys and sweep cells.  This
module is the one place any key, or ``"<key>@<handle>"`` reference to a node's
port, comes from: a run creates one :class:`Keys` and every consumer in it asks
that, so each node's key is computed once per run.
Use :func:`aiflow.core.get_hash`, and :func:`format_hash_diff` to explain why
two nodes hash differently; the rest of this module is private.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import TYPE_CHECKING, Any

# A module reference, not ``from .node import Node``: aiflow.core.node imports
# this module, so either may be imported first.
from aiflow.core import node as _node
from aiflow.core.ports import Port, values_equal
from aiflow.core.storage.generic import JSONGroup
from aiflow.core.storage.reconstruction.util import get_type

if TYPE_CHECKING:
    from aiflow.core.node import Node


class KeyPending(LookupError):
    """A key that needs the output of a non-deterministic node that has not run
    yet in this run.  Not a failure: the node downstream is keyed once it has."""


def _templates(node: Node):
    """The nodes *node* receives as values, to run itself: a loop's step, a
    branch's two sides."""
    for port in node.inputs.ports.values():
        if isinstance(port._value, _node.Node):
            yield port._value
        elif port.connected:
            source = port.source()
            if source is not None and source[1] == "self":
                yield source[0]


def _any_template(node: Node, flag: str, expected: bool, seen: set[int]) -> bool:
    """Whether *node* or a template of it, at any depth, has ``flag`` != *expected*."""
    if id(node) in seen:
        return False
    seen.add(id(node))
    if getattr(node, flag, expected) != expected:
        return True
    return any(_any_template(t, flag, expected, seen) for t in _templates(node))


def is_deterministic(node: Node) -> bool:
    """Whether *node*'s outputs are a function of its inputs, the assumption
    behind keying a result by its inputs.

    ``False`` for a node declared with ``as_function_node(deterministic=False)``
    and for a node that runs one as a template: a loop whose step asks the user
    returns what the answers made of it.
    """
    return not _any_template(node, "_deterministic", True, set())


def is_interactive(node: Node) -> bool:
    """Whether *node* asks the user, or runs a template that does: it must run
    on the thread of the run, where the run's host answers."""
    return _any_template(node, "_interactive", False, set())


def _content_key(value: Any) -> str:
    """The key of an output *value*: its hash when the value codec can write
    it, else a key no other value has, so nothing keyed by it is ever reused."""
    # Not at module level: the codec imports numpy, which importing core must not.
    from aiflow.core.values import UnsavableValue, encode

    try:
        data = json.dumps(encode(value), sort_keys=True, allow_nan=False)
    except UnsavableValue:
        return hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class Keys:
    """The keys of one run: each node's key is computed once.

    A node is keyed as it stands when first asked, so a :class:`Keys` must not
    outlive the run that created it: a later edit would not reach the key.

    A non-deterministic node's outputs are not a function of its inputs, so what
    is downstream of it is keyed by the values it returned: :meth:`record_outputs`
    takes them once it has run, :meth:`ref` raises :class:`KeyPending` before.
    """

    def __init__(self) -> None:
        # id(node) -> (node, key); the node is kept so its id stays unique.
        self._keys: dict[int, tuple[Node, str]] = {}
        # id(node) -> (node, {output label: key of its value}), of the
        # non-deterministic nodes that have run.
        self._outputs: dict[int, tuple[Node, dict[str, str]]] = {}

    def of(self, node: Node, inputs: dict | None = None) -> str:
        """The key of *node*.

        *inputs* are literal values for some of its ports, used for this
        key only instead of the ports' own literal values (a sweep cell); a
        port fed by a source keeps its source's reference.  Such a key is
        not memoized.
        """
        if inputs is None and id(node) in self._keys:
            return self._keys[id(node)][1]
        key = get_hash(node_to_jsongroup(node, self, inputs))
        if inputs is None:
            self._keys[id(node)] = (node, key)
        return key

    def ref(self, node: Node, handle: str) -> str:
        """The reference ``"<key>@<handle>"`` to *node*'s port *handle*: for a
        non-deterministic node the key of the value it returned there.

        Raises:
            KeyPending: *node* is non-deterministic and has not run yet.
        """
        if is_deterministic(node) or handle == "self":
            return self.of(node) + "@" + handle
        held = self._outputs.get(id(node))
        if held is None or handle not in held[1]:
            raise KeyPending(
                f"'{node.label}' is not deterministic: its outputs have no key "
                f"before it has run"
            )
        return held[1][handle] + "@" + handle

    def record_outputs(self, node: Node) -> None:
        """Key the outputs of *node*, a non-deterministic node that has just
        run, by their values.  Replaces an earlier run of it, as in a loop."""
        self._outputs[id(node)] = (
            node,
            {label: _content_key(port._value) for label, port in node.outputs.items()},
        )
        # The keys taken so far may name what *node* returned before.
        self._keys.clear()

    def entry(self, node: Node) -> tuple[str, dict]:
        """*node*'s key and the JSON payload it is computed from: what the
        database stores as the node's row."""
        json_group = node_to_jsongroup(node, self)
        return get_hash(json_group), json_group.data


def node_to_jsongroup(
    node: Node, keys: Keys | None = None, inputs: dict | None = None
) -> JSONGroup:
    keys = keys or Keys()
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

    inputs_jg = node_inputs_to_jsongroup(node, keys, inputs)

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

    A node is keyed with a fresh :class:`Keys`, so the key follows any edit
    made since an earlier call.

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


def source_ref(port: Port, keys: Keys) -> str | None:
    """Which key and handle feed *port*: ``"<key>@<handle>"``, or ``None``
    when its value is a literal."""
    raw = port._value
    if not port.connected:
        # Direct Node reference: hash it.
        if isinstance(raw, _node.Node):
            return keys.ref(raw, "self")
        # Check for a pre-computed source hash attached by GroupNode._sync_exposed_inputs.
        # This covers inputs forwarded through a GroupNode boundary (e.g. engine forwarded
        # from grace_engine → mu_mg.engine → inner.relaxed.engine) where no graph edge
        # exists inside the subgraph to trace back to the outer source node.
        _src_hash = getattr(port, "_source_hash", None)
        if _src_hash:
            return _src_hash
        # For all pre-resolved inputs, check the node's internal graph edges
        # first.  pull() resolves values but leaves port.connected=False on
        # copies, so we trace the graph to recover the source reference.
        # This covers both _do_not_serialize ports (engine) and regular node
        # inputs (opt_parameters) that were wired before the copy was made.
        node = port.node
        graph = getattr(node, "_graph", None)
        if graph is not None:
            node_label = getattr(node, "label", None)
            port_label = getattr(port, "label", None)
            if node_label and port_label:
                for edge in getattr(graph, "edges", []):
                    if edge.target == node_label and edge.targetHandle == port_label:
                        src = graph.nodes.get(edge.source)
                        if src is not None:
                            return keys.ref(src, edge.sourceHandle)
        return None
    # Standard connection: the edge that feeds the port.
    source = port.source()
    if source is not None:
        return keys.ref(*source)
    # Fallback for connected ports whose edge is not in their node's graph.
    # In this case `_value` holds the source Port. Use its owner node
    # and its label to build the hash reference.
    if isinstance(raw, Port) and isinstance(raw.node, _node.Node):
        return keys.ref(raw.node, raw.label)
    # Self‑connection (sourceHandle == "self"): the port's internal `_value`
    # holds the source node itself. Treat the label as "self".
    if isinstance(raw, _node.Node):
        return keys.ref(raw, "self")
    return None


def node_inputs_to_jsongroup(
    node: Node, keys: Keys | None = None, inputs: dict | None = None
) -> JSONGroup:
    keys = keys or Keys()
    inputs = inputs or {}

    def resolve_connections(value: Any) -> Any:
        ref = source_ref(value, keys)
        if ref is not None:
            return ref
        if value.connected and value.label not in inputs:
            # Numpy arrays, dataframes, etc.: left to JSON serialization.
            return value._value
        raw = inputs.get(value.label, value._value)
        if getattr(raw, "_do_not_serialize", False):
            return _stable_id_for_unserializable(raw)
        return inputs.get(value.label, value.value)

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

            value = inputs.get(k, v.value)
            # Special handling for numpy arrays
            if isinstance(value, np.ndarray) or isinstance(v.default, np.ndarray):
                # For numpy arrays, we need to use np.array_equal for comparison
                if isinstance(value, np.ndarray) and isinstance(v.default, np.ndarray):
                    is_different = not np.array_equal(value, v.default)
                else:
                    # One is array, one is not => definitely different
                    is_different = True
            else:
                # Standard comparison for other types
                is_different = not values_equal(value, v.default)

            # Handle special cases (None, empty collections, etc.)
            if is_different or v._has_explicit_default:
                output[k] = resolve_connections(v)

    json_group = JSONGroup({})
    json_group.update(output)

    return json_group
