# BSD 3-Clause License
#
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

"""
The save format of graphs and groups.

One writer and one reader of the JSON-native document that :meth:`Graph.save`,
:meth:`Graph.load` and the instance database use.  Transport (pickle, deepcopy,
workers) is a different job and does not go through here.

The document
------------
A graph is ``{"format": "aiflow.graph", "version": 2, "label", "description",
["recording_enabled",] "nodes": {label: entry}, "edges": [...]}``.  A node entry
is ``{"type", "label", "inputs": {name: {"value"}}, "outputs": [label, ...],
"expanded"}`` plus, where they apply, ``"state"``, ``"portlists"``,
``"isolate"`` (when it differs from the class default) and ``"source"`` (the
self-contained definition of a node that has no import path, see
:mod:`aiflow.core.node_source`).  A group is written nested: its entry carries
its own ``"subgraph"`` (a graph without the ``format``/``version`` envelope) and
every graph level carries its own ``"edges"``.  A group saved on its own, as the
database does, carries the envelope ``"format": "aiflow.group"`` instead.

What is written
---------------
Every value goes through the value codec (:mod:`aiflow.core.values`).  A value
outside its set raises :class:`~aiflow.core.values.UnsavableValue` naming the
port; with ``on_unsavable="omit"`` the entry lists it under ``"omitted"`` instead
and the port is restored unset.  Not part of the format, by rule: such values of
the ``store``, ``executor`` and ``debug`` ports (run-context resources, never
data), values of connected ports (the edge restores them), an unset port
(``NotData``) and ``force_module_reload`` (an argument of the loader).

Versions
--------
Documents are written in the current version.  Every reader goes through
:func:`upgrade`, which brings an older document to it and refuses a newer one.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Literal

from .edge import Edge
from .groups import _is_sentinel
from .node import (
    RESERVED_PORTS,
    GroupNode,
    Node,
    Port,
    create_node_from_source,
    get_node_from_path,
)
from .node_source import (
    is_local_group_node,
    is_local_node,
    self_contained_factory_source,
    self_contained_node_source,
)
from .ports import NotData, PortList, get_port_list, is_port_list_port
from .values import UnsavableValue, decode, encode

__all__ = [
    "FORMAT_GRAPH",
    "FORMAT_GROUP",
    "FORMAT_VERSION",
    "graph_to_dict",
    "graph_from_dict",
    "load_graph_into",
    "group_to_dict",
    "group_from_dict",
    "load_group_into",
    "omitted_ports",
    "upgrade",
]

FORMAT_GRAPH = "aiflow.graph"
FORMAT_GROUP = "aiflow.group"
FORMAT_VERSION = 2

OnUnsavable = Literal["raise", "omit"]


def _encode(value: Any, where: str, on_unsavable: OnUnsavable) -> tuple[Any, bool]:
    """*value* encoded, and whether it had to be left out (``None`` then)."""
    try:
        return encode(value, where=where), False
    except UnsavableValue:
        if on_unsavable == "raise":
            raise
        return None, True


def _decode(data: Any, where: str) -> Any:
    try:
        return decode(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{where}: malformed saved value ({type(exc).__name__}: {exc})"
        ) from exc


def _is_unset(value: Any) -> bool:
    return isinstance(value, str) and value == NotData


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


def serialise_port(
    port: Port, where: str, on_unsavable: OnUnsavable
) -> tuple[dict, bool]:
    """A port as a JSON-native dict, and whether a value had to be left out.

    Always carries ``value`` and ``default`` (``None`` when left out) so that
    :func:`restore_port_from_dict` can tell "explicitly ``None``" from "absent".
    A value that was left out is not claimed ready.  *where* names the port.
    """
    type_hint = port.type
    if type_hint is not None and not isinstance(type_hint, str):
        if isinstance(type_hint, type):
            try:
                type_hint = f"{type_hint.__module__}.{type_hint.__qualname__}"
            except AttributeError:
                type_hint = str(type_hint)
        else:
            # A subscripted typing construct is not a class, and its
            # __qualname__ is the bare name ("Optional" for Optional[str]), so
            # going through it would drop the argument.  str() keeps it.
            type_hint = str(type_hint)

    port_list = get_port_list(port)
    ready = port.ready
    value = default = None
    lost = False
    # The edge restores a connected port; a PortList is carried separately.
    if port_list is None:
        if not (port._connected or isinstance(port._value, (Port, Node))):
            value, lost = _encode(port._value, where, on_unsavable)
            ready = ready and not lost
        default, default_lost = _encode(port.default, where, on_unsavable)
        lost = lost or default_lost

    out = {
        "type": type_hint,
        "value": value,
        "default": default,
        "has_explicit_default": port.has_explicit_default,
        "ready": ready,
    }
    if port_list is not None:
        out["portlist"] = port_list.to_dict()
    if getattr(port, "_portlist_parent", None):
        out["portlist_parent"] = port._portlist_parent
    return out, lost


def restore_port_from_dict(collection, port_name: str, pdata: dict) -> None:
    """Put a port back from :func:`serialise_port`'s dict, whose values the
    caller has decoded."""
    type_hint = pdata.get("type")
    if isinstance(type_hint, str):
        try:
            module_path, _, cls_name = type_hint.rpartition(".")
            if module_path:
                mod = importlib.import_module(module_path)
                type_hint = getattr(mod, cls_name, type_hint)
        except Exception:
            pass
    if isinstance(type_hint, str):
        # Still a string: either a subscripted generic, which no attribute
        # lookup can produce, or a name that did not import.  _resolve_type
        # evaluates the former and hands the latter straight back.
        from .ports import _resolve_type

        type_hint = _resolve_type(type_hint)

    if port_name not in collection.ports:
        # Add port WITHOUT value: Port.__init__ loses None.
        collection.add(
            port_name,
            port_type=type_hint,
            default=pdata.get("default"),
            has_explicit_default=pdata.get("has_explicit_default", False),
        )

    p = collection.ports[port_name]

    # Set all fields directly: bypasses Port.__init__'s None fallback.
    if "value" in pdata:
        # NotData is compared by identity elsewhere; JSON hands back a copy.
        p._value = NotData if _is_unset(pdata["value"]) else pdata["value"]
    if "default" in pdata:
        p.default = pdata["default"]
    p.ready = pdata.get("ready", False)
    p._has_explicit_default = pdata.get("has_explicit_default", False)
    if type_hint is not None:
        p.type = type_hint

    if "portlist" in pdata:
        p.type = PortList
        p._value = PortList.from_dict(pdata["portlist"])
        p.default = p._value.copy()
        p.ready = True
    if pdata.get("portlist_parent"):
        p._portlist_parent = pdata["portlist_parent"]


def _restore_port_lists(node: Node, entry: dict) -> None:
    """Re-apply a node's saved ``portlists``.

    Must run *before* the ``"inputs"`` loop so the dynamic children already
    exist; otherwise they fall through to the untyped ``inputs.add`` fallback
    and lose their item type and requiredness.
    """
    for parent, pl_state in (entry.get("portlists") or {}).items():
        port_list = PortList.from_dict(pl_state)
        if parent not in node.inputs.ports:
            node.inputs.add(
                parent,
                port_type=PortList,
                default=port_list.copy(),
                has_explicit_default=True,
            )
        port = node.inputs.ports[parent]
        if isinstance(port._value, PortList):
            # Drop the children the freshly constructed node declared before
            # installing the saved labels: set_port_list diffs against the
            # *current* declaration.  Guarded on _value because the fallback
            # declaration in `default` is shared by the whole class.
            node.inputs.set_port_list(parent, [])
        port.type = PortList
        port._value = port_list
        port.ready = True
        port._has_explicit_default = True
        node.inputs.set_port_list(parent, list(port_list.labels))


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _node_entry(node: Node, path: str, on_unsavable: OnUnsavable) -> dict:
    inputs: dict = {}
    omitted: list[str] = []
    for name, port in node.inputs.ports.items():
        if port.connected or get_port_list(port) is not None:
            continue
        value = port._value
        if _is_unset(value) or isinstance(value, (Port, Node)):
            continue
        reserved = name in RESERVED_PORTS
        data, lost = _encode(
            value, f"{path}.{name}", "omit" if reserved else on_unsavable
        )
        if not lost:
            inputs[name] = {"value": data}
        elif not reserved:
            omitted.append(name)

    entry = {
        "type": node.module_path,
        "label": node.label,
        "inputs": inputs,
        "outputs": list(node.outputs.ports),
        "expanded": getattr(node, "expanded", None),
    }
    if hasattr(node, "state"):
        entry["state"] = node.state
    # The decorator records the node author's choice on the class.
    isolate = bool(getattr(node, "isolate", False))
    if isolate != getattr(type(node), "_isolate_default", False):
        entry["isolate"] = isolate
    if is_local_node(node):
        entry["source"] = self_contained_node_source(node)
    # PortList declarations are not writable values, so the loop above skips
    # them.  Record them with item_type and requiredness so a restore can
    # recreate the child ports properly typed.
    port_lists = {
        name: pl.to_dict()
        for name, port in node.inputs.ports.items()
        if (pl := get_port_list(port)) is not None
    }
    if port_lists:
        entry["portlists"] = port_lists
    if omitted:
        entry["omitted"] = omitted
    return entry


def group_structure(node: GroupNode) -> dict:
    """What a group is besides its ports, values and subgraph: type, label,
    boundaries, exposed maps, aliases and factory metadata.

    JSON-native.  The save format and the transport state both start here, so
    the two cannot disagree on which parts of a group there are.
    """
    return {
        "type": node._module_path,
        "label": node.label,
        "expanded": getattr(node, "expanded", False),
        "input_boundaries": {
            gport: bp.to_dict() for gport, bp in node._input_boundaries.items()
        },
        "output_boundaries": {
            gport: bp.to_dict() for gport, bp in node._output_boundaries.items()
        },
        "exposed_input_map": {k: list(v) for k, v in node._exposed_input_map.items()},
        "exposed_output_map": {k: list(v) for k, v in node._exposed_output_map.items()},
        "extra_exposed_input_map": {
            k: [list(pair) for pair in vs]
            for k, vs in node._extra_exposed_input_map.items()
        },
        "input_aliases": {
            alias: [port.node.label, port.label]
            for alias, port in node.input_aliases._aliases.items()
            if port.node is not None
        },
        "output_aliases": {
            alias: [port.node.label, port.label]
            for alias, port in node.output_aliases._aliases.items()
            if port.node is not None
        },
        "factory_name": node._factory_name,
        "factory_module": node._factory_module,
        "factory_nested": node._factory_nested,
        "factory_source": node._factory_source,
        "factory_version": node._factory_version,
        "factory_defaults": node._factory_defaults,
    }


def _group_entry(node: GroupNode, path: str, on_unsavable: OnUnsavable) -> dict:
    omitted: list[str] = []
    input_ports = {}
    for name, port in node.inputs.ports.items():
        reserved = name in RESERVED_PORTS
        input_ports[name], lost = serialise_port(
            port, f"{path}.{name}", "omit" if reserved else on_unsavable
        )
        if lost and not reserved:
            omitted.append(name)
    # An output's value is a result, which a run computes again.
    output_ports = {
        name: serialise_port(port, f"{path}.{name}", "omit")[0]
        for name, port in node.outputs.ports.items()
    }
    factory: dict[str, dict] = {}
    for key, values in (
        ("factory_inputs", node._factory_inputs),
        ("factory_defaults", node._factory_defaults),
    ):
        factory[key] = {}
        for name, value in values.items():
            if isinstance(value, (Port, Node)) or _is_sentinel(value):
                continue  # connected: the edge restores it
            data, lost = _encode(value, f"{path}.{name}", on_unsavable)
            if lost:
                omitted.append(f"{key}.{name}")
            else:
                factory[key][name] = data

    entry = {
        **group_structure(node),
        "input_ports": input_ports,
        "output_ports": output_ports,
        **factory,
        "subgraph": _graph_body(node.subgraph, f"{path}/", on_unsavable),
    }
    if is_local_group_node(node):
        entry["factory_source"] = self_contained_factory_source(node)
    if omitted:
        entry["omitted"] = omitted
    return entry


def _graph_body(graph, prefix: str, on_unsavable: OnUnsavable) -> dict:
    body = {
        "label": graph.label,
        "description": graph.description,
        "nodes": {
            node.label: (_group_entry if isinstance(node, GroupNode) else _node_entry)(
                node, f"{prefix}{node.label}", on_unsavable
            )
            for node in graph.nodes.values()
        },
        "edges": [e.asdict() for e in graph.edges],
    }
    # Only when a decision was actually made about it; see load_graph_into.
    if graph._recording_enabled is not None:
        body["recording_enabled"] = bool(graph._recording_enabled)
    return body


def graph_to_dict(graph, *, on_unsavable: OnUnsavable = "raise") -> dict:
    """The save document of *graph*.

    Raises :class:`~aiflow.core.values.UnsavableValue` for a value that can't be
    saved, or with ``on_unsavable="omit"`` lists it (:func:`omitted_ports`).
    """
    return {
        "format": FORMAT_GRAPH,
        "version": FORMAT_VERSION,
        **_graph_body(graph, "", on_unsavable),
    }


def group_to_dict(node: GroupNode, *, on_unsavable: OnUnsavable = "raise") -> dict:
    """The save document of a group on its own; see :func:`graph_to_dict`."""
    return {
        "format": FORMAT_GROUP,
        "version": FORMAT_VERSION,
        **_group_entry(node, node.label, on_unsavable),
    }


def omitted_ports(doc: dict) -> list[str]:
    """``"node.port"`` of every value the document had to leave out."""
    found: list[str] = []

    def walk_entry(entry: dict, prefix: str) -> None:
        label = f"{prefix}{entry.get('label', '')}"
        found.extend(f"{label}.{name}" for name in entry.get("omitted", []))
        if "subgraph" in entry:
            walk_graph(entry["subgraph"], f"{label}/")

    def walk_graph(body: dict, prefix: str) -> None:
        for entry in body.get("nodes", {}).values():
            walk_entry(entry, prefix)

    if "subgraph" in doc:
        walk_entry(doc, "")
    else:
        walk_graph(doc, "")
    return found


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------


def _graph_v1_to_v2(body: dict) -> dict:
    return {
        **{k: v for k, v in body.items() if k != "force_module_reload"},
        "nodes": {k: _entry_v1_to_v2(e) for k, e in body.get("nodes", {}).items()},
    }


def _entry_v1_to_v2(entry: dict) -> dict:
    """Version 1 wrote values as plain JSON, and the type of a ``Node`` port as
    the bare string ``"Node"`` where the annotation was one."""

    def values(data: dict) -> dict:
        return {k: encode(v) for k, v in data.items()}

    def port(data: dict) -> dict:
        new = {
            **data,
            **values({k: data[k] for k in ("value", "default") if k in data}),
        }
        if data.get("type") == "Node":
            new["type"] = f"{Node.__module__}.{Node.__qualname__}"
        return new

    new = dict(entry)
    if "inputs" in entry:
        new["inputs"] = {k: values(v) for k, v in entry["inputs"].items()}
    for key in ("input_ports", "output_ports"):
        if key in entry:
            new[key] = {k: port(v) for k, v in entry[key].items()}
    for key in ("factory_inputs", "factory_defaults"):
        if key in entry:
            new[key] = values(entry[key])
    if "subgraph" in entry:
        new["subgraph"] = _graph_v1_to_v2(entry["subgraph"])
    return new


def _v1_to_v2(doc: dict) -> dict:
    return _entry_v1_to_v2(doc) if "subgraph" in doc else _graph_v1_to_v2(doc)


# The step from each older version to the next: pure, on plain dicts.
_UPGRADES = {1: _v1_to_v2}


def upgrade(doc: dict) -> dict:
    """*doc* in the current version of the format; *doc* itself is unchanged.

    Raises :class:`ValueError` for a document without a version this aiflow
    knows, such as one written by a newer aiflow.
    """
    version = doc.get("version")
    if type(version) is int and version > FORMAT_VERSION:
        raise ValueError(
            f"this document was written by a newer aiflow: it has format version "
            f"{version}, and this aiflow reads up to version {FORMAT_VERSION}"
        )
    if type(version) is not int or (
        version != FORMAT_VERSION and version not in _UPGRADES
    ):
        raise ValueError(
            f"not a saved aiflow document: its format version is {version!r}; "
            f"re-create it from the workflow's .py source"
        )
    while version != FORMAT_VERSION:
        doc = {**_UPGRADES[version](doc), "version": version + 1}
        version += 1
    return doc


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _read_envelope(doc: Any, expected: str) -> dict:
    """*doc* in the current version, if it is a document of format *expected*."""
    if not isinstance(doc, dict) or doc.get("format") != expected:
        found = doc.get("format") if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(f"not an aiflow {expected!r} document (found {found!r})")
    return upgrade(doc)


def _node_from_source(node_type: str, source: str) -> Node:
    node, why = create_node_from_source(source, node_type.rpartition(".")[2])
    if node is None:
        raise RuntimeError(why)
    node._module_path = node_type  # part of the node's hash
    # Not what inspect finds: for a dataclass that is a class of the same name in
    # the running script, and for a function it lacks the imports.
    node._source = source
    return node


def _make_node(graph, label: str, entry: dict, prefix: str = "") -> Node:
    if "subgraph" in entry:
        node = object.__new__(GroupNode)
        _fill_group(node, entry, graph.force_module_reload, prefix)
        return node

    node_type = entry.get("type", "")
    if "source" not in entry and node_type.endswith(".Node"):
        node = Node(label)
    else:
        try:
            if "source" in entry:
                node = _node_from_source(node_type, entry["source"])
            else:
                node = get_node_from_path(node_type, graph=graph)
            if node is None:
                raise ImportError(f"get_node_from_path returned None for {node_type!r}")
        except Exception as exc:
            problem = "rebuilt from its source" if "source" in entry else "imported"
            warnings.warn(
                f"Node {label!r}: its type {node_type!r} could not be {problem} "
                f"({type(exc).__name__}: {exc}); loaded as a placeholder without "
                f"behaviour.",
                stacklevel=2,
            )
            node = Node(label)
        # A new node is named after its class.
        node.label = entry["label"]

    _restore_port_lists(node, entry)
    for name, data in entry.get("inputs", {}).items():
        value = _decode(data["value"], f"{prefix}{label}.{name}")
        if name in node.inputs:
            node.inputs[name].value = value
        else:
            node.inputs.add(name, None, None, value)
    if "isolate" in entry:
        node.isolate = entry["isolate"]
    if "state" in entry:
        node.state = entry["state"]
    if "expanded" in entry:
        node.expanded = entry["expanded"]
    return node


def _fill_graph(
    graph, body: dict, force_module_reload: bool | None, prefix: str = ""
) -> None:
    """*prefix* is the path of groups *body* sits in, for error messages."""
    from .graph import EdgeCollection, NodesDict

    graph.label = body.get("label", "")
    graph.description = body.get("description", "")
    graph.force_module_reload = force_module_reload
    # Restored only when the file recorded one.  Leaving it ``None`` otherwise is
    # the signal callers use to mean "this workflow expresses no preference,
    # apply the configured default"; setting it unconditionally would erase that.
    if "recording_enabled" in body:
        graph._recording_enabled = bool(body["recording_enabled"])
    # The store is never saved.
    graph._store = None
    graph.nodes = NodesDict()
    graph.edges = EdgeCollection()

    for label, entry in body.get("nodes", {}).items():
        node = _make_node(graph, label, entry, prefix)
        node.parent = None
        node._graph = graph
        graph.nodes[label] = node

    registry = _node_registry(graph)
    edges = body.get("edges", [])
    # Make sure every port an edge names exists.
    for e in edges:
        src_node = registry.get(e["source"])
        if src_node is not None and e["sourceHandle"] != "self":
            if e["sourceHandle"] not in src_node.outputs.ports:
                src_node.outputs.add(e["sourceHandle"])
        tgt_node = registry.get(e["target"])
        if tgt_node is not None:
            tgt_port = tgt_node.inputs.ports.get(e["targetHandle"])
            if tgt_port is None:
                tgt_node.inputs.add(e["targetHandle"])
            elif is_port_list_port(tgt_port):
                raise ValueError(
                    f"Edge {e['source']}.{e['sourceHandle']} -> {e['target']}."
                    f"{e['targetHandle']} targets a PortList declaration"
                )
        graph.edges.append(
            Edge(
                source=e["source"],
                sourceHandle=e["sourceHandle"],
                target=e["target"],
                targetHandle=e["targetHandle"],
            )
        )

    wire_edges(graph)


def _node_registry(graph) -> dict[str, Node]:
    """Every node of *graph* and of the groups below it, by label: an edge of
    one level may name a node inside a group.  A node of this level wins over
    a node of a group below it that has the same label."""
    registry: dict[str, Node] = dict(graph.nodes)

    def register(node: Node) -> None:
        if isinstance(node, GroupNode):
            for child in node.subgraph.nodes.values():
                registry.setdefault(child.label, child)
                register(child)

    for node in graph.nodes.values():
        register(node)
    return registry


def wire_edges(graph) -> None:
    """Make every edge's target port reflect its source: ``_value`` the source
    Port (the source Node for a ``self`` edge), ``ready`` and ``_connected``."""
    registry = _node_registry(graph)
    for edge in graph.edges:
        src_node = registry.get(edge.source)
        tgt_node = registry.get(edge.target)
        if not (src_node and tgt_node):
            continue
        tgt_port = tgt_node.inputs.ports.get(edge.targetHandle)
        if tgt_port is None:
            continue
        if edge.sourceHandle == "self":
            tgt_port._value = src_node
        else:
            src_port = src_node.outputs.ports.get(edge.sourceHandle)
            if not src_port:
                continue
            tgt_port._value = src_port
        tgt_port.ready = True
        tgt_port._connected = True


def _fill_group(
    node: GroupNode, entry: dict, force_module_reload: bool | None, prefix: str = ""
) -> None:
    from .graph import Graph

    subgraph = Graph()
    path = f"{prefix}{entry['label']}"
    _fill_graph(subgraph, entry["subgraph"], force_module_reload, f"{path}/")

    def values(data: dict) -> dict:
        return {k: _decode(v, f"{path}.{k}") for k, v in data.items()}

    decoded = {
        key: {
            name: {
                **port,
                **{
                    k: _decode(port[k], f"{path}.{name}")
                    for k in ("value", "default")
                    if k in port
                },
            }
            for name, port in entry.get(key, {}).items()
        }
        for key in ("input_ports", "output_ports")
    }
    for key in ("factory_inputs", "factory_defaults"):
        decoded[key] = values(entry.get(key, {}))
    restore_group(node, {**entry, **decoded}, subgraph)


def restore_group(node: GroupNode, entry: dict, subgraph) -> None:
    """Put *node* together from :func:`group_structure`, its port dicts
    (:func:`restore_port_from_dict`'s shape), ``factory_inputs`` and *subgraph*.
    Values are plain, not encoded: transport carries them as they are."""
    from .graph import BoundaryPort

    # __init__ sets up registries, factory attrs, _module_path and the boundary
    # dicts, and calls node.parent = label for all subgraph children.
    GroupNode.__init__(node, label=entry["label"], subgraph=subgraph)

    # __init__ computes _module_path from the class, which is the base GroupNode
    # when restored through object.__new__(GroupNode).  Overwrite it with the
    # path recorded at construction time so that node_to_jsongroup produces the
    # right qualname and module and the hash matches the live node's.
    if "type" in entry:
        node._module_path = entry["type"]
    node.expanded = entry.get("expanded", False)

    node._input_boundaries = {
        gport: BoundaryPort.from_dict(d)
        for gport, d in entry.get("input_boundaries", {}).items()
    }
    node._output_boundaries = {
        gport: BoundaryPort.from_dict(d)
        for gport, d in entry.get("output_boundaries", {}).items()
    }
    node._exposed_input_map = {
        k: tuple(v) for k, v in entry.get("exposed_input_map", {}).items()
    }
    node._exposed_output_map = {
        k: tuple(v) for k, v in entry.get("exposed_output_map", {}).items()
    }
    node._extra_exposed_input_map = {
        k: [tuple(pair) for pair in vs]
        for k, vs in entry.get("extra_exposed_input_map", {}).items()
    }

    for port_name, pdata in entry.get("input_ports", {}).items():
        restore_port_from_dict(node.inputs, port_name, pdata)
    for port_name, pdata in entry.get("output_ports", {}).items():
        restore_port_from_dict(node.outputs, port_name, pdata)

    for alias, (node_lbl, port_lbl) in entry.get("input_aliases", {}).items():
        child = subgraph.nodes.get(node_lbl)
        port = None if child is None else child.inputs.ports.get(port_lbl)
        if port is not None:
            node.input_aliases._aliases[alias] = port
    for alias, (node_lbl, port_lbl) in entry.get("output_aliases", {}).items():
        child = subgraph.nodes.get(node_lbl)
        port = None if child is None else child.outputs.ports.get(port_lbl)
        if port is not None:
            node.output_aliases._aliases[alias] = port

    node._factory_name = entry.get("factory_name")
    node._factory_module = entry.get("factory_module")
    node._factory_nested = entry.get("factory_nested", False)
    node._factory_source = entry.get("factory_source")
    node._factory_version = entry.get("factory_version")
    node._factory_inputs = entry.get("factory_inputs", {})
    node._factory_defaults = entry.get("factory_defaults", {})


def load_graph_into(
    graph, doc: dict, *, force_module_reload: bool | None = None
) -> None:
    """Fill *graph* from a document written by :func:`graph_to_dict`."""
    _fill_graph(graph, _read_envelope(doc, FORMAT_GRAPH), force_module_reload)


def graph_from_dict(doc: dict, *, force_module_reload: bool | None = None):
    """The graph of a document written by :func:`graph_to_dict`, with
    *force_module_reload* applied to the modules its nodes come from."""
    from .graph import Graph

    graph = Graph()
    load_graph_into(graph, doc, force_module_reload=force_module_reload)
    return graph


def load_group_into(node: GroupNode, doc: dict) -> None:
    """Fill *node* from a document written by :func:`group_to_dict`."""
    _fill_group(node, _read_envelope(doc, FORMAT_GROUP), None)


def group_from_dict(cls, doc: dict):
    node = object.__new__(cls)
    load_group_into(node, doc)
    return node
