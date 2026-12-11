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
A graph is ``{"format": "aiflow.graph", "version": 1, "label", "description",
"force_module_reload", ["recording_enabled",] "nodes": {label: entry},
"edges": [...]}``.  A group is written nested: its entry carries its own
``"subgraph"`` (a graph without the ``format``/``version`` envelope) and every
graph level carries its own ``"edges"``.  A group saved on its own, as the
database does, carries the envelope ``"format": "aiflow.group"`` instead.

What is written
---------------
Values that JSON can hold: ``str``, ``int``, ``float``, ``bool``, ``None`` and
lists and dicts (string keys) of them.  Anything else cannot be written, and is
never dropped silently: the entry lists it under ``"omitted"`` and the port is
restored unset.  Not part of the format, by rule: the ``store``, ``executor`` and
``debug`` ports' non-writable values (run-context resources, never data), values
of connected ports (the edge restores them) and an unset port (``NotData``).

Reading refuses a document whose ``format`` or ``version`` it does not know.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

from .edge import Edge
from .node import (
    RESERVED_PORTS,
    GroupNode,
    Node,
    Port,
    get_node_from_path,
)
from .ports import NotData, PortList, get_port_list, is_port_list_port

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
]

FORMAT_GRAPH = "aiflow.graph"
FORMAT_GROUP = "aiflow.group"
FORMAT_VERSION = 1


def _writable(value: Any) -> bool:
    """True when JSON can hold *value* and read it back as the same type."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return True
    if isinstance(value, list):
        return all(_writable(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _writable(v) for k, v in value.items())
    return False


def _is_unset(value: Any) -> bool:
    return isinstance(value, str) and value == NotData


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


def serialise_port(port: Port) -> tuple[dict, bool]:
    """A port as a JSON-native dict, and whether a value had to be left out.

    Always carries ``value`` and ``default`` (``None`` when unwritable) so that
    :func:`restore_port_from_dict` can tell "explicitly ``None``" from "absent".
    A value that cannot be written is not claimed ready.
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

    value = port._value
    default = port.default
    ready = port.ready
    lost = False
    if port._connected or isinstance(value, (Port, Node)):
        # The edge restores it.
        value = None
    elif not _writable(value):
        value = None
        ready = False
        lost = True
    if not _writable(default):
        default = None
        lost = True

    out = {
        "type": type_hint,
        "value": value,
        "default": default,
        "has_explicit_default": port.has_explicit_default,
        "ready": ready,
    }
    # A PortList is not writable as a value; carry it separately.
    port_list = get_port_list(port)
    if port_list is not None:
        out["portlist"] = port_list.to_dict()
        out["value"] = None
        out["default"] = None
        out["ready"] = port.ready
        lost = False  # the declaration is carried, not a lost value
    if getattr(port, "_portlist_parent", None):
        out["portlist_parent"] = port._portlist_parent
    return out, lost


def restore_port_from_dict(collection, port_name: str, pdata: dict) -> None:
    """Put a port back from :func:`serialise_port`'s dict."""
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


def _node_entry(node: Node) -> dict:
    inputs: dict = {}
    omitted: list[str] = []
    for name, port in node.inputs.ports.items():
        if port.connected or get_port_list(port) is not None:
            continue
        value = port._value
        if _is_unset(value) or isinstance(value, (Port, Node)):
            continue
        if _writable(value):
            inputs[name] = {"value": value}
        elif name not in RESERVED_PORTS:
            omitted.append(name)

    entry = {
        "type": getattr(
            node,
            "_module_path",
            f"{node.__class__.__module__}.{node.__class__.__name__}",
        ),
        "label": node.label,
        "inputs": inputs,
        "expanded": getattr(node, "expanded", None),
    }
    if hasattr(node, "state"):
        entry["state"] = node.state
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


def _group_entry(node: GroupNode) -> dict:
    omitted: list[str] = []
    input_ports = {}
    for name, port in node.inputs.ports.items():
        doc, lost = serialise_port(port)
        input_ports[name] = doc
        if lost and name not in RESERVED_PORTS:
            omitted.append(name)
    output_ports = {
        name: serialise_port(port)[0] for name, port in node.outputs.ports.items()
    }
    factory_inputs = {}
    for name, value in node._factory_inputs.items():
        if _writable(value):
            factory_inputs[name] = value
        else:
            omitted.append(f"factory_inputs.{name}")

    entry = {
        **group_structure(node),
        "input_ports": input_ports,
        "output_ports": output_ports,
        "factory_inputs": factory_inputs,
        "subgraph": _graph_body(node.subgraph),
    }
    if omitted:
        entry["omitted"] = omitted
    return entry


def _graph_body(graph) -> dict:
    body = {
        "label": graph.label,
        "description": graph.description,
        "force_module_reload": graph.force_module_reload,
        "nodes": {
            node.label: (
                _group_entry(node) if isinstance(node, GroupNode) else _node_entry(node)
            )
            for node in graph.nodes.values()
        },
        "edges": [e.asdict() for e in graph.edges],
    }
    # Only when a decision was actually made about it; see load_graph_into.
    if graph._recording_enabled is not None:
        body["recording_enabled"] = bool(graph._recording_enabled)
    return body


def graph_to_dict(graph) -> dict:
    """The save document of *graph*."""
    return {"format": FORMAT_GRAPH, "version": FORMAT_VERSION, **_graph_body(graph)}


def group_to_dict(node: GroupNode) -> dict:
    """The save document of a group on its own."""
    return {"format": FORMAT_GROUP, "version": FORMAT_VERSION, **_group_entry(node)}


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
# Reading
# ---------------------------------------------------------------------------


def _check_envelope(doc: Any, expected: str) -> None:
    if not isinstance(doc, dict):
        raise ValueError(f"not an aiflow {expected!r} document: {type(doc).__name__}")
    if "version" not in doc or doc.get("format") != expected:
        raise ValueError(
            f"not a version-{FORMAT_VERSION} aiflow {expected!r} document (it has "
            f"no 'version' or another 'format'); re-create it from the workflow's "
            f".py source"
        )
    if doc["version"] != FORMAT_VERSION:
        raise ValueError(
            f"unsupported version {doc['version']!r} of the aiflow {expected!r} "
            f"format (this aiflow reads version {FORMAT_VERSION}); re-create it "
            f"from the workflow's .py source"
        )


def _make_node(graph, label: str, entry: dict) -> Node:
    if "subgraph" in entry:
        node = object.__new__(GroupNode)
        _fill_group(node, entry)
        return node

    node_type = entry.get("type", "")
    if node_type.endswith(".Node"):
        node = Node(label)
    else:
        try:
            node = get_node_from_path(node_type, graph=graph)
            if node is None:
                raise ImportError(f"get_node_from_path returned None for {node_type!r}")
        except Exception as exc:
            warnings.warn(
                f"Node {label!r}: its type {node_type!r} could not be imported "
                f"({type(exc).__name__}: {exc}); loaded as a placeholder without "
                f"behaviour.",
                stacklevel=2,
            )
            node = Node(label)
        # get_node_from_path names the node after its class.
        node.label = entry["label"]

    _restore_port_lists(node, entry)
    for name, data in entry.get("inputs", {}).items():
        if name in node.inputs:
            node.inputs[name].value = data["value"]
        else:
            node.inputs.add(name, None, None, data["value"])
    if "state" in entry:
        node.state = entry["state"]
    if "expanded" in entry:
        node.expanded = entry["expanded"]
    return node


def _fill_graph(graph, body: dict) -> None:
    from .graph import EdgeCollection, NodesDict

    graph.label = body.get("label", "")
    graph.description = body.get("description", "")
    graph.force_module_reload = body.get("force_module_reload")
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
        node = _make_node(graph, label, entry)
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


def _fill_group(node: GroupNode, entry: dict) -> None:
    from .graph import Graph

    subgraph = Graph()
    _fill_graph(subgraph, entry["subgraph"])
    restore_group(node, entry, subgraph)


def restore_group(node: GroupNode, entry: dict, subgraph) -> None:
    """Put *node* together from :func:`group_structure`, its port dicts
    (:func:`restore_port_from_dict`'s shape), ``factory_inputs`` and *subgraph*."""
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


def load_graph_into(graph, doc: dict) -> None:
    """Fill *graph* from a document written by :func:`graph_to_dict`."""
    _check_envelope(doc, FORMAT_GRAPH)
    _fill_graph(graph, doc)


def graph_from_dict(cls, doc: dict):
    graph = cls()
    load_graph_into(graph, doc)
    return graph


def load_group_into(node: GroupNode, doc: dict) -> None:
    """Fill *node* from a document written by :func:`group_to_dict`."""
    _check_envelope(doc, FORMAT_GROUP)
    _fill_group(node, doc)


def group_from_dict(cls, doc: dict):
    node = object.__new__(cls)
    load_group_into(node, doc)
    return node
