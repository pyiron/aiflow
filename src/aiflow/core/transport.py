"""What a group or graph carries when it is pickled or deep-copied.

One object has two serialised forms:

* the **save format**, ``__getstate__``, is written to workflow files, the
  instance database and hashes.  It keeps only primitive input values
  (str, int, float, bool, None).
* the **transport state**, what ``__reduce__`` hands to pickle, cloudpickle and
  ``copy.deepcopy`` when a node, group or graph is sent to a worker or a sweep
  cell.  A copy made this way must be equivalent to the original, so it also
  carries every input value the save format drops.

The transport state is the save state plus one overlay,
``{node path: {port name: value}}``, under :data:`TRANSPORT_OVERLAY_KEY`.  A
node path is the tuple of labels from the transported object down to the node,
through nested groups, e.g. ``("grp", "Sum")``.  For a transported group the
empty path ``()`` names the group itself, so its surface ports live there.

``__setstate__`` rebuilds the structure and edges from the save state as before
and then writes the overlay values onto the ports.  A state without an overlay
(a save file, or an older pickle) restores exactly as it always did.

Function nodes need none of this: their own ``__reduce__`` already carries the
live input values.
"""

from typing import Any

from .ports import NotData, Port, is_port_list_port

__all__ = [
    "TRANSPORT_OVERLAY_KEY",
    "apply_transport_overlay",
    "resolve_port_value",
    "transport_state",
]

TRANSPORT_OVERLAY_KEY = "_transport_overlay"

_PRIMITIVE_TYPES = (str, int, float, bool, type(None))
_MAX_CHAIN_DEPTH = 100


def resolve_port_value(value: Any, label: str | None = None) -> Any:
    """Follow a chain of ``Port`` references to the value it ends in.

    ``add_edge`` stores the source ``Port`` itself on a group surface port, and
    a port fed that way can in turn feed another, so a stored value may be a
    chain of ports.  Returns the first value that is not a ``Port``.

    The one resolver for such chains: ``Graph._resolve_port_value``,
    ``GroupNode._push_value`` and the transport state all use it.

    Raises
    ------
    RuntimeError
        If the chain is longer than 100 links, i.e. the references form a
        cycle.  *label* names the port in the message.
    """
    depth = 0
    while isinstance(value, Port):
        depth += 1
        if depth > _MAX_CHAIN_DEPTH:
            raise RuntimeError(
                f"Circular Port reference detected after {_MAX_CHAIN_DEPTH} "
                f"dereferences on port '{label}'"
            )
        value = value._value
    return value


def transport_state(obj) -> dict:
    """The save state of a ``GroupNode`` or ``Graph``, plus the overlay.

    The overlay is left out when there is nothing to carry, so the state of an
    object holding only primitive values equals its save state.
    """
    state = obj.__getstate__()
    overlay = _collect_overlay(obj)
    if overlay:
        state[TRANSPORT_OVERLAY_KEY] = overlay
    return state


def apply_transport_overlay(obj, state: dict) -> None:
    """Write the overlay in *state* (if any) onto the restored *obj*.

    Call this at the end of ``__setstate__``, once the nodes, subgraphs and
    edges exist, so the values are not overwritten by the edge sync and land on
    ports that PortList restoration has already created.
    """
    overlay = state.get(TRANSPORT_OVERLAY_KEY)
    if not overlay:
        return
    for path, values in overlay.items():
        node = _node_at(obj, path)
        if node is None:
            continue
        for name, value in values.items():
            port = node.inputs.ports.get(name)
            if port is None:
                continue
            port._value = value
            port.ready = True


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _collect_overlay(obj) -> dict:
    from .node import GroupNode

    overlay: dict[tuple, dict] = {}
    if isinstance(obj, GroupNode):
        targets = _edge_targets(obj.subgraph)
        _collect_node(obj, (), targets, overlay, is_root=True)
    else:
        _collect_graph(obj, (), _edge_targets(obj), overlay)
    return overlay


def _edge_targets(graph) -> set[tuple[str, str]]:
    """``(node label, port name)`` of every edge target in *graph*, at any depth.

    Such a port gets its value from the rebuilt edge, so it is not carried.
    """
    from .node import GroupNode

    targets = {(edge.target, edge.targetHandle) for edge in graph.edges}
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            targets |= _edge_targets(node.subgraph)
    return targets


def _collect_graph(graph, prefix: tuple, targets: set, overlay: dict) -> None:
    for label, node in graph.nodes.items():
        _collect_node(node, (*prefix, label), targets, overlay)


def _collect_node(
    node, path: tuple, targets: set, overlay: dict, is_root: bool = False
) -> None:
    from .node import RESERVED_PORTS, GroupNode

    values = {}
    for name, port in node.inputs.ports.items():
        # A live executor is not picklable, and the worker must not resubmit.
        if name in RESERVED_PORTS:
            continue
        # A declaration carries labels, which the save format already keeps.
        if is_port_list_port(port):
            continue
        if not is_root and (node.label, name) in targets:
            continue
        raw = port._value
        value = resolve_port_value(raw, label=name)
        if value is NotData:
            continue
        # The save format keeps a primitive held directly on an unconnected
        # port; one reached through a Port reference or on a connected port
        # it drops.
        if (
            isinstance(value, _PRIMITIVE_TYPES)
            and not isinstance(raw, Port)
            and not port.connected
        ):
            continue
        values[name] = value
    if values:
        overlay[path] = values
    if isinstance(node, GroupNode):
        _collect_graph(node.subgraph, path, targets, overlay)


def _node_at(obj, path: tuple):
    """The node at *path* below *obj*; for a group, ``()`` is the group itself."""
    from .node import GroupNode

    node = obj if isinstance(obj, GroupNode) else None
    graph = obj.subgraph if isinstance(obj, GroupNode) else obj
    for label in path:
        if graph is None:
            return None
        node = graph.nodes.get(label)
        if node is None:
            return None
        graph = node.subgraph if isinstance(node, GroupNode) else None
    return node
