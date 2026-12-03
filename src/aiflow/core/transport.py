"""Transport and in-process copy of a :class:`Graph` or :class:`GroupNode`.

This is the one place that says what travels when a graph or a group is
pickled (to a worker, a cluster job, a sweep cell) or deep-copied, and the one
place that puts it together again.  It is not the save format
(:mod:`aiflow.core.graph_format`): a copy carries every value as it is, the
save format only what JSON can hold.  Both start from
:func:`~aiflow.core.graph_format.group_structure`, so they cannot disagree on
which parts a group has.

A state is a plain dict.  Children are carried as objects, through their own
``__reduce__``, so a node defined in ``__main__`` travels by value under
cloudpickle, and one node object that is referenced twice (a ``Workflow``
keeps each node in its graph and as an attribute) stays one object.

What never travels is the run context: the store, the cancellation event, the
status callback, locks.  The *values* of a group's ``store`` and ``executor``
ports are the one other exception, and only on the way to a worker
(``for_worker=True``): a live executor cannot be pickled and a worker must not
resubmit.  In-process copies keep them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .edge import Edge
from .graph_format import group_structure, restore_group
from .node import RESERVED_PORTS, GroupNode, Node, Port
from .ports import NotData, get_port_list, resolve_port_value

#: Ports whose value is a live handle of the running process.
_RUN_CONTEXT_PORTS = frozenset({"store", "executor"})

#: Values that are known to pickle, so the trial pickling below skips them.
_PLAIN_VALUES = (str, int, float, bool, bytes, type(None), np.ndarray)


def _check_picklable(owner: str, port_name: str, value: Any) -> None:
    """Raise now, naming the node and port, for a value that cannot be pickled.

    The pickling error alone ("cannot pickle '_thread.lock' object") names
    neither, and it is raised after ``__reduce__`` has returned.
    """
    if isinstance(value, _PLAIN_VALUES) or value is NotData:
        return
    import cloudpickle

    try:
        cloudpickle.dumps(value)
    except Exception as exc:
        raise TypeError(
            f"cannot copy '{owner}': the value of its input '{port_name}' cannot "
            f"be pickled ({type(exc).__name__}: {exc})"
        ) from exc


def _port_state(
    owner: str, name: str, port: Port, *, for_worker: bool
) -> dict[str, Any]:
    """A port as :func:`restore_port_from_dict` reads it, with raw values."""
    value = resolve_port_value(port)
    ready = port.ready
    if for_worker:
        if name in _RUN_CONTEXT_PORTS:
            value, ready = port.default, False
        elif name not in RESERVED_PORTS and not isinstance(value, Node):
            _check_picklable(owner, name, value)
    state: dict[str, Any] = {
        "type": port.type,
        "value": value,
        "default": port.default,
        "has_explicit_default": port.has_explicit_default,
        "ready": ready,
    }
    port_list = get_port_list(port)
    if port_list is not None:
        state["portlist"] = port_list.to_dict()
    if getattr(port, "_portlist_parent", None):
        state["portlist_parent"] = port._portlist_parent
    return state


def graph_state(graph, *, for_worker: bool) -> dict[str, Any]:
    """Everything of *graph* that travels: its nodes (as objects), its edges and
    its settings."""
    if for_worker:
        for label, node in graph.nodes.items():
            if isinstance(node, GroupNode):
                continue  # checks its own surface ports
            for name, port in node.inputs.ports.items():
                # A pushed copy of a group's surface value is checked there.
                if port.connected or port._injected or name in RESERVED_PORTS:
                    continue
                if not isinstance(port._value, (Port, Node)):
                    _check_picklable(label, name, port._value)
    return {
        "label": graph.label,
        "description": graph.description,
        "force_module_reload": graph.force_module_reload,
        "recording_enabled": graph._recording_enabled,
        "nodes": dict(graph.nodes),
        "edges": [edge.asdict() for edge in graph.edges],
    }


def reconstruct_graph(state: dict[str, Any]):
    """Rebuild a graph from :func:`graph_state`."""
    from .graph import Graph
    from .graph_format import wire_edges

    graph = Graph(
        label=state["label"], force_module_reload=state["force_module_reload"]
    )
    graph.description = state["description"]
    if state["recording_enabled"] is not None:
        graph._recording_enabled = state["recording_enabled"]
    for label, node in state["nodes"].items():
        graph.nodes[label] = node
        node._graph = graph
    for edge in state["edges"]:
        graph.edges.append(Edge(**edge))
    wire_edges(graph)
    return graph


def group_state(node: GroupNode, *, for_worker: bool) -> dict[str, Any]:
    """Everything of *node* that travels: its structure, its surface ports with
    their values, its factory arguments and its subgraph (as an object)."""
    parent = node.parent
    return {
        **group_structure(node),
        "parent": parent if isinstance(parent, str) else getattr(parent, "label", None),
        "input_ports": {
            name: _port_state(node.label, name, port, for_worker=for_worker)
            for name, port in node.inputs.ports.items()
        },
        "output_ports": {
            name: _port_state(node.label, name, port, for_worker=False)
            for name, port in node.outputs.ports.items()
        },
        "factory_inputs": dict(node._factory_inputs),
        "subgraph": node.subgraph,
    }


def reconstruct_group(state: dict[str, Any]) -> GroupNode:
    """Rebuild a group from :func:`group_state`."""
    node = object.__new__(GroupNode)
    restore_group(node, state, state["subgraph"])
    node.parent = state["parent"]
    return node
