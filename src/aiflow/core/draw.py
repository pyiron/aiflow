"""Pictures of a graph, laid out by Graphviz.

:func:`draw` writes the graph in Graphviz' DOT language and has the ``dot``
program render it.  ``dot`` is a separate program, not a Python dependency: it
is looked up when a graph is drawn, on ``PATH`` and next to the running
interpreter, where a conda environment has it.

An expanded group is a frame around its child nodes.  Its ports are two boxes
inside the frame, ``inputs`` and ``outputs``, so an edge can be followed from
outside the group to the child port it feeds.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .node import GroupNode, Node
from .paths import expand_user_path
from .ports import NotData, is_port_list_port

if TYPE_CHECKING:
    from .graph import Graph

#: How much of each node is drawn, see :func:`draw`.
Detail = Literal["names", "connected", "full"]
_DETAILS = ("names", "connected", "full")

#: The handle of an edge that passes the node itself, not one of its outputs.
_SELF = "self"

#: (border, header) colours by kind of node, those of the GUI's canvas.
_FUNCTION = ("#cbd5e1", "#f1f5f9")
_GROUP = ("#fbbf24", "#fef3c7")
_INPUT_DATACLASS = ("#60a5fa", "#dbeafe")
_OUTPUT_DATACLASS = ("#34d399", "#d1fae5")

#: Font sizes in points: a node's label, its type, and its ports.
_LABEL_SIZE, _TYPE_SIZE, _PORT_SIZE = 18, 12, 13

_PREAMBLE = f"""\
rankdir=LR; compound=true; nodesep=0.3; ranksep=0.7; bgcolor=white;
graph [fontname="Helvetica,Arial,sans-serif", fontsize={_PORT_SIZE}];
node [shape=plain, fontname="Helvetica,Arial,sans-serif", fontsize={_PORT_SIZE}];
edge [color="#6366f1", arrowsize=0.7];"""

_PNG_DPI = 200

#: Characters of an input's value that are shown.
_MAX_VALUE = 32


def draw(
    graph: Graph,
    path: str | os.PathLike | None = None,
    *,
    detail: Detail = "connected",
    expand_groups: bool = False,
) -> Path:
    """Draw *graph* into an image file and return the file's path.

    Nothing is displayed: the picture is only written to the file.

    Args:
        graph: The graph to draw.
        path: The file to write, ``.svg`` or ``.png``; a relative path is
            taken from the current directory (a notebook's own folder in
            Jupyter).  Default: ``<graph label>.png`` there.
        detail: What a node shows besides its name and type: nothing
            (``"names"``), the ports with an edge (``"connected"``), or every
            port and the values of the inputs (``"full"``).
        expand_groups: Draw the nodes inside each group instead of one box.

    Raises:
        ValueError: For an unknown *detail* or file type.
        RuntimeError: When Graphviz is not installed or fails.
    """
    if detail not in _DETAILS:
        raise ValueError(f"Unknown detail {detail!r}. Use one of {_DETAILS}.")
    target = expand_user_path(f"{graph.label}.png" if path is None else path)
    if target.suffix.lower() not in (".svg", ".png"):
        raise ValueError(f"Cannot draw to {str(target)!r}: use .svg or .png.")

    dot = _Dot(detail, expand_groups).render(graph)
    if target.suffix.lower() == ".png":
        image = _graphviz(dot, "png", f"-Gdpi={_PNG_DPI}")
    else:
        image = _graphviz(dot, "svg")
    target.write_bytes(image)
    return target.resolve()


def _graphviz(dot: str, fmt: str, *options: str) -> bytes:
    """*dot* rendered as *fmt* by the ``dot`` program."""
    program = shutil.which("dot") or shutil.which(
        "dot", path=str(Path(sys.executable).parent)
    )
    if program is None:
        raise RuntimeError(
            "Drawing a workflow needs Graphviz, whose `dot` program was not "
            "found. Install it, e.g. with `conda install -c conda-forge graphviz`."
        )
    result = subprocess.run(
        [program, f"-T{fmt}", *options], input=dot.encode("utf-8"), capture_output=True
    )
    if result.returncode:
        raise RuntimeError(f"Graphviz failed: {result.stderr.decode(errors='replace')}")
    return result.stdout


@dataclass
class _Box:
    """A drawn box: its DOT id, and the ids of its ports by handle."""

    id: str
    inputs: dict[str, str]
    outputs: dict[str, str]

    def target(self, handle: str) -> str:
        """Where an edge to *handle* ends: the title if the port is not shown."""
        return f"{self.id}:{self.inputs.get(handle, 'title')}:w"

    def source(self, handle: str) -> str:
        """Where an edge from *handle* starts."""
        return f"{self.id}:{self.outputs.get(handle, 'title')}:e"


class _Dot:
    """Writes a graph as DOT.  Boxes and ports get numbered ids, so a label may
    hold any character and occur again inside a group."""

    def __init__(self, detail: Detail, expand_groups: bool):
        self.detail = detail
        self.expand_groups = expand_groups
        self.lines: list[str] = []
        self.count = 0

    def render(self, graph: Graph) -> str:
        self._graph(graph, [])
        return "\n".join(["digraph {", _PREAMBLE, *self.lines, "}"])

    def _graph(self, graph: Graph, boundary: list[tuple]) -> None:
        """Write the nodes and edges of *graph*.

        An edge is ``(source, source handle, target, target handle)``.
        *boundary* has those between the enclosing group's port boxes and its
        child nodes; a port box is given as its :class:`_Box`, a node by label.
        """
        edges = [
            *(
                (e.source, e.sourceHandle, e.target, e.targetHandle)
                for e in graph.edges
            ),
            *boundary,
        ]
        sources: dict[str, _Box] = {}
        targets: dict[str, _Box] = {}
        for label, node in graph.nodes.items():
            used_in = {handle for _, _, target, handle in edges if target == label}
            used_out = {handle for source, handle, _, _ in edges if source == label}
            inputs, outputs = self._shown_ports(node, used_in, used_out)
            if self.expand_groups and isinstance(node, GroupNode) and len(node):
                targets[label], sources[label] = self._expanded_group(
                    node, inputs, outputs, used_in, used_out
                )
            else:
                box = self._node_box(node, inputs, outputs)
                targets[label] = sources[label] = box

        drawn = {}  # in order, and without the repeats that "names" leads to
        for source, source_handle, target, target_handle in edges:
            start = source if isinstance(source, _Box) else sources.get(source)
            end = target if isinstance(target, _Box) else targets.get(target)
            if start is None or end is None:
                continue  # a dangling edge, which Graph.validate reports
            style = " [style=dashed]" if source_handle == _SELF else ""
            line = f"{start.source(source_handle)} -> {end.target(target_handle)}"
            drawn[line + style] = None
        self.lines += drawn

    def _shown_ports(
        self, node: Node, used_in: set, used_out: set
    ) -> tuple[dict[str, str], dict[str, str]]:
        """The ports *node* shows at this level of detail, as handle: text."""

        def shown(name: str, used: set) -> bool:
            return self.detail == "full" or (
                self.detail == "connected" and name in used
            )

        inputs = {
            name: name if name in used_in else name + _value_text(port.value)
            for name, port in node.inputs.ports.items()
            if shown(name, used_in) and not is_port_list_port(port)
        }
        outputs = {name: name for name in node.outputs.ports if shown(name, used_out)}
        return inputs, outputs

    def _expanded_group(
        self, group: GroupNode, inputs: dict, outputs: dict, used_in: set, used_out: set
    ) -> tuple[_Box | None, _Box | None]:
        """Write *group* as a frame; return its ``inputs`` and ``outputs`` boxes,
        ``None`` for one that would have neither a port nor an edge."""
        border, _ = _GROUP
        self.count += 1
        self.lines += [
            f"subgraph cluster_{self.count} {{",
            f"label=<{_title(group)}>; labeljust=l; style=rounded; "
            f'color="{border}"; penwidth=1.5; bgcolor="#fffdf5";',
        ]
        entry = exit_ = None
        boundary: list[tuple] = []
        interface = group.interface
        if inputs or used_in:
            entry = self._port_box("inputs", inputs)
            for name in group.inputs.ports:
                if name in inputs or name in used_in:
                    children = [interface["inputs"].get(name)]
                    children += group._extra_exposed_input_map.get(name, [])
                    boundary += [(entry, name, *c) for c in children if c is not None]
        if outputs or used_out:
            exit_ = self._port_box("outputs", outputs)
            for name in group.outputs.ports:
                child = interface["outputs"].get(name)
                if child is not None and (name in outputs or name in used_out):
                    boundary.append((*child, exit_, name))
        self._graph(group.subgraph, boundary)
        self.lines.append("}")
        return entry, exit_

    def _node_box(self, node: Node, inputs: dict, outputs: dict) -> _Box:
        """Write *node* with its inputs on the left and its outputs on the right."""
        in_ids = {name: f"i{k}" for k, name in enumerate(inputs)}
        out_ids = {name: f"o{k}" for k, name in enumerate(outputs)}
        left = [_cell(in_ids[name], "LEFT", text) for name, text in inputs.items()]
        right = [_cell(out_ids[name], "RIGHT", text) for name, text in outputs.items()]
        rows = [a + b for a, b in zip_longest(left, right, fillvalue="<TD></TD>")]
        return _Box(self._table(_title(node), _colors(node), rows), in_ids, out_ids)

    def _port_box(self, title: str, names: dict) -> _Box:
        """Write the inputs or the outputs of an expanded group.  Edges arrive at
        the left of a port and leave at its right."""
        ids = {name: f"p{k}" for k, name in enumerate(names)}
        rows = [_cell(ids[name], "CENTER", text) for name, text in names.items()]
        return _Box(self._table(f"<I>{title}</I>", _GROUP, rows), ids, ids)

    def _table(self, title: str, colors: tuple[str, str], rows: list[str]) -> str:
        """Write a box of table *rows* under *title* (HTML); return its id."""
        self.count += 1
        border, fill = colors
        body = "".join(f"<TR>{row}</TR>" for row in rows)
        self.lines.append(
            f'n{self.count} [label=<<TABLE STYLE="ROUNDED" BORDER="1" CELLBORDER="0" '
            f'CELLSPACING="0" CELLPADDING="4" COLOR="{border}" BGCOLOR="{fill}">'
            f'<TR><TD PORT="title" COLSPAN="2">{title}</TD></TR>'
            f"{'<HR/>' if rows else ''}{body}</TABLE>>];"
        )
        return f"n{self.count}"


def _cell(port: str, align: str, text: str) -> str:
    return f'<TD PORT="{port}" ALIGN="{align}">{html.escape(text)}</TD>'


def _title(node: Node) -> str:
    """The label of *node*, and its type where that says more, as HTML."""
    title = f'<FONT POINT-SIZE="{_LABEL_SIZE}"><B>{html.escape(node.label)}</B></FONT>'
    kind = node.module_path.rpartition(".")[2]
    if isinstance(node, GroupNode):
        kind = node._factory_name or "group"
    if kind != node.label:
        title += (
            f'<BR/><FONT POINT-SIZE="{_TYPE_SIZE}" COLOR="#6b7280">'
            f"{html.escape(kind)}</FONT>"
        )
    return title


def _colors(node: Node) -> tuple[str, str]:
    if isinstance(node, GroupNode):
        return _GROUP
    return {
        "inp_dataclass_node": _INPUT_DATACLASS,
        "out_dataclass_node": _OUTPUT_DATACLASS,
    }.get(getattr(node, "node_type", ""), _FUNCTION)


def _value_text(value: object) -> str:
    """`` = value`` for a short plain value, the type's name for any other."""
    if value is NotData:
        return ""
    if value is None or isinstance(value, (bool, int, float, str)):
        text = repr(value)
        return f" = {text if len(text) <= _MAX_VALUE else text[: _MAX_VALUE - 1] + '…'}"
    return f" = <{type(value).__name__}>"
