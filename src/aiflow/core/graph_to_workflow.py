"""
Print a workflow as Python code.

:func:`document_to_code` prints a save document (:mod:`aiflow.core.graph_format`)
as a workflow file; :func:`graph_to_workflow_code` prints a graph through its
document.  The printer reads the document only, never live nodes, so a ``.py``
and a ``.json`` file hold exactly the same workflow.

The printed file starts with :data:`PRINTED_MARKER`, then the description as
the module docstring, the imports, the definitions of nodes and group factories
that no import reaches (from the document's ``source``), and the workflow::

    # Printed by aiflow from a workflow document (version 2).
    \"\"\"
    Adds two numbers.
    \"\"\"

    from aiflow.core import Workflow
    from my_nodes import Add, AddGroup

    wf = Workflow("adder")

    wf.add = Add(x=1.0, y=2.0)
    wf.grp = AddGroup(x=wf.add, y=3.0)

Values are written by the value codec (:func:`aiflow.core.values.to_source`),
port references by :func:`port_reference`, and every group as a
``@group_node`` factory: the call of an importable factory, or, for a group
defined in a script or built in the GUI, a factory printed from its subgraph.
"""

from __future__ import annotations

import ast
import json
import keyword
import os
import re
import unicodedata
from typing import Literal

from .graph_format import (
    FORMAT_VERSION,
    OnUnsavable,
    graph_to_dict,
    group_to_dict,
    upgrade,
)
from .node_source import _is_local_module
from .paths import expand_user_path
from .ports import NotData, PortCollection
from .values import decode, string_literal, to_source

__all__ = [
    "PRINTED_MARKER",
    "document_to_code",
    "graph_to_workflow_code",
    "group_node_definition_code",
    "is_printed_by_aiflow",
    "port_reference",
]

_MARKER_PREFIX = "# Printed by aiflow"
PRINTED_MARKER = (
    f"{_MARKER_PREFIX} from a workflow document (version {FORMAT_VERSION})."
)

_INNER = "inner_wf"


def is_printed_by_aiflow(path: str | os.PathLike) -> bool:
    """Whether the file at *path* starts with the marker of a printed workflow."""
    with open(expand_user_path(path), encoding="utf-8", errors="replace") as f:
        return f.readline().startswith(_MARKER_PREFIX)


# =========================================================================== #
#  Port references                                                              #
# =========================================================================== #


def _is_python_name(name: str) -> bool:
    """Whether *name* written in source names *name*: an identifier, not a
    keyword, and unchanged by the normalization Python applies to identifiers
    (PEP 3131: ``ﬁ`` would name ``fi``)."""
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and unicodedata.normalize("NFKC", name) == name
    )


def port_reference(
    node_expr: str, direction: Literal["inputs", "outputs"], label: str
) -> str:
    """Return an expression for port *label* of the node *node_expr* names.

    The attribute form (``n.inputs.x``) is used where it resolves to the port;
    a keyword, a non-identifier or a name the port collection itself has
    (``items``, ``ports``, ...) is written in the bracket form
    (``n.inputs["items"]``).
    """
    if (
        _is_python_name(label)
        and not keyword.issoftkeyword(label)
        # An instance, so that attributes set in __init__ count too.
        and not hasattr(PortCollection(None), label)
    ):
        return f"{node_expr}.{direction}.{label}"
    return f"{node_expr}.{direction}[{string_literal(label)}]"


# =========================================================================== #
#  Entry points                                                                 #
# =========================================================================== #


def graph_to_workflow_code(graph) -> str:
    """*graph* as a workflow file: :func:`document_to_code` of its document.

    Raises :class:`~aiflow.core.values.UnsavableValue` for a value the
    document can't hold.
    """
    return document_to_code(graph_to_dict(graph))


def group_node_definition_code(
    group_node, *, on_unsavable: OnUnsavable = "raise"
) -> str:
    """The imports and ``@group_node`` factory of *group_node*, printed from
    its subgraph.  *on_unsavable* is that of :func:`group_to_dict`."""
    printer = _Printer()
    printer.define_group(upgrade(group_to_dict(group_node, on_unsavable=on_unsavable)))
    return "\n".join([*printer.import_lines(), "", "", *printer.definitions])


def document_to_code(doc: dict) -> str:
    """The workflow file of the graph document *doc*."""
    doc = upgrade(doc)
    printer = _Printer()
    printer.imports_from("aiflow.core", "Workflow")
    workflow = printer.graph_lines(doc, "wf", {})

    lines = [PRINTED_MARKER]
    if doc.get("description"):
        lines.append(_docstring(doc["description"]))
    lines += ["", *printer.import_lines(), ""]
    for definition in printer.definitions:
        lines += ["", definition, ""]
    lines += ["", f"wf = Workflow({string_literal(doc['label'])})", *workflow]
    return "\n".join(lines) + "\n"


def _docstring(text: str) -> str:
    # Escaped where the text would end the literal or not survive as source.
    # The loader reads it with ast.get_docstring, which removes the padding
    # newlines and also cleans the text (inspect.cleandoc).
    body = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    body = re.sub(
        "[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff]",
        lambda match: f"\\u{ord(match.group()):04x}",
        body,
    )
    return f'"""\n{body}\n"""'


# =========================================================================== #
#  The printer                                                                  #
# =========================================================================== #


def _is_local_group(entry: dict) -> bool:
    """Whether no import reaches the factory of the group *entry*."""
    return bool(entry.get("factory_nested")) or _is_local_module(
        entry.get("factory_module")
    )


def _factory_name(entry: dict) -> str:
    return entry.get("factory_name") or entry["label"]


def _value_source(data) -> tuple[str, frozenset[str]] | None:
    """Source of an encoded value, or ``None`` for an unset port."""
    value = decode(data)
    if isinstance(value, str) and value == NotData:
        return None
    return to_source(value)


def _same_encoding(a, b) -> bool:
    """Whether two encoded values are the same value, also in type
    (``0``, ``0.0`` and ``False`` differ)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _port_list_source(state: dict) -> str:
    """A ``PortList(...)`` call that recreates the declaration *state*."""
    parts = [f"[{', '.join(string_literal(label) for label in state['labels'])}]"]
    if state.get("item_type") is not None:
        parts.append(f"item_type={string_literal(state['item_type'])}")
    if state.get("prefix") is not None:
        parts.append(f"prefix={string_literal(state['prefix'])}")
    if not state.get("required", True):
        parts.append("required=False")
    return f"PortList({', '.join(parts)})"


def _call(callee: str, arguments: dict[str, str]) -> str:
    """``callee(name=expr, ...)``; a name that can't be a keyword argument
    (``or``) is passed through ``**{...}``."""
    plain = [
        f"{name}={expr}" for name, expr in arguments.items() if _is_python_name(name)
    ]
    other = [
        f"{string_literal(name)}: {expr}"
        for name, expr in arguments.items()
        if not _is_python_name(name)
    ]
    if other:
        plain.append(f"**{{{', '.join(other)}}}")
    return f"{callee}({', '.join(plain)})"


def _topological_order(nodes: dict, edges: list) -> list[str]:
    """Labels of *nodes*, each after the nodes it reads from; document order
    where that leaves a choice (and for a cycle)."""
    pending = {label: set() for label in nodes}
    for edge in edges:
        if edge["source"] in nodes and edge["target"] in nodes:
            pending[edge["target"]].add(edge["source"])
    order: list[str] = []
    done: set[str] = set()
    while pending:
        ready = [label for label, deps in pending.items() if deps <= done]
        for label in ready or list(pending):
            order.append(label)
            done.add(label)
            del pending[label]
    return order


class _Printer:
    """Collects the imports and definitions while printing graph levels."""

    def __init__(self) -> None:
        self._from: dict[str, set[str]] = {}
        self._plain: set[str] = set()
        self.definitions: list[str] = []
        self._defined: set[str] = set()

    # -- imports ------------------------------------------------------------

    def imports_from(self, module: str, name: str) -> None:
        self._from.setdefault(module, set()).add(name)

    def _add_import_statements(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.ImportFrom):
                module = "." * statement.level + (statement.module or "")
                for alias in statement.names:
                    name = alias.name
                    if alias.asname:
                        name += f" as {alias.asname}"
                    self.imports_from(module, name)
            else:
                self._plain.add(ast.unparse(statement))

    def _value(self, data) -> str | None:
        source = _value_source(data)
        if source is None:
            return None
        expression, imports = source
        for line in imports:
            self._add_import_statements(ast.parse(line).body)
        return expression

    def import_lines(self) -> list[str]:
        lines = sorted(self._plain)
        lines += [
            f"from {module} import {', '.join(sorted(names))}"
            for module, names in sorted(self._from.items())
        ]
        return lines

    # -- definitions --------------------------------------------------------

    def _define_source(self, source: str) -> None:
        """Inline a self-contained definition: its imports join the file's.

        The definition is kept verbatim, also through a formatter, since it is
        the node's saved source.
        """
        module = ast.parse(source)
        imports = [
            s for s in module.body if isinstance(s, (ast.Import, ast.ImportFrom))
        ]
        self._add_import_statements(imports)
        lines = source.splitlines()
        rest = [s for s in module.body if s not in imports]
        if rest:
            first = rest[0]
            start = min(
                [first.lineno]
                + [d.lineno for d in getattr(first, "decorator_list", [])]
            )
            definition = "\n".join(lines[start - 1 :]).strip()
            self.definitions.append(f"# fmt: off\n{definition}\n# fmt: on")

    def define_group(self, entry: dict) -> None:
        """Print the ``@group_node`` factory of the group *entry* from its
        subgraph, after the definitions it uses."""
        self.imports_from("aiflow.core", "group_node")
        self.imports_from("aiflow.core", "Workflow")
        ports = entry.get("input_ports", {})
        defaults = entry.get("factory_defaults", {})

        # (inner node, inner port) -> the factory parameter that feeds it
        params: dict[tuple[str, str], str] = {}
        for gport, boundary in entry.get("input_boundaries", {}).items():
            params[(boundary["internal_node"], boundary["internal_port"])] = gport
        for gport, (node, port) in entry.get("exposed_input_map", {}).items():
            params.setdefault((node, port), gport)
        for gport, pairs in entry.get("extra_exposed_input_map", {}).items():
            for node, port in pairs:
                params.setdefault((node, port), gport)

        required: list[str] = []
        defaulted: list[str] = []
        for gport in dict.fromkeys(params.values()):
            port = ports.get(gport, {})
            if port.get("portlist_parent"):
                continue  # reached through its declaration
            if "portlist" in port:
                self.imports_from("aiflow.core", "PortList")
                defaulted.append(f"{gport}={_port_list_source(port['portlist'])}")
            elif gport in defaults:
                defaulted.append(f"{gport}={self._value(defaults[gport])}")
            elif port.get("has_explicit_default"):
                defaulted.append(f"{gport}={self._value(port['default'])}")
            else:
                required.append(gport)

        outputs = dict(
            {
                gport: (b["internal_node"], b["internal_port"])
                for gport, b in entry.get("output_boundaries", {}).items()
            },
            **{
                gport: tuple(pair)
                for gport, pair in entry.get("exposed_output_map", {}).items()
                if gport not in entry.get("output_boundaries", {})
            },
        )

        body = entry["subgraph"]
        inner = self.graph_lines(body, _INNER, params)
        lines = [
            f"@group_node({', '.join(string_literal(o) for o in outputs)})",
            f"def {_factory_name(entry)}({', '.join(required + defaulted)}):",
            f"    {_INNER} = Workflow({string_literal(body['label'])})",
            *(f"    {line}" if line else "" for line in inner),
        ]
        if outputs:
            returned = ", ".join(
                port_reference(f"{_INNER}.{node}", "outputs", port)
                for node, port in outputs.values()
            )
            lines.append(f"    return {returned}")
        self.definitions.append("\n".join(lines))

    # -- graph levels -------------------------------------------------------

    def _callee(self, entry: dict) -> str:
        """The name a node of *entry* is created with, defined or imported."""
        if "subgraph" in entry:
            name = _factory_name(entry)
            if not _is_local_group(entry):
                self.imports_from(entry["factory_module"], name)
            elif name not in self._defined:
                self._defined.add(name)
                self.define_group(entry)
            return name
        module, _, name = entry["type"].rpartition(".")
        if "source" not in entry:
            self.imports_from(module, name)
        elif entry["type"] not in self._defined:
            self._defined.add(entry["type"])
            self._define_source(entry["source"])
        return name

    def graph_lines(self, body: dict, var: str, params: dict) -> list[str]:
        """The statements that put the nodes of the graph level *body* into
        the workflow *var*; *params* maps the inner ports a group factory's
        parameters feed."""
        nodes = body["nodes"]
        incoming = {
            (e["target"], e["targetHandle"]): (e["source"], e["sourceHandle"])
            for e in body["edges"]
        }

        def reference(source: str, handle: str) -> str:
            entry = nodes[source]
            outputs = entry.get("outputs", list(entry.get("output_ports", ())))
            if handle == "self" or [o for o in outputs if o != "self"] == [handle]:
                return f"{var}.{source}"
            return port_reference(f"{var}.{source}", "outputs", handle)

        lines = []
        if "recording_enabled" in body:
            lines.append(f"{var}.storage_enabled = {bool(body['recording_enabled'])}")
        for label in _topological_order(nodes, body["edges"]):
            entry = nodes[label]
            callee = self._callee(entry)
            if "subgraph" in entry:
                # A parameter at its factory default is not passed: the factory
                # treats a passed value as set, also at the default.
                defaults = entry.get("factory_defaults", {})
                at_default = {
                    name
                    for name, port in entry.get("input_ports", {}).items()
                    if name in defaults
                    and _same_encoding(port.get("value"), defaults[name])
                }
                values = {
                    name: port["value"]
                    for name, port in entry.get("input_ports", {}).items()
                    if "portlist" not in port and name not in at_default
                }
                port_lists = {
                    name: port["portlist"]
                    for name, port in entry.get("input_ports", {}).items()
                    if "portlist" in port
                }
            else:
                values = {n: data["value"] for n, data in entry["inputs"].items()}
                port_lists = entry.get("portlists", {})

            arguments: dict[str, str] = {}
            fed_by_param: set[str] = set()
            for name, state in port_lists.items():
                if (label, name) in params:
                    fed_by_param.update(state["labels"])
                else:
                    self.imports_from("aiflow.core", "PortList")
                    arguments[name] = _port_list_source(state)
            for name, data in values.items():
                if (expression := self._value(data)) is not None:
                    arguments[name] = expression
            for (target, name), param in params.items():
                if target == label:
                    arguments[name] = param
            for (target, name), source in incoming.items():
                if target == label:
                    arguments[name] = reference(*source)
            for name in fed_by_param:
                arguments.pop(name, None)

            lines.append("")
            lines.append(f"{var}.{label} = {_call(callee, arguments)}")
            if "isolate" in entry:
                lines.append(f"{var}.{label}.isolate = {bool(entry['isolate'])}")
        return lines
