"""``NODE_INDEX.md``: every installed node, as one page the agent reads.

The page is rendered from what :class:`~aiflow.discovery.NodeDiscovery` yields,
so the assistant sees exactly the libraries and nodes the GUI shows.  It exists
because the alternative, telling the agent to grep a large library tree, is
what made agents run out of wall clock before they wrote anything.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from aiflow.discovery import NodeDiscovery, NodeEntry, NodeLibrary

__all__ = ["NODE_INDEX_NAME", "node_line", "render_node_index", "write_node_index"]

#: Filename of the page, dropped into the agent's working directory so it is
#: readable without granting another directory.
NODE_INDEX_NAME = "NODE_INDEX.md"

_KIND_MARKS = {"group": " [group]", "dataclass": " [dataclass]"}


def _squeeze(text: str, max_len: int) -> str:
    """The first non-empty line of *text*, cut to *max_len* characters."""
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    return line if len(line) <= max_len else line[: max_len - 1] + "…"


def node_line(entry: NodeEntry, name: str | None = None) -> str:
    """*entry* as one line: ``Name(port: type, …) -> outputs`` with its kind
    and the first line of its description; a broken node says why.

    *name* replaces the entry's own name, e.g. by its import path.
    """
    name = name or entry.name
    if entry.kind == "error":
        return f"`{name}` [broken] — {_squeeze(entry.error, 200)}"
    inputs = ", ".join(
        f"{label}: {kind}" if kind else label for label, kind in entry.inputs
    )
    outputs = ", ".join(label for label, _ in entry.outputs)
    doc = _squeeze(entry.description, 100)
    # Ports are known only of an installed node.
    signature = f"({inputs})" if entry.installed else ""
    return (
        f"`{name}{signature}`"
        + (f" -> {outputs}" if outputs else "")
        + _KIND_MARKS.get(entry.kind, "")
        + (f" — {doc}" if doc else "")
    )


def render_node_index(
    discovery: NodeDiscovery,
    root_for: Callable[[NodeLibrary], Path] | None = None,
) -> str:
    """Every installed node of every library of *discovery*, by module.

    A node or module that cannot be imported is listed as ``[broken]``, with
    the reason, so the agent neither looks for it nor uses it.  *root_for*
    gives the folder shown for a library (default: its ``root``), for a caller
    that hands the agent a copy of it.
    """
    root_for = root_for or (lambda library: library.root)
    libraries = discovery.libraries()
    sections: list[str] = []
    places: list[str] = []
    example = ""
    total = 0
    for library in libraries:
        places.append(
            f"- `{library.name}`: module `{library.name}.a.b` is the file "
            f"`{root_for(library)}/a/b.py`."
        )
        for module in discovery.modules(library.name):
            entries = discovery.nodes(module)
            if not entries:
                continue
            sections.append(
                f"## {module}\n" + "\n".join(f"- {node_line(e)}" for e in entries)
            )
            nodes = [e for e in entries if e.kind != "error"]
            total += len(nodes)
            if not example and nodes:
                example = f"from {module} import {nodes[0].name}"
    if not libraries:
        return "# Node index\n\nNo node library is installed or configured.\n"
    remote = (
        "\n`search_node_library` also finds nodes on the configured sim-atlas "
        "servers that are not installed here."
        if discovery.config.servers
        else ""
    )
    body = "\n\n".join(sections)
    imports = f", e.g.\n\n    {example}\n" if example else ".\n"
    return f"""\
# Node index

Every installed node of the node libraries below — {total} nodes across \
{len(sections)} modules.
This list is complete for installed nodes: if a node is not here, it is not \
installed.{remote}

Each entry is `NodeName(input: type, …) -> output ports`. Import a node from the
module heading above it{imports}
Where the libraries are:
{chr(10).join(places)}

`[group]` marks a `@group_node` factory, `[dataclass]` an input/output dataclass
node, `[broken]` a node or module that cannot be imported: do not use it.

Read the source of a node only once you have decided to use it.

{body}
"""


def write_node_index(
    discovery: NodeDiscovery,
    workdir: str | Path,
    root_for: Callable[[NodeLibrary], Path] | None = None,
) -> Path:
    """Drop :func:`render_node_index` into *workdir* as :data:`NODE_INDEX_NAME`.

    The agent's own working directory, so no library gets a generated file
    written into it.
    """
    target = Path(workdir) / NODE_INDEX_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_node_index(discovery, root_for), encoding="utf-8")
    return target
