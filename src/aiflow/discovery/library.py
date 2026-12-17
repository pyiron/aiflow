"""Node libraries: where they are, and which of their files are node modules.

A library is an importable package.  It is *located*, never imported: the
top-level package through :func:`importlib.util.find_spec`, which runs no code
of the package, and each further part of a dotted name by a path search in the
folder found so far.  A library may therefore be broken, slow to import or have
side effects, and still be found.

Installed plugins register under :data:`ENTRY_POINT_GROUP`.  The entry point's
value names the package or subpackage that is the library
(``my_nodes = "my_nodes"``).  aiflow registers its own standard library this
way.  The entry point is never loaded.

Which files of a library are node modules, and what they are imported as, is
decided by :func:`is_node_module` alone (see :func:`node_modules`).
"""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import importlib.util
import keyword
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "ENTRY_POINT_GROUP",
    "NodeLibrary",
    "is_node_module",
    "locate",
    "node_modules",
    "plugin_packages",
]

#: Entry-point group under which node libraries register; the value names a
#: package or subpackage.
ENTRY_POINT_GROUP = "aiflow.node_libraries"

#: Folder names below a library that never hold node modules.
_EXCLUDED_NAMES = ("tests",)


@dataclass(frozen=True)
class NodeLibrary:
    """One node library: an importable package and its source folder."""

    #: Import name, e.g. ``"my_nodes"``.
    name: str
    #: Source folder of the package, as found by :func:`locate`.
    root: Path
    #: ``"plugin"`` (an installed entry point), ``"configured"`` (listed in the
    #: ``discovery`` settings) or ``"custom"`` (the ``custom_nodes`` package).
    origin: Literal["plugin", "configured", "custom"]
    #: Whether aiflow writes node modules into it: only the custom package.
    writable: bool = False


def locate(name: str) -> Path:
    """The source folder of the package *name*, without importing anything.

    Raises ``LookupError`` saying why when *name* is not a package that can
    be found: not a module name, not installed, or a module rather than a
    package.
    """
    parts = name.split(".")
    if not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        raise LookupError(f"{name!r} is not a module name")
    try:
        # A top-level name: no parent package is imported to find it.
        spec = importlib.util.find_spec(parts[0])
    except (ImportError, ValueError) as exc:
        raise LookupError(f"{parts[0]!r} cannot be found: {exc}") from exc
    for depth in range(1, len(parts)):
        if spec is None or not spec.submodule_search_locations:
            break
        spec = importlib.machinery.PathFinder.find_spec(
            ".".join(parts[: depth + 1]), list(spec.submodule_search_locations)
        )
    if spec is None:
        raise LookupError(f"{name!r} is not installed")
    if not spec.submodule_search_locations:
        raise LookupError(f"{name!r} is a module, not a package")
    return Path(next(iter(spec.submodule_search_locations)))


def plugin_packages() -> tuple[list[str], list[str]]:
    """``(packages, problems)`` of the installed plugins.

    Each package is named once, in entry-point order; an entry point whose
    value cannot be read is a problem.  No entry point is loaded.
    """
    packages: list[str] = []
    problems: list[str] = []
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            package = ep.module
        except Exception as exc:
            problems.append(
                f"plugin {ep.name!r}: cannot read entry point {ep.value!r}: {exc}"
            )
            continue
        if package not in packages:
            packages.append(package)
    return packages, problems


def is_node_module(parts: tuple[str, ...] | list[str]) -> bool:
    """Whether the module at *parts* below a library root is a node module.

    *parts* are the folder names and the module's own name, without ``.py``.
    Every part must be an importable name that does not start with ``_`` (so
    no ``__init__``, ``__pycache__`` or private module) and is not a tests
    folder.  Hidden files and folders fail the first test.
    """
    return bool(parts) and all(
        part.isidentifier()
        and not keyword.iskeyword(part)
        and not part.startswith("_")
        and part not in _EXCLUDED_NAMES
        for part in parts
    )


def node_modules(library: NodeLibrary) -> list[str]:
    """Import names of the node modules of *library*, sorted.

    Every ``*.py`` below the root whose relative parts pass
    :func:`is_node_module`, imported as ``library.name`` plus those parts.
    Namespace subpackages (no ``__init__.py``) are walked like any other.
    """
    modules = []
    for path in library.root.rglob("*.py"):
        parts = path.relative_to(library.root).with_suffix("").parts
        if is_node_module(parts):
            modules.append(".".join((library.name, *parts)))
    return sorted(modules)
