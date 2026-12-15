"""``NodeDiscovery``: which node libraries and nodes exist, for every consumer.

The assistant, the GUI and the evals all ask one :class:`NodeDiscovery`
(per process: :func:`get_discovery`), so for one configuration they all see
the same libraries and nodes.  Its sources are

- the installed plugins, always (:data:`~aiflow.discovery.library.ENTRY_POINT_GROUP`);
- the module names and sim-atlas servers of the ``discovery`` settings;
- the ``custom_nodes`` package, the one place aiflow writes node modules to.

Libraries are located without running their code
(:func:`~aiflow.discovery.library.locate`), and which of their files are node
modules is decided by :func:`~aiflow.discovery.library.is_node_module`.  Node
modules are parsed by the local sim-atlas index (:mod:`aiflow.discovery.index`,
imported only when nodes are asked for, as it needs sim-atlas).

Nothing broken takes discovery down: a library that cannot be located and a
server that fails are reported by :meth:`NodeDiscovery.problems`, and a module
that cannot be imported is listed as an ``error`` entry.
"""

from __future__ import annotations

import asyncio
import importlib
import re
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

from aiflow.discovery import catalog_client
from aiflow.discovery.config import DiscoveryConfig
from aiflow.discovery.library import (
    NodeLibrary,
    is_node_module,
    locate,
    node_modules,
    plugin_packages,
)
from aiflow.discovery.sources import (
    CatalogHit,
    HttpAtlasSource,
    NodeSource,
    availability,
    filter_all,
    hit_kind,
    search_all,
)

__all__ = ["NodeEntry", "NodeDiscovery", "get_discovery"]

#: A sim-atlas id as it may appear in the header of a node used locally.
_ATLAS_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")

#: What a node module of the custom package's ``atlas`` package imports: the
#: names a record's source uses without importing them (a function node's
#: source is the decorated function alone).
_ATLAS_IMPORTS = (
    "from aiflow.core import (\n"
    "    Node,\n"
    "    as_function_node,\n"
    "    as_inp_dataclass_node,\n"
    "    as_out_dataclass_node,\n"
    "    group_node,\n"
    ")\n"
)


@dataclass(frozen=True)
class NodeEntry:
    """One node, installed or found on a server."""

    name: str
    #: ``"pkg.mod.Name"``.
    import_path: str
    kind: Literal["function", "dataclass", "group", "error"]
    #: The library's name, or the server's URL for a node not installed.
    library: str
    installed: bool
    description: str = ""
    #: ``(label, type)`` per port.
    inputs: tuple[tuple[str, str], ...] = ()
    outputs: tuple[tuple[str, str], ...] = ()
    #: The node's sim-atlas id.
    atlas_id: str = ""
    #: Every library and server that returned the node.
    sources: tuple[str, ...] = ()
    #: For a node not installed: the command that installs it, from the
    #: server's record (``pip install …`` or ``conda install …``); ``""`` when
    #: the record names no package.
    install_hint: str = ""
    #: From :meth:`NodeDiscovery.search`: which places hold the node --
    #: ``"local"``, ``"remote"``, ``"synced"`` (both, agreeing) or ``"differs"``
    #: (both, the copies deviating) -- and a sentence saying so.  ``""`` when
    #: unknown, and on entries :meth:`NodeDiscovery.nodes` lists.
    availability: str = ""
    availability_detail: str = ""
    #: The source a server returned with a hit that is not installed.
    source: str = ""
    #: Why the module or node could not be parsed (``kind == "error"``).
    error: str = ""
    #: The sim-atlas record of an installed node, kept for publishing.
    record: object | None = None


def _kind(node_type: str, decorator: str | None) -> str:
    """``NodeEntry.kind`` from the index's node type and decorator."""
    if node_type == "error":
        return "error"
    if decorator == "group_node":
        return "group"
    return "dataclass" if node_type == "class" else "function"


def _ports(annotations) -> tuple[tuple[str, str], ...]:
    return tuple((a.label, a.datatype or "") for a in annotations or ())


def _run(coroutine):
    """Run *coroutine* on a thread of its own, also when a loop is running."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


class NodeDiscovery:
    """The node libraries and nodes of one :class:`DiscoveryConfig`."""

    def __init__(self, config: DiscoveryConfig | None = None):
        self.config = config if config is not None else DiscoveryConfig.load()
        #: Problems of the last build, and of the last search or source lookup.
        self._build_problems: list[str] = []
        self._search_problems: list[str] = []

    # -- libraries --------------------------------------------------------

    def _find_libraries(self) -> tuple[list[NodeLibrary], list[str]]:
        plugins, problems = plugin_packages()
        custom = self.config.custom_nodes
        names = [*plugins, *self.config.libraries, *([custom] if custom else [])]
        libraries = []
        for name in dict.fromkeys(names):
            if name == custom:
                origin = "custom"
            elif name in plugins:
                origin = "plugin"
            else:
                origin = "configured"
            try:
                root = locate(name)
            except LookupError as exc:
                problems.append(f"{origin} library {name!r} skipped: {exc}")
                continue
            libraries.append(NodeLibrary(name, root, origin, origin == "custom"))
        return libraries, problems

    def libraries(self) -> list[NodeLibrary]:
        """Plugins, then configured libraries, then the custom package.

        A name listed in several places is one library.  None of their code
        runs.
        """
        return self._find_libraries()[0]

    def problems(self) -> list[str]:
        """What was skipped and why: libraries now, and modules and servers in
        the last build, search or source lookup."""
        return [
            *self._find_libraries()[1],
            *self._build_problems,
            *self._search_problems,
        ]

    def _library(self, name: str) -> NodeLibrary:
        for library in self.libraries():
            if library.name == name:
                return library
        raise KeyError(f"no node library {name!r}")

    def modules(self, library: str) -> list[str]:
        """Import names of the node modules of the library named *library*."""
        return node_modules(self._library(library))

    # -- nodes ------------------------------------------------------------

    @staticmethod
    def _parts(library: NodeLibrary, module: str) -> list[str]:
        """*module*'s parts below *library*'s root."""
        return module[len(library.name) + 1 :].split(".")

    def _owner(
        self, module: str, libraries: list[NodeLibrary] | None = None
    ) -> tuple[NodeLibrary, Path] | None:
        """The library and file of the node module *module*, if it exists."""
        for library in sorted(
            libraries if libraries is not None else self.libraries(),
            key=lambda lib: -len(lib.name),
        ):
            if not module.startswith(library.name + "."):
                continue
            parts = self._parts(library, module)
            path = library.root.joinpath(*parts).with_suffix(".py")
            if is_node_module(parts) and path.is_file():
                return library, path
            return None
        return None

    @staticmethod
    def _index(library: NodeLibrary):
        """The process's index of *library*'s top-level package.

        The index names a module after its path below the parent of the
        folder it was made for, so it is made for the top-level package's
        folder.  A package whose folder is not named as it is imported
        (setuptools' ``package_dir`` renaming it) is not supported.
        """
        from aiflow.discovery.index import get_index

        depth = library.name.count(".")
        return get_index(library.root.parents[depth - 1] if depth else library.root)

    def nodes(self, module: str, *, refresh: bool = False) -> list[NodeEntry]:
        """The nodes defined in the node module *module*, in definition order.

        A module that cannot be imported or parsed gives one ``error`` entry.
        With *refresh* the module is imported afresh even if unchanged on disk.
        Raises ``KeyError`` when no library has a node module *module*.
        """
        owner = self._owner(module)
        if owner is None:
            raise KeyError(f"no node module {module!r}")
        library, path = owner
        try:
            index = self._index(library)
            rows = index.functions_for_file(path, force=refresh)
            hits = {
                hit.python_import: hit
                for hit in index.filter_nodes(module + ".", case_sensitive=True)
            }
            ids = [
                hits[row["import_path"]].artifact_id
                for row in rows
                if row["import_path"] in hits
            ]

            async def read_records():
                return [await index.store.read_node(node_id) for node_id in ids]

            records = dict(zip(ids, _run(read_records())))
        except Exception as exc:
            return [
                NodeEntry(
                    name=module.rpartition(".")[2],
                    import_path=module,
                    kind="error",
                    library=library.name,
                    installed=True,
                    sources=(library.name,),
                    error=f"{type(exc).__name__}: {exc}",
                )
            ]
        entries = []
        for row in rows:
            import_path = row["import_path"] or module
            hit = hits.get(import_path)
            record = records.get(hit.artifact_id) if hit is not None else None
            entries.append(
                NodeEntry(
                    name=row["name"],
                    import_path=import_path,
                    kind=_kind(row["type"], row["decorator"]),
                    library=library.name,
                    installed=True,
                    description=hit.description if hit is not None else "",
                    inputs=_ports(getattr(record, "inputs", ())),
                    outputs=_ports(getattr(record, "outputs", ())),
                    atlas_id=hit.artifact_id if hit is not None else "",
                    sources=(library.name,),
                    error=row.get("error") or "",
                    record=record,
                )
            )
        return entries

    def build(
        self,
        on_done: Callable[[], None] | None = None,
        *,
        background: bool = False,
    ) -> None:
        """Index every node module of every library, then call *on_done*.

        A module unchanged on disk since it was last indexed is not imported
        again.  With *background* the work runs on a daemon thread.
        """
        if background:
            threading.Thread(
                target=self.build, args=(on_done,), name="node-discovery", daemon=True
            ).start()
            return
        problems = []
        for library in self.libraries():
            try:
                index = self._index(library)
            except ImportError as exc:
                problems.append(f"{library.name} not indexed: {exc}")
                continue
            for module in node_modules(library):
                path = library.root.joinpath(*self._parts(library, module))
                try:
                    index.index_file(path.with_suffix(".py"))
                except Exception as exc:
                    problems.append(f"{module} not indexed: {exc}")
        self._build_problems = problems
        if on_done is not None:
            on_done()

    # -- search -----------------------------------------------------------

    def _sources(self, libraries: list[NodeLibrary]) -> list[NodeSource]:
        """One source per local index (libraries may share one), then one
        per server."""
        sources: list[NodeSource] = []
        if libraries:
            try:
                from aiflow.discovery.index import LocalIndexSource

                indexes = {}
                for library in libraries:
                    index = self._index(library)
                    indexes.setdefault(id(index), LocalIndexSource(index, library.name))
                sources += indexes.values()
            except ImportError as exc:
                self._search_problems.append(f"libraries not searched: {exc}")
        return sources + [
            HttpAtlasSource(url, label=url) for url in self.config.servers
        ]

    def search(
        self,
        query: str,
        *,
        mode: Literal["rank", "contains"] = "rank",
        limit: int = 25,
        case_sensitive: bool = False,
    ) -> list[NodeEntry]:
        """Nodes of every library and server matching *query*, best first.

        ``"rank"`` ranks by relevance; ``"contains"`` lists the nodes whose
        name or import path contains *query*, ignoring case unless
        *case_sensitive*.  A node found in several places is one entry,
        installed when a library holds it, with its ``availability``.
        Servers that fail are reported by :meth:`problems`; the other results
        still come back.
        """
        self._search_problems = []
        libraries = self.libraries()
        if libraries:
            self.build()
        sources = self._sources(libraries)
        if mode == "contains":
            outcome = filter_all(
                sources, query, limit=limit, case_sensitive=case_sensitive
            )
        else:
            outcome = search_all(sources, query, limit=limit)
        self._search_problems += [
            f"{label}: {error}" for label, error in outcome.errors
        ]
        entries: list[NodeEntry] = []
        listed: dict[str, list[NodeEntry]] = {}
        for hit in outcome.hits:
            entry = self._entry(hit, libraries, listed)
            if entry is not None:
                entries.append(entry)
            if len(entries) == limit:
                break
        return entries

    def _entry(
        self,
        hit: CatalogHit,
        libraries: list[NodeLibrary],
        listed: dict[str, list[NodeEntry]],
    ) -> NodeEntry | None:
        """*hit* as a :class:`NodeEntry`; ``None`` for a stale index entry.

        An installed node is the entry :meth:`nodes` lists for it, with every
        source that returned it.  The index may still hold a module that is
        gone or is no node module; such a hit counts only where a server
        returned it too.
        """
        module = hit.python_import.rpartition(".")[0]
        owner = self._owner(module, libraries)
        local = owner is not None and any(ref.kind == "local" for ref in hit.refs)
        remote = [ref.label for ref in hit.refs if ref.kind == "remote"]
        if not local and not remote:
            return None
        labels = []
        for ref in hit.refs:
            if ref.kind == "remote":
                labels.append(ref.label)
            elif local:
                labels.append(owner[0].name)
        sources = tuple(dict.fromkeys(labels))
        state, detail = availability(hit)
        if local:
            if module not in listed:
                listed[module] = self.nodes(module)
            for entry in listed[module]:
                if entry.import_path == hit.python_import:
                    return replace(
                        entry,
                        sources=sources,
                        availability=state,
                        availability_detail=detail,
                    )
        node_type, decorator = hit_kind(hit)
        return NodeEntry(
            name=hit.name,
            import_path=hit.python_import,
            kind=_kind(node_type, decorator),
            library=owner[0].name if local else remote[0],
            installed=local,
            description=hit.description,
            atlas_id=hit.artifact_id,
            sources=sources,
            availability=state,
            availability_detail=detail,
            source="" if local else hit.source,
            install_hint="" if local else hit.install_hint,
        )

    def source(self, entry: NodeEntry) -> str:
        """The source code of *entry*; ``""`` when it cannot be had."""
        record_source = getattr(entry.record, "source_code", "") or entry.source
        if record_source:
            return record_source
        if entry.installed:
            module = entry.import_path.rpartition(".")[0]
            if self._owner(module) is not None:
                for node in self.nodes(module):
                    if (
                        node.import_path == entry.import_path
                        and node.record is not None
                    ):
                        return getattr(node.record, "source_code", "") or ""
        servers = [url for url in entry.sources if url in self.config.servers]
        outcome = filter_all(
            [HttpAtlasSource(url, label=url) for url in servers],
            entry.import_path,
            limit=100,
        )
        self._search_problems += [
            f"{label}: {error}" for label, error in outcome.errors
        ]
        for hit in outcome.hits:
            if hit.python_import == entry.import_path or (
                entry.atlas_id and hit.artifact_id == entry.atlas_id
            ):
                return hit.source
        return ""

    # -- writing into the custom package ------------------------------------

    def _custom_path(self, module: str) -> tuple[NodeLibrary, Path]:
        """The custom package and the path of *module* in it, without suffix.

        The one check of every write: *module* is a dotted node-module name
        relative to the custom package, names no other library, and stays
        inside the package's folder.
        """
        custom = self.config.custom_nodes
        if not custom:
            raise PermissionError(
                "No custom_nodes package is set: aiflow writes node modules only "
                "into the package named by the 'custom_nodes' discovery setting."
            )
        libraries = self.libraries()
        library = next((lib for lib in libraries if lib.writable), None)
        if library is None:
            raise PermissionError(
                f"The custom_nodes package {custom!r} cannot be found; install it "
                f"with 'pip install -e <its folder>'."
            )
        parts = module.split(".")
        if not is_node_module(parts):
            raise ValueError(
                f"{module!r} is not a node-module name: dotted Python identifiers, "
                f"none starting with '_' or naming a tests folder."
            )
        if parts[0] in {lib.name.partition(".")[0] for lib in libraries}:
            raise ValueError(
                f"{module!r} names a library; give the module's name relative to "
                f"the custom package {custom!r}."
            )
        for depth in range(1, len(parts)):
            if library.root.joinpath(*parts[:depth]).with_suffix(".py").exists():
                raise ValueError(
                    f"{module!r} would put a package beside the module "
                    f"{'.'.join(parts[:depth])!r}, which it would hide"
                )
        root = library.root.resolve()
        path = library.root.joinpath(*parts)
        if root not in path.resolve().parents:
            raise ValueError(f"{module!r} lies outside the custom package {custom!r}")
        return library, path

    @staticmethod
    def _make_package(root: Path, folder: Path) -> None:
        """Create *folder* below *root*, with an ``__init__.py`` in every
        folder this creates."""
        current = root
        for part in folder.relative_to(root).parts:
            current = current / part
            if not current.exists():
                current.mkdir()
                (current / "__init__.py").write_text("")

    @staticmethod
    def _modules_at(library: NodeLibrary, path: Path) -> list[str]:
        """Import names of the files of the package folder *path*, or of the
        module *path*``.py``."""
        files = (
            sorted(path.rglob("*.py")) if path.is_dir() else [path.with_suffix(".py")]
        )
        return [
            ".".join(
                (library.name, *file.relative_to(library.root).with_suffix("").parts)
            )
            for file in files
        ]

    def _reindex(self, library: NodeLibrary, path: Path) -> None:
        """Index afresh the node modules at *path* (see :meth:`_modules_at`)."""
        importlib.invalidate_caches()
        for module in self._modules_at(library, path):
            if self._owner(module, [library]) is not None:
                self.nodes(module, refresh=True)

    def _forget(self, library: NodeLibrary, modules: list[str]) -> None:
        """Drop *modules*, which are gone from disk, from the index.

        Otherwise a search would still return their nodes, and a node moved
        to another module would keep its old import path: the index stores a
        node once per source, under the module that holds it first.
        """
        importlib.invalidate_caches()
        try:
            index = self._index(library)
        except ImportError:
            return
        for module in modules:
            index.drop_module(module)

    def write_module(self, module: str, source: str) -> str:
        """Write *source* as the module *module* of the custom package.

        *module* is relative to the package (``"analysis.fits"``); missing
        package folders are created.  An existing module is replaced.  Returns
        the module's import name, after indexing it.
        """
        library, path = self._custom_path(module)
        if path.is_dir():
            raise ValueError(f"{module!r} is a package; a module there would be hidden")
        self._make_package(library.root, path.parent)
        path.with_suffix(".py").write_text(source)
        self._reindex(library, path)
        return f"{library.name}.{module}"

    def use_locally(self, entry: NodeEntry, *, consent: bool) -> str:
        """Write the server's node *entry* into the custom package and import
        it from there; the node's new import path.

        Fetched source is never run in place.  With the user's *consent* for
        this node, it is written into the module ``atlas.<module>`` of the
        custom package (``<module>``: the remote import path's module part,
        ``.`` replaced by ``_``), headed by a comment naming its sim-atlas id
        and server, and imported, so it saves, reloads and hashes like any
        other node.  The nodes of one remote module share one module (as do
        remote modules that differ only in ``.`` and ``_``); a node already
        there is not written again.  The source is the one that came with
        *entry*, which is what a caller showed the user for consent, else the
        server's record of its id.  It runs once, when it is imported.

        Raises :class:`PermissionError` without consent or without a custom
        package, :class:`ValueError` for an entry of no configured server,
        :class:`LookupError` when the server has no source for it,
        :class:`FileExistsError` when another version of the node is used
        locally already, and the import's error when the written source does
        not import, after taking the write back.
        """
        if not consent:
            raise PermissionError(
                f"{entry.import_path} is used locally only with consent: its "
                "source is saved into the custom package and run."
            )
        if entry.installed:
            return entry.import_path
        remote_module, _, name = entry.import_path.rpartition(".")
        server = entry.library
        if server not in self.config.servers:
            raise ValueError(
                f"{entry.import_path} is from {server!r}, which is no configured server"
            )
        if not name.isidentifier() or not _ATLAS_ID.fullmatch(entry.atlas_id):
            raise ValueError(f"{entry.import_path!r} has no usable name and id")
        module = f"atlas.{remote_module.replace('.', '_')}"
        library, path = self._custom_path(module)
        full = f"{library.name}.{module}"
        file = path.with_suffix(".py")
        previous = file.read_text() if file.is_file() else None
        # What to take back if the source does not import: all this writes.
        created = "atlas" if not path.parent.exists() else module
        header = (
            f"# Used locally from sim-atlas: {name}\n"
            f"#   id:     {entry.atlas_id}\n"
            f"#   server: {server}\n"
        )
        if previous is not None and header in previous:
            return f"{full}.{name}"
        if previous is not None and header.partition("\n")[0] + "\n" in previous:
            raise FileExistsError(
                f"{full} already holds another node {name} (used locally for "
                f"{entry.import_path} or a module of the same local name); remove "
                f"it from there first."
            )
        source = entry.source
        if not source:
            record = catalog_client.get_artifact(entry.atlas_id, base_url=server)
            source = record.source if record is not None else ""
        if not source:
            raise LookupError(
                f"{server} has no source for {entry.import_path}"
                + (
                    f"; install it instead: {entry.install_hint}"
                    if entry.install_hint
                    else ""
                )
            )
        # Indexing the written module imports it afresh; that import is the
        # one this needs, so it is not repeated (the source would run twice).
        sys.modules.pop(full, None)
        try:
            self.write_module(
                module,
                f"{header}{_ATLAS_IMPORTS}\n\n{source.strip()}\n"
                if previous is None
                else f"{previous.rstrip()}\n\n\n{header}{source.strip()}\n",
            )
            loaded = sys.modules.get(full) or importlib.import_module(full)
            if not hasattr(loaded, name):
                raise ImportError(
                    f"the source of {entry.import_path} defines no {name}"
                )
        except BaseException:
            if previous is None:
                created_path = library.root.joinpath(*created.split("."))
                if created_path.exists() or created_path.with_suffix(".py").exists():
                    self.remove_module(created)
                sys.modules.pop(full, None)
                sys.modules.pop(f"{library.name}.{created}", None)
            else:
                sys.modules.pop(full, None)
                self.write_module(module, previous)
            raise
        return f"{full}.{name}"

    def create_package(self, package: str) -> str:
        """Create the package *package* in the custom package; its import name."""
        library, path = self._custom_path(package)
        if path.exists() or path.with_suffix(".py").exists():
            raise FileExistsError(f"{library.name}.{package} exists")
        self._make_package(library.root, path)
        return f"{library.name}.{package}"

    def remove_module(self, module: str) -> None:
        """Delete the module or package *module* of the custom package."""
        library, path = self._custom_path(module)
        gone = self._modules_at(library, path)
        if path.is_dir():
            shutil.rmtree(path)
        elif path.with_suffix(".py").is_file():
            path.with_suffix(".py").unlink()
        else:
            raise FileNotFoundError(f"{library.name}.{module} does not exist")
        self._forget(library, gone)

    def rename_module(self, old: str, new: str) -> str:
        """Move the module or package *old* of the custom package to *new*.

        Returns the new import name, after indexing what moved.
        """
        library, old_path = self._custom_path(old)
        _, new_path = self._custom_path(new)
        is_package = old_path.is_dir()
        source = old_path if is_package else old_path.with_suffix(".py")
        if not source.exists():
            raise FileNotFoundError(f"{library.name}.{old} does not exist")
        if new_path.exists() or new_path.with_suffix(".py").exists():
            raise FileExistsError(f"{library.name}.{new} exists")
        gone = self._modules_at(library, old_path)
        self._make_package(library.root, new_path.parent)
        source.rename(new_path if is_package else new_path.with_suffix(".py"))
        self._forget(library, gone)
        self._reindex(library, new_path)
        return f"{library.name}.{new}"

    def create_custom_package(self, path: Path, name: str) -> Path:
        """Write the skeleton of a custom node package *name* into *path*.

        The skeleton is a ``pyproject.toml`` registering the package as a node
        library and the package with its ``__init__.py``.  Nothing is
        installed: the user runs ``pip install -e <path>``.  Refuses a *path*
        that already holds files.  Returns *path*.
        """
        if not is_node_module([name]):
            raise ValueError(f"{name!r} is not a valid package name")
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"{path} is not empty")
        (path / name).mkdir(parents=True)
        (path / name / "__init__.py").write_text("")
        (path / "pyproject.toml").write_text(
            f"""\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "{name}"
version = "0.0.1"
description = "My aiflow nodes"
dependencies = ["aiflow"]

[project.entry-points."aiflow.node_libraries"]
{name} = "{name}"

[tool.hatch.build.targets.wheel]
packages = ["{name}"]
"""
        )
        return path


_DISCOVERY: NodeDiscovery | None = None
_DISCOVERY_LOCK = threading.Lock()


def get_discovery() -> NodeDiscovery:
    """The process's :class:`NodeDiscovery`, for the saved configuration.

    Made afresh when the saved configuration differs from the one the
    current instance was made for, so a saved change takes effect at the
    next call.
    """
    global _DISCOVERY
    config = DiscoveryConfig.load()
    with _DISCOVERY_LOCK:
        if _DISCOVERY is None or _DISCOVERY.config != config:
            _DISCOVERY = NodeDiscovery(config)
        return _DISCOVERY
