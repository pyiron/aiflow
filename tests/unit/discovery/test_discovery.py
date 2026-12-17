"""``NodeDiscovery``: the one answer to "which node libraries and nodes exist".

Contract tests for the rules every consumer relies on, through the public API:

- one configuration gives one set of libraries and nodes;
- finding a library runs none of its code;
- a broken library or server never takes discovery down;
- which files are node modules, and their import names, is decided in one
  place (:meth:`NodeDiscovery.modules`);
- nothing aiflow writes lands outside the ``custom_nodes`` package.

Libraries are throwaway packages below ``tmp_path``, put on ``sys.path`` by the
test (aiflow itself never changes it) and registered as plugins with the
``register_node_libraries`` fixture.  Servers are faked at the HTTP layer.
Listing nodes needs the local sim-atlas index, so those cases skip without
the ``discovery`` extra.
"""

import importlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import threading
import tomllib
import urllib.error
import urllib.request
import uuid
from dataclasses import replace

import pytest

import aiflow
from aiflow.core import settings, stdlib
from aiflow.discovery import (
    ENTRY_POINT_GROUP,
    DiscoveryConfig,
    NodeDiscovery,
    NodeEntry,
    NodeLibrary,
    get_discovery,
)

needs_index = pytest.mark.skipif(
    importlib.util.find_spec("sim_atlas_toolkit") is None,
    reason="listing nodes needs the discovery extra (sim-atlas)",
)

SERVER = "https://atlas.example/api/v1"

NODE = """
from aiflow.core import as_function_node


@as_function_node
def Scale(x: float = 1.0, factor: float = 2.0):
    'Multiply x by a factor.'
    scaled = x * factor
    return scaled
"""


def _node(name):
    """:data:`NODE` named *name*.  sim-atlas identifies a node by its source,
    so two modules holding the same source hold one node."""
    return NODE.replace("Scale", name)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """``site(files, init="")`` makes a package of *files* (relative path →
    text) below ``tmp_path/site``, which is on ``sys.path``; returns its name
    and folder."""
    folder = tmp_path / "site"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    names = []

    def make(files=(), init=""):
        name = f"lib_{uuid.uuid4().hex[:8]}"
        names.append(name)
        root = folder / name
        root.mkdir()
        (root / "__init__.py").write_text(init)
        for rel, text in dict(files).items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        importlib.invalidate_caches()
        return name, root

    yield make
    for module in [m for m in sys.modules if m.split(".")[0] in names]:
        del sys.modules[module]


def _tree(root):
    """Every path below *root* with its content, to compare before and after."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None
        for p in sorted(root.rglob("*"))
        if "__pycache__" not in p.parts
    }


def _serve(monkeypatch, respond):
    """Answer every HTTP request with *respond(request)*; the requested URLs."""
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        return respond(request)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


class _Response:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def _search_response(*import_paths):
    data = [
        {
            "score": 1.0,
            "node": {
                "id": f"id-{path}",
                "name": path.rpartition(".")[2],
                "python_import": path,
                "artifact_type": "function",
                "keywords": ["aiflow", "function_node"],
                "source_code": f"def {path.rpartition('.')[2]}(): ...",
            },
        }
        for path in import_paths
    ]
    return _Response(json.dumps({"results": {"data": data}}).encode())


# --------------------------------------------------------------------------- #
#  One configuration, one set of libraries and nodes                           #
# --------------------------------------------------------------------------- #


def test_plugins_configured_libraries_and_the_custom_package_are_listed_once_each(
    site, register_node_libraries
):
    plugin, plugin_root = site()
    configured, configured_root = site()
    custom, custom_root = site()
    register_node_libraries(plugin, custom, plugin)
    config = DiscoveryConfig(
        libraries=(configured, plugin, f"{configured}"), custom_nodes=custom
    )

    libraries = NodeDiscovery(config).libraries()

    assert libraries == [
        NodeLibrary(plugin, plugin_root, "plugin", writable=False),
        NodeLibrary(custom, custom_root, "custom", writable=True),
        NodeLibrary(configured, configured_root, "configured", writable=False),
    ]


@pytest.mark.parametrize("origin", ["plugin", "configured"])
def test_a_named_subpackage_is_a_library_of_its_own(
    site, register_node_libraries, origin
):
    """The library is the package named and what is below it, not its parents."""
    name, root = site(
        {
            "other.py": "",
            "sub/__init__.py": "",
            "sub/ops.py": "",
            "sub/deeper/__init__.py": "",
            "sub/deeper/ops.py": "",
        }
    )
    named = f"{name}.sub"
    register_node_libraries(*[named] if origin == "plugin" else [])
    config = DiscoveryConfig(libraries=(named,) if origin == "configured" else ())

    discovery = NodeDiscovery(config)

    assert discovery.libraries() == [NodeLibrary(named, root / "sub", origin)]
    assert discovery.modules(named) == [f"{named}.deeper.ops", f"{named}.ops"]


@needs_index
def test_every_stdlib_node_is_listed_and_found_once_aiflow_is_installed(
    register_node_libraries,
):
    """With the entry points of this checkout's ``pyproject.toml``: an install
    made before they changed still has the old ones."""
    pyproject = pathlib.Path(__file__).parents[3] / "pyproject.toml"
    entry_points = tomllib.loads(pyproject.read_text())["project"]["entry-points"]
    register_node_libraries(*entry_points.get(ENTRY_POINT_GROUP, {}).values())
    discovery = NodeDiscovery(DiscoveryConfig())
    exported = {f"{getattr(stdlib, n).__module__}.{n}" for n in stdlib.__all__}

    listed = {
        entry.import_path
        for library in discovery.libraries()
        for module in discovery.modules(library.name)
        for entry in discovery.nodes(module)
        if entry.kind != "error"
    }
    found = {
        entry.import_path
        for entry in discovery.search(stdlib.__name__, mode="contains", limit=500)
        if entry.installed
    }

    # Every stdlib node, and nothing else of aiflow.
    assert exported <= listed
    assert exported <= found
    assert all(path.startswith(stdlib.__name__ + ".") for path in listed)


@needs_index
@pytest.mark.parametrize(
    "library, module",
    [
        ("{lib}", "{lib}.nodes"),
        ("{lib}", "{lib}.ns.nodes"),  # a namespace subpackage (no __init__.py)
        ("{lib}.pkg", "{lib}.pkg.nodes"),  # a configured subpackage
    ],
)
def test_a_node_is_named_by_its_import_path_whatever_the_library_layout(
    site, register_node_libraries, library, module
):
    register_node_libraries()
    lib, _ = site(
        {
            "nodes.py": _node("Top"),
            "ns/nodes.py": _node("Namespaced"),
            "pkg/__init__.py": "",
            "pkg/nodes.py": _node("Nested"),
        }
    )
    library, module = library.format(lib=lib), module.format(lib=lib)
    discovery = NodeDiscovery(DiscoveryConfig(libraries=(library,)))

    assert module in discovery.modules(library)
    (entry,) = discovery.nodes(module)
    assert entry.import_path == f"{module}.{entry.name}"
    assert entry.library == library and entry.record is not None
    assert "Multiply x by a factor." in entry.description


@needs_index
def test_nodes_are_listed_with_their_kind_ports_and_record(
    node_package, register_node_libraries
):
    register_node_libraries(node_package.name)
    discovery = NodeDiscovery(DiscoveryConfig())
    module = f"{node_package.name}.ops"

    entries = discovery.nodes(module)

    assert [(e.name, e.kind, e.import_path) for e in entries] == [
        ("Multiply", "function", f"{module}.Multiply"),
        ("Negate", "function", f"{module}.Negate"),
        ("Settings", "dataclass", f"{module}.Settings"),
    ]
    multiply = entries[0]
    assert [label for label, _ in multiply.inputs] == ["x", "y"]
    assert [label for label, _ in multiply.outputs] == ["product"]
    assert multiply.installed and multiply.library == node_package.name
    assert multiply.atlas_id and multiply.record is not None
    assert "product = x * y" in discovery.source(multiply)


@needs_index
def test_a_node_installed_and_on_a_server_is_one_installed_entry(
    node_package, register_node_libraries, monkeypatch
):
    register_node_libraries(node_package.name)
    installed = f"{node_package.name}.ops.Multiply"
    _serve(monkeypatch, lambda _: _search_response(installed, "far_lib.mod.Remote"))
    discovery = NodeDiscovery(DiscoveryConfig(servers=(SERVER,)))

    entries = {e.import_path: e for e in discovery.search("multiply")}

    listed = discovery.nodes(f"{node_package.name}.ops")[0]
    assert entries[installed].installed
    assert entries[installed].sources == (node_package.name, SERVER)
    assert entries[installed].record is not None
    # The same node however it was found, and where it was found.
    assert entries[installed] == replace(
        listed,
        sources=(node_package.name, SERVER),
        availability=entries[installed].availability,
        availability_detail=entries[installed].availability_detail,
    )
    remote = entries["far_lib.mod.Remote"]
    assert not remote.installed
    assert (remote.library, remote.sources) == (SERVER, (SERVER,))
    assert discovery.problems() == []


@needs_index
@pytest.mark.parametrize("mode", ["rank", "contains"])
@pytest.mark.parametrize(
    "served, expected",
    [
        ("nothing", "local"),
        ("same node", "synced"),
        ("same code, another id", "synced"),
        ("other code", "differs"),
    ],
)
def test_search_says_which_places_hold_a_node_and_whether_they_agree(
    node_package, register_node_libraries, monkeypatch, mode, served, expected
):
    register_node_libraries(node_package.name)
    module = f"{node_package.name}.ops"
    discovery = NodeDiscovery(DiscoveryConfig(servers=(SERVER,)))
    listed = discovery.nodes(module)[0]
    local_source = discovery.source(listed)
    node = {
        "nothing": None,
        "same node": (listed.atlas_id, local_source),
        "same code, another id": ("another-id", local_source),
        "other code": ("another-id", "def Multiply(x, y):\n    return x / y\n"),
    }[served]
    data = (
        [
            {
                "score": 1.0,
                "node": {
                    "id": node[0],
                    "name": "Multiply",
                    "python_import": listed.import_path,
                    "keywords": ["aiflow", "function_node"],
                    "source_code": node[1],
                },
            }
        ]
        if node
        else []
    )
    body = json.dumps({"results": {"data": data}}).encode()
    _serve(monkeypatch, lambda _: _Response(body))

    (entry,) = [
        e for e in discovery.search("Multiply", mode=mode) if e.name == "Multiply"
    ]

    assert entry.installed and entry.availability == expected
    assert entry.availability_detail
    assert discovery.nodes(module)[0].availability == ""


@needs_index
@pytest.mark.parametrize("mode", ["rank", "contains"])
def test_a_node_only_on_a_server_is_found_with_its_source(
    register_node_libraries, monkeypatch, mode
):
    register_node_libraries()
    calls = _serve(monkeypatch, lambda _: _search_response("far_lib.mod.Remote"))
    discovery = NodeDiscovery(DiscoveryConfig(servers=(SERVER,)))

    (entry,) = discovery.search("remote", mode=mode)
    asked = len(calls)

    assert (entry.installed, entry.availability) == (False, "remote")
    assert SERVER in entry.availability_detail
    assert entry.source == "def Remote(): ..."
    assert discovery.source(entry) == entry.source
    assert len(calls) == asked  # the source came with the hit


@needs_index
def test_a_contains_search_ignores_case_unless_asked_not_to(
    site, register_node_libraries
):
    name, _ = site({"nodes.py": _node("ScaleUp")})
    register_node_libraries(name)
    discovery = NodeDiscovery(DiscoveryConfig())

    def found(query, **kwargs):
        return [e.name for e in discovery.search(query, mode="contains", **kwargs)]

    assert found("scaleup") == ["ScaleUp"]
    assert found("scaleup", case_sensitive=True) == []
    assert found("ScaleUp", case_sensitive=True) == ["ScaleUp"]


@needs_index
@pytest.mark.parametrize("mode", ["rank", "contains"])
def test_search_finds_installed_nodes_in_every_library(
    site, register_node_libraries, mode
):
    first, _ = site({"nodes.py": _node("Scale")})
    second, _ = site({"more/nodes.py": _node("scale_more")})
    register_node_libraries(first)
    discovery = NodeDiscovery(DiscoveryConfig(libraries=(second,)))

    found = discovery.search("scale", mode=mode)

    assert sorted(e.import_path for e in found) == sorted(
        [f"{first}.nodes.Scale", f"{second}.more.nodes.scale_more"]
    )
    assert all(e.installed and e.kind == "function" for e in found)


# --------------------------------------------------------------------------- #
#  Finding a library runs none of its code                                     #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "plugin, configured, custom_nodes, library",
    [
        ("{name}", "", "", "{name}"),
        ("{name}.sub", "", "", "{name}.sub"),
        ("", "{name}", "", "{name}"),
        ("", "{name}.sub", "", "{name}.sub"),
        ("", "", "{name}", "{name}"),
    ],
    ids=["plugin", "plugin-sub", "configured", "configured-sub", "custom"],
)
def test_finding_a_library_runs_none_of_its_code(
    site, register_node_libraries, tmp_path, plugin, configured, custom_nodes, library
):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').close()\nraise RuntimeError('ran')\n"
    name, _ = site({"plugin.py": code, "sub/__init__.py": code}, init=code)
    register_node_libraries(*[plugin.format(name=name)] if plugin else [])
    config = DiscoveryConfig(
        libraries=(configured.format(name=name),),
        custom_nodes=custom_nodes.format(name=name),
    )

    libraries = NodeDiscovery(config).libraries()

    assert [lib.name for lib in libraries] == [library.format(name=name)]
    assert not marker.exists()
    assert not [m for m in sys.modules if m.split(".")[0] == name]


# --------------------------------------------------------------------------- #
#  Nothing broken takes discovery down                                         #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "plugin, configured",
    [
        ("missing_package_for_aiflow_tests", ""),
        ("json.decoder", ""),  # a module, not a package
        ("json.decoder:JSONDecoder", ""),  # the package is not guessed from it
        ("", "missing_module_for_aiflow_tests"),
        ("", "json.decoder"),  # a module, not a package
        ("", "not-a-module-name"),
    ],
)
def test_a_library_that_cannot_be_found_is_a_problem_not_an_error(
    site, register_node_libraries, plugin, configured
):
    good, _ = site()
    register_node_libraries(*[v for v in (plugin, good) if v])
    discovery = NodeDiscovery(DiscoveryConfig(libraries=(configured,)))

    assert [library.name for library in discovery.libraries()] == [good]
    (problem,) = discovery.problems()
    assert (plugin or configured).partition(":")[0] in problem


@needs_index
@pytest.mark.parametrize(
    "text, reason",
    [
        ("import a_module_that_does_not_exist\n", "a_module_that_does_not_exist"),
        ("raise RuntimeError('broken on import')\n", "broken on import"),
        ("def broken(:\n", "SyntaxError"),
    ],
)
def test_a_module_that_cannot_be_imported_is_an_error_entry(
    site, register_node_libraries, text, reason
):
    name, _ = site({"bad.py": text, "nodes.py": NODE})
    register_node_libraries(name)
    discovery = NodeDiscovery(DiscoveryConfig())

    (entry,) = discovery.nodes(f"{name}.bad")

    assert entry.kind == "error" and reason in entry.error
    assert [e.import_path for e in discovery.search("Scale")] == [f"{name}.nodes.Scale"]


@needs_index
@pytest.mark.parametrize("background", [False, True])
def test_building_the_index_survives_broken_modules(
    site, register_node_libraries, background
):
    name, _ = site(
        {
            "missing.py": "import a_module_that_does_not_exist\n",
            "raises.py": "raise RuntimeError('broken on import')\n",
            "syntax.py": "def broken(:\n",
            "nodes.py": NODE,
        }
    )
    register_node_libraries(name)
    discovery = NodeDiscovery(DiscoveryConfig())
    done = threading.Event()
    calls = []

    discovery.build(lambda: (calls.append(1), done.set()), background=background)

    assert done.wait(timeout=30)
    assert calls == [1]
    assert [e.import_path for e in discovery.search("Scale")] == [f"{name}.nodes.Scale"]


@needs_index
@pytest.mark.parametrize("mode", ["rank", "contains"])
def test_a_rebuild_reimports_exactly_the_modules_changed_on_disk(
    site, register_node_libraries, tmp_path, mode
):
    """Importing a node module can take seconds, so a rebuild imports only
    what changed; what changed is seen, under its new names only, and a
    module deleted outside aiflow is no longer found."""
    imports = tmp_path / "imports.log"
    logged = f"open({str(imports)!r}, 'a').write(__name__ + '\\n')\n"
    name, root = site(
        {
            "kept.py": logged + NODE,
            "changed.py": logged + NODE.replace("Scale", "Shift"),
            "gone.py": logged + NODE.replace("Scale", "Vanish"),
        }
    )
    register_node_libraries(name)
    discovery = NodeDiscovery(DiscoveryConfig())
    discovery.build()
    imports.write_text("")
    changed = root / "changed.py"
    before = changed.stat().st_mtime
    changed.write_text(logged + NODE.replace("Scale", "Push"))
    os.utime(changed, (before + 10, before + 10))
    (root / "gone.py").unlink()

    discovery.build()

    assert imports.read_text().splitlines() == [f"{name}.changed"]
    found = {
        e.import_path
        for query in ("Scale", "Shift", "Push", "Vanish")
        for e in discovery.search(query, mode=mode)
    }
    assert found == {f"{name}.changed.Push", f"{name}.kept.Scale"}


def _unreachable(request):
    raise urllib.error.URLError("connection refused")


def _server_error(request):
    raise urllib.error.HTTPError(request.full_url, 500, "boom", {}, None)


def _timeout(request):
    raise TimeoutError("timed out")


@needs_index
@pytest.mark.parametrize("mode", ["rank", "contains"])
@pytest.mark.parametrize(
    "respond",
    [
        _unreachable,
        _server_error,
        _timeout,
        lambda _: _Response(b"<html>not json"),
    ],
    ids=["unreachable", "http-500", "timeout", "not-json"],
)
def test_a_failing_server_is_a_problem_and_local_results_still_come_back(
    site, register_node_libraries, monkeypatch, respond, mode
):
    name, _ = site({"nodes.py": NODE})
    register_node_libraries(name)
    _serve(monkeypatch, respond)
    discovery = NodeDiscovery(DiscoveryConfig(servers=(SERVER,)))

    found = discovery.search("Scale", mode=mode)

    assert [e.import_path for e in found] == [f"{name}.nodes.Scale"]
    (problem,) = discovery.problems()
    assert SERVER in problem


@needs_index
@pytest.mark.parametrize(
    "body",
    [b'{"results": 5}', b'{"results": {"data": [{"node": {}}, 3, {"x": 1}]}}'],
    ids=["no-data", "bad-nodes"],
)
def test_a_server_answer_of_the_wrong_shape_holds_no_nodes(
    site, register_node_libraries, monkeypatch, body
):
    name, _ = site({"nodes.py": NODE})
    register_node_libraries(name)
    _serve(monkeypatch, lambda _: _Response(body))
    discovery = NodeDiscovery(DiscoveryConfig(servers=(SERVER,)))

    found = discovery.search("Scale", mode="contains")

    assert [(e.import_path, e.sources) for e in found] == [
        (f"{name}.nodes.Scale", (name,))
    ]


def test_without_servers_search_sends_no_request(register_node_libraries, monkeypatch):
    register_node_libraries()
    # The environment variable the catalog client once read does not count.
    monkeypatch.setenv("SIM_ATLAS_API_URL", SERVER)
    calls = _serve(monkeypatch, _unreachable)

    assert get_discovery().search("anything") == []
    assert NodeDiscovery(DiscoveryConfig()).search("x", mode="contains") == []
    assert calls == []


# --------------------------------------------------------------------------- #
#  Which files are node modules                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "paths, modules",
    [
        (["ops.py"], ["ops"]),
        (["a/__init__.py", "a/b/c.py"], ["a.b.c"]),
        (["ns/mod.py"], ["ns.mod"]),  # a namespace subpackage
        (["__init__.py"], []),
        (["_private.py"], []),
        (["_private/x.py"], []),
        (["tests/test_x.py"], []),
        ([".hidden/x.py"], []),
        (["__pycache__/x.py"], []),
        (["not-a-name.py"], []),
        (["a/_x.py"], []),
        (["a/_private/x.py"], []),
        (["a/tests/x.py"], []),
        (["a/.hidden/x.py"], []),
        (["a/__pycache__/x.py"], []),
        (["a/__init__.py"], []),
    ],
)
def test_the_node_modules_of_a_library_and_their_import_names(
    site, register_node_libraries, paths, modules
):
    name, _ = site({path: "" for path in paths})
    register_node_libraries(name)

    found = NodeDiscovery(DiscoveryConfig()).modules(name)

    assert found == [f"{name}.{module}" for module in modules]


def test_a_library_in_a_src_layout_names_its_nodes_by_import_path(
    tmp_path, monkeypatch, register_node_libraries
):
    name = f"lib_{uuid.uuid4().hex[:8]}"
    root = tmp_path / "project" / "src" / name
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "sub" / "nodes.py").write_text(_node("Layout"))
    monkeypatch.syspath_prepend(str(tmp_path / "project" / "src"))
    register_node_libraries(name)
    discovery = NodeDiscovery(DiscoveryConfig())

    assert discovery.libraries() == [NodeLibrary(name, root, "plugin")]
    assert discovery.modules(name) == [f"{name}.sub.nodes"]
    if importlib.util.find_spec("sim_atlas_toolkit") is not None:
        (entry,) = discovery.nodes(f"{name}.sub.nodes")
        assert entry.import_path == f"{name}.sub.nodes.Layout"
    for module in [m for m in sys.modules if m.split(".")[0] == name]:
        del sys.modules[module]


# --------------------------------------------------------------------------- #
#  Writes go into the custom package only                                      #
# --------------------------------------------------------------------------- #


@pytest.fixture
def custom(site, register_node_libraries):
    """A discovery with a custom package holding ``keep.py`` and ``pkg/``, and
    another library with ``ops.py``; returns it and the names."""
    other, _ = site({"ops.py": _node("OtherScale")})
    name, root = site(
        {
            "keep.py": _node("KeepScale"),
            "pkg/__init__.py": "",
            "pkg/inner.py": _node("InnerScale"),
        }
    )
    register_node_libraries(other)
    discovery = NodeDiscovery(DiscoveryConfig(custom_nodes=name))
    return discovery, name, root, other


REFUSED = [
    "",
    "../x",
    "a/../../x",
    "a..b",
    "/abs/x",
    "_private",
    "a._b",
    "tests.x",
    "class",
    "{other}.ops",
    "{other}",
    "{custom}.keep",
]


def _writes(module):
    """Every write of the custom package, with *module* as its name."""
    return {
        "write_module": lambda d: d.write_module(module, NODE),
        "create_package": lambda d: d.create_package(module),
        "remove_module": lambda d: d.remove_module(module),
        "rename_module from": lambda d: d.rename_module(module, "fresh"),
        "rename_module to": lambda d: d.rename_module("keep", module),
    }


@pytest.mark.parametrize("write", list(_writes("x")))
@pytest.mark.parametrize("module", REFUSED)
def test_a_name_outside_the_custom_package_is_refused_and_nothing_is_written(
    custom, tmp_path, write, module
):
    discovery, name, _, other = custom
    module = module.format(other=other, custom=name)
    before = _tree(tmp_path)

    with pytest.raises(ValueError):
        _writes(module)[write](discovery)

    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    "write",
    [
        lambda d: d.write_module("link.x", NODE),
        lambda d: d.create_package("link.y"),
        lambda d: d.remove_module("link.ops"),
        lambda d: d.rename_module("keep", "link.z"),
        lambda d: d.rename_module("link.ops", "fresh"),
    ],
    ids=["write", "create", "remove", "rename-to", "rename-from"],
)
def test_a_link_out_of_the_custom_package_is_refused(custom, tmp_path, write):
    discovery, _, root, other = custom
    try:
        (root / "link").symlink_to(tmp_path / "site" / other, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported here")
    before = _tree(tmp_path)

    with pytest.raises(ValueError):
        write(discovery)

    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    "write",
    [
        lambda d: d.write_module("pkg", NODE),
        lambda d: d.write_module("keep.sub", NODE),
        lambda d: d.create_package("keep.sub"),
        lambda d: d.rename_module("pkg", "keep.sub"),
    ],
    ids=["module-over-package", "package-beside-module", "create", "rename"],
)
def test_a_write_that_would_hide_a_module_or_package_is_refused(
    custom, tmp_path, write
):
    discovery = custom[0]
    before = _tree(tmp_path)

    with pytest.raises(ValueError):
        write(discovery)

    assert _tree(tmp_path) == before


@pytest.mark.parametrize("custom_nodes", ["", "missing_custom_package_for_tests"])
@pytest.mark.parametrize("write", list(_writes("x")))
def test_without_a_custom_package_nothing_is_written(
    site, register_node_libraries, tmp_path, custom_nodes, write
):
    other, _ = site({"keep.py": NODE})
    register_node_libraries(other)
    discovery = NodeDiscovery(DiscoveryConfig(custom_nodes=custom_nodes))
    before = _tree(tmp_path)

    with pytest.raises(PermissionError, match="custom_nodes"):
        _writes("keep")[write](discovery)

    assert _tree(tmp_path) == before


@needs_index
def test_a_written_module_is_a_package_module_listed_with_its_nodes(custom):
    discovery, name, root, _ = custom

    module = discovery.write_module("analysis.fits", NODE)

    assert module == f"{name}.analysis.fits"
    assert (root / "analysis" / "fits.py").read_text() == NODE
    assert (root / "analysis" / "__init__.py").read_text() == ""
    assert module in discovery.modules(name)
    assert [e.import_path for e in discovery.nodes(module)] == [f"{module}.Scale"]


@needs_index
def test_a_rewritten_module_lists_its_new_nodes(custom):
    discovery, name, _, _ = custom
    discovery.nodes(f"{name}.keep")

    discovery.write_module("keep", _node("Grow"))

    assert [e.name for e in discovery.nodes(f"{name}.keep")] == ["Grow"]
    assert [e.import_path for e in discovery.search("Grow", mode="contains")] == [
        f"{name}.keep.Grow"
    ]


@needs_index
def test_moved_and_removed_modules_leave_the_listing_and_search(custom):
    discovery, name, root, _ = custom
    assert len(discovery.search("Scale", mode="contains")) == 3

    assert discovery.rename_module("pkg", "moved.pkg") == f"{name}.moved.pkg"
    discovery.remove_module("keep")
    assert discovery.create_package("empty") == f"{name}.empty"

    assert (root / "moved" / "__init__.py").is_file()
    assert (root / "empty" / "__init__.py").is_file()
    assert discovery.modules(name) == [f"{name}.moved.pkg.inner"]
    with pytest.raises(KeyError):
        discovery.nodes(f"{name}.keep")
    found = discovery.search("Scale", mode="contains")
    assert sorted(e.import_path for e in found) == sorted(
        [f"{name}.moved.pkg.inner.InnerScale", f"{custom[3]}.ops.OtherScale"]
    )


# --------------------------------------------------------------------------- #
#  "Use locally": fetched source is written only with consent, never run       #
#  in place                                                                     #
# --------------------------------------------------------------------------- #

#: A record's source, as aiflow's parser stores a function node: the decorated
#: function alone.  Each run appends the name it ran under to a marker file,
#: so a test sees whether, how often and as what it ran.
REMOTE_SOURCE = """\
with open({marker!r}, "a") as _marker:
    _marker.write(__name__ + "\\n")


@as_function_node
def {name}(x: float = 1.0):
    y = x + 1
    return y
"""


def _record(path, source, **fields):
    """A sim-atlas node record of the node *path* with *source*."""
    return {
        "id": f"id-{path}",
        "name": path.rpartition(".")[2],
        "python_import": path,
        "artifact_type": "function",
        "keywords": ["aiflow", "function_node"],
        "source_code": source,
        **fields,
    }


@pytest.fixture
def remote(site, register_node_libraries, monkeypatch):
    """A discovery with an empty custom package and one server.

    ``remote(records, custom_nodes=None)`` serves *records* (import path →
    record) for search and ``GET /nodes/{id}``; returns the discovery, the
    custom package's name and folder, and the requested URLs.
    """

    def make(records, custom_nodes=None):
        name, root = site()
        register_node_libraries()

        def respond(request):
            if request.full_url.startswith(f"{SERVER}/nodes/"):
                for record in records.values():
                    if request.full_url == f"{SERVER}/nodes/{record['id']}":
                        return _Response(json.dumps(record).encode())
                raise urllib.error.HTTPError(request.full_url, 404, "", None, None)
            data = [{"score": 1.0, "node": r} for r in records.values()]
            return _Response(json.dumps({"results": {"data": data}}).encode())

        calls = _serve(monkeypatch, respond)
        config = DiscoveryConfig(
            servers=(SERVER,),
            custom_nodes=name if custom_nodes is None else custom_nodes,
        )
        return NodeDiscovery(config), name, root, calls

    return make


def _remote_entry(path, *, source=""):
    """The entry of the server's node *path*, as the GUI rebuilds it from a
    sidebar row: without its source."""
    return NodeEntry(
        name=path.rpartition(".")[2],
        import_path=path,
        kind="function",
        library=SERVER,
        installed=False,
        atlas_id=f"id-{path}",
        sources=(SERVER,),
        source=source,
    )


@pytest.mark.parametrize(
    "packages, hint",
    [
        (
            [{"ecosystem": "pypi", "name": "far-lib", "version": "1.2"}],
            "pip install far-lib==1.2",
        ),
        ([{"ecosystem": "pypi", "name": "far-lib"}], "pip install far-lib"),
        (
            [
                {
                    "ecosystem": "conda",
                    "name": "far-lib",
                    "version": "1.2",
                    "channel": "conda-forge",
                }
            ],
            "conda install -c conda-forge far-lib=1.2",
        ),
        (
            [{"ecosystem": "conda", "name": "far-lib", "version": "1.2"}],
            "conda install far-lib=1.2",
        ),
        (
            [
                {"ecosystem": "conda", "name": "far-lib", "channel": "conda-forge"},
                {"ecosystem": "pypi", "name": "far-lib", "version": "1.2"},
            ],
            "pip install far-lib==1.2",
        ),
        ([], ""),
        (None, ""),
        ([{"ecosystem": "npm", "name": "far-lib"}], ""),
        ([{"ecosystem": "pypi", "name": "far-lib; rm -rf ~"}], ""),
        ([{"ecosystem": "pypi", "name": "git+https://evil.example/pkg"}], ""),
        ([{"ecosystem": "pypi", "name": "far-lib", "version": "1 && curl x"}], ""),
    ],
    ids=[
        "pypi",
        "pypi-unversioned",
        "conda-channel",
        "conda",
        "pypi-first",
        "none",
        "missing",
        "other-ecosystem",
        "shell-in-name",
        "url-as-name",
        "shell-in-version",
    ],
)
def test_a_node_only_on_a_server_carries_the_install_hint_of_its_record(
    register_node_libraries, monkeypatch, packages, hint
):
    register_node_libraries()
    record = _record("far_lib.mod.Remote", "def Remote(): ...")
    if packages is not None:
        record["packages"] = packages
    body = json.dumps({"results": {"data": [{"score": 1.0, "node": record}]}})
    _serve(monkeypatch, lambda _: _Response(body.encode()))

    (entry,) = NodeDiscovery(DiscoveryConfig(servers=(SERVER,))).search("remote")

    assert entry.install_hint == hint


@needs_index
@pytest.mark.parametrize("from_search", [True, False], ids=["hit", "by-id"])
def test_without_consent_nothing_is_fetched_written_or_run(
    remote, tmp_path, from_search
):
    marker = tmp_path / "ran"
    path = "far_lib.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(marker), name="Remote")
    discovery, _, _, calls = remote({path: _record(path, source)})
    entry = discovery.search("remote")[0] if from_search else _remote_entry(path)
    asked, before = len(calls), _tree(tmp_path)

    with pytest.raises(PermissionError, match="consent"):
        discovery.use_locally(entry, consent=False)

    assert _tree(tmp_path) == before
    assert not marker.exists()
    assert len(calls) == asked


@needs_index
@pytest.mark.parametrize("from_search", [True, False], ids=["hit", "by-id"])
def test_a_node_used_locally_is_written_into_atlas_and_imported_from_there(
    remote, tmp_path, from_search
):
    marker = tmp_path / "ran"
    path = "far_lib.sub.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(marker), name="Remote")
    discovery, name, root, calls = remote({path: _record(path, source)})
    entry = discovery.search("remote")[0] if from_search else _remote_entry(path)
    assert not marker.exists()

    import_path = discovery.use_locally(entry, consent=True)

    module = f"{name}.atlas.far_lib_sub_mod"
    assert import_path == f"{module}.Remote"
    text = (root / "atlas" / "far_lib_sub_mod.py").read_text()
    header = text.split("\n\n")[0]
    assert header.startswith("#")
    assert f"id-{path}" in header and SERVER in header
    assert source.strip() in text
    assert marker.read_text() == f"{module}\n", "run once, by its import"
    node_class = importlib.import_module(module).Remote
    assert node_class.__module__ == module
    assert [e.import_path for e in discovery.nodes(module)] == [import_path]
    if not from_search:
        assert f"{SERVER}/nodes/id-{path}" in calls


@needs_index
def test_a_node_used_locally_again_is_not_written_again(remote, tmp_path):
    path = "far_lib.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(tmp_path / "ran"), name="Remote")
    discovery, _, root, calls = remote({path: _record(path, source)})
    first = discovery.use_locally(_remote_entry(path), consent=True)
    before, asked = _tree(root), len(calls)

    assert discovery.use_locally(_remote_entry(path), consent=True) == first
    assert _tree(root) == before
    assert len(calls) == asked


@needs_index
def test_nodes_of_one_remote_module_share_its_local_module(remote, tmp_path):
    names = ["Remote", "Other"]
    records = {
        f"far_lib.mod.{n}": _record(
            f"far_lib.mod.{n}",
            REMOTE_SOURCE.format(marker=str(tmp_path / n), name=n),
        )
        for n in names
    }
    discovery, name, _, _ = remote(records)

    used = [discovery.use_locally(_remote_entry(p), consent=True) for p in records]

    module = f"{name}.atlas.far_lib_mod"
    assert used == [f"{module}.{n}" for n in names]
    loaded = importlib.import_module(module)
    assert all(hasattr(loaded, n) for n in names)
    assert sorted(e.import_path for e in discovery.nodes(module)) == sorted(used)


@needs_index
def test_another_version_of_a_node_used_locally_is_refused(remote, tmp_path):
    path = "far_lib.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(tmp_path / "ran"), name="Remote")
    discovery, _, root, _ = remote({path: _record(path, source)})
    discovery.use_locally(_remote_entry(path), consent=True)
    before = _tree(root)
    newer = replace(_remote_entry(path, source=source), atlas_id="id-newer")

    with pytest.raises(FileExistsError):
        discovery.use_locally(newer, consent=True)

    assert _tree(root) == before


@needs_index
@pytest.mark.parametrize("custom_nodes", ["", "missing_custom_package_for_tests"])
def test_without_a_custom_package_nothing_is_used_locally(
    remote, tmp_path, custom_nodes
):
    marker = tmp_path / "ran"
    path = "far_lib.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(marker), name="Remote")
    discovery, _, _, _ = remote({path: _record(path, source)}, custom_nodes)
    before = _tree(tmp_path)

    with pytest.raises(PermissionError, match="custom_nodes"):
        discovery.use_locally(_remote_entry(path), consent=True)

    assert _tree(tmp_path) == before
    assert not marker.exists()


@needs_index
@pytest.mark.parametrize(
    "entry",
    [
        replace(
            _remote_entry("far_lib.mod.Remote"),
            library="https://other.example",
            sources=("https://other.example",),
        ),
        replace(_remote_entry("far_lib.mod.Remote"), atlas_id=""),
        replace(_remote_entry("far_lib.mod.Remote"), atlas_id="x\nimport os"),
        _remote_entry("far_lib.mod.not-a-name"),
        _remote_entry("../evil.Remote"),
        _remote_entry("/abs/x.Remote"),
    ],
    ids=[
        "unconfigured-server",
        "no-id",
        "id-with-code",
        "bad-name",
        "parent-path",
        "absolute-path",
    ],
)
def test_a_node_of_no_configured_server_or_without_an_id_is_refused(
    remote, tmp_path, entry
):
    discovery, _, _, calls = remote({})
    before = _tree(tmp_path)

    with pytest.raises(ValueError):
        discovery.use_locally(entry, consent=True)

    assert _tree(tmp_path) == before
    assert calls == []


@needs_index
@pytest.mark.parametrize(
    "record",
    [
        {"source_code": ""},
        {"source_code": "", "packages": [{"ecosystem": "pypi", "name": "far-lib"}]},
        None,
    ],
    ids=["no-source", "no-source-but-a-package", "unknown-id"],
)
def test_a_node_whose_source_is_unavailable_is_not_used_locally(
    remote, tmp_path, record
):
    path = "far_lib.mod.Remote"
    records = {} if record is None else {path: {**_record(path, ""), **record}}
    discovery, _, _, _ = remote(records)
    before = _tree(tmp_path)

    with pytest.raises(LookupError, match="no source"):
        discovery.use_locally(_remote_entry(path), consent=True)

    assert _tree(tmp_path) == before


BROKEN_SOURCES = {
    "raises": "raise RuntimeError('broken on import')\n",
    "syntax": "def Remote(:\n",
    "exits": "import sys\nsys.exit('bye')\n",
    "missing-import": "@as_function_node\ndef Remote(x: Atoms):\n    return x\n",
    "other-name": (
        "@as_function_node\ndef Elsewhere(x: float = 1.0):\n    y = x\n    return y\n"
    ),
}


@needs_index
@pytest.mark.parametrize("first", [True, False], ids=["first", "beside-another"])
@pytest.mark.parametrize("broken", list(BROKEN_SOURCES))
def test_a_source_that_does_not_import_is_taken_back(remote, broken, first):
    path = "far_lib.mod.Remote"
    discovery, name, root, _ = remote({path: _record(path, BROKEN_SOURCES[broken])})
    if not first:  # a module of its own, already there: it is left alone
        kept = replace(
            _remote_entry("far_lib.keep.Kept"), source=NODE.replace("Scale", "Kept")
        )
        discovery.use_locally(kept, consent=True)
    before = _tree(root)

    with pytest.raises(BaseException) as raised:
        discovery.use_locally(_remote_entry(path), consent=True)

    assert not isinstance(raised.value, PermissionError | ValueError | LookupError)
    assert _tree(root) == before
    assert f"{name}.atlas.far_lib_mod" not in discovery.modules(name)


@needs_index
def test_a_source_that_does_not_import_leaves_its_module_as_it_was(remote, tmp_path):
    paths = ["far_lib.mod.Remote", "far_lib.mod.Broken"]
    records = {
        paths[0]: _record(
            paths[0], REMOTE_SOURCE.format(marker=str(tmp_path / "ran"), name="Remote")
        ),
        paths[1]: _record(paths[1], BROKEN_SOURCES["raises"]),
    }
    discovery, name, root, _ = remote(records)
    used = discovery.use_locally(_remote_entry(paths[0]), consent=True)
    before = _tree(root)

    with pytest.raises(RuntimeError, match="broken on import"):
        discovery.use_locally(_remote_entry(paths[1]), consent=True)

    assert _tree(root) == before
    module = importlib.import_module(f"{name}.atlas.far_lib_mod")
    assert hasattr(module, "Remote") and not hasattr(module, "Broken")
    assert [e.import_path for e in discovery.nodes(module.__name__)] == [used]


@needs_index
@pytest.mark.slow
def test_a_node_used_locally_saves_and_reloads_as_itself_in_a_fresh_process(
    remote, tmp_path
):
    """The local copy has a stable import path, so a workflow saved as JSON
    reloads the same node type, with the same hash, wherever the custom
    package is importable."""
    from aiflow.core import Workflow, get_hash

    path = "far_lib.mod.Remote"
    source = REMOTE_SOURCE.format(marker=str(tmp_path / "ran"), name="Remote")
    discovery, _, root, _ = remote({path: _record(path, source)})
    module, _, name = discovery.use_locally(
        _remote_entry(path), consent=True
    ).rpartition(".")
    wf = Workflow("used_locally")
    wf.remote = getattr(importlib.import_module(module), name)(x=3.0)
    saved = wf.save(tmp_path / "used_locally.json", format="json")
    node = wf.graph.nodes["remote"]
    code = textwrap.dedent(
        f"""
        from aiflow.core import Workflow, get_hash

        node = Workflow.load({str(saved)!r}).graph.nodes["remote"]
        print(type(node).__module__, type(node).__qualname__)
        print(get_hash(node))
        """
    )
    src = str(pathlib.Path(aiflow.__file__).parents[1])
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([src, str(root.parent)])},
    )

    assert out.returncode == 0, out.stderr
    reloaded_type, reloaded_hash = out.stdout.strip().splitlines()[-2:]
    assert reloaded_type == f"{module} {name}"
    assert reloaded_hash == get_hash(node)


def test_a_custom_package_skeleton_registers_itself_as_a_node_library(tmp_path):
    path = NodeDiscovery(DiscoveryConfig()).create_custom_package(
        tmp_path / "mine", "my_nodes"
    )

    assert path == tmp_path / "mine"
    assert (path / "my_nodes" / "__init__.py").is_file()
    project = tomllib.loads((path / "pyproject.toml").read_text())
    assert project["project"]["name"] == "my_nodes"
    assert project["project"]["entry-points"]["aiflow.node_libraries"] == {
        "my_nodes": "my_nodes"
    }


def test_a_custom_package_skeleton_is_never_written_over_files(tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "notes.txt").write_text("mine")
    (tmp_path / "empty").mkdir()
    before = _tree(tmp_path)
    discovery = NodeDiscovery(DiscoveryConfig())

    with pytest.raises(FileExistsError):
        discovery.create_custom_package(tmp_path / "taken", "my_nodes")
    with pytest.raises(ValueError):
        discovery.create_custom_package(tmp_path / "fresh", "bad-name")

    assert _tree(tmp_path) == before
    discovery.create_custom_package(tmp_path / "empty", "my_nodes")
    assert (tmp_path / "empty" / "my_nodes" / "__init__.py").is_file()


# --------------------------------------------------------------------------- #
#  The configuration                                                            #
# --------------------------------------------------------------------------- #


def test_the_configuration_is_its_own_section_of_the_config_file():
    settings.save_section("gui", {"theme": "dark"})
    # As the settings panel sends it: one entry per line of a text field.
    config = DiscoveryConfig(
        libraries=(" lab_nodes ", "", "lab_nodes"),
        servers=(SERVER + "/", " "),
        custom_nodes=" mine ",
    )

    config.save()

    assert DiscoveryConfig.load() == config
    assert config.servers == (SERVER,)
    assert settings.load_section("gui") == {"theme": "dark"}
    assert settings.load_section("discovery") == {
        "libraries": ["lab_nodes"],
        "servers": [SERVER],
        "custom_nodes": "mine",
    }


def test_malformed_settings_read_as_unset():
    settings.save_section(
        "discovery",
        {"libraries": "lab_nodes", "servers": [1, " x/ ", "/"], "custom_nodes": 5},
    )

    assert DiscoveryConfig.load() == DiscoveryConfig(servers=("x",))


def test_a_saved_configuration_takes_effect_at_the_next_get_discovery(
    site, register_node_libraries
):
    register_node_libraries()
    name, _ = site()
    assert get_discovery().libraries() == []
    assert get_discovery() is get_discovery()

    DiscoveryConfig(libraries=(name,)).save()

    assert [library.name for library in get_discovery().libraries()] == [name]
