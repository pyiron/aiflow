"""A package imports only itself and the packages below it; so do its tests.

:data:`LAYERS` is the one statement of the layering: ``aiflow.core`` is the
bottom layer, ``aiflow.database`` and ``aiflow.ai`` build on core only, and
``aiflow.gui`` on all three.  The same table applies to the tests of each
package: a core test that reaches into the GUI tests the GUI, and passes or
skips depending on what else is installed.  A rule that spans packages is
tested directly in ``tests/unit``, whose top-level modules are not checked.

The test helpers in ``tests/unit/fixtures`` and the contract suites in
``tests/unit/contracts`` belong to core unless a module says otherwise with a
module-level ``LAYER = "<package>"``; importing one counts as importing its
layer.

Every import counts, at any depth, including one inside a function that only
some code path runs.  The rule is checked by reading the source, so it also
holds for a module whose optional dependencies are not installed;
``tests/unit/ai/test_package_dependencies.py`` and
``tests/unit/core/stdlib/test_stdlib_dependencies.py`` check what importing a
package actually loads.
"""

import ast
import pathlib

UNIT = pathlib.Path(__file__).parent
REPO = UNIT.parents[1]
SRC = REPO / "src" / "aiflow"

#: Each package, and the packages below it that it may import.
LAYERS = {
    "core": (),
    "database": ("core",),
    "ai": ("core",),
    "gui": ("core", "database", "ai"),
}

#: The functions that import the module whose name they are given.
DYNAMIC_IMPORTS = ("importorskip", "import_module", "__import__")

#: The test helpers importable as top-level packages, see the module docstring.
SHARED_TEST_PACKAGES = ("fixtures", "contracts")

#: Today's violations, by the stage issue that removes them (plan #187).  An
#: entry is ``(path relative to the repository, imported name)``.  The list may
#: only shrink: an entry that no longer occurs fails
#: :func:`test_the_allowlist_holds_only_violations_that_still_occur`.
ALLOWED = {
    # The core API for sibling packages.
    "#189": {
        (
            "src/aiflow/database/instance_database/node.py",
            "aiflow.core.identity._format_hash_diff",
        ),
        (
            "src/aiflow/gui/flow_widget.py",
            "aiflow.core.graph_utils._find_node_and_graph",
        ),
    },
    #
    # The result-store contract suite.
    "#190": {
        (
            "tests/unit/core/stdlib/test_stdlib_iter_storage.py",
            "fixtures.memory_db.MemoryDB",
        ),
        ("tests/unit/core/test_non_modal.py", "aiflow.database"),
        ("tests/unit/core/test_non_modal.py", "fixtures.memory_db.MemoryDB"),
        ("tests/unit/core/test_queue_failure.py", "aiflow.database"),
        ("tests/unit/core/test_queue_failure.py", "fixtures.memory_db.MemoryDB"),
        ("tests/unit/core/test_queue_watchdog.py", "aiflow.database"),
        ("tests/unit/core/test_queue_watchdog.py", "fixtures.memory_db.MemoryDB"),
        ("tests/unit/core/test_remote_recovery.py", "aiflow.database"),
        ("tests/unit/core/test_remote_recovery.py", "fixtures.memory_db.MemoryDB"),
        (
            "tests/unit/core/test_remote_recovery.py",
            "aiflow.database.instance_database.node.store_node_in_database",
        ),
        (
            "tests/unit/core/test_result_store.py",
            "aiflow.database.PostgreSQLInstanceDatabase",
        ),
        ("tests/unit/core/test_storage_failures.py", "fixtures.memory_db.MemoryDB"),
        (
            "tests/unit/core/test_storage_flag_persistence.py",
            "aiflow.database.PostgreSQLInstanceDatabase",
        ),
        (
            "tests/unit/core/test_storage_path_default.py",
            "aiflow.database.PostgreSQLInstanceDatabase",
        ),
        (
            "tests/unit/core/test_trim_to_needed.py",
            "aiflow.database.PostgreSQLInstanceDatabase",
        ),
    },
    #
    # The assistant on its own host.
    "#192": {
        ("tests/unit/ai/conftest.py", "aiflow.gui.flow_widget.PyironFlowWidget"),
        (
            "tests/unit/ai/test_graph_tools.py",
            "aiflow.gui.flow_widget.PyironFlowWidget",
        ),
        ("tests/unit/ai/test_graph_tools.py", "aiflow.gui.reactflow.ReactFlowWidget"),
        (
            "tests/unit/ai/test_tool_bridge.py",
            "aiflow.gui.flow_widget.PyironFlowWidget",
        ),
        ("tests/unit/ai/test_tool_bridge.py", "aiflow.gui.reactflow.ReactFlowWidget"),
    },
}


def _parse(path: pathlib.Path) -> ast.Module:
    """*path*'s syntax tree; empty for a file that is deliberately not valid
    Python (test data such as ``fixtures/bench_workflows/bad_syntax.py``)."""
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        if SRC in path.parents:
            raise
        return ast.Module(body=[], type_ignores=[])


def _declared_layer(path: pathlib.Path) -> str | None:
    """The ``LAYER = "<package>"`` a module assigns at module level, if any."""
    for node in _parse(path).body:
        if (
            isinstance(node, ast.Assign)
            and [getattr(t, "id", None) for t in node.targets] == ["LAYER"]
            and isinstance(node.value, ast.Constant)
        ):
            layer = node.value.value
            assert layer in LAYERS, f"{path}: LAYER = {layer!r} is not in LAYERS"
            return layer
    return None


def _modules():
    """Every checked module: ``(path, its layer, its dotted package)``.

    The dotted package resolves relative imports.
    """

    def dotted(path, root, *prefix):
        return ".".join((*prefix, *path.parent.relative_to(root).parts))

    for package in LAYERS:
        for path in sorted((SRC / package).rglob("*.py")):
            yield path, package, dotted(path, SRC, "aiflow")
        for path in sorted((UNIT / package).rglob("*.py")):
            yield path, package, dotted(path, UNIT, "tests", "unit")
    for shared in SHARED_TEST_PACKAGES:
        for path in sorted((UNIT / shared).rglob("*.py")):
            layer = _declared_layer(path) or "core"
            yield path, layer, dotted(path, UNIT, "tests", "unit")


def _imported_names(path: pathlib.Path, package: str) -> set[str]:
    """One absolute name per name *path* imports, at any depth.

    ``import a.b`` gives ``a.b``; ``from a import b`` gives ``a.b``; relative
    imports are resolved against *package*, the dotted package of *path*.  A
    module named by a string literal to :data:`DYNAMIC_IMPORTS`
    (``pytest.importorskip("aiflow.database")``) is imported too.
    """
    names = set()
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module
            names.update(f"{module}.{alias.name}" for alias in node.names)
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            in DYNAMIC_IMPORTS
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.add(node.args[0].value)
    return names


def _shared_module(name: str) -> pathlib.Path | None:
    """The file of a ``fixtures``/``contracts`` module *name* imports, if any."""
    for prefix in ("tests.unit.", "tests.", ""):
        if name.startswith(prefix):
            parts = name[len(prefix) :].split(".")
            if parts[0] in SHARED_TEST_PACKAGES:
                break
    else:
        return None
    # ``from fixtures.nodes import Add`` names ``fixtures.nodes.Add``: the
    # longest prefix that is a module or a package is what is imported.
    for end in range(len(parts), 1, -1):
        module = UNIT.joinpath(*parts[:end])
        for path in (module.with_suffix(".py"), module / "__init__.py"):
            if path.is_file():
                return path
    return None


def _layer_of(name: str) -> str | None:
    """The package an imported *name* belongs to; ``None`` when it is none of
    them (the standard library, a third-party package, a sibling test)."""
    parts = name.split(".")
    if parts[0] == "aiflow" and len(parts) > 1 and parts[1] in LAYERS:
        return parts[1]
    # Another package's tests: ``from tests.unit.gui.conftest import …``.
    for prefix in (["tests", "unit"], ["tests"]):
        rest = parts[len(prefix) :]
        if parts[: len(prefix)] == prefix and rest and rest[0] in LAYERS:
            return rest[0]
    shared = _shared_module(name)
    if shared is not None:
        return _declared_layer(shared) or "core"
    return None


def _is_private(name: str) -> bool:
    """Whether *name* reaches a ``_name`` below ``aiflow``: the imported name
    itself or a module on its path (dunders such as ``__init__`` excepted)."""
    return any(
        part.startswith("_") and not part.startswith("__")
        for part in name.split(".")[2:]
    )


def _violations():
    """``(path, name, rule)`` for every import that breaks the layering."""
    for path, layer, package in _modules():
        where = path.relative_to(REPO).as_posix()
        for name in _imported_names(path, package):
            target = _layer_of(name)
            if target is None or target == layer:
                continue
            if target not in LAYERS[layer]:
                yield where, name, f"{layer} must not import {target}"
            elif name.startswith("aiflow.") and _is_private(name):
                yield where, name, f"private name of aiflow.{target}"


def _allowed() -> set[tuple[str, str]]:
    return set().union(*ALLOWED.values())


def test_the_check_reads_the_source_and_the_tests_of_every_package():
    """Without this, a path that no longer points at the tree would make the
    checks below pass by finding nothing to check."""
    modules = [path for path, _, _ in _modules()]
    checked = {(SRC in path.parents, layer) for path, layer, _ in _modules()}
    assert checked >= {(where, layer) for where in (True, False) for layer in LAYERS}
    assert any(UNIT / "fixtures" in path.parents for path in modules)


def test_a_package_and_its_tests_import_only_the_packages_below_it():
    found = sorted(
        (where, name, rule)
        for where, name, rule in _violations()
        if "must not import" in rule and (where, name) not in _allowed()
    )
    assert found == []


def test_no_package_imports_a_private_name_of_another_package():
    found = sorted(
        (where, name)
        for where, name, rule in _violations()
        if rule.startswith("private") and (where, name) not in _allowed()
    )
    assert found == []


def test_the_allowlist_holds_only_violations_that_still_occur():
    occurring = {(where, name) for where, name, _ in _violations()}
    assert sorted(_allowed() - occurring) == []
