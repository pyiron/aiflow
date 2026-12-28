"""aiflow's public API: the names each public package lists in ``__all__``.

Only these packages are public; every deeper module (``aiflow.core.node``,
``aiflow.core.sweep``, ``aiflow.core.remote_cache``, ``aiflow.gui``, …) is
private, whatever its names look like, except for the members in
:data:`CORE_API_FOR_SIBLINGS`.  Node libraries and ``evals/`` import only from
here.

The lists below pin the public API.  Removing or renaming a listed name breaks
consumers, so it takes a deliberate edit of this file **and** an entry under
"Changed (breaking)" in ``CHANGELOG.md``.  Adding a name is an edit here and an
entry under "Added".
"""

import importlib

import pytest

PUBLIC_API = {
    "aiflow.core": (
        "ChangeRecord",
        "CheckpointStore",
        "DataArray",
        "Edge",
        "EmptyArrayField",
        "FileStore",
        "ForkExecutor",
        "FunctionNode",
        "Graph",
        "GraphCancelled",
        "GroupNode",
        "Hit",
        "MigrationReport",
        "Node",
        "NodeStatus",
        "NodeSubmitted",
        "NotData",
        "Port",
        "PortList",
        "QueueJobDied",
        "QueueJobFailed",
        "ResultStore",
        "RunInfo",
        "Workflow",
        "as_function_node",
        "as_inp_dataclass_node",
        "as_macro_node",
        "as_out_dataclass_node",
        "attach_stopper",
        "current_cancel",
        "format_job_report",
        "get_hash",
        "get_node_from_path",
        "group_node",
        "is_cancelled",
        "is_non_modal",
        "job_report",
        "mark_non_modal",
        "rename_node_type",
        "rename_port",
        "run_external",
        "run_sweep",
        "set_reserved_port",
        "sweep_records",
        "watch_queue",
    ),
    "aiflow.core.stdlib": (
        "And",
        "Append",
        "AskNumber",
        "AskText",
        "Branch",
        "Checkbox",
        "ChooseFrom",
        "ComboBox",
        "Confirm",
        "DictOf",
        "Equal",
        "FloatSlider",
        "FluxClusterExecutor",
        "ForkExecutor",
        "GetAttribute",
        "GetItem",
        "Greater",
        "IntSlider",
        "Len",
        "Less",
        "Linspace",
        "ListOf",
        "ListOfBooleans",
        "ListOfFloats",
        "ListOfIntegers",
        "ListOfStrings",
        "Map",
        "Not",
        "Or",
        "Prepend",
        "Print",
        "ProcessPoolExecutor",
        "Product",
        "Range",
        "ReadJSON",
        "ReadText",
        "Reduce",
        "SingleNodeExecutor",
        "SlurmAdvancedSettings",
        "SlurmExecutor",
        "Sweep",
        "TextInput",
        "ThreadPoolExecutor",
        "Value",
        "WhileLoop",
        "WriteJSON",
        "WriteText",
        "Zip",
    ),
    "aiflow.database": (
        "PostgreSQLInstanceDatabase",
        "check_db_info",
        "load_pyiron_db",
        "read_db_table",
        "restore_node_from_database",
    ),
    "aiflow.database.nodes": (
        "CreateDB",
        "DeleteDB",
        "DeleteNode",
        "FilterTable",
        "GetDownstreamNodes",
        "GetHash",
        "GetHashesByUpstreamQualname",
        "GetIdFromHash",
        "GetNode",
        "GetStoredOutput",
        "GetUpstreamGraph",
        "ShowOutstandingSubmissions",
        "ShowTable",
        "ShowVariedInputs",
    ),
    "aiflow.ai": (
        "AssistantHost",
        "AssistantSession",
        "WorkflowHost",
    ),
}


@pytest.mark.parametrize("package", PUBLIC_API)
def test_public_package_lists_exactly_the_pinned_names_and_each_resolves(package):
    module = importlib.import_module(package)
    assert sorted(module.__all__) == sorted(PUBLIC_API[package])
    unresolved = [
        name
        for name in module.__all__
        if not hasattr(module, name) or name not in dir(module)
    ]
    assert unresolved == []


def _resolve(owner):
    """``"package"`` or ``"package:Class"``."""
    module, _, cls = owner.partition(":")
    found = importlib.import_module(module)
    return getattr(found, cls) if cls else found


#: What aiflow's other packages (database, gui, ai) use of core beyond
#: :data:`PUBLIC_API`: members of its classes, and two functions of deeper
#: modules.  Renaming one breaks a sibling package, so they are pinned too;
#: anything else of core that starts with ``_`` is core's own.
CORE_API_FOR_SIBLINGS = {
    "aiflow.core:Node": ("run_info", "source", "module_path", "copy"),
    "aiflow.core:Port": ("has_explicit_default", "restore"),
    "aiflow.core:Graph": ("store",),
    "aiflow.core:Workflow": ("graph",),
    "aiflow.core.graph_utils": ("find_node",),
    "aiflow.core.identity": ("format_hash_diff",),
}


@pytest.mark.parametrize(
    "owner, name",
    [(owner, name) for owner, names in CORE_API_FOR_SIBLINGS.items() for name in names],
)
def test_core_offers_its_sibling_packages_the_pinned_members(owner, name):
    assert hasattr(_resolve(owner), name)


#: Names removed from the public API, by where they were: none may come back
#: as an alias.  ``get_hash`` is ``aiflow.core``'s; storing and restoring go
#: through a ``ResultStore``.  The private names core's sibling packages used
#: before :data:`CORE_API_FOR_SIBLINGS` are gone too, so none can be reached
#: for again.
REMOVED = {
    "aiflow.database": (
        "STATUS_INCOMPLETE",
        "STATUS_PENDING",
        "STATUS_SUBMITTED",
        "get_hash",
        "restore_node_outputs",
        "store_node_in_database",
        "store_node_outputs",
    ),
    "aiflow.core:Workflow": ("db", "storage_path"),
    "aiflow.core:Node": ("_start_time", "_execution_time", "_user", "_hash_parent"),
    "aiflow.core.graph_utils": ("_find_node_and_graph",),
    "aiflow.core.identity": ("_format_hash_diff",),
}


@pytest.mark.parametrize(
    "owner, name", [(owner, name) for owner, names in REMOVED.items() for name in names]
)
def test_removed_names_are_gone(owner, name):
    assert not hasattr(_resolve(owner), name)


def _calls():
    from aiflow.core import Graph, Workflow

    from .fixtures.nodes import Add

    return {
        "Workflow()": lambda **kw: Workflow("w", **kw),
        "Workflow.run()": lambda **kw: Workflow("w").run(**kw),
        "Graph()": lambda **kw: Graph("g", **kw),
        "Graph.run()": lambda **kw: Graph("g").run(**kw),
        "Node.run()": lambda **kw: Add().run(**kw),
    }


@pytest.mark.parametrize(
    "keyword", ["db", "storage_path", "store_path", "global_store", "verbose"]
)
@pytest.mark.parametrize(
    "call", ["Workflow()", "Workflow.run()", "Graph()", "Graph.run()", "Node.run()"]
)
def test_the_old_storage_keywords_are_refused(call, keyword):
    """``store=`` and ``store_all=`` replace them; none is silently ignored."""
    with pytest.raises(TypeError, match=keyword):
        _calls()[call](**{keyword: None})
