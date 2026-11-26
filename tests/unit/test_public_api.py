"""aiflow's public API: the names each public package lists in ``__all__``.

Only these packages are public; every deeper module (``aiflow.core.node``,
``aiflow.core.sweep``, ``aiflow.core.remote_cache``, ``aiflow.gui``, …) is
private, whatever its names look like.  Node libraries and ``evals/`` import
only from here.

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
        "Branch",
        "DictOf",
        "Equal",
        "FluxClusterExecutor",
        "ForkExecutor",
        "GetAttribute",
        "GetItem",
        "Greater",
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
        "ThreadPoolExecutor",
        "Value",
        "WhileLoop",
        "WriteJSON",
        "WriteText",
        "Zip",
    ),
    "aiflow.database": (
        "PostgreSQLInstanceDatabase",
        "STATUS_INCOMPLETE",
        "STATUS_PENDING",
        "STATUS_SUBMITTED",
        "check_db_info",
        "get_hash",
        "load_pyiron_db",
        "read_db_table",
        "restore_node_from_database",
        "restore_node_outputs",
        "store_node_in_database",
        "store_node_outputs",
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
        "ENTRY_POINT_GROUP",
        "NodeLibrary",
        "registered_libraries",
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


@pytest.mark.parametrize(
    "name", ["get_hash", "restore_node_outputs", "store_node_outputs"]
)
def test_database_reexports_cores_hash_and_output_files_not_a_copy(name):
    """A node has one hash: ``aiflow.database`` hands out core's functions
    until Stage 8 (#170) removes the names, so its cache keys cannot drift."""
    import aiflow.database
    from aiflow.core import identity
    from aiflow.core.storage import outputs

    core = identity if name == "get_hash" else outputs
    assert getattr(aiflow.database, name) is getattr(core, name)
