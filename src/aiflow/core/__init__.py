from .cancellation import (
    ForkExecutor,
    attach_stopper,
    current_cancel,
    is_cancelled,
    run_external,
)
from .edge import Edge
from .graph import Graph, GraphCancelled
from .groups import group_node
from .identity import get_hash

# from .gui import ShowGUI, PyironFlow
from .migration import ChangeRecord, MigrationReport, rename_node_type, rename_port
from .node import (
    FunctionNode,
    GroupNode,
    Node,
    NodeStatus,
    NotData,
    Port,
    RunInfo,
    as_function_node,
    as_inp_dataclass_node,
    as_macro_node,
    as_out_dataclass_node,
    get_node_from_path,
    set_reserved_port,
)
from .ports import PortList
from .remote_cache import (
    NodeSubmitted,
    QueueJobDied,
    QueueJobFailed,
    format_job_report,
    is_non_modal,
    job_report,
    mark_non_modal,
    watch_queue,
)
from .result_store import CheckpointStore, FileStore, Hit, ResultStore
from .sweep import run_sweep, sweep_records
from .workflow import Workflow


def __getattr__(name):
    # data_fields imports numpy, which `import aiflow.core` must not load
    # (tests/unit/core/stdlib/test_stdlib_dependencies.py); load it on first use.
    if name in ("DataArray", "EmptyArrayField"):
        from . import data_fields

        return getattr(data_fields, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ForkExecutor",
    "attach_stopper",
    "current_cancel",
    "is_cancelled",
    "run_external",
    "DataArray",
    "EmptyArrayField",
    "Edge",
    "Graph",
    "GraphCancelled",
    "group_node",
    "get_hash",
    "ChangeRecord",
    "MigrationReport",
    "rename_node_type",
    "rename_port",
    "FunctionNode",
    "GroupNode",
    "Node",
    "NodeStatus",
    "NotData",
    "RunInfo",
    "Port",
    "as_function_node",
    "as_inp_dataclass_node",
    "as_macro_node",
    "as_out_dataclass_node",
    "get_node_from_path",
    "set_reserved_port",
    "PortList",
    "NodeSubmitted",
    "QueueJobDied",
    "QueueJobFailed",
    "format_job_report",
    "is_non_modal",
    "job_report",
    "mark_non_modal",
    "watch_queue",
    "CheckpointStore",
    "FileStore",
    "Hit",
    "ResultStore",
    "run_sweep",
    "sweep_records",
    "Workflow",
]
