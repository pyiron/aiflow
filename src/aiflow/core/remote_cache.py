"""Make a node that runs on a cluster survivable when the client dies.

A node wired to a ``SlurmExecutor`` blocks the notebook for as long as the SLURM
job takes.  The job itself does not care: ``sbatch`` detaches, the job runs to
completion and *the compute job writes its own result* into executorlib's cache
directory.  What dies with the kernel is everything on this side — the graph
that produced the node, and the name under which the result was filed.

This module supplies both halves of the way back, keyed on one string:

``executorlib_submit_kwargs``
    Hands executorlib an explicit ``cache_key`` instead of letting it hash the
    cloudpickled function.  The key is ``aiflow.core.get_hash(node)``, which
    is stable across sessions and — because the hash deliberately ignores the
    ``store``/``executor``/``debug`` ports — identical whether or not an executor
    is wired.  Re-running the node therefore lands on the same cache entry, and
    executorlib's own idempotence takes over: it reads ``<key>_o.h5`` if the job
    finished, and re-attaches to the recorded ``queue_id`` if it is still in the
    queue.  Nothing is resubmitted.

``record_submission``
    Writes the node *and its whole upstream graph* into the instance database
    before the wait begins, marked ``STATUS_SUBMITTED``.  Without this the only
    node that is never recorded is the one node you need to find again.  With
    it, ``GetUpstreamGraph(db, node_id=<hash>)`` rebuilds the workflow from the
    database alone, and the row's ``executor`` column leads to the executor
    node — whose own row carries the ``cache_directory`` holding the result.

``collect_from_cache`` / ``queue_status_for``
    The way back *without* an executor.  Once the cache key is the node hash,
    the result can be read straight out of the cache directory and the job
    looked up in the queue — no executor object to rebuild, and no blocking.
    This is what lets a canvas restored from the database report "still
    running" or hand back a finished result in one step.

``job_report`` / ``dead_submission``
    The post-mortem.  The queue can only be asked about jobs it still holds, so
    "finished yesterday", "killed for running out of memory" and "never
    existed" all arrive as the same silence.  ``sacct`` and the job's own
    working directory can tell them apart, and until they have,
    ``run_on_executor`` refuses to submit over a job that left no result —
    re-running it unchanged would fail the same way and overwrite the evidence.

The executor is duck-typed, the same way :mod:`aiflow.core.cancellation` keeps
schedulers out of ``core``, and nothing here imports executorlib at module
level.  The two reporting functions above do import it — and ``pysqa`` —
*inside* the call, degrading to empty answers when neither is installed: they
read a file format and a queue, which cannot be duck-typed away.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref

from aiflow.core.identity import Keys, is_deterministic
from aiflow.core.result_store import (
    STATUS_INCOMPLETE,
    STATUS_SUBMITTED,
    CheckpointStore,
    resolve_store,
)

logger = logging.getLogger(__name__)

__all__ = [
    "is_recoverable_executor",
    "is_outstanding_submission",
    "is_checkpoint_row",
    "recovery_hash",
    "executorlib_submit_kwargs",
    "record_submission",
    "cache_directory_for",
    "resources_for",
    "queue_status_for",
    "queue_runtime",
    "stamp_submission",
    "carry_over_provenance",
    "collect_from_cache",
    "live_submission",
    "job_history",
    "working_directory_for",
    "list_working_directory",
    "read_working_file",
    "job_report",
    "format_job_report",
    "dead_submission",
    "record_attempt",
    "attempt_history",
    "clear_submission",
    "NodeSubmitted",
    "QueueJobFailed",
    "QueueJobDied",
    "watch_queue",
    "mark_non_modal",
    "is_non_modal",
    "publish_non_modal",
    "run_is_non_modal",
    "publish_retry",
    "run_is_retry",
    "RunNode",
    "publish_run_node",
    "current_run_node",
    "executor_cache_directory",
    "wait_for_queue_id",
    "release_executor",
    "collect_executors",
    "run_on_executor",
]

#: Seconds to wait for the scheduler to hand out a job id after a non-modal
#: submission.  ``submit()`` only hands the task to executorlib's background
#: thread; the ``sbatch`` happens there.  Returning before it has run would
#: report a job that does not exist yet — and, worse, would let the run release
#: the executor out from under the submission.
QUEUE_ID_TIMEOUT_S = 60.0


def is_outstanding_submission(node_data) -> bool:
    """Whether a database row describes a submission that never came back.

    Such a row has no ``output_path`` — it was written *before* the node ran —
    and must not be mistaken for the metadata-only row of a node that finished
    but had nothing storable to show for it.  The two are indistinguishable
    without this marker, and confusing them silently skips the node.

    True only for the node that was actually handed to the queue.  Use
    :func:`is_checkpoint_row` for "this row was written before its node
    finished", which also covers the upstream graph stored alongside it.
    """
    if node_data is None:
        return False
    return getattr(node_data, "status", None) == STATUS_SUBMITTED


def is_checkpoint_row(node_data) -> bool:
    """Whether a database row was written *before* its node finished.

    Covers both halves of a check-point: the submitted node itself and the
    upstream graph recorded with it.  Neither carries outputs, so neither may
    stand in for running the node — which is the distinction the restore path
    needs, while a queue report wants :func:`is_outstanding_submission`.
    """
    if node_data is None:
        return False
    return getattr(node_data, "status", None) in STATUS_INCOMPLETE


def is_recoverable_executor(executor) -> bool:
    """Whether *executor* is an executorlib executor with a file-backed cache.

    Probed rather than ``isinstance``-checked so that ``core`` never imports
    executorlib.  ``info`` and ``future_queue`` are the two properties every
    ``executorlib.executor.base.BaseExecutor`` exposes and that no
    ``concurrent.futures`` executor — nor :class:`aiflow.core.ForkExecutor` —
    has.
    """
    if executor is None:
        return False
    return hasattr(executor, "info") and hasattr(executor, "future_queue")


def recovery_hash(
    node, node_hash: str | None = None, keys: Keys | None = None
) -> str | None:
    """The structural hash of *node*, or ``None`` if it cannot be computed.

    A node holding an input that cannot be hashed must still run — it simply
    runs without recovery, exactly as it did before this module existed.  Prefer
    a caller-supplied *node_hash*: :meth:`Graph._execute_nodes` pins the
    pre-execution hash for nodes that mutate their inputs while running, and
    that pinned value is the one the next run will look up.  Otherwise the key
    comes from *keys*, the run's, or a fresh :class:`Keys`.  A non-deterministic
    node has none: its inputs do not name its result, so nothing may recover it.
    """
    if not is_deterministic(node):
        return None
    if node_hash is not None:
        return node_hash
    pinned = getattr(node, "_pre_exec_hash", None)
    if pinned is not None:
        return pinned
    try:
        return (keys or Keys()).of(node)
    except Exception:
        logger.debug(
            "No recovery hash for '%s'; falling back to executorlib's own "
            "cache key, which does not survive an edit elsewhere in the module.",
            getattr(node, "label", "?"),
            exc_info=True,
        )
        return None


def executorlib_submit_kwargs(node, executor, node_hash: str | None = None) -> dict:
    """Extra ``submit()`` kwargs that make this task recoverable, or ``{}``.

    Returns ``{"resource_dict": {"cache_key": <hash>}}`` for an executorlib
    executor and ``{}`` for everything else.  executorlib merges a per-task
    ``resource_dict`` *over* the executor-level one, filling only the keys the
    task did not set, so ``partition``, ``run_time_max`` and the submission
    template configured on the executor are untouched.
    """
    if not is_recoverable_executor(executor):
        return {}
    node_hash = recovery_hash(node, node_hash)
    if node_hash is None:
        return {}
    return {"resource_dict": {"cache_key": node_hash}}


# --------------------------------------------------------------------------
# Reading the queue back without an executor
# --------------------------------------------------------------------------


def resolve_cache_directory(cache_directory: str) -> str:
    """Anchor a relative *cache_directory* under the configured data storage.

    An executor configured with the default ``./cache`` resolves that against
    the data storage root when it is built, but the database stores the input
    verbatim.  Reading the directory back out of a row therefore has to repeat
    the same anchoring, or it lands on a path relative to wherever the kernel
    happens to have been started.

    A leading ``~`` is the home directory; an absolute path is honoured as given.
    """
    from aiflow.core.paths import expand_user_path

    if not cache_directory:
        return ""
    path = expand_user_path(cache_directory)
    if path.is_absolute():
        return str(path)
    from aiflow.core.settings import storage_paths

    return str((storage_paths().data / "executorlib_cache" / path).resolve())


def cache_directory_for(store, key: str | None) -> str:
    """Where the queue wrote the result of the node stored under *key*,
    according to *store*'s rows.

    Submission records the hash of the executor node in the row's ``executor``
    column, and that node's own row carries ``cache_directory`` among its
    inputs.  So the directory is recoverable from the rows alone — no schema
    change, and no need for the executor object to still exist.

    Returns ``""`` when the chain cannot be followed, which is not an error:
    the node may simply never have run on a cluster, or *store* keeps no rows
    (it is not a :class:`~aiflow.core.result_store.CheckpointStore`).
    """
    if not key or not isinstance(store, CheckpointStore):
        return ""
    try:
        executor_hash = (store.record(key) or {}).get("executor")
        if not executor_hash:
            return ""
        inputs = (store.record(executor_hash) or {}).get("inputs")
    except Exception:
        return ""
    if not isinstance(inputs, dict):
        return ""
    return resolve_cache_directory(inputs.get("cache_directory", "") or "")


def _referenced_inputs(db, value) -> "dict | None":
    """The inputs of the row a ``"<hash>@<port>"`` input value points at.

    A connected input is stored as that string; a plain string value can look
    like one, hence the length check rather than a bare ``"@" in value``.
    """
    if not isinstance(value, str):
        return None
    head, separator, _ = value.rpartition("@")
    if not separator or len(head) < 32:  # shorter than any node hash
        return None
    try:
        row = db.read(head)
    except Exception:
        return None
    inputs = getattr(row, "inputs", None)
    return inputs if isinstance(inputs, dict) else None


def _resource_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def resources_for(db, executor_hash: str) -> dict:
    """Cores and GPUs the executor behind a row was configured with.

    *executor_hash* is a row's ``executor`` column — the same trail
    :func:`cache_directory_for` follows — and this goes one hop further,
    because ``SlurmExecutor`` keeps its resource settings on a connected
    ``SlurmAdvancedSettings`` node rather than among its own inputs.

    ``cores`` is ``cores × threads_per_core``, which is the figure executorlib
    hands to pysqa (``task_scheduler/file/spawner_pysqa.py`` multiplies the two
    and drops the thread count) and therefore what the batch script asks Slurm
    for.  ``SlurmExecutor`` exposes ``threads_per_core`` directly, so that is
    the primary lever for parallelism; it may also appear on a connected
    ``SlurmAdvancedSettings`` row for older workflow graphs.

    ``gpus`` is ``gpus_per_core × cores`` *as configured*, which is worth
    showing and worth knowing the limits of: the same spawner deletes
    ``gpus_per_core`` before submitting, so a non-zero figure here is a request
    the queue never saw.

    Both are ``None`` when the database cannot say — no executor on the row, a
    node that never ran on a cluster, or an executor that describes its
    parallelism some other way (a thread pool's ``max_workers`` is not a core
    count and is deliberately not reported as one).
    """
    blank = {"cores": None, "gpus": None}
    if db is None or not executor_hash:
        return blank
    try:
        executor_row = db.read(executor_hash)
    except Exception:
        return blank
    inputs = getattr(executor_row, "inputs", None)
    if not isinstance(inputs, dict):
        return blank

    settings = dict(inputs)
    advanced = _referenced_inputs(db, inputs.get("advanced"))
    if advanced:
        settings.update(advanced)

    if "cores" not in settings and "threads_per_core" not in settings:
        return blank
    cores = _resource_int(settings.get("cores"), 1)
    threads = _resource_int(settings.get("threads_per_core"), 1)
    gpus_per_core = _resource_int(settings.get("gpus_per_core"), 0)
    return {"cores": cores * threads, "gpus": gpus_per_core * cores}


def queue_status_for(cache_directory: str, node_hash: str) -> dict:
    """What the queue and the cache directory say about one task.

    Keys are always present so callers can render a table without branching:
    ``queue_id``, ``queue_status`` (the scheduler's own word, ``"gone"`` when
    it no longer knows the job, ``""`` when there is nothing to ask about),
    ``result_ready`` and ``runtime``.

    Everything is best-effort.  Without ``executorlib`` the queue id cannot be
    read out of the input file, and without ``pysqa`` the job cannot be looked
    up — in both cases the answer is simply less complete, never an exception.
    """
    import os

    report = {
        "queue_id": None,
        "queue_status": "",
        "result_ready": False,
        "runtime": None,
    }
    if not cache_directory or not node_hash:
        return report

    input_file = os.path.join(cache_directory, f"{node_hash}_i.h5")
    output_file = os.path.join(cache_directory, f"{node_hash}_o.h5")
    report["result_ready"] = os.path.exists(output_file)

    try:
        from executorlib.standalone.hdf import get_queue_id, get_runtime
    except ImportError:
        return report

    if os.path.exists(input_file):
        try:
            report["queue_id"] = get_queue_id(input_file)
        except Exception:
            pass
    if report["result_ready"]:
        try:
            report["runtime"] = get_runtime(output_file)
        except Exception:
            pass

    if report["queue_id"] is not None:
        try:
            from pysqa import QueueAdapter

            # pysqa wants either a directory holding a queue.yaml or the name
            # of the scheduler, and refuses to guess.  The jobs that reach
            # here are the ones an executorlib cluster executor submitted, so
            # asking SLURM is the right default; ``PYSQA_QUEUE_TYPE`` covers
            # a site that runs something else.
            queue_type = os.environ.get("PYSQA_QUEUE_TYPE", "slurm")
            report["queue_status"] = (
                QueueAdapter(queue_type=queue_type).get_status_of_job(
                    process_id=report["queue_id"]
                )
                or "gone"
            )
        except Exception:
            report["queue_status"] = "unknown"

    return report


def queue_runtime(cache_directory: str, node_hash: str) -> float | None:
    """Seconds the compute job itself spent on the task, or ``None``.

    The figure executorlib writes into ``<hash>_o.h5`` when the job finishes.
    It is the only honest answer for the ``cpu_time`` of a node that ran on a
    queue: collecting the result is a few seconds of reading HDF5, so timing
    the collection would record minutes for a job that ran for hours.

    Best-effort like the rest of this module — no executorlib, no output file
    or an older file without the entry all mean ``None``, never an exception.
    """
    import os

    if not cache_directory or not node_hash:
        return None
    output_file = os.path.join(cache_directory, f"{node_hash}_o.h5")
    if not os.path.exists(output_file):
        return None
    try:
        from executorlib.standalone.hdf import get_runtime

        runtime = get_runtime(output_file)
    except Exception:
        return None
    return float(runtime) if runtime else None


def stamp_submission(node) -> None:
    """Record who submitted *node* and when, if it has not run in this process.

    ``Node.run`` sets both in ``node.run_info`` before executing, but a sweep's
    cell is a template with the swept inputs set and never goes through ``run``
    on the client, so without this its check-point row is written without a
    user or start time.  Values already set are left alone.
    """
    import getpass
    from datetime import datetime

    info = node.run_info
    if info.user is None:
        info.user = getpass.getuser()
    if info.start_time is None:
        info.start_time = datetime.now()


def carry_over_provenance(
    node, store, node_hash: str, cache_directory: str | None
) -> None:
    """Give a node whose job finished on a queue the provenance of its run.

    The store saves ``node.run_info`` with the result, and a node rebuilt from
    the database, or a sweep cell that only ever existed as a template, never
    went through ``Node.run`` — so completing its row would blank the columns
    the check-point row had already filled in.

    ``start_time`` and ``user`` come back from the check-point row (a
    :class:`~aiflow.core.CheckpointStore`'s ``record``): the run started when it
    was submitted, not when it was collected, and it belongs to whoever
    submitted it.  A cell's link to its sweep (``master_hash``) lives only on
    the row as well.  The execution time is the only one the row cannot have
    had, and the job's own output file knows it (:func:`queue_runtime`); it is
    left unset rather than guessed when the file does not carry it, because
    submission-to-collection would read a job collected the next morning as
    fourteen hours of work.
    """
    import getpass

    from .result_store import CheckpointStore

    previous = None
    if isinstance(store, CheckpointStore):
        try:
            previous = store.record(node_hash)
        except Exception:
            previous = None
    previous = previous or {}

    info = node.run_info
    if previous.get("start_time") is not None:
        info.start_time = previous["start_time"]
    if previous.get("master_hash"):
        info.parent_hash = previous["master_hash"]
    info.user = previous.get("user") or getpass.getuser()

    if cache_directory:
        runtime = queue_runtime(cache_directory, node_hash)
        if runtime is not None:
            info.execution_time = runtime


def collect_from_cache(cache_directory: str, node_hash: str):
    """Read a finished queue result straight out of the cache directory.

    Returns ``(ready, result)``.  ``ready`` is False — with ``result`` None —
    when the job has not written its output yet, and also when there is no
    cache entry at all.  Never blocks and never needs an executor: the compute
    job wrote the file itself, and after the cache key became the node hash the
    file can be named without asking anyone.

    Raises whatever the remote function raised, if it raised: an error that
    reached the cache is a real result and must not be swallowed into "not
    ready yet".
    """
    if not cache_directory or not node_hash:
        return False, None
    try:
        from executorlib.standalone.hdf import get_future_from_cache
    except ImportError:
        logger.info("executorlib is not installed; cannot read the queue cache.")
        return False, None

    try:
        future = get_future_from_cache(
            cache_directory=cache_directory, cache_key=node_hash
        )
    except FileNotFoundError:
        return False, None

    if not future.done():
        return False, None
    return True, future.result()


def live_submission(node, store=None, node_hash=None) -> dict | None:
    """The queue job this node already has outstanding, or ``None``.

    *store* is where the node is check-pointed; by default the store of the
    run executing it (:func:`run_store`).

    "Outstanding" is not enough on its own: a check-point row also survives a
    job that was cancelled or that the scheduler has long forgotten, and those
    genuinely do need re-running.  So a job counts as live only when its result
    is already on disk, or the scheduler still knows about it.

    Never raises — a node whose history cannot be read simply runs.
    """
    if store is None:
        store = run_store(node)
    if not isinstance(store, CheckpointStore):
        return None
    node_hash = recovery_hash(node, node_hash)
    if node_hash is None:
        return None
    try:
        row = store.record(node_hash)
        if row is None or row.get("status") != STATUS_SUBMITTED:
            return None
        cache_directory = cache_directory_for(store, node_hash)
        report = queue_status_for(cache_directory, node_hash)
    except Exception:
        logger.debug("Could not check for a live submission", exc_info=True)
        return None

    alive = report["result_ready"] or report["queue_status"] not in (
        "",
        "gone",
        "unknown",
    )
    if not alive:
        return None
    return {"hash": node_hash, "cache_directory": cache_directory, **report}


# --------------------------------------------------------------------------
# Post-mortem: what happened to a job the queue no longer knows
# --------------------------------------------------------------------------
#
# ``queue_status_for`` can only ask the *live* queue — pysqa's
# ``get_status_of_job`` reads ``squeue``, so a job that finished an hour ago and
# a job that never existed both come back as ``"gone"``.  That is not enough to
# decide anything: a node whose job was killed for running out of memory looks
# exactly like a node that was never submitted, and submitting it again wastes
# hours and overwrites the evidence.
#
# Everything needed to tell them apart is on disk already: ``sacct`` remembers
# the job's final state long after it left the queue, and the job's working
# directory keeps its stdout, its stderr and its submission script.  The
# functions below read both, always best-effort — a site without ``sacct``, or a
# job too old to be in the accounting database, gets a poorer report, never an
# exception.

#: Seconds to wait before believing that a job which has left the queue left no
#: result behind.  The compute job writes ``<key>_o.h5`` as it ends, so "no
#: longer in the queue" and "result on disk" race by a moment, and losing that
#: race would mean calling a perfectly good job dead.
DEAD_JOB_RECHECK_S = 5.0

#: ``sacct`` fields, in the order they are parsed out of ``--parsable2`` output.
_SACCT_FIELDS = (
    "job_id",
    "state",
    "exit_code",
    "submit",
    "start",
    "end",
    "elapsed",
    "req_mem",
    "max_rss",
    "nodelist",
    "reason",
)

#: Final states that mean the job did not get to finish its work.  Anything
#: else ``sacct`` may report (``COMPLETED``, ``RUNNING``, …) is not a failure by
#: itself — the absence of a result is what makes it one.
_FAILED_STATES = (
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "CANCELLED",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
)


def job_history(queue_id, *, timeout: float = 15.0) -> dict:
    """What the scheduler's accounting database remembers about a finished job.

    The one source that outlives the queue: ``sacct`` keeps a job's final state,
    exit code and resource usage for as long as the site's retention policy
    says, which is how "job 22884092 is gone" becomes "job 22884092 was killed
    for using 908 MB of a 3 GB request".

    Returns ``{}`` when there is nothing to report — no ``sacct`` on this
    machine, no such job, or a scheduler that is not SLURM.  Keys otherwise are
    those of :data:`_SACCT_FIELDS` plus ``failed``.
    """
    import shutil
    import subprocess

    if queue_id is None or not shutil.which("sacct"):
        return {}

    try:
        completed = subprocess.run(
            [
                "sacct",
                "-j",
                str(queue_id),
                "--parsable2",
                "--noheader",
                "--format=JobID,State,ExitCode,Submit,Start,End,Elapsed,"
                "ReqMem,MaxRSS,NodeList,Reason",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        logger.debug("Could not ask sacct about job %s", queue_id, exc_info=True)
        return {}

    history: dict = {}
    for line in completed.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < len(_SACCT_FIELDS):
            continue
        row = dict(zip(_SACCT_FIELDS, fields))
        if "." not in row["job_id"]:
            # The job itself: state, exit code and what was requested.
            history.update({k: v for k, v in row.items() if v})
        elif row.get("max_rss") and not history.get("max_rss"):
            # A step (``.batch``, ``.0``, …) — the only place SLURM records how
            # much memory was actually used.
            history["max_rss"] = row["max_rss"]

    if history:
        state = history.get("state", "")
        history["failed"] = any(state.startswith(bad) for bad in _FAILED_STATES)
    return history


def working_directory_for(cache_directory: str, node_hash: str) -> str:
    """The directory the compute job ran in, or ``""``.

    executorlib gives each task its own subdirectory of the cache directory,
    named after the cache key, and points ``#SBATCH --output`` at it.  So the
    submission script, stdout and stderr of a job are all findable from the
    node hash alone.
    """
    import os

    if not cache_directory or not node_hash:
        return ""
    path = os.path.join(cache_directory, node_hash)
    return path if os.path.isdir(path) else ""


def list_working_directory(cache_directory: str, node_hash: str) -> list[dict]:
    """The job's own files — ``[{"name", "size", "mtime"}]``, largest last.

    A listing rather than the files themselves on purpose: a simulation writes
    trajectories of hundreds of megabytes next to its log, and the point of
    looking is to choose what to read.
    """
    import os

    directory = working_directory_for(cache_directory, node_hash)
    if not directory:
        return []
    entries = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    for name in names:
        try:
            stat = os.stat(os.path.join(directory, name))
        except OSError:
            continue
        entries.append(
            {
                "name": name,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "directory": os.path.isdir(os.path.join(directory, name)),
            }
        )
    return entries


def read_working_file(
    cache_directory: str,
    node_hash: str,
    name: str,
    *,
    tail_lines: int = 200,
    max_bytes: int = 65536,
) -> dict:
    """The tail of one file in the job's working directory.

    Always bounded, and deliberately offers no way to ask for more: these files
    are written by the application, and ``dump.out`` from a molecular-dynamics
    run is routinely half a gigabyte.  The end is also the interesting part —
    that is where a crash says why.

    Returns ``{"name", "path", "size", "truncated", "text", "error"}``.
    """
    import os

    result = {
        "name": name,
        "path": "",
        "size": 0,
        "truncated": False,
        "text": "",
        "error": "",
    }
    directory = working_directory_for(cache_directory, node_hash)
    if not directory:
        result["error"] = "there is no working directory for this task"
        return result
    if not name or os.path.basename(name) != name:
        # Only files of this job, by plain name: the caller passes a name that
        # came from a table row, and a row is not a licence to read the disk.
        result["error"] = f"{name!r} is not a file in the working directory"
        return result

    path = os.path.join(directory, name)
    result["path"] = path
    try:
        result["size"] = os.path.getsize(path)
        with open(path, "rb") as handle:
            if result["size"] > max_bytes:
                handle.seek(result["size"] - max_bytes)
                result["truncated"] = True
            data = handle.read(max_bytes)
    except OSError as error:
        result["error"] = str(error)
        return result

    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if result["truncated"] and lines:
        lines = lines[1:]  # the first line was cut in half by the seek
    if len(lines) > tail_lines:
        lines = lines[-tail_lines:]
        result["truncated"] = True
    result["text"] = "\n".join(lines)
    return result


#: Where a job's diagnostics end up, most specific name first.  Which files
#: exist is a property of the *submission template*, not of executorlib: the
#: default template here sets only ``--output=time.out``, so on this cluster a
#: SLURM cancellation message lands in ``time.out`` and there is no
#: ``error.out`` at all, while a template that sets ``--error`` gets both.  The
#: report must show what the job actually wrote either way.
_STDERR_NAMES = ("error.out", "error.txt", "stderr.out", "job.err")
_STDOUT_NAMES = ("time.out", "output.out", "stdout.out", "job.out")


def job_report(
    cache_directory: str,
    node_hash: str,
    *,
    label: str = "",
    tail_lines: int = 40,
) -> dict:
    """Everything known about one queued task, in one dict.

    The single answer behind every "what happened to my job?" button: the live
    queue (:func:`queue_status_for`), the accounting record
    (:func:`job_history`), the working directory listing, and the tails of
    stderr and stdout.  Nothing here needs an executor, a graph or a database —
    a cache directory and a hash are the whole input.

    ``verdict`` summarises it in one word:

    ``"ready"``
        the result is on disk and only needs collecting;
    ``"running"``
        the scheduler still has the job;
    ``"failed"``
        the job ended without writing a result, and ``sacct`` says why;
    ``"vanished"``
        the job ended without writing a result and nothing remembers it;
    ``"unknown"``
        the scheduler could not be asked;
    ``"none"``
        no job was ever submitted under this key.
    """
    report = {
        "label": label,
        "node_hash": node_hash,
        "cache_directory": cache_directory,
        **queue_status_for(cache_directory, node_hash),
    }
    report["working_directory"] = working_directory_for(cache_directory, node_hash)
    report["files"] = list_working_directory(cache_directory, node_hash)
    report["history"] = (
        job_history(report["queue_id"]) if not report["result_ready"] else {}
    )

    if report["result_ready"]:
        report["verdict"] = "ready"
    elif report["queue_id"] is None:
        report["verdict"] = "none"
    elif report["queue_status"] == "unknown":
        report["verdict"] = "unknown"
    elif report["queue_status"] != "gone":
        report["verdict"] = "running"
    elif report["history"].get("failed"):
        report["verdict"] = "failed"
    elif report["history"]:
        # sacct says it finished cleanly, yet there is no result: something ate
        # the output file, or the task died in a way the scheduler cannot see.
        report["verdict"] = "failed"
    else:
        report["verdict"] = "vanished"

    report["state"] = report["history"].get("state") or (
        report["queue_status"] if report["verdict"] == "running" else ""
    )
    present = {entry["name"] for entry in report["files"]}
    for key, candidates in (("stderr", _STDERR_NAMES), ("stdout", _STDOUT_NAMES)):
        name = next((n for n in candidates if n in present), "")
        report[key] = (
            read_working_file(cache_directory, node_hash, name, tail_lines=tail_lines)
            if name
            else None
        )
    # A submission template that sets only ``--output`` sends stderr there too,
    # which is how the default template on this cluster is written: the one file
    # is then both, and printing it twice would only pad the report.
    if report["stdout"] and report["stderr"]:
        import os

        if os.path.realpath(report["stdout"]["path"]) == os.path.realpath(
            report["stderr"]["path"]
        ):
            report["stdout"] = None
    return report


def _human_size(size: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"  # pragma: no cover - unreachable


def format_job_report(report: dict) -> str:
    """Render :func:`job_report` as markdown.

    Used unchanged by the GUI's output panel and by ``print()`` in a notebook,
    so that what the button shows and what the API prints cannot drift apart.
    """
    import datetime

    headline = {
        "ready": "finished — the result is ready to collect",
        "running": "still in the queue",
        "failed": "ended without writing a result",
        "vanished": "left the queue without a trace",
        "unknown": "could not be looked up",
        "none": "was never submitted",
    }[report["verdict"]]

    name = f"'{report['label']}'" if report.get("label") else "task"
    lines = [f"## {name} · {headline}", ""]

    # Key-value info table
    rows = []
    if report["queue_id"]:
        rows.append(("**Job**", str(report["queue_id"])))
    rows.append(("**Cache key**", f"`{report['node_hash'][:16]}`"))
    if report["verdict"] == "running":
        rows.append(("**Queue status**", str(report["queue_status"])))
    if report.get("runtime"):
        rows.append(("**Runtime**", f"{report['runtime']:.0f} s"))

    history = report.get("history") or {}
    if history:
        sched = "state={state} · exit={exit_code} · elapsed={elapsed}".format(
            state=history.get("state", "?"),
            exit_code=history.get("exit_code", "?"),
            elapsed=history.get("elapsed", "?"),
        )
        rows.append(("**Scheduler**", sched))
        if history.get("req_mem") or history.get("max_rss"):
            rows.append(
                (
                    "**Memory**",
                    f"requested {history.get('req_mem', '?')}, "
                    f"used {history.get('max_rss', '?')}",
                )
            )
        if history.get("reason") and history["reason"] not in ("None", ""):
            rows.append(("**Reason**", history["reason"]))
    elif report["verdict"] in ("failed", "vanished"):
        rows.append(("**Scheduler**", "no accounting record (sacct knows nothing)"))

    if rows:
        lines += ["| | |", "|:--|:--|"]
        lines += [f"| {k} | {v} |" for k, v in rows]
        lines.append("")

    if report.get("working_directory"):
        wd = report["working_directory"]
        lines.append(f"**Working directory:** `{wd}`")
        lines.append("")

        files = report.get("files", [])
        if files:
            lines += ["| File | Size | Modified |", "|:-----|-----:|:---------|"]
            for entry in files:
                when = datetime.datetime.fromtimestamp(entry["mtime"]).strftime(
                    "%Y-%m-%d %H:%M"
                )
                size = _human_size(entry["size"])
                if entry.get("directory"):
                    cell = f"{entry['name']}/"
                else:
                    abs_path = f"{wd}/{entry['name']}"
                    esc_name = entry["name"].replace("&", "&amp;").replace("<", "&lt;")
                    esc_path = abs_path.replace('"', "&quot;")
                    cell = f'<a href="#" data-pf-open="{esc_path}">{esc_name}</a>'
                lines.append(f"| {cell} | {size} | {when} |")
            lines.append("")

    for key in ("stderr", "stdout"):
        chunk = report.get(key)
        if chunk and chunk.get("text"):
            label = chunk["name"]
            if chunk["truncated"]:
                label += " (tail)"
            lines.append(f"**`{label}`**")
            lines.append("```")
            lines.append(chunk["text"])
            lines.append("```")
            lines.append("")

    return "\n".join(lines)


def dead_submission(
    cache_directory: str,
    node_hash: str,
    *,
    label: str = "",
    recheck: float | None = None,
) -> dict | None:
    """A previous job under this cache key that ended without a result.

    ``None`` means there is nothing in the way: no submission on record, a job
    still in the queue, a result already on disk, or a scheduler that could not
    be asked (uncertainty is not evidence of death).  Anything else is a report
    from :func:`job_report`, and the caller must not submit.

    The result is checked twice, ``recheck`` seconds apart, because the compute
    job writes its output as it leaves the queue: seeing "gone" and "no result"
    in the same instant is exactly what a job finishing right now looks like.
    """
    import time

    report = job_report(cache_directory, node_hash, label=label)
    if report["verdict"] not in ("failed", "vanished"):
        return None

    # Read at call time, not bound as a default, so a test (or a site with a
    # slower filesystem) can change the delay.
    if recheck is None:
        recheck = DEAD_JOB_RECHECK_S
    if recheck:
        time.sleep(recheck)
        report = job_report(cache_directory, node_hash, label=label)
        if report["verdict"] not in ("failed", "vanished"):
            return None
    return report


def record_attempt(cache_directory: str, node_hash: str, report: dict) -> None:
    """Append one attempt to ``<hash>_history.json``, next to the cache entry.

    The only durable record there is.  ``<hash>_i.h5`` is overwritten by the
    next submission, the working directory is reused by it, ``sacct`` ages out,
    and the database table cannot grow a column (the shared instance is owned
    by another role).  A small JSON file beside the cache entry belongs to
    whoever owns the cache directory and needs no schema.
    """
    import json
    import os
    import time

    if not cache_directory or not node_hash:
        return
    path = os.path.join(cache_directory, f"{node_hash}_history.json")
    entry = {
        "recorded": time.time(),
        "label": report.get("label", ""),
        "queue_id": report.get("queue_id"),
        "verdict": report.get("verdict", ""),
        "state": report.get("state", ""),
        "history": report.get("history") or {},
    }
    try:
        existing = []
        if os.path.exists(path):
            with open(path) as handle:
                existing = json.load(handle)
        if not isinstance(existing, list):
            existing = [existing]
        existing.append(entry)
        with open(path, "w") as handle:
            json.dump(existing, handle, indent=1)
    except Exception:
        logger.debug("Could not record the attempt for %s", node_hash, exc_info=True)


def attempt_history(cache_directory: str, node_hash: str) -> list[dict]:
    """Every attempt recorded by :func:`record_attempt`, oldest first."""
    import json
    import os

    if not cache_directory or not node_hash:
        return []
    path = os.path.join(cache_directory, f"{node_hash}_history.json")
    try:
        with open(path) as handle:
            entries = json.load(handle)
    except Exception:
        return []
    return entries if isinstance(entries, list) else [entries]


def clear_submission(cache_directory: str, node_hash: str, report=None) -> dict:
    """Make this cache key submittable again, keeping the evidence.

    What Retry does, and the only thing that does it.  The dead job's working
    directory is *moved aside* rather than deleted, because the next job would
    otherwise write its own ``error.out`` over the one explaining why the last
    one died — which is precisely how the original report of this bug lost its
    evidence.  ``<hash>_i.h5`` then goes, and the next run submits as if for the
    first time.

    Returns ``{"queue_id", "archived", "removed"}`` describing what was done.
    """
    import os
    import shutil

    if report is None:
        report = job_report(cache_directory, node_hash)
    record_attempt(cache_directory, node_hash, report)

    outcome = {"queue_id": report.get("queue_id"), "archived": "", "removed": []}
    directory = working_directory_for(cache_directory, node_hash)
    if directory:
        suffix = report.get("queue_id") or "unknown"
        target = f"{directory}.failed-{suffix}"
        index = 1
        while os.path.exists(target):
            index += 1
            target = f"{directory}.failed-{suffix}.{index}"
        try:
            shutil.move(directory, target)
            outcome["archived"] = target
        except OSError:
            logger.warning("Could not archive %s", directory, exc_info=True)

    for suffix in ("_i.h5", "_o.h5"):
        path = os.path.join(cache_directory, f"{node_hash}{suffix}")
        if os.path.exists(path):
            try:
                os.remove(path)
                outcome["removed"].append(path)
            except OSError:
                logger.warning("Could not remove %s", path, exc_info=True)
    return outcome


def _records_status(store) -> bool:
    """Whether *store* can check-point: keep a ``STATUS_SUBMITTED`` row.

    Only a :class:`~aiflow.core.result_store.CheckpointStore` keeps rows.  And a
    shared PostgreSQL table owned by another role cannot be migrated by the
    user connecting to it, so ``init()`` may have had to drop the ``status``
    column and carry on at the older schema level.  Check-pointing must then be
    switched off rather than degraded: an unmarked row with no ``output_path``
    is exactly what :func:`aiflow.core.result_store.run_cached` reads as
    "already ran, nothing to restore", and writing one would make the next run
    skip the node.

    Stores that do not advertise their columns (test doubles) are taken
    at their word.
    """
    if not isinstance(store, CheckpointStore):
        return False
    has_column = getattr(store, "has_column", None)
    if has_column is None:
        return True
    try:
        return bool(has_column("status"))
    except Exception:
        return True


def record_submission(
    node,
    store=None,
    node_hash: str | None = None,
    *,
    executor_hash: str | None = None,
    master_hash: str | None = None,
    show_status: bool = True,
) -> str | None:
    """Check-point *node* and its upstream graph in *store* before waiting.

    *store* defaults to the store of the run executing *node*
    (:func:`run_store`).  Returns the hash written, or ``None`` if nothing was
    written — a store that keeps no rows, no hash, or a backend that cannot
    store a status.  Never raises: a run must not fail because its safety net
    could not be hung.

    A sweep check-pointing one of its cells passes the cell's *node_hash*, the
    *executor_hash* of the sweep's executor (the template has no executor port
    of its own) and the sweep's hash as *master_hash*, and ``show_status=False``
    — the template on the canvas is not itself the thing in the queue.

    The row carries no outputs.  That is what ``STATUS_SUBMITTED`` is for:
    :func:`aiflow.core.result_store.run_cached` would otherwise read a row with
    no ``output_path`` as "this node already ran and had nothing to store" and
    skip execution on the next run, handing ``NotData`` downstream.
    """
    if store is None:
        store = run_store(node)
    if not isinstance(store, CheckpointStore):
        return None

    if not _records_status(store):
        logger.info(
            "Not check-pointing '%s': this database cannot record a submission "
            "status, so a row written now would be indistinguishable from a "
            "finished node and would make the next run skip it.",
            getattr(node, "label", "?"),
        )
        return None

    node_hash = recovery_hash(node, node_hash)
    if node_hash is None:
        return None

    if master_hash is not None:
        node.run_info.parent_hash = master_hash
    try:
        store.mark_submitted(node, node_hash, executor_hash=executor_hash)
    except Exception:
        logger.warning(
            "Could not check-point '%s' before submitting it; the result will "
            "still be recoverable from the executor cache, but the workflow "
            "will not be rebuildable from the database.",
            getattr(node, "label", "?"),
            exc_info=True,
        )
        return None

    # The badge, like the row, outlives this session: a canvas reopened after
    # the kernel died reads it back from the database in
    # ``PyironFlowWidget._sync_node_status``.  Route it through the graph when
    # there is one so the live canvas updates too — the node is about to block
    # for hours, and "Running" says nothing about where.
    from .node import NodeStatus

    if not show_status:
        return node_hash
    _graph = getattr(node, "_graph", None)
    if _graph is not None:
        _graph._set_status(node, NodeStatus.SUBMITTED)
    else:
        node.last_run_status = NodeStatus.SUBMITTED

    logger.info(
        "Check-pointed '%s' as %s (hash %s)",
        getattr(node, "label", "?"),
        NodeStatus.SUBMITTED,
        node_hash[:16],
    )
    return node_hash


# --------------------------------------------------------------------------
# Not waiting for the queue
# --------------------------------------------------------------------------


class NodeSubmitted(Exception):
    """*node* is in the queue and this run is not waiting for it.

    A signal, not a failure — the role :class:`aiflow.core.cancellation.GraphCancelled`
    plays for Stop.  :meth:`Graph._execute_nodes` catches it, leaves the node
    ``Submitted``, skips the nodes downstream of it and carries on with the
    rest of the graph, so a ``for`` loop submitting one workflow per parameter
    never sees an exception.

    ``resubmitted`` is False when the job was already outstanding from an
    earlier run: re-running must report it, never submit it twice.
    """

    def __init__(
        self,
        label: str,
        node_hash: str,
        cache_directory: str = "",
        queue_id=None,
        resubmitted: bool = True,
    ):
        self.label = label
        self.node_hash = node_hash
        self.cache_directory = cache_directory
        self.queue_id = queue_id
        self.resubmitted = resubmitted
        #: Labels left un-run because they need this node's output.  Filled in
        #: by the graph, which is the only thing that knows the work list.
        self.blocked: list[str] = []
        super().__init__(self.describe())

    def describe(self) -> str:
        """One line naming the job, for a log or the GUI's output panel."""
        where = f"job {self.queue_id}" if self.queue_id else "job id not yet assigned"
        verb = (
            "submitted to the queue as"
            if self.resubmitted
            else "is already in the queue as"
        )
        return f"'{self.label}' {verb} {where}"


class QueueJobFailed(RuntimeError):
    """The job submitted for this node under this cache key died.

    Raised *instead of* submitting again.  A queued job that left no result is
    the one case where re-running is the wrong reflex: the second job runs the
    same function with the same inputs under the same limits, so it fails the
    same way — three hours later, with the first job's ``error.out`` overwritten
    by its own.  Better to stop and say what the scheduler said.

    Recovery is explicit and takes one of two shapes: collect the working
    directory's evidence and fix the cause (``memory_max`` and ``run_time_max``
    live on the *executor* node, which the node hash ignores, so raising them
    keeps the cache key and the retry lands where the first attempt left off),
    or accept the loss and re-run with ``retry=True``.

    Carries the whole :func:`job_report` so callers — a log line, the GUI's
    output panel, a notebook traceback — can be as detailed as they need.
    """

    def __init__(self, label: str, report: dict, non_modal: bool = False):
        self.label = label
        self.report = report
        self.non_modal = non_modal
        self.node_hash = report.get("node_hash", "")
        self.cache_directory = report.get("cache_directory", "")
        self.queue_id = report.get("queue_id")
        self.state = report.get("state", "")
        self.verdict = report.get("verdict", "")
        self.working_directory = report.get("working_directory", "")
        #: Labels left un-run because they need this node's output, filled in by
        #: the graph — same contract as :class:`NodeSubmitted`.
        self.blocked: list[str] = []
        super().__init__(self.describe())

    def describe(self) -> str:
        """One line for a log or the GUI's output panel."""
        job = f"job {self.queue_id}" if self.queue_id else "its job"
        if self.state:
            what = f"ended as {self.state}"
        else:
            what = "left the queue and the scheduler no longer remembers it"
        return (
            f"'{self.label}' was not re-submitted: {job} {what} without writing "
            f"a result. Look at the job report before retrying — re-running it "
            f"unchanged would fail the same way (retry=True submits it again)."
        )

    def details(self) -> str:
        """The full post-mortem, as :func:`format_job_report` renders it."""
        return format_job_report(self.report)

    def __reduce__(self):
        # The default rebuilds an exception from ``self.args`` — the message —
        # which is not this constructor's signature.  Needed because the queue
        # watchdog hands the exception to executorlib through a pickle file.
        return (type(self), (self.label, self.report, self.non_modal))


class QueueJobDied(QueueJobFailed):
    """The job a run was waiting for ended without writing a result.

    Raised from the waiting future by the queue watchdog (:func:`watch_queue`)
    rather than when submitting; everything else — the report, ``details()``,
    and the refusal to submit over the dead job on the next run — is
    :class:`QueueJobFailed`'s.
    """

    def describe(self) -> str:
        job = f"job {self.queue_id}" if self.queue_id else "its job"
        if self.state:
            what = f"ended as {self.state}"
        else:
            what = "left the queue and the scheduler no longer remembers it"
        message = f"'{self.label}': {job} {what} without writing a result."
        stderr = (self.report.get("stderr") or {}).get("text", "").strip()
        if stderr:
            message += "\n" + "\n".join(stderr.splitlines()[-5:])
        if self.working_directory:
            message += f"\nWorking directory: {self.working_directory}"
        return message


#: Seconds between two looks at the queue by the watchdog of :func:`watch_queue`.
#: A dead job is noticed within this, plus :data:`DEAD_JOB_RECHECK_S`.
WATCH_INTERVAL_S = 30.0

#: Executor -> its watchdog thread.  Weak, so a watched executor is not kept
#: alive by being watched; the thread ends once the executor is gone.
_watchdogs: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_watchdogs_lock = threading.Lock()


def watch_queue(executor) -> None:
    """Fail the futures of *executor* whose job dies, instead of waiting forever.

    executorlib completes a future only from ``<key>_o.h5``, which the compute
    job writes as it ends.  A job killed by the scheduler — time limit, memory,
    a failed node — never writes it, so whatever waits on the future waits
    forever.  Registered from the executor node, like
    :func:`aiflow.core.cancellation.attach_stopper`, so every path that submits
    to the executor is covered.

    A background thread looks at the cache directory every
    :data:`WATCH_INTERVAL_S` seconds.  A task submitted since the watch began,
    or seen alive in the queue since, whose job is confirmed dead by
    :func:`dead_submission` gets an ``_o.h5`` holding :class:`QueueJobDied`,
    which executorlib raises from the future; the death is logged as a
    warning.  On the next look the file is removed again, so the cache records
    a dead job exactly as before and the next run refuses to submit over it
    unless retried.  Jobs that were dead before the watch began are someone
    else's and left alone.

    Does nothing for an executor without a cache directory.
    """
    if not is_recoverable_executor(executor):
        return
    cache_directory = executor_cache_directory(executor)
    if not cache_directory:
        return
    import time

    # Taken here, not in the thread: the first submission may beat the thread
    # to its first line.  The slack absorbs file systems (NFS) whose
    # modification times are only accurate to the second.
    started = time.time() - 2.0
    with _watchdogs_lock:
        if executor in _watchdogs:
            return
        thread = threading.Thread(
            target=_watch,
            args=(weakref.ref(executor), cache_directory, started),
            name=f"aiflow-queue-watch-{cache_directory}",
            daemon=True,
        )
        _watchdogs[executor] = thread
    thread.start()


def _watch(executor_ref, cache_directory: str, started: float) -> None:
    import os
    import time

    seen_alive: set = set()
    delivered: set = set()  # keys whose QueueJobDied sits in ``_o.h5``
    while True:
        # Read at each look, not bound once, so a test can shorten it.
        time.sleep(WATCH_INTERVAL_S)
        executor = executor_ref()
        if executor is None:
            return
        non_modal = is_non_modal(executor)
        del executor  # never keep the executor alive across the sleep

        for key in list(delivered):
            # Delivered one look ago: executorlib has long since read it.
            with contextlib.suppress(OSError):
                os.remove(os.path.join(cache_directory, f"{key}_o.h5"))
            delivered.discard(key)
        if non_modal:
            continue  # nothing waits on these futures

        try:
            names = os.listdir(cache_directory)
        except OSError:
            continue
        for name in names:
            if not name.endswith("_i.h5"):
                continue
            key = name[: -len("_i.h5")]
            if os.path.exists(os.path.join(cache_directory, f"{key}_o.h5")):
                continue
            try:
                _check_task(cache_directory, key, started, seen_alive, delivered)
            except Exception:  # noqa: BLE001 - a watchdog must outlive one bad file
                logger.debug("Queue watchdog could not check %s", key, exc_info=True)


def _check_task(cache_directory, key, started, seen_alive, delivered) -> None:
    import os

    status = queue_status_for(cache_directory, key)
    if status["queue_id"] is None or status["queue_status"] in ("", "unknown"):
        return
    if status["queue_status"] != "gone":
        seen_alive.add(key)
        return
    submitted = os.path.getmtime(os.path.join(cache_directory, f"{key}_i.h5"))
    if key not in seen_alive and submitted < started:
        return  # dead before the watch began: not a job anyone here waits on

    report = dead_submission(cache_directory, key, label=key[:16])
    if report is None:
        return
    seen_alive.discard(key)
    error = QueueJobDied(label=key[:16], report=report)
    logger.warning("%s", error)
    _deliver_error(cache_directory, key, error)
    delivered.add(key)


def _deliver_error(cache_directory: str, key: str, error: Exception) -> None:
    """Write *error* as the task's result, the way a compute job writes one.

    Written under another name and renamed, like executorlib's own backend
    does, so its scheduler never reads a half-written file.
    """
    import os

    from executorlib.standalone.hdf import dump

    partial = os.path.join(cache_directory, f"{key}_r.h5")
    dump(file_name=partial, data_dict={"error": error})
    os.rename(partial, os.path.join(cache_directory, f"{key}_o.h5"))


#: Executor object -> True, for executors built with ``non_modal=True``.  Weak
#: for the same reason as ``cancellation._stoppers``: remembering a preference
#: must not keep a queue connection alive past its last real reference.
_non_modal: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: Thread-local, not global — see ``cancellation._active``.  Holds the
#: run-level ``wait=False`` flag and the executors this run has submitted to
#: without waiting.
_active = threading.local()


def mark_non_modal(executor) -> None:
    """Remember that *executor* was built to submit without waiting.

    Registered from the node library rather than passed through ``core`` for
    the same reason as :func:`aiflow.core.cancellation.attach_stopper`: the flag is a
    property of the executor the user configured, and ``core`` must not import
    executorlib to find it out.
    """
    try:
        _non_modal[executor] = True
    except TypeError:  # pragma: no cover - not weak-referenceable
        logger.debug("Cannot mark %r non-modal", type(executor).__name__)


def is_non_modal(executor) -> bool:
    """Whether *executor* was built with ``non_modal=True``."""
    try:
        return bool(_non_modal.get(executor, False))
    except TypeError:  # pragma: no cover - unhashable executor
        return False


@contextlib.contextmanager
def publish_non_modal(wait):
    """Publish this run's ``wait`` flag for the duration.

    ``wait=None`` inherits whatever is already published rather than clearing
    it: a GroupNode running its subgraph calls ``Graph.run()`` with no opinion
    of its own, and must not turn the outer ``wf.run(wait=False)`` back into a
    blocking run.
    """
    if wait is None:
        yield
        return
    previous = getattr(_active, "non_modal", None)
    _active.non_modal = not wait
    try:
        yield
    finally:
        _active.non_modal = previous


def run_is_non_modal() -> bool:
    """Whether the run on this thread was started with ``wait=False``."""
    return bool(getattr(_active, "non_modal", False))


@contextlib.contextmanager
def publish_retry(retry):
    """Publish this run's ``retry`` flag for the duration.

    Thread-local and inherited by nested runs, exactly like
    :func:`publish_non_modal`: a GroupNode running its subgraph passes
    ``retry=None`` and must not cancel the retry the user asked for outside.
    """
    if not retry:
        yield
        return
    previous = getattr(_active, "retry", False)
    _active.retry = True
    try:
        yield
    finally:
        _active.retry = previous


def run_is_retry() -> bool:
    """Whether the run on this thread was started with ``retry=True``."""
    return bool(getattr(_active, "retry", False))


class RunNode:
    """The node a graph is executing right now, and the store the run uses.

    Published by :meth:`Graph._execute_nodes` around each node's execution, so
    that a node which runs *other* nodes — a sweep running its template once per
    cell, a GroupNode running its subgraph — reaches the run's store, links what
    it stores to itself, and names the executor its cells go to.  The template
    cannot find any of that through its own ``_graph``: nodes are shared
    between a graph and its copies, and the GUI runs a copy.

    ``enclosing`` is the run node that was current when this one was published:
    the GroupNode whose subgraph this run belongs to, if any.  ``keys`` are the
    run's :class:`~aiflow.core.identity.Keys`, which a sweep keys its cells with.

    Hashes are computed on first use; most nodes never ask.
    """

    def __init__(self, graph, node, store, keys, enclosing=None):
        self.graph = graph
        self.node = node
        self.store = store
        self.keys = keys
        self.enclosing = enclosing
        self._hash = None
        self._executor_hash = None

    @property
    def node_hash(self) -> str | None:
        if self._hash is None:
            self._hash = recovery_hash(self.node, keys=self.keys)
        return self._hash

    @property
    def executor_hash(self) -> str | None:
        """Hash of the node wired into this node's ``executor`` port."""
        if self._executor_hash is None:
            for edge in getattr(self.graph, "edges", []):
                if edge.target == self.node.label and edge.targetHandle == "executor":
                    source = self.graph.nodes.get(edge.source)
                    if source is not None:
                        self._executor_hash = recovery_hash(source, keys=self.keys)
                    break
        return self._executor_hash


def run_store(node):
    """The store *node* check-points into: the store of the run executing it,
    or else the store a run of its graph would use.

    The run's comes first because a node inside a GroupNode belongs to the
    subgraph, which names no store of its own.
    """
    run = current_run_node()
    if run is not None and run.node is node:
        return run.store
    return resolve_store(getattr(node, "_graph", None))


def resolve_recording(graph) -> bool:
    """Whether a run of *graph* saves anything: its ``storage_enabled``, or
    else that of the graph of the nearest enclosing run that sets it, or else
    ``True``."""
    run = current_run_node()
    while True:
        flag = getattr(graph, "_recording_enabled", None)
        if flag is not None:
            return flag
        if run is None:
            return True
        graph, run = run.graph, run.enclosing


@contextlib.contextmanager
def publish_run_node(graph, node, store, keys):
    """Publish *node* as the one *graph* is executing into *store*, with the
    run's *keys*, for the duration."""
    previous = getattr(_active, "run_node", None)
    _active.run_node = RunNode(graph, node, store, keys, enclosing=previous)
    try:
        yield
    finally:
        _active.run_node = previous


def current_run_node() -> "RunNode | None":
    """The node the graph on this thread is executing, or ``None``."""
    return getattr(_active, "run_node", None)


def executor_cache_directory(executor) -> str:
    """The directory *executor* tells its compute jobs to write results into.

    ``""`` when there is none — an in-process executor keeps its results in
    memory, and there is no file for a later run to come back to.
    """
    try:
        info = getattr(executor, "info", None) or {}
        return (info.get("executor_kwargs") or {}).get("cache_directory", "") or ""
    except Exception:  # pragma: no cover - defensive, info is a property
        return ""


def wait_for_queue_id(
    cache_directory: str, node_hash: str, timeout: float = QUEUE_ID_TIMEOUT_S
):
    """Block until the scheduler has given this task a job id, or give up.

    ``submit()`` returns as soon as the task is on executorlib's internal
    queue; the ``sbatch`` happens on its background thread a moment later.  A
    non-modal run has to wait for that much — it is about to tell the user what
    was queued, and about to release the executor — but no longer.

    Returns the job id, or ``None`` on timeout or a pressed Stop, in which case
    the submission is still good and only the report is poorer.
    """
    import time

    from .cancellation import is_cancelled

    if not cache_directory or not node_hash:
        return None
    deadline = time.monotonic() + timeout
    while True:
        report = queue_status_for(cache_directory, node_hash)
        if report["queue_id"] is not None:
            return report["queue_id"]
        if time.monotonic() >= deadline:
            logger.warning(
                "No job id for '%s' after %.0fs; it was submitted, but this "
                "run cannot say under which id.",
                node_hash[:16],
                timeout,
            )
            return None
        if is_cancelled():
            return None
        time.sleep(0.2)


def release_executor(executor) -> None:
    """Let go of *executor* without disturbing the jobs it submitted.

    Necessary, not merely tidy: the thread executorlib uses to run ``sbatch``
    is not a daemon and its loop only ends on a shutdown item, and CPython
    joins non-daemon threads *before* running ``atexit`` handlers.  A script
    that submits non-modally and returns would therefore hang forever at exit
    unless the executor is shut down here.

    ``cancel_futures`` stays False on purpose — that flag, and only that flag,
    is what makes executorlib ``scancel`` the jobs it submitted.  With it off,
    shutdown merely detaches the futures, which is exactly the fire-and-forget
    the caller asked for.
    """
    shutdown = getattr(executor, "shutdown", None)
    if not callable(shutdown):
        return
    try:
        shutdown(wait=False, cancel_futures=False)
    except Exception:
        logger.debug(
            "Could not release %s after a non-modal run",
            type(executor).__name__,
            exc_info=True,
        )


@contextlib.contextmanager
def collect_executors():
    """Release every executor this run submitted to without waiting.

    Installed by :meth:`Graph._execute_nodes` around the whole work list rather
    than by the submitting node, because several nodes may share one executor:
    releasing after the first would leave the second nowhere to submit.  A
    nested run (a GroupNode driving its subgraph) gets a list of its own, so it
    can only release what it used itself.
    """
    previous = getattr(_active, "used_executors", None)
    _active.used_executors = used = []
    try:
        yield used
    finally:
        _active.used_executors = previous
        for executor in used:
            release_executor(executor)


def _note_executor(executor) -> None:
    """Remember *executor* for release at the end of the run, if one is open."""
    used = getattr(_active, "used_executors", None)
    if used is None:
        # No run context — a bare ``node.run()``.  Nothing else will submit to
        # this executor, so let go of it now rather than leaking the thread.
        release_executor(executor)
        return
    if not any(e is executor for e in used):
        used.append(executor)


def _guard_dead_submission(
    label: str, cache_directory: str, node_hash: str, *, non_modal: bool
) -> None:
    """Refuse to submit over a job that died, unless this run is a retry.

    Raises :class:`QueueJobFailed` for the refusal.  With ``retry=True`` it
    clears the way instead — archiving the dead job's working directory — so
    that the submission below is a first submission again.
    """
    if not cache_directory or not node_hash:
        # Nothing to come back to and nothing to check: an in-process executor
        # keeps its results in memory, and there is no earlier job to protect.
        return

    dead = dead_submission(cache_directory, node_hash, label=label)
    if dead is None:
        return

    if run_is_retry():
        outcome = clear_submission(cache_directory, node_hash, dead)
        logger.warning(
            "Retrying '%s' after %s ended as %s. The dead job's working "
            "directory is kept at %s.",
            label,
            f"job {dead['queue_id']}" if dead["queue_id"] else "its job",
            dead.get("state") or "an unknown state",
            outcome["archived"] or "(nothing to archive)",
        )
        return

    # Once per job, not once per attempt to run: the user may press Run several
    # times before reading the message, and a history of identical entries
    # would bury the one attempt that matters.
    if not any(
        entry.get("queue_id") == dead["queue_id"]
        for entry in attempt_history(cache_directory, node_hash)
    ):
        record_attempt(cache_directory, node_hash, dead)
    raise QueueJobFailed(label=label, report=dead, non_modal=non_modal)


def run_on_executor(node, executor, fn, kwargs, *, label: str, node_hash=None):
    """Run ``fn(**kwargs)`` on *executor* on behalf of *node*.

    The single submit path, shared by :class:`FunctionNode` and by a GroupNode
    sending its whole subgraph away, so that recovery and the non-modal option
    work the same for both.

    Modal (the default) is unchanged: check-point the node, then block in
    :func:`aiflow.core.cancellation.submit_and_wait` so Stop still reaches the job.

    Non-modal — ``SlurmExecutor(non_modal=True)`` or ``wf.run(wait=False)`` —
    never blocks:

    * the result is already in the cache — return it, and the node simply
      succeeds;
    * the job is still out from an earlier run — raise :class:`NodeSubmitted`
      *without* resubmitting, because two jobs writing one cache entry is worse
      than waiting;
    * otherwise check-point it, submit, wait only for the job id, and raise
      :class:`NodeSubmitted`.

    Falls back to blocking, with a warning, when the executor has no cache
    directory or the node has no stable hash: without a file to come back to,
    walking away would lose the work rather than park it.
    """
    from .cancellation import submit_and_wait, submit_detached

    submit_kwargs = executorlib_submit_kwargs(node, executor, node_hash)
    wanted = is_non_modal(executor) or run_is_non_modal()

    def _modal():
        if submit_kwargs:
            record_submission(node, node_hash=node_hash)
        return submit_and_wait(
            executor, fn, kwargs, label=label, submit_kwargs=submit_kwargs
        )

    hash_ = recovery_hash(node, node_hash)
    cache_directory = executor_cache_directory(executor)

    # Did the last job under this key die?  Asked on *both* paths, because the
    # resubmission this guards against is executorlib's own: its spawner
    # resubmits whenever the recorded job is no longer in the queue
    # (``spawner_pysqa``), and its file scheduler re-runs whenever ``_o.h5`` is
    # missing.  Modal or not, the second attempt would be as doomed as the
    # first and would overwrite the evidence of it.
    try:
        _guard_dead_submission(label, cache_directory, hash_, non_modal=wanted)
    except QueueJobFailed:
        # Nothing was submitted, so nothing else will use this executor on this
        # node's behalf.  Hand it to the run to be released — otherwise the
        # refusal leaves executorlib's submit thread, which is not a daemon,
        # running forever, and a script that reports a dead job would hang at
        # exit instead of printing the report.  Same reason as the
        # ``_note_executor`` below; only the path is different.
        _note_executor(executor)
        raise

    if not wanted:
        return _modal()

    if not hash_ or not cache_directory:
        logger.warning(
            "'%s' was asked to run without waiting, but a %s keeps its results "
            "in memory%s — waiting for it instead, because nothing would be "
            "left to collect afterwards.",
            label,
            type(executor).__name__,
            "" if cache_directory else " (no cache directory)",
        )
        return _modal()

    _note_executor(executor)

    ready, result = collect_from_cache(cache_directory, hash_)
    if ready:
        logger.info(
            "'%s' was already computed by the queue (cache key %s); collected "
            "it instead of submitting again.",
            label,
            hash_[:16],
        )
        return result

    # Already submitted under this cache key?  Asked of the cache directory and
    # the scheduler rather than of the database, because both are right here
    # and neither depends on the row having been written.  Only a scheduler
    # that positively does not know the job allows a resubmission: "unknown"
    # means pysqa could not tell us, and two jobs writing one cache entry is a
    # worse answer than one report too many.
    report = queue_status_for(cache_directory, hash_)
    if report["queue_id"] is not None and report["queue_status"] != "gone":
        raise NodeSubmitted(
            label=label,
            node_hash=hash_,
            cache_directory=cache_directory,
            queue_id=report["queue_id"],
            resubmitted=False,
        )

    record_submission(node, node_hash=hash_)
    try:
        submit_detached(executor, fn, kwargs, label=label, submit_kwargs=submit_kwargs)
    except RuntimeError as error:
        raise RuntimeError(
            f"Cannot submit '{label}': this executor has already been released "
            f"after a non-modal submission. Build a new one — inside a workflow "
            f"that happens by itself, since the executor node runs afresh on "
            f"every run."
        ) from error

    queue_id = wait_for_queue_id(cache_directory, hash_)
    raise NodeSubmitted(
        label=label,
        node_hash=hash_,
        cache_directory=cache_directory,
        queue_id=queue_id,
        resubmitted=True,
    )
