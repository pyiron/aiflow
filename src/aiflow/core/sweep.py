"""The engine under the stdlib's sweeps and loops: run a template node repeatedly.

The higher-order nodes in :mod:`aiflow.core.stdlib.controls` (``Map``,
``Reduce``, …) receive a *template* node through a ``Node``-typed port and run
it once per value.  The machinery for that lives here, in core, because it is
tied to storage and remote execution: per-cell rows in the database, cluster
check-pointing and recovery.  :func:`run_sweep` is public, for node libraries
that build their own sweeps on it (a DataFrame of the cells, say).
"""

import logging
from concurrent.futures import Future, as_completed
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from typing import Any

from aiflow.core.identity import Keys
from aiflow.core.node import inject_executor_resource_kwargs
from aiflow.core.result_store import (
    CheckpointStore,
    ResultStore,
    keeps_outputs,
    resolve_store,
    run_cached,
)


def _is_sequence(value) -> bool:
    """Whether *value* is a tuple, list, numpy array or similar — not text."""
    return (
        not isinstance(value, (str, bytes, dict))
        and hasattr(value, "__len__")
        and hasattr(value, "__getitem__")
    )


# ---------------------------------------------------------------------------
# Per-iteration content-addressed storage for higher-order nodes
# ---------------------------------------------------------------------------
#
# Higher-order nodes (Map, Reduce) execute a *template* node once per swept
# value.  When the template opts into storage (``store=True``) each cell goes
# through :func:`aiflow.core.result_store.run_cached`, as a node of a graph
# does: distinct input value -> distinct key -> its own stored result.  A store
# that keeps rows (a ``CheckpointStore``) also gets a ``master_hash`` link back
# to the sweep that ran the cell, which recovers per-iteration provenance and
# lets the Database panel list a sweep's cells.
#
# The store is the one of the graph *running the sweep*, published as
# ``aiflow.core.remote_cache.current_run_node()`` — not ``template._graph``,
# which after ``Graph.copy()`` (the GUI always runs a copy) points at a graph
# without one.  Outside a graph run it is the store a run of the template's
# graph would use.  ``storage_enabled = False`` on the workflow turns saving off.
#
# With an out-of-process executor (Slurm, Flux, process pools) the store never
# travels with the task — a database cannot be pickled and carries
# credentials.  Restore and storage then run on the client, around each
# submission; see ``_restore_on_client`` / ``_store_on_client``.  On a cluster
# executor with a ``CheckpointStore`` every cell is also check-pointed and
# submitted under its own key, whether or not the template stores, so a crashed
# client loses nothing: see ``_submit_cells``.


@dataclass(frozen=True)
class _CellStorage:
    """Where the cells of one sweep are stored.

    *record* is the run's ``Workflow.storage_enabled``; *parent_hash* is what
    each cell's row links back to, ``None`` for a store without rows; *keys*
    are the run's, which each cell is keyed with, or fresh ones.
    """

    store: ResultStore
    record: bool
    parent_hash: str | None
    keys: Keys = field(default_factory=Keys)


def _cell_storage(node) -> _CellStorage:
    """The storage of the cells a sweep of *node* runs: the store of the graph
    run executing the sweep or, outside one, of a run of *node*'s graph."""
    from aiflow.core.remote_cache import current_run_node, resolve_recording

    run = current_run_node()
    graph = run.graph if run is not None else getattr(node, "_graph", None)
    store = resolve_store(None if run is not None else graph)
    keys = _run_keys()
    parent_hash = (
        _parent_hash(node, keys) if isinstance(store, CheckpointStore) else None
    )
    return _CellStorage(store, resolve_recording(graph), parent_hash, keys)


def _run_keys() -> Keys:
    """The keys of the graph run executing the sweep, or fresh ones outside
    one."""
    from aiflow.core.remote_cache import current_run_node

    run = current_run_node()
    return run.keys if run is not None else Keys()


def _run_cell(node, cells: _CellStorage | None, swept: dict) -> Any:
    """Run one cell, restoring it from or saving it to *cells* when the
    template keeps its outputs.  *swept* are the cell's swept values
    (:func:`_set_sweep_inputs`), which its key is taken with.

    Without *cells* (a worker that has no store), or when the template does not
    store, this is exactly ``node.run()``.
    """
    if cells is None or not keeps_outputs(node, False):
        return node.run()

    def run():
        # After ``node.run()``, which starts a new run record.
        node.run()
        node.run_info.parent_hash = cells.parent_hash

    run_cached(
        node,
        cells.store,
        run,
        is_terminal=False,
        record=cells.record,
        keys=cells.keys,
        inputs=swept,
    )
    return node._collect_outputs()


def _sweep_labels(input_label: str) -> list[str]:
    """Split a comma-separated ``input_label`` into the swept port names.

    ``"x"`` sweeps one port; ``"task_index, model, rep"`` sweeps three at once,
    in which case every swept value is a tuple with one entry per label, or a
    dict keyed by label.  It stays a plain string so the GUI can render it as
    an editable text field — and so the canvas knows, without running anything,
    which ports of the template the sweep sets (it hides them).
    """
    return [label.strip() for label in str(input_label).split(",") if label.strip()]


def _check_sweep_values(labels: list[str], values) -> None:
    """Fail before the first iteration — and before anything is queued — when a
    multi-label sweep is handed values of the wrong shape."""
    if len(labels) < 2:
        return
    for idx, value in enumerate(values):
        if isinstance(value, dict):
            missing = [label for label in labels if label not in value]
            extra = [key for key in value if key not in labels]
            if missing or extra:
                raise ValueError(
                    f"values[{idx}] has keys {sorted(value)} but input_label is "
                    f"{', '.join(labels)!r} (missing {missing}, extra {extra})"
                )
        elif not _is_sequence(value) or len(value) != len(labels):
            raise ValueError(
                f"values[{idx}] = {value!r} does not match input_label "
                f"{', '.join(labels)!r}: expected a tuple of {len(labels)} entries "
                "or a dict keyed by label"
            )


def _sweep_items(labels: list[str], value) -> list:
    """The per-label entries of one multi-label sweep value, in label order."""
    if isinstance(value, dict):
        return [value[label] for label in labels]
    return list(value)


def _set_sweep_inputs(node, input_label: str, value) -> dict:
    """Set the swept port(s) of *node* — one value per label in *input_label*.

    Returns the values the ports took, by label: what the cell is keyed with.
    """
    labels = _sweep_labels(input_label)
    items = [value] if len(labels) == 1 else _sweep_items(labels, value)
    for label, item in zip(labels, items):
        node.inputs.__setattr__(label, item)
    return {label: node.inputs.ports[label].value for label in labels}


def _warn_about_set_swept_ports(node, labels: list[str]) -> None:
    """Say so when a port the sweep overwrites was given a value on the template.

    The value never reaches a computation — every cell sets the port — so an
    edit there silently does nothing.  The canvas hides these ports; code that
    sets them anyway gets this warning.
    """
    from aiflow.core.node import NotData, _differs_from_default

    for label in labels:
        port = node.inputs.ports.get(label)
        if port is None or port.connected or port._value is NotData:
            continue
        if _differs_from_default(port._value, port.default):
            logging.warning(
                "'%s.%s' = %r is ignored: the sweep sets it for every cell. "
                "Change it where the sweep values come from.",
                getattr(node, "label", node),
                label,
                port._value,
            )


def _run_cell_closure(node, input_label, value, cells):
    """Module-level (picklable) worker for the parallel iteration path."""
    swept = _set_sweep_inputs(node, input_label, value)
    return _run_cell(node, cells, swept)


def _cell_copy(node):
    """A copy of *node* for one cell run concurrently with others in-process."""
    try:
        return node.copy()
    except Exception as exc:  # noqa: BLE001 — fall back to the old behaviour
        logging.warning(
            "Could not copy '%s' for a parallel cell (%s); cells share one "
            "node and may see each other's inputs.",
            getattr(node, "label", node),
            exc,
        )
        return node


def _runs_in_process(executor) -> bool:
    """Whether *executor* runs tasks in threads of this process.

    Only then may a task share objects that cannot be pickled — the database
    handle above all.  Every other executor (process pools, executorlib's
    Slurm and Flux executors) serialises what it is given.
    """
    from concurrent.futures import ThreadPoolExecutor

    return isinstance(executor, ThreadPoolExecutor)


def _check_picklable(node, values) -> None:
    """Raise now, on the canvas, if a sweep cannot be sent to its executor.

    executorlib serialises a task in a background thread; when that fails the
    thread dies without a trace and the sweep hangs.  One trial serialisation
    turns that into an error naming the template.
    """
    import cloudpickle

    try:
        cloudpickle.dumps((node, list(values)))
    except Exception as exc:
        raise TypeError(
            f"cannot send '{getattr(node, 'label', node)}' to the executor: one "
            f"of its inputs or swept values cannot be pickled ({exc})"
        ) from exc


def _restore_on_client(node, input_label, value, cells):
    """A completed future holding the stored outputs of this cell, or ``None``.

    The lookup is :func:`run_cached`'s; it runs nothing here, because the
    cell runs on the executor if it is not stored.
    """
    swept = _set_sweep_inputs(node, input_label, value)
    if not run_cached(
        node,
        cells.store,
        lambda: None,
        is_terminal=False,
        record=False,
        keys=cells.keys,
        inputs=swept,
    ):
        return None
    future = Future()
    future.set_result(node._collect_outputs())
    return future


def _store_on_client(out, node, input_label, value, cells, cache_directory=None):
    """Save one remotely computed cell, as :func:`_run_cell` does in-process.

    A template that does not store saves only a record of the run, if the
    store keeps records: the completion of a cell that was check-pointed for
    recovery.  The cell never ran on this side, so its user, start time and the
    job's runtime come from its check-point row and *cache_directory*.
    """
    from aiflow.core.node import set_node_outputs
    from aiflow.core.remote_cache import carry_over_provenance

    swept = _set_sweep_inputs(node, input_label, value)
    key = cells.keys.of(node, swept)
    carry_over_provenance(node, cells.store, key, cache_directory)
    node.run_info.parent_hash = cells.parent_hash
    run_cached(
        node,
        cells.store,
        lambda: set_node_outputs(node, out),
        is_terminal=False,
        record=cells.record,
        keys=cells.keys,
        inputs=swept,
    )


def _parent_hash(node, keys: Keys):
    """Hash of the sweep running *node* — what each cell row links to.

    Falls back to the template's own hash outside a graph run, where nothing
    names the sweep.
    """
    from aiflow.core.remote_cache import current_run_node

    run = current_run_node()
    if run is not None and run.node is not node and run.node_hash:
        return run.node_hash
    try:
        return keys.of(node)
    except Exception:  # noqa: BLE001 — provenance link is best-effort
        return None


def _cells_are_recoverable(node, executor) -> bool:
    """Whether cells of *node* can be check-pointed and collected later.

    That needs an executorlib executor with a cache directory to come back to,
    and a function node — its function, called with its resolved inputs, is
    what goes to the queue, so the cache holds exactly what a node-level
    submission would and the Database panel can collect it the same way.
    """
    from aiflow.core.remote_cache import (
        executor_cache_directory,
        is_recoverable_executor,
    )

    return (
        is_recoverable_executor(executor)
        and bool(executor_cache_directory(executor))
        and callable(getattr(node, "func", None))
        and callable(getattr(node, "_call_inputs", None))
    )


def _submit_cells(node, input_label, values, executor, cells, stores, to_store) -> dict:
    """Submit every cell of a sweep so that it survives the client.

    Per cell, keyed on the cell's own hash (the template with the swept inputs
    set — the key per-cell storage uses too):

    * outputs already stored, or a result already in the executor cache —
      use it, submit nothing;
    * the last job under this key died — report it for this cell instead of
      submitting a second doomed job (``retry=True`` clears the way);
    * otherwise check-point a ``Submitted`` row (linked to the sweep and to
      the executor node, so the Database panel can collect it) and submit
      under that key.  A job still out from an earlier session is re-attached
      by executorlib itself, which finds the key's queue id in the cache.

    A non-modal run (``SlurmExecutor(non_modal=True)``, ``wf.run(wait=False)``)
    does not wait: once every cell is either done or in the queue, the sweep
    is check-pointed and :class:`~aiflow.core.remote_cache.NodeSubmitted` raised.  A
    later run picks up what has finished.

    Returns ``{future: (index, value)}``; the futures whose cells are saved on
    completion are added to *to_store* for the result loop.
    """
    from aiflow.core.cancellation import _submit
    from aiflow.core.remote_cache import (
        NodeSubmitted,
        QueueJobFailed,
        _guard_dead_submission,
        _note_executor,
        collect_from_cache,
        current_run_node,
        executor_cache_directory,
        is_non_modal,
        queue_status_for,
        record_submission,
        run_is_non_modal,
        stamp_submission,
        wait_for_queue_id,
    )

    run = current_run_node()
    executor_hash = run.executor_hash if run is not None else None
    cache_directory = executor_cache_directory(executor)
    non_modal = is_non_modal(executor) or run_is_non_modal()

    def done(result):
        future = Future()
        future.set_result(result)
        return future

    def failed(exc):
        future = Future()
        future.set_exception(exc)
        return future

    futures: dict = {}
    pending: list[str] = []
    submitted_now = False
    for idx, value in enumerate(values):
        swept = _set_sweep_inputs(node, input_label, value)
        label = f"{getattr(node, 'label', 'cell')}[{idx}]"
        try:
            cell_hash = cells.keys.of(node, swept)
        except Exception:  # noqa: BLE001 — unhashable: run it unrecoverably
            cell_hash = None
        if cell_hash is None:
            futures[
                executor.submit(_run_cell_closure, node, input_label, value, None)
            ] = (idx, value)
            continue

        if stores:
            restored = _restore_on_client(node, input_label, value, cells)
            if restored is not None:
                futures[restored] = (idx, value)
                continue

        ready, result = collect_from_cache(cache_directory, cell_hash)
        if ready:
            future = done(result)
            futures[future] = (idx, value)
            to_store.add(future)
            continue

        try:
            _guard_dead_submission(
                label, cache_directory, cell_hash, non_modal=non_modal
            )
        except QueueJobFailed as exc:
            futures[failed(exc)] = (idx, value)
            continue

        if non_modal:
            report = queue_status_for(cache_directory, cell_hash)
            if report["queue_id"] is not None and report["queue_status"] != "gone":
                pending.append(cell_hash)  # still out from an earlier run
                continue

        stamp_submission(node)
        record_submission(
            node,
            cells.store,
            node_hash=cell_hash,
            executor_hash=executor_hash,
            master_hash=cells.parent_hash,
            show_status=False,
        )
        kwargs, _ = node._call_inputs()
        future = _submit(
            executor,
            node.func,
            kwargs,
            {"resource_dict": {"cache_key": cell_hash}},
        )
        submitted_now = True
        if non_modal:
            wait_for_queue_id(cache_directory, cell_hash)
            pending.append(cell_hash)
            continue
        futures[future] = (idx, value)
        to_store.add(future)

    if pending:
        _note_executor(executor)
        sweep = run.node if run is not None else node
        sweep_hash = run.node_hash if run is not None else cells.parent_hash
        if run is not None and sweep_hash:
            record_submission(sweep, cells.store, node_hash=sweep_hash)
        raise NodeSubmitted(
            label=f"{getattr(sweep, 'label', 'sweep')} ({len(pending)} cell(s))",
            node_hash=sweep_hash or "",
            cache_directory=cache_directory,
            queue_id=None,
            resubmitted=submitted_now,
        )
    return futures


@contextmanager
def _swept_ports_restored(node, labels: list[str]):
    """Put the swept ports of *node* back as they were once the sweep is done.

    The swept ports are set on the template for each cell, so without this the
    template would end the sweep holding the last cell's values.  It would
    carry them into the sweep's hash — making the next run's cache key depend
    on run history — and, on the canvas, into ports the user cannot see.
    """
    saved = {
        label: (port._value, port.ready)
        for label in labels
        if (port := node.inputs.ports.get(label)) is not None
    }
    try:
        yield
    finally:
        for label, (value, ready) in saved.items():
            port = node.inputs.ports[label]
            port._value = value
            port.ready = ready


def run_sweep(
    node,
    input_label: str,
    values,
    copy_results=True,
    collect_errors=False,
    debug=False,
    executor=None,
) -> tuple[list, list, list[str | None]]:
    """Run *node* once per value of *values*, setting the port(s) *input_label*.

    Returns ``(outputs, inputs, errors)``, one entry per value and in its
    order: the cell's output, its swept value and its error message (``None``
    on success).  With *collect_errors* a failing cell yields ``None`` and its
    message; without it, the first failure raises.

    This is the engine of :func:`Map`, with per-cell storage and cluster
    recovery; the template ends the sweep exactly as it started.
    """
    labels = _sweep_labels(input_label)
    _check_sweep_values(labels, values)
    _warn_about_set_swept_ports(node, labels)
    with _swept_ports_restored(node, labels):
        return _run_sweep_unguarded(
            node,
            input_label,
            values,
            copy_results=copy_results,
            collect_errors=collect_errors,
            debug=debug,
            executor=executor,
        )


def _run_sweep_unguarded(
    node,
    input_label: str,
    values,
    copy_results=True,
    collect_errors=False,
    debug=False,
    executor=None,
) -> tuple[list, list, list[str | None]]:
    out_lst = []
    inp_lst = []
    err_lst: list[str | None] = []

    cells = _cell_storage(node)

    # futures of remotely computed cells to save on this thread
    to_store: set = set()
    # The executor lives on the sweep, not on the template, so a GroupNode
    # template never injects its resource kwargs (threads_per_core, …) itself.
    # Both parallel branches below carry the injected values: the in-process
    # one copies the template per cell, the other pickles it.
    inject_executor_resource_kwargs(node, executor)
    if executor is None:
        # Sequential execution
        for value in values:
            swept = _set_sweep_inputs(node, input_label, value)
            try:
                out = _run_cell(node, cells, swept)
                if copy_results:
                    out = copy(out)
                err = None
            except Exception as e:
                if collect_errors:
                    out = None
                    err = f"{type(e).__name__}: {e}"
                else:
                    raise
            out_lst.append(out)
            inp_lst.append(value)
            err_lst.append(err)
            if debug:
                print(f"iterating over {input_label} = {value}, out={out}")
                print("out list: ", [id(o) for o in out_lst])
    elif _runs_in_process(executor):
        # Parallel execution in threads of this process: the store is shared
        # in memory, so per-iteration storage happens in the worker.
        # Every cell gets its own copy of the template: with one shared node,
        # concurrent cells overwrite each other's inputs and outputs between
        # setting them and reading them back.  The copy shares the input
        # *values* — an engine stays one engine — only the ports are its own.
        futures = {
            executor.submit(
                _run_cell_closure, _cell_copy(node), input_label, value, cells
            ): (
                idx,
                value,
            )
            for idx, value in enumerate(values)
        }
    else:
        # Parallel execution in other processes or batch jobs.  Only the node and
        # the swept value cross over: a database handle holds locks and
        # credentials, and an executor that cannot serialise an argument (such
        # as executorlib's background thread) dies silently, leaving the sweep
        # waiting forever on futures that never complete.  Storage runs here on
        # the client instead, around each submission.
        _check_picklable(node, values)
        stores = keeps_outputs(node, False)
        if (
            cells.record
            and isinstance(cells.store, CheckpointStore)
            and _cells_are_recoverable(node, executor)
        ):
            futures = _submit_cells(
                node, input_label, values, executor, cells, stores, to_store
            )
            values_iter = ()
        else:
            futures = {}
            values_iter = values
        for idx, value in enumerate(values_iter):
            restored = (
                _restore_on_client(node, input_label, value, cells) if stores else None
            )
            if restored is not None:
                futures[restored] = (idx, value)
                continue
            future = executor.submit(_run_cell_closure, node, input_label, value, None)
            if stores:
                to_store.add(future)
            futures[future] = (idx, value)

    if executor is not None:
        from aiflow.core.remote_cache import executor_cache_directory

        cache_directory = executor_cache_directory(executor)
        results = [None] * len(values)
        errors: list[str | None] = [None] * len(values)
        for future in as_completed(futures):
            idx, val = futures[future]
            try:
                out = future.result()
                if future in to_store:
                    _store_on_client(
                        out,
                        node,
                        input_label,
                        val,
                        cells,
                        cache_directory=cache_directory,
                    )
                if copy_results:
                    out = copy(out)
                err = None
            except Exception as e:
                if collect_errors:
                    out = None
                    err = f"{type(e).__name__}: {e}"
                else:
                    raise
            results[idx] = out
            errors[idx] = err
            if debug:
                print(f"Parallel iter: {input_label}={val}, out={out}")
        out_lst = results
        inp_lst = list(values)
        err_lst = errors

    return out_lst, inp_lst, err_lst


def run_fold(node, input_label: str, values, initial):
    """Fold *values* into one result with *node*, one value after another.

    *input_label* names two ports of *node*, ``"acc, x"``: the first gets the
    result so far (*initial* for the first value), the second the next value,
    and the node's output is the new result.  Each step is stored as its own
    row when the template opts into storage, as a cell of :func:`run_sweep`
    is; the template ends the fold exactly as it started.
    """
    labels = _sweep_labels(input_label)
    if len(labels) != 2:
        raise ValueError(
            f"input_label {input_label!r} must name two ports of the template: "
            "the result so far and the next value, e.g. 'acc, x'"
        )
    cells = _cell_storage(node)
    _warn_about_set_swept_ports(node, labels)
    result = initial
    with _swept_ports_restored(node, labels):
        for value in values:
            swept = _set_sweep_inputs(node, input_label, (result, value))
            result = copy(_run_cell(node, cells, swept))
    return result


def run_until(node, loop_variable: str, max_steps: int):
    """Run *node* repeatedly, feeding its result back, until it says it is done.

    *node* has an input port *loop_variable*, whose current value is the start,
    and two outputs: the next value of the loop variable and a boolean that
    ends the loop.  Returns ``(x, n_steps)``: the value from the step that
    ended the loop and how many steps ran.  Raises ``RuntimeError`` when
    *max_steps* steps did not end it.  Each step is stored as its own row when
    the template opts into storage; the template ends the loop exactly as it
    started.
    """
    if loop_variable not in node.inputs.ports:
        raise ValueError(
            f"{loop_variable!r} is not an input port of "
            f"'{getattr(node, 'label', node)}'; available ports: "
            f"{list(node.inputs.ports)}"
        )
    outputs = _output_labels(node)
    if len(outputs) != 2:
        raise ValueError(
            f"'{getattr(node, 'label', node)}' has the outputs {outputs}; a loop "
            "step needs two: the next value of the loop variable and a boolean "
            "that ends the loop"
        )
    cells = _cell_storage(node)
    x = node.inputs.ports[loop_variable].value
    with _swept_ports_restored(node, [loop_variable]):
        for n_steps in range(1, max_steps + 1):
            swept = _set_sweep_inputs(node, loop_variable, x)
            x, done = _run_cell(node, cells, swept)
            x = copy(x)
            if done:
                return x, n_steps
    raise RuntimeError(
        f"'{getattr(node, 'label', node)}' did not finish within {max_steps} steps"
    )


def _output_labels(node) -> list[str]:
    """The labels of *node*'s output ports, in order."""
    return [label for label in node.outputs.ports if label != "self"]


def sweep_records(node, input_label: str, values, executor=None) -> list[dict]:
    """Run a sweep like :func:`run_sweep` and return one flat dict per cell.

    A failing cell does not stop the sweep.  Each record has a key per swept
    label, a key per output port of *node* and ``"error"``: the message of a
    failed cell, whose outputs are ``None``, or ``None`` on success.  A swept
    label that is also an output, or is called ``error``, is keyed
    ``input_<label>``; an output called ``error`` is rejected before anything
    runs.  No pandas needed; a library turns the records into a table with
    ``pandas.DataFrame(records)``.
    """
    labels = _sweep_labels(input_label)
    output_labels = _output_labels(node)
    if "error" in output_labels:
        raise ValueError(
            f"'{getattr(node, 'label', node)}' has an output called 'error', "
            "which sweep records use for the error of a failed cell; rename it"
        )
    taken = {*output_labels, "error"}
    input_keys = [f"input_{label}" if label in taken else label for label in labels]
    outputs, inputs, errors = run_sweep(
        node, input_label, values, collect_errors=True, executor=executor
    )
    records = []
    for out, value, err in zip(outputs, inputs, errors):
        items = [value] if len(labels) == 1 else _sweep_items(labels, value)
        record = dict(zip(input_keys, items))
        if len(output_labels) == 1:
            record[output_labels[0]] = out
        else:
            record.update(
                zip(output_labels, out if err is None else [None] * len(output_labels))
            )
        record["error"] = err
        records.append(record)
    return records
