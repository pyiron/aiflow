"""Stopping a run part-way through.

A run started from the GUI executes on a worker thread and can be cancelled by
setting a ``threading.Event``.  Python cannot interrupt a call already in
progress, so cancellation is *cooperative*: the check happens between nodes, the
node currently executing runs to completion, and everything still queued is left
at :attr:`~aiflow.core.node.NodeStatus.CANCELLED`.

What is asserted here is what the user sees after pressing Stop: finished work
kept, nothing half-marked, and no exception that looks like a failure.
"""

import pickle
import threading

import pytest

from aiflow.core import GraphCancelled, NodeStatus, Workflow
from fixtures.nodes import Add, Mul

# --------------------------------------------------------------------------- #
#  Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def chain():
    """``a -> b -> c``: long enough that a stop can land in the middle."""
    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.c = Add(x=wf.b, y=100)
    return wf


@pytest.fixture
def wide():
    """``a``, then ``b1`` and ``b2`` side by side, then ``c``: a level of two."""
    wf = Workflow("wide")
    wf.a = Add(x=1, y=2)
    wf.b1 = Mul(x=wf.a, y=10)
    wf.b2 = Mul(x=wf.a, y=20)
    wf.c = Add(x=wf.b1, y=wf.b2)
    return wf


def stop_after(event, target_label, target_status=NodeStatus.SUCCESS):
    """A ``status_cb`` that sets *event* once *target_label* reaches a status.

    Stands in for the user pressing Stop at a precise moment; a real stop
    arrives from the IOLoop thread while the worker is inside a node.
    """
    seen = []

    def status_cb(label, status):
        seen.append((label, status))
        if label == target_label and status == target_status:
            event.set()

    status_cb.seen = seen
    return status_cb


def statuses(wf):
    return {label: n.last_run_status for label, n in wf._graph.nodes.items()}


# --------------------------------------------------------------------------- #
#  Cancelling                                                                  #
# --------------------------------------------------------------------------- #


def test_an_event_set_before_the_run_stops_it_before_the_first_node(
    chain, run_executor
):
    event = threading.Event()
    event.set()

    with pytest.raises(GraphCancelled) as excinfo:
        chain._graph.run(executor=run_executor, cancel=event)

    # The check sits at the *top* of the loop, so not one node started.
    assert excinfo.value.node_label == "a"
    assert statuses(chain) == {
        "a": NodeStatus.CANCELLED,
        "b": NodeStatus.CANCELLED,
        "c": NodeStatus.CANCELLED,
    }


def test_stopping_mid_run_keeps_what_already_finished(chain, run_executor):
    event = threading.Event()

    with pytest.raises(GraphCancelled) as excinfo:
        chain._graph.run(
            executor=run_executor, cancel=event, status_cb=stop_after(event, "a")
        )

    assert excinfo.value.node_label == "b"
    assert statuses(chain) == {
        "a": NodeStatus.SUCCESS,
        "b": NodeStatus.CANCELLED,
        "c": NodeStatus.CANCELLED,
    }
    # The result of the node that did run is still there.
    assert chain._graph.nodes["a"].outputs.result.value == 3


@pytest.mark.parametrize("stop_at", [None, "a"])
def test_stopping_before_a_level_of_two_cancels_both_and_what_follows(
    wide, run_executor, stop_at
):
    event = threading.Event()
    if stop_at is None:
        event.set()
    cb = stop_after(event, stop_at or "a")

    with pytest.raises(GraphCancelled):
        wide._graph.run(executor=run_executor, cancel=event, status_cb=cb)

    expected = NodeStatus.CANCELLED if stop_at is None else NodeStatus.SUCCESS
    assert statuses(wide) == {
        "a": expected,
        "b1": NodeStatus.CANCELLED,
        "b2": NodeStatus.CANCELLED,
        "c": NodeStatus.CANCELLED,
    }
    for label in statuses(wide):
        reported = [s for lbl, s in cb.seen if lbl == label]
        assert NodeStatus.RUNNING not in reported[-1:]


def test_the_node_executing_when_stop_arrives_still_finishes(chain, run_executor):
    """Stop lands while ``b`` is running; ``b`` completes, ``c`` never starts.

    This is the cooperative part made explicit: a stop cannot unwind a call that
    has already begun, so no node is ever left showing ``Running``.
    """
    event = threading.Event()
    cb = stop_after(event, "b", NodeStatus.RUNNING)

    with pytest.raises(GraphCancelled):
        chain._graph.run(executor=run_executor, cancel=event, status_cb=cb)

    assert statuses(chain) == {
        "a": NodeStatus.SUCCESS,
        "b": NodeStatus.SUCCESS,
        "c": NodeStatus.CANCELLED,
    }
    assert NodeStatus.RUNNING not in statuses(chain).values()


def test_no_node_is_left_reported_as_running(chain, run_executor):
    event = threading.Event()
    cb = stop_after(event, "a")

    with pytest.raises(GraphCancelled):
        chain._graph.run(executor=run_executor, cancel=event, status_cb=cb)

    # Whatever went Running was followed by a terminal status for that label.
    for label in ("a", "b", "c"):
        reported = [s for lbl, s in cb.seen if lbl == label]
        if NodeStatus.RUNNING in reported:
            assert reported[-1] != NodeStatus.RUNNING


def test_a_pull_can_be_cancelled_the_same_way(chain):
    event = threading.Event()

    with pytest.raises(GraphCancelled):
        chain._graph.pull_node("c", cancel=event, status_cb=stop_after(event, "a"))

    assert statuses(chain)["a"] == NodeStatus.SUCCESS
    assert statuses(chain)["c"] == NodeStatus.CANCELLED


# --------------------------------------------------------------------------- #
#  Not cancelling                                                              #
# --------------------------------------------------------------------------- #


def test_an_unset_event_changes_nothing(chain, run_executor):
    chain._graph.run(executor=run_executor, cancel=threading.Event())

    assert set(statuses(chain).values()) == {NodeStatus.SUCCESS}


def test_no_event_at_all_changes_nothing(chain):
    chain._graph.run()

    assert set(statuses(chain).values()) == {NodeStatus.SUCCESS}


def test_a_failure_is_still_a_failure_not_a_cancellation(chain, run_executor):
    """``GraphCancelled`` must not swallow real errors."""
    chain._graph.nodes["b"].func = lambda **kw: 1 / 0

    with pytest.raises(ZeroDivisionError):
        chain._graph.run(executor=run_executor, cancel=threading.Event())

    assert statuses(chain)["b"] == NodeStatus.FAILED


# --------------------------------------------------------------------------- #
#  The event is only borrowed                                                  #
# --------------------------------------------------------------------------- #


def test_the_event_is_not_left_attached_after_the_run(chain):
    chain._graph.run(cancel=threading.Event())

    assert chain._graph._cancel is None


def test_the_event_is_not_left_attached_after_a_cancelled_run(chain):
    event = threading.Event()
    event.set()

    with pytest.raises(GraphCancelled):
        chain._graph.run(cancel=event)

    assert chain._graph._cancel is None


def test_a_nested_run_restores_the_outer_event(chain):
    outer = threading.Event()
    inner = threading.Event()

    graph = chain._graph
    with graph._cancellation(outer):
        with graph._cancellation(inner):
            assert graph._cancel is inner
        assert graph._cancel is outer
    assert graph._cancel is None


def test_the_event_is_restored_even_when_the_run_raises(chain):
    outer = threading.Event()
    graph = chain._graph

    with graph._cancellation(outer):
        with pytest.raises(RuntimeError):
            with graph._cancellation(threading.Event()):
                raise RuntimeError("boom")
        assert graph._cancel is outer


def test_passing_none_leaves_an_inherited_event_alone(chain):
    """``None`` means "no opinion", not "clear it".

    ``pull_node`` is called from inside a run in a few places; a ``None`` there
    must not disarm the Stop button the outer run installed.
    """
    event = threading.Event()
    graph = chain._graph

    with graph._cancellation(event):
        with graph._cancellation(None):
            assert graph._cancel is event


def test_the_event_is_never_copied_or_serialised(chain):
    chain._graph._cancel = threading.Event()

    assert chain._graph.copy()._cancel is None
    assert "_cancel" not in chain._graph.to_dict()
    assert getattr(pickle.loads(pickle.dumps(chain._graph)), "_cancel", None) is None


def test_a_graph_restored_from_a_pickle_still_runs():
    """Unpickling bypasses ``__init__``, so ``_cancel`` may be absent.

    The cancel check reads it through ``getattr`` for exactly this case; without
    that, unpickling a graph and running it raises ``AttributeError``.
    """
    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    graph = wf._graph

    restored = pickle.loads(pickle.dumps(graph))

    assert not hasattr(restored, "_cancel")
    restored.run()  # must not raise
    assert restored.nodes["a"].last_run_status == NodeStatus.SUCCESS


# --------------------------------------------------------------------------- #
#  Group nodes                                                                 #
# --------------------------------------------------------------------------- #


def test_a_group_stops_its_subgraph_too():
    """Without lending the event to the subgraph, a group would run to the end.

    A group holding a long chain is precisely the case Stop exists for, so the
    children have to see the event as well.
    """
    from fixtures.nodes import MulAddGroup

    wf = Workflow("grouped")
    wf.grp = MulAddGroup(x=2, y=3, z=4)

    event = threading.Event()
    cb = stop_after(event, "mul")

    with pytest.raises(GraphCancelled) as excinfo:
        wf._graph.run(cancel=event, status_cb=cb)

    assert excinfo.value.node_label == "add"

    subgraph = wf._graph.nodes["grp"].subgraph
    assert subgraph.nodes["mul"].last_run_status == NodeStatus.SUCCESS
    assert subgraph.nodes["add"].last_run_status == NodeStatus.CANCELLED
    # The group itself is Cancelled, not Failed — nothing went wrong in it.
    assert wf._graph.nodes["grp"].last_run_status == NodeStatus.CANCELLED
    # ...and nothing is left attached to a subgraph that may later be pickled.
    assert subgraph._cancel is None
    assert subgraph._status_cb is None
