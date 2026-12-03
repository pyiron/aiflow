"""Run-status tracking on nodes.

Every node records the outcome of its last execution on ``last_run_status``, and
a graph run can report each transition to a callback.  Together these drive the
status ring and header badge on the GUI canvas, so what is asserted here is
exactly what a user sees light up while a workflow runs.
"""

import pickle
import threading

import pytest

from aiflow.core import Edge, Graph, NodeStatus, Workflow
from fixtures.nodes import Add, Mul

# --------------------------------------------------------------------------- #
#  Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def chain():
    """``a -> b``: two arithmetic nodes wired into a straight line."""
    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    return wf


# --------------------------------------------------------------------------- #
#  Recording the status                                                        #
# --------------------------------------------------------------------------- #


def test_a_fresh_node_has_not_run():
    node = Add(x=1, y=2)
    assert node.last_run_status == NodeStatus.NOT_RUN


def test_a_completed_run_leaves_every_node_successful(chain, run_executor):
    chain.run(executor=run_executor)

    assert [n.last_run_status for n in chain._graph.nodes.values()] == [
        NodeStatus.SUCCESS,
        NodeStatus.SUCCESS,
    ]


def test_a_standalone_node_run_records_success():
    node = Add(x=1, y=2)
    node.run()
    assert node.last_run_status == NodeStatus.SUCCESS


def test_a_failing_node_is_marked_failed_and_its_upstream_stays_successful(
    chain, run_executor
):
    # Make the multiplication blow up without touching the addition before it.
    chain._graph.nodes["b"].func = lambda **kw: 1 / 0

    with pytest.raises(ZeroDivisionError):
        chain.run(executor=run_executor)

    assert chain._graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert chain._graph.nodes["b"].last_run_status == NodeStatus.FAILED


def test_a_failing_standalone_node_is_marked_failed():
    node = Add(x=1, y=2)
    node.func = lambda **kw: 1 / 0

    with pytest.raises(ZeroDivisionError):
        node.run()

    assert node.last_run_status == NodeStatus.FAILED


# --------------------------------------------------------------------------- #
#  Reporting it live                                                           #
# --------------------------------------------------------------------------- #


def test_the_callback_sees_queued_then_running_then_success(chain, run_executor):
    seen = []
    threads = set()

    def status_cb(label, status):
        seen.append((label, status))
        threads.add(threading.current_thread())

    chain._graph.run(executor=run_executor, status_cb=status_cb)

    # The GUI hears every change from the thread that runs the graph, never
    # from an executor's worker.
    assert threads == {threading.current_thread()}

    # Everything is announced as queued up front, so the canvas can show the
    # whole work list rather than only the node currently executing.
    queued = [label for label, status in seen if status == NodeStatus.QUEUED]
    assert queued == ["a", "b"]

    for label in ("a", "b"):
        states = [status for lbl, status in seen if lbl == label]
        assert states == [
            NodeStatus.QUEUED,
            NodeStatus.RUNNING,
            NodeStatus.SUCCESS,
        ]

    # ...and "a" finishes before "b" starts.
    assert seen.index(("a", NodeStatus.SUCCESS)) < seen.index(("b", NodeStatus.RUNNING))


def test_the_callback_reports_a_failure(chain, run_executor):
    seen = []
    chain._graph.nodes["b"].func = lambda **kw: 1 / 0

    with pytest.raises(ZeroDivisionError):
        chain._graph.run(
            executor=run_executor,
            status_cb=lambda label, status: seen.append((label, status)),
        )

    assert ("b", NodeStatus.FAILED) in seen


def test_a_broken_callback_cannot_break_the_run(chain):
    def explode(label, status):
        raise RuntimeError("the GUI is on fire")

    # The run still completes and still records the statuses.
    chain._graph.run(status_cb=explode)
    assert chain._graph.nodes["b"].last_run_status == NodeStatus.SUCCESS


def test_the_callback_is_not_left_attached_after_the_run(chain):
    chain._graph.run(status_cb=lambda label, status: None)
    assert chain._graph._status_cb is None


def test_a_pull_reports_only_the_nodes_it_needs():
    wf = Workflow("fan")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.unrelated = Add(x=5, y=5)

    seen = []
    wf._graph.pull_node("b", status_cb=lambda label, s: seen.append((label, s)))

    assert {label for label, _ in seen} == {"a", "b"}
    assert wf._graph.nodes["unrelated"].last_run_status == NodeStatus.NOT_RUN


# --------------------------------------------------------------------------- #
#  Downstream closure                                                          #
# --------------------------------------------------------------------------- #


def test_collect_dependents_returns_the_forward_closure():
    #   a ─┬─> b ──> d
    #      └─> c
    #   e (isolated)
    wf = Workflow("diamond")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=2)
    wf.c = Mul(x=wf.a, y=3)
    wf.d = Add(x=wf.b, y=1)
    wf.e = Add(x=7, y=7)

    # The node itself is included, mirroring _collect_deps.
    assert wf._graph._collect_dependents("a") == {"a", "b", "c", "d"}
    assert wf._graph._collect_dependents("b") == {"b", "d"}
    assert wf._graph._collect_dependents("d") == {"d"}
    assert wf._graph._collect_dependents("e") == {"e"}


def test_collect_dependents_is_the_mirror_of_collect_deps():
    wf = Workflow("chain3")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=2)
    wf.c = Add(x=wf.b, y=1)

    assert wf._graph._collect_deps("c") == {"a", "b", "c"}
    assert wf._graph._collect_dependents("a") == {"a", "b", "c"}


def test_collect_dependents_terminates_on_a_cycle():
    graph = Graph()
    a, b = Add(x=1, y=1), Add(x=1, y=1)
    a.label, b.label = "a", "b"
    graph.add_node(a)
    graph.add_node(b)
    graph.add_edge(Edge("a", "result", "b", "x"))
    graph.add_edge(Edge("b", "result", "a", "x"))

    assert graph._collect_dependents("a") == {"a", "b"}


# --------------------------------------------------------------------------- #
#  Serialisation                                                               #
# --------------------------------------------------------------------------- #


def test_the_callback_is_never_copied_or_serialised(chain):
    chain._graph._status_cb = lambda label, status: None

    assert chain._graph.copy()._status_cb is None
    assert "_status_cb" not in chain._graph.to_dict()
    assert getattr(pickle.loads(pickle.dumps(chain._graph)), "_status_cb", None) is None


# --------------------------------------------------------------------------- #
#  Group nodes                                                                 #
# --------------------------------------------------------------------------- #


def test_a_group_reports_its_children_as_well_as_itself():
    """The callback reaches into a subgraph.

    An expanded GroupNode draws its children on the canvas as individual nodes,
    so each of them needs its own badge while the group runs.
    """
    from fixtures.nodes import MulAddGroup

    wf = Workflow("grouped")
    wf.grp = MulAddGroup(x=2, y=3, z=4)

    seen = []
    wf._graph.run(status_cb=lambda label, status: seen.append((label, status)))

    by_label = {}
    for label, status in seen:
        by_label.setdefault(label, []).append(status)

    assert by_label["grp"][-1] == NodeStatus.SUCCESS
    # The subgraph's own nodes report through the same callback.
    assert by_label["mul"][-1] == NodeStatus.SUCCESS
    assert by_label["add"][-1] == NodeStatus.SUCCESS

    subgraph = wf._graph.nodes["grp"].subgraph
    assert subgraph.nodes["mul"].last_run_status == NodeStatus.SUCCESS
    # ...and no callable is left attached to a subgraph that may be pickled.
    assert subgraph._status_cb is None


def test_a_group_still_reports_its_children_after_the_graph_is_copied():
    """A node's ``_graph`` back-pointer goes stale across :meth:`Graph.copy`.

    The GUI always works on a copy, so the callback has to reach the subgraph
    from the graph that is driving the run rather than from that back-pointer.
    """
    from fixtures.nodes import MulAddGroup

    wf = Workflow("grouped")
    wf.grp = MulAddGroup(x=2, y=3, z=4)
    graph = wf._graph.copy()

    seen = []
    graph.run(status_cb=lambda label, status: seen.append((label, status)))

    assert ("mul", NodeStatus.SUCCESS) in seen
    assert ("add", NodeStatus.SUCCESS) in seen
