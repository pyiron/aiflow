"""A node restored from the database runs with the literal inputs it was stored with.

``restore_node_from_database`` writes the stored literal into the port without
the value setter (to keep the hash byte-identical), which left the port not
ready.  The GUI showed the value, but a run read the port's default instead:
``temperature=300.0`` (a parameter without a default) arrived in the node as ``None``.
"""

import pathlib

from test_graph_edge_storage import MockDB

from aiflow.core import Workflow
from aiflow.database.instance_database.node import (
    get_hash,
    restore_node_from_database,
)
from fixtures.nodes import Add, Scale


def _stored_chain(tmp_path):
    wf = Workflow("restore_literals")
    wf.storage_enabled = True
    wf.add = Add(x=1.0, y=2.0)
    wf.mul = Scale(x=wf.add, factor=4.0)
    db = MockDB(storage_path=pathlib.Path(tmp_path))
    wf._graph._db = db
    wf.run()
    return wf, db


def test_restored_literal_input_is_ready(tmp_path):
    wf, db = _stored_chain(tmp_path)
    node, _ = restore_node_from_database(db=db, node_hash=get_hash(wf.mul))
    assert node.inputs.factor.value == 4.0
    assert node.inputs.factor.ready


def test_restored_graph_runs_with_its_literal_inputs(tmp_path):
    wf, db = _stored_chain(tmp_path)
    _, graph = restore_node_from_database(db=db, node_hash=get_hash(wf.mul))
    assert graph.run() == 12.0  # (1 + 2) * 4; a not-ready factor would read its default


def test_restoring_does_not_change_the_hash(tmp_path):
    wf, db = _stored_chain(tmp_path)
    node, _ = restore_node_from_database(db=db, node_hash=get_hash(wf.mul))
    assert get_hash(node) == get_hash(wf.mul)
