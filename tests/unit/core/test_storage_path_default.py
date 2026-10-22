"""Hash-based storage without a database or graph path uses the configured
``paths.DATA_STORAGE`` — also in the checks that run before anything executes.
"""

from aiflow import database
from aiflow.core import Workflow
from fixtures.nodes import Add


def test_a_stored_result_is_found_before_the_first_run(tmp_path, monkeypatch):
    # Imported here: other tests re-import the config module, replacing ``paths``.
    from aiflow.core.config import paths

    monkeypatch.setattr(paths, "DATA_STORAGE", tmp_path)
    wf = Workflow("restorable")
    wf.a = Add(x=1, y=2, store=True)
    graph = wf._graph
    node = graph.nodes["a"]
    (tmp_path / f"{database.get_hash(node)}.hdf5").touch()

    assert graph._can_restore_node(node)
