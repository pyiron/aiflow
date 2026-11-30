"""Every filesystem path a user supplies has ``~`` expanded.

A path typed into a node input, a ``save``/``load`` call or an executor
setting is relative to the home directory when it starts with ``~``.  The
shell does that for a command line; Python does not, so a path used as given
either fails (a missing ``~`` directory) or, worse, is treated as relative and
silently lands under the working directory or the data storage in a directory
literally named ``~``.

One parametrized test per kind of effect runs each entry point that takes a
path with ``HOME`` set to a temporary directory (the autouse
``_isolated_settings`` fixture) and checks where things end up: under the
home directory, and in no directory named ``~`` anywhere.
"""

import os
import pathlib

import pytest

from aiflow.core import Graph, Workflow, get_hash
from aiflow.core.remote_cache import resolve_cache_directory
from aiflow.core.settings import storage_paths
from aiflow.core.stdlib import executors as ex
from aiflow.core.stdlib.files import ReadJSON, ReadText, WriteJSON, WriteText
from aiflow.core.stdlib.utilities import ListOf


@pytest.fixture
def home(_isolated_settings, tmp_path, monkeypatch):
    """The fake home, with the working directory elsewhere."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return _isolated_settings


def no_literal_tilde_directory(*roots):
    """No file or directory named ``~`` under any of *roots*."""
    for root in roots:
        for _, dirs, files in os.walk(root):
            assert "~" not in dirs + files, f"a literal '~' entry under {root}"


@pytest.fixture
def fake_cluster_executors(monkeypatch):
    """Record the keyword arguments the cluster executors are built with."""
    import executorlib

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.clear()
            seen.update(kwargs)

    monkeypatch.setattr(executorlib, "SlurmClusterExecutor", Recorder)
    monkeypatch.setattr(executorlib, "FluxClusterExecutor", Recorder)
    monkeypatch.setattr(ex, "_make_stoppable", lambda *args: None)
    # a queue configuration directory without a real pysqa setup
    monkeypatch.setattr(ex, "_pysqa_queue", lambda directory, partition: "queue")
    return seen


def _slurm_with_cwd():
    wf = Workflow("slurm")
    wf.settings = ex.SlurmAdvancedSettings(cwd="~/cache_x")
    wf.slurm = ex.SlurmExecutor(advanced=wf.settings)
    return wf


@pytest.mark.parametrize(
    "build, recorded",
    [
        (
            lambda: ex.SlurmExecutor(cache_directory="~/cache_x"),
            lambda seen: seen["cache_directory"],
        ),
        (
            lambda: ex.FluxClusterExecutor(cache_directory="~/cache_x"),
            lambda seen: seen["cache_directory"],
        ),
        (
            lambda: ex.SlurmExecutor(pysqa_config_directory="~/cache_x"),
            lambda seen: seen["pysqa_config_directory"],
        ),
        (
            _slurm_with_cwd,
            lambda seen: seen["resource_dict"]["cwd"],
        ),
    ],
    ids=["slurm-cache", "flux-cache", "slurm-pysqa-config", "slurm-cwd"],
)
def test_executor_settings_expand_the_home_directory(
    home, fake_cluster_executors, build, recorded
):
    build().run()

    assert pathlib.Path(recorded(fake_cluster_executors)) == home / "cache_x"


def test_a_relative_cache_directory_is_still_anchored_and_an_absolute_one_kept(home):
    anchored = storage_paths().data / "executorlib_cache" / "cache"

    assert pathlib.Path(resolve_cache_directory("./cache")) == anchored
    assert resolve_cache_directory("/abs/cache") == "/abs/cache"


def test_a_cache_directory_in_the_home_directory_is_not_anchored_under_the_storage(
    home,
):
    """What the recovery path reads back from the database is the same place."""
    assert pathlib.Path(resolve_cache_directory("~/cache_x")) == home / "cache_x"
    assert not (storage_paths().data / "executorlib_cache").exists()


@pytest.mark.parametrize(
    "write, read",
    [
        (lambda p: WriteText(text="hello", path=p), lambda p: ReadText(path=p)),
        (lambda p: WriteJSON(data=[1, 2], path=p), lambda p: ReadJSON(path=p)),
    ],
    ids=["text", "json"],
)
def test_file_nodes_expand_the_home_directory(home, write, read):
    node = write("~/out.dat")
    typed_hash = get_hash(node)
    node.run()

    # the input stays as typed, so the node hash (the cache key) is unchanged
    assert node.inputs.path.value == "~/out.dat"
    assert get_hash(node) == typed_hash
    assert (home / "out.dat").exists()
    assert read("~/out.dat").run() == read(str(home / "out.dat")).run()
    no_literal_tilde_directory(home, pathlib.Path.cwd())


@pytest.mark.parametrize("fmt", ["code", "json"])
def test_workflow_save_and_load_expand_the_home_directory(home, fmt):
    wf = Workflow("w")
    wf.a = ListOf(items={"x": 1})
    suffix = {"code": "py", "json": "json"}[fmt]

    wf.save(f"~/w.{suffix}", format=fmt)

    assert (home / f"w.{suffix}").exists()
    assert list(Workflow.load(f"~/w.{suffix}")._graph.nodes) == ["a"]
    no_literal_tilde_directory(home, pathlib.Path.cwd())


def test_graph_save_and_load_expand_the_home_directory(home):
    wf = Workflow("w")
    wf.a = ListOf(items={"x": 1})

    wf._graph.save("~/g.json")

    assert (home / "g.json").exists()
    assert list(Graph.load("~/g.json").nodes) == ["a"]
    no_literal_tilde_directory(home, pathlib.Path.cwd())


def test_graph_save_as_code_and_load_from_code_expand_the_home_directory(home):
    wf = Workflow("w")
    wf.a = ListOf(items={"x": 1})

    wf._graph.save_as_code("~/g.py")

    assert (home / "g.py").exists()
    assert list(Graph.load_from_code("~/g.py").nodes) == ["a"]
    no_literal_tilde_directory(home, pathlib.Path.cwd())


def test_a_storage_path_expands_the_home_directory(home):
    from aiflow.core.storage.outputs import store_node_outputs

    node = ListOf(items={"x": 1})
    node.run()

    stored = store_node_outputs(node, storage_path="~/results")

    assert pathlib.Path(stored).parent == home / "results"
    no_literal_tilde_directory(home, pathlib.Path.cwd())
