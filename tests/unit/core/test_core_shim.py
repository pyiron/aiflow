"""The temporary ``core`` alias (``core_shim/``) for code written before ``aiflow.core``.

legacy core shim: delete this file together with ``core_shim/``.
"""

import importlib.util
import pickle
import warnings

import pytest

import aiflow.core
import aiflow.core.node
import aiflow.core.stdlib.utilities
from aiflow.core import Graph, Workflow


def _shim_installed() -> bool:
    spec = importlib.util.find_spec("core")
    # Without the shim, ``core`` can resolve to the namespace package formed by
    # tests/unit/core, which has no origin.
    return spec is not None and spec.origin is not None


pytestmark = pytest.mark.skipif(
    not _shim_installed(), reason="core_shim is not installed"
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


def test_core_is_aiflow_core():
    import core

    assert core is aiflow.core
    from core import Workflow as LegacyWorkflow
    from core import as_function_node

    assert LegacyWorkflow is Workflow
    assert as_function_node is aiflow.core.as_function_node


def test_submodules_are_the_same_module_objects():
    import core.node
    import core.stdlib.utilities

    assert core.node is aiflow.core.node
    assert core.stdlib.utilities is aiflow.core.stdlib.utilities
    assert core.node.__spec__.name == "aiflow.core.node"


def test_a_pickle_naming_core_resolves_to_the_aiflow_class():
    data = pickle.dumps(aiflow.core.node.NodeStatus, protocol=0)
    legacy = data.replace(b"aiflow.core.node", b"core.node")
    assert b"ccore.node\n" in legacy

    assert pickle.loads(legacy) is aiflow.core.node.NodeStatus


def test_a_graph_saved_before_the_move_loads_real_nodes(tmp_path):
    wf = Workflow("legacy")
    wf.item = aiflow.core.stdlib.utilities.GetItem(obj=[1, 2, 3], index=1)
    path = tmp_path / "graph.json"
    wf._graph.save(str(path))
    text = path.read_text(encoding="utf-8")
    assert "aiflow.core.stdlib.utilities" in text
    path.write_text(text.replace("aiflow.core.", "core."), encoding="utf-8")

    graph = Graph.load(str(path))

    node = graph.nodes["item"]
    assert type(node).__name__ == "GetItem", "fell back to a bare Node"
    assert list(node.inputs.ports) == ["obj", "index"]
