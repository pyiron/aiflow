"""aiflow's sim-atlas parser describes every kind of aiflow node.

The nodes are parsed the way sim-atlas parses them: through the toolkit's
pipeline, with the parser looked up by its entry-point name, into the local
store the node index uses.  What is checked is what the sidebar and the
assistant read off a record: its import path, its kind, its ports with their
types, its docstring and its id.  A module whose import raises is an index
matter, covered by ``test_sim_atlas_index.py``.
"""

import sys
import threading

import pytest

# Without the discovery extra there is no sim-atlas to parse with.
pytest.importorskip("sim_atlas_toolkit")

from sim_atlas_toolkit import ToolkitSettings, upload_modules  # noqa: E402

from aiflow.discovery.index import LocalSimAtlas  # noqa: E402
from aiflow.discovery.sources import node_kind  # noqa: E402


def _parse(*modules: str) -> dict:
    """The records of *modules*' nodes by import path, from a fresh store."""
    store = LocalSimAtlas(threading.RLock())
    upload_modules(
        ToolkitSettings(llm_docstrings="no", embed=False),
        list(modules),
        parsers=["aiflow"],
        store=store,
    )
    # A sim-atlas NodeStore reads one node by id and lists none, so the
    # records are listed from the store's storage.
    page = store.storage.search(None, limit=max(store.storage.count(), 1))
    return {item.node.python_import: item.node for item in page.results.data}


@pytest.fixture(scope="module")
def records():
    return _parse("fixtures.nodes")


FUNCTION = ("function", "as_function_node")
GROUP = ("function", "group_node")
INPUT_DATACLASS = ("class", "as_inp_dataclass_node")
OUTPUT_DATACLASS = ("class", "as_out_dataclass_node")


@pytest.mark.parametrize(
    "name, kind, inputs, outputs, docstring",
    [
        pytest.param(
            "Scale",
            FUNCTION,
            [("x", "float"), ("factor", "float | None"), ("offset", "int | None")],
            [("scaled", "float")],
            "Scale *x* by *factor* and shift it by *offset*.",
            id="function-with-pipe-and-optional-ports",
        ),
        pytest.param(
            "Square", FUNCTION, [("n", "int")], [("out", "int")], "", id="function"
        ),
        pytest.param(
            "Cutoffs",
            INPUT_DATACLASS,
            [("radius", "float"), ("shells", "int | None")],
            [("output", "Cutoffs")],
            "",
            id="input-dataclass",
        ),
        pytest.param(
            "EnergyReport",
            OUTPUT_DATACLASS,
            [("input", "EnergyReport")],
            [("energy", "float"), ("converged", "bool")],
            "",
            id="output-dataclass",
        ),
        pytest.param(
            "AddGroup",
            GROUP,
            [("x", "float"), ("y", "float")],
            [("sum", "float")],
            "",
            id="group",
        ),
        pytest.param(
            "BroadcastGroup",
            GROUP,
            [("x", "float")],
            [("result", "float")],
            "A single boundary parameter fans out to two inner nodes.",
            id="group-with-docstring",
        ),
    ],
)
def test_every_node_kind_is_described_with_its_ports(
    records, name, kind, inputs, outputs, docstring
):
    record = records[f"fixtures.nodes.{name}"]

    assert node_kind(record.keywords) == kind
    assert [(a.label, a.datatype) for a in record.inputs] == inputs
    assert [(a.label, a.datatype) for a in record.outputs] == outputs
    assert record.docstring == docstring


def test_a_node_keeps_its_id_while_its_source_is_unchanged(records):
    again = _parse("fixtures.nodes")

    assert {k: r.id for k, r in again.items()} == {k: r.id for k, r in records.items()}


KINDS = """
from aiflow.core import Workflow, as_function_node, as_inp_dataclass_node, group_node


@as_function_node
def Multiply(x: float = 1.0, y: float = 2.0):
    product = x * y
    return product


@as_function_node
def Negate(x: float = 1.0):
    negated = -x
    return negated


@as_inp_dataclass_node
class Settings:
    cutoff: float = 1.0


@group_node("twice")
def Twice(x: float = 1.0):
    wf = Workflow("inner")
    wf.once = Multiply(x=x, y=2.0)
    return wf.once
"""


@pytest.mark.parametrize(
    "name, old, new",
    [
        ("Multiply", "product = x * y", "product = 2.0 * x * y"),
        ("Settings", "cutoff: float = 1.0", "cutoff: float = 2.5"),
        (
            "Twice",
            "    return wf.once",
            "    wf.again = Multiply(x=wf.once, y=2.0)\n    return wf.again",
        ),
    ],
    ids=["function", "dataclass", "group"],
)
def test_a_node_gets_a_new_id_when_its_source_changes(node_package, name, old, new):
    module = f"{node_package.name}.kinds"
    (node_package / "kinds.py").write_text(KINDS)
    before = _parse(module)
    (node_package / "kinds.py").write_text(KINDS.replace(old, new))
    del sys.modules[module]
    after = _parse(module)

    changed, unchanged = f"{module}.{name}", f"{module}.Negate"
    assert after[changed].id != before[changed].id
    assert after[unchanged].id == before[unchanged].id
