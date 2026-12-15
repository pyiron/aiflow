"""Renames rewrite exactly the references to the renamed node or port.

Each case gives a workflow before the rename and exactly what the rename must
leave: the whole text of a ``.py`` file, the whole dict of a ``.json``
document.  The result must also load against the library as the rename leaves
it (``fixtures/rename_library.py``).
"""

import copy
import json
from pathlib import Path

import pytest

from aiflow.core import Graph, Workflow
from aiflow.core.graph_format import upgrade
from aiflow.core.migration import rename_node_type, rename_port
from fixtures.rename_library import forget_library, install_library


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Installs the library (keyword arguments of ``install_library``)."""
    root = tmp_path / "lib"
    monkeypatch.syspath_prepend(str(root))
    yield lambda **names: install_library(root, **names)
    forget_library()


# ─── .py files ───────────────────────────────────────────────────────────────

RETYPE_SAME_MODULE = ("mignodes.foo.Static", "mignodes.foo.AseStatic")
RETYPE_MOVE = ("mignodes.foo.Static", "mignodes.bar.AseStatic")

NODE_TYPE_CASES = {
    "same module: import and call sites, comments and blank lines kept": (
        RETYPE_SAME_MODULE,
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

# Static calculations
wf = Workflow("wf")

wf.a = Static(structure="Al")  # the first Static

wf.größe = Static(energy=wf.a)
""",
        """\
from mignodes.foo import AseStatic
from aiflow.core import Workflow

# Static calculations
wf = Workflow("wf")

wf.a = AseStatic(structure="Al")  # the first Static

wf.größe = AseStatic(energy=wf.a)
""",
    ),
    "another module, same name, single-line import": (
        ("mignodes.foo.Static", "mignodes.bar.Static"),
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
""",
        """\
from mignodes.bar import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
""",
    ),
    "several-name import with a comment, one moves: split": (
        RETYPE_MOVE,
        """\
from mignodes.foo import Other, Static, Join  # the library
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        """\
from mignodes.foo import Other, Join  # the library
from mignodes.bar import AseStatic
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
wf.b = Other(energy=wf.a)
""",
    ),
    "parenthesised multi-line import, one moves: split": (
        RETYPE_MOVE,
        """\
from mignodes.foo import (
    Other,  # the reference
    Static,  # the calculator
)
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        """\
from mignodes.foo import (
    Other,  # the reference
)
from mignodes.bar import AseStatic
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
wf.b = Other(energy=wf.a)
""",
    ),
    "backslash-continued import, the last name moves: split": (
        RETYPE_MOVE,
        """\
from mignodes.foo import Other, \\
    Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        """\
from mignodes.foo import Other
from mignodes.bar import AseStatic
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
wf.b = Other(energy=wf.a)
""",
    ),
    "parenthesised multi-line import, the last name moves before )": (
        RETYPE_MOVE,
        """\
from mignodes.foo import (
    Other,  # the reference
    Static)
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        """\
from mignodes.foo import (
    Other,  # the reference
)
from mignodes.bar import AseStatic
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
wf.b = Other(energy=wf.a)
""",
    ),
    "parenthesised multi-line import, all move": (
        RETYPE_MOVE,
        """\
from mignodes.foo import (
    Static,  # the calculator
)
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
""",
        """\
from mignodes.bar import (
    AseStatic,  # the calculator
)
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
""",
    ),
    "import after other code on its line, one moves: split": (
        RETYPE_MOVE,
        """\
import json; from mignodes.foo import Static, Other
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        """\
import json; from mignodes.foo import Other
from mignodes.bar import AseStatic
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = AseStatic()
wf.b = Other(energy=wf.a)
""",
    ),
    "aliased import keeps the alias at call sites": (
        RETYPE_MOVE,
        """\
from mignodes.foo import Static as S, Other
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = S(structure="Al")
wf.b = Other(energy=wf.a)
""",
        """\
from mignodes.foo import Other
from mignodes.bar import AseStatic as S
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = S(structure="Al")
wf.b = Other(energy=wf.a)
""",
    ),
    "import m as x, and the same name from another module": (
        RETYPE_MOVE,
        """\
import mignodes.foo as mf  # the library
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mf.Static(structure="Al")
wf.b = Static(energy=wf.a)
""",
        """\
import mignodes.foo as mf  # the library
import mignodes.bar
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mignodes.bar.AseStatic(structure="Al")
wf.b = Static(energy=wf.a)
""",
    ),
    "import m, same module": (
        RETYPE_SAME_MODULE,
        """\
import mignodes.foo
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mignodes.foo.Static()
wf.b = mignodes.foo.Other(energy=wf.a)
""",
        """\
import mignodes.foo
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mignodes.foo.AseStatic()
wf.b = mignodes.foo.Other(energy=wf.a)
""",
    ),
    "from package import module, and the same name from another module": (
        RETYPE_SAME_MODULE,
        """\
from mignodes import foo
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = foo.Static()
wf.b = Static(energy=wf.a)
""",
        """\
from mignodes import foo
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = foo.AseStatic()
wf.b = Static(energy=wf.a)
""",
    ),
    "only the same name from another module: unchanged": (
        RETYPE_MOVE,
        """\
from mignodes.foo import Other
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Other(energy=wf.a)
""",
        None,
    ),
    "inside a @group_node body": (
        RETYPE_SAME_MODULE,
        """\
from mignodes.foo import Static
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(structure: str = "Al"):
    wf = Workflow("Twice")
    wf.first = Static(structure=structure)
    wf.second = Static(energy=wf.first.outputs.energy)
    return wf.second.outputs.energy


wf = Workflow("wf")
wf.twice = Twice(structure="Cu")
""",
        """\
from mignodes.foo import AseStatic
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(structure: str = "Al"):
    wf = Workflow("Twice")
    wf.first = AseStatic(structure=structure)
    wf.second = AseStatic(energy=wf.first.outputs.energy)
    return wf.second.outputs.energy


wf = Workflow("wf")
wf.twice = Twice(structure="Cu")
""",
    ),
}


@pytest.mark.parametrize("case", NODE_TYPE_CASES.values(), ids=NODE_TYPE_CASES)
def test_rename_node_type_rewrites_exactly_its_references(tmp_path, library, case):
    (old_path, new_path), before, after = case
    path = tmp_path / "workflow.py"
    path.write_text(before)

    report = rename_node_type(old_path, new_path, targets=[path])

    assert report.errors == []
    assert path.read_text() == (after or before)
    assert [c.file for c in report.changes] == ([str(path)] if after else [])
    library(static=new_path)
    Graph.load_from_code(path)


PORT_CASES = {
    "input: keywords and references of the class's nodes only": (
        ("energy", "shift", True),
        {"inp": "shift"},
        """\
from mignodes.foo import Other, Static
from othernodes import Static as Foreign
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(structure="Größe", energy=1.0)  # energy in, energy out
wf.b = Static(energy=wf.a.outputs.energy)
wf.c = Other(energy=wf.b.outputs.energy)
wf.d = Foreign(energy=2.0)
wf.a.inputs["energy"].value = 0.5
wf.b.inputs.structure = "Cu"
wf.c.inputs.energy = 3.0
""",
        """\
from mignodes.foo import Other, Static
from othernodes import Static as Foreign
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(structure="Größe", shift=1.0)  # energy in, energy out
wf.b = Static(shift=wf.a.outputs.energy)
wf.c = Other(energy=wf.b.outputs.energy)
wf.d = Foreign(energy=2.0)
wf.a.inputs.shift.value = 0.5
wf.b.inputs.structure = "Cu"
wf.c.inputs.energy = 3.0
""",
    ),
    "output: references of the class's nodes only, not the input": (
        ("energy", "total", False),
        {"out": "total"},
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0)
wf.b = Static(energy=wf.a.outputs.energy)
wf.c = Other(energy=wf.b.outputs["energy"])
wf.d = Other(energy=wf.c.outputs.energy)
""",
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0)
wf.b = Static(energy=wf.a.outputs.total)
wf.c = Other(energy=wf.b.outputs.total)
wf.d = Other(energy=wf.c.outputs.energy)
""",
    ),
    "output renamed to a keyword: brackets": (
        ("energy", "class", False),
        {"out": "class"},
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Static(energy=wf.a.outputs.energy)
""",
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static()
wf.b = Static(energy=wf.a.outputs["class"])
""",
    ),
    "input renamed to a keyword: brackets and a ** argument": (
        ("energy", "lambda", True),
        None,  # a function can't take a parameter called `lambda`
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0, structure="Al")
wf.a.inputs.energy = 2.0
""",
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(**{"lambda": 1.0}, structure="Al")
wf.a.inputs["lambda"].value = 2.0
""",
    ),
    "input renamed to a collection attribute: brackets, a value on assignment": (
        ("energy", "items", True),
        {"inp": "items"},
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0)
wf.a.inputs.energy = 2.0
wf.b = Static(energy=wf.a.inputs.energy.value)
""",
        """\
from mignodes.foo import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(items=1.0)
wf.a.inputs["items"].value = 2.0
wf.b = Static(items=wf.a.inputs["items"].value)
""",
    ),
    "output inside a @group_node body and its return alias": (
        ("energy", "total", False),
        {"out": "total"},
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(structure: str = "Al"):
    wf = Workflow("Twice")
    wf.first = Static(structure=structure)
    wf.second = Static(energy=wf.first.outputs.energy)
    return wf.second.outputs.energy


wf = Workflow("wf")
wf.twice = Twice(structure="Cu")
wf.next = Other(energy=wf.twice.outputs.energy)
""",
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(structure: str = "Al"):
    wf = Workflow("Twice")
    wf.first = Static(structure=structure)
    wf.second = Static(energy=wf.first.outputs.total)
    return wf.second.outputs.total


wf = Workflow("wf")
wf.twice = Twice(structure="Cu")
wf.next = Other(energy=wf.twice.outputs.energy)
""",
    ),
    "input in a @group_node body, the same names outside are another node": (
        ("energy", "shift", True),
        {"inp": "shift"},
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(energy: float = 0.0):
    wf = Workflow("Twice")
    wf.first = Static(energy=energy)
    wf.first.inputs.energy = energy
    return wf.first.outputs.energy


wf = Workflow("wf")
wf.first = Other(energy=1.0)
wf.first.inputs.energy = 2.0
wf.twice = Twice(energy=wf.first.outputs.energy)
""",
        """\
from mignodes.foo import Other, Static
from aiflow.core import Workflow, group_node


@group_node("energy")
def Twice(energy: float = 0.0):
    wf = Workflow("Twice")
    wf.first = Static(shift=energy)
    wf.first.inputs.shift = energy
    return wf.first.outputs.energy


wf = Workflow("wf")
wf.first = Other(energy=1.0)
wf.first.inputs.energy = 2.0
wf.twice = Twice(energy=wf.first.outputs.energy)
""",
    ),
    "only the same name from another module: unchanged": (
        ("energy", "shift", True),
        None,
        """\
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0)
wf.b = Static(energy=wf.a.outputs.energy)
wf.b.inputs.energy = 2.0
""",
        None,
    ),
    "output of the same name from another module: unchanged": (
        ("energy", "total", False),
        None,
        """\
from othernodes import Static
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = Static(energy=1.0)
wf.b = Static(energy=wf.a.outputs.energy)
""",
        None,
    ),
    "aliased import and import m as x": (
        ("energy", "shift", True),
        {"inp": "shift"},
        """\
import mignodes.foo as mf
from mignodes.foo import Static as S
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = S(energy=1.0)
wf.b = mf.Static(energy=wf.a.outputs.energy)
wf.b.inputs.energy = 2.0
""",
        """\
import mignodes.foo as mf
from mignodes.foo import Static as S
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = S(shift=1.0)
wf.b = mf.Static(shift=wf.a.outputs.energy)
wf.b.inputs.shift = 2.0
""",
    ),
    "output through import m as x": (
        ("energy", "total", False),
        {"out": "total"},
        """\
import mignodes.foo as mf
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mf.Static(energy=1.0)
wf.b = mf.Other(energy=wf.a.outputs.energy)
""",
        """\
import mignodes.foo as mf
from aiflow.core import Workflow

wf = Workflow("wf")
wf.a = mf.Static(energy=1.0)
wf.b = mf.Other(energy=wf.a.outputs.total)
""",
    ),
}


@pytest.mark.parametrize("case", PORT_CASES.values(), ids=PORT_CASES)
def test_rename_port_rewrites_exactly_its_references(tmp_path, library, case):
    (old, new, is_input), renamed_library, before, after = case
    path = tmp_path / "workflow.py"
    path.write_text(before)

    report = rename_port(
        "mignodes.foo.Static", old, new, is_input=is_input, targets=[path]
    )

    assert report.errors == []
    assert path.read_text() == (after or before)
    assert [c.file for c in report.changes] == ([str(path)] if after else [])
    if renamed_library is not None:
        library(**renamed_library)
        Graph.load_from_code(path)


def test_rename_port_rewrites_port_list_lines_not_collection_methods(tmp_path, library):
    path = tmp_path / "workflow.py"
    path.write_text("""\
from mignodes.foo import Join
from othernodes import Join as OtherJoin
from aiflow.core import Workflow

wf = Workflow("wf")
wf.j = Join()
wf.j.inputs.set_port_list("items", ["p", "q", "r"])
wf.k = OtherJoin()
wf.k.inputs.set_port_list("items", ["p", "q", "r"])
names = [name for name, _ in wf.j.inputs.items()]
""")

    report = rename_port("mignodes.foo.Join", "items", "tasks", targets=[path])

    assert report.errors == []
    assert (
        path.read_text()
        == """\
from mignodes.foo import Join
from othernodes import Join as OtherJoin
from aiflow.core import Workflow

wf = Workflow("wf")
wf.j = Join()
wf.j.inputs.set_port_list("tasks", ["p", "q", "r"])
wf.k = OtherJoin()
wf.k.inputs.set_port_list("items", ["p", "q", "r"])
names = [name for name, _ in wf.j.inputs.items()]
"""
    )
    library(items="tasks")
    Graph.load_from_code(path)


def test_a_rewrite_that_is_not_valid_python_is_not_written(tmp_path):
    # The new name is no identifier, so the import can't name it.
    before = "from mignodes.foo import Static\n\nwf_a = Static()\n"
    path = tmp_path / "workflow.py"
    path.write_text(before)

    report = rename_node_type(
        "mignodes.foo.Static", "mignodes.foo.Not-A-Name", targets=[path]
    )

    assert path.read_text() == before
    assert report.changes == []
    assert report.errors


@pytest.mark.parametrize(
    "rename",
    [
        lambda p, dry: rename_node_type(*RETYPE_MOVE, targets=[p], dry_run=dry),
        lambda p, dry: rename_port(
            "mignodes.foo.Static", "energy", "shift", targets=[p], dry_run=dry
        ),
    ],
    ids=["node type", "port"],
)
def test_dry_run_reports_the_changes_and_writes_nothing(tmp_path, rename):
    before = "from mignodes.foo import Static\n\nwf_a = Static(energy=1.0)\n"
    py = tmp_path / "workflow.py"
    py.write_text(before)
    doc = {
        "format": "aiflow.graph",
        "version": 1,
        "label": "wf",
        "nodes": {
            "a": {
                "type": "mignodes.foo.Static",
                "label": "a",
                "inputs": {"energy": {"value": 1.0}},
            }
        },
        "edges": [],
    }
    js = tmp_path / "workflow.json"
    js.write_text(json.dumps(doc))

    dry = rename(tmp_path, True)

    assert (py.read_text(), json.loads(js.read_text())) == (before, doc)
    assert sorted(c.file for c in dry.changes) == [str(js), str(py)]
    assert [str(c) for c in rename(tmp_path, False).changes] == [
        str(c) for c in dry.changes
    ]


def test_report_names_each_changed_file_and_what_changed(tmp_path):
    path = tmp_path / "workflow.py"
    path.write_text("from mignodes.foo import Static\n\na = Static()\nb = Static()\n")

    report = rename_node_type(*RETYPE_MOVE, targets=[tmp_path])

    assert [str(c) for c in report.changes] == [
        f"{path}: rename node type 'mignodes.foo.Static' → 'mignodes.bar.AseStatic'"
    ]
    assert str(report).startswith("1 change(s):")


def test_invalid_path_returns_error():
    report = rename_node_type("NoModule", "pyiron_nodes.bar.New")
    assert len(report.errors) == 1
    assert "module.ClassName" in report.errors[0]


# ─── JSON documents ──────────────────────────────────────────────────────────


def _saved(tmp_path: Path) -> tuple[Path, dict]:
    """A saved workflow of the library before the rename, and its document."""
    from mignodes.foo import Join, Other, Pair, Static
    from othernodes import Static as Foreign

    wf = Workflow("wf")
    # String values equal to the old names, which a rename must leave alone.
    wf.a = Static(structure="mignodes.foo.Static", energy=1.0)
    wf.b = Static(structure="energy", energy=wf.a)
    wf.c = Other(energy=wf.b.outputs.energy)
    wf.p = Pair(structure="Static")
    wf.f = Foreign(structure="Al", energy=2.0)
    wf.j = Join()
    wf.j.inputs.set_port_list("items", ["energy", "q"])
    path = tmp_path / "workflow.json"
    wf.graph.save(str(path))
    return path, json.loads(path.read_text())


def _retyped(doc: dict) -> dict:
    nodes, pair = doc["nodes"], doc["nodes"]["p"]["subgraph"]["nodes"]
    for entry in (nodes["a"], nodes["b"], pair["s"], pair["t"]):
        entry["type"] = "mignodes.bar.AseStatic"
    return doc


def _rename_key(d: dict, old: str, new: str) -> None:
    d[new] = d.pop(old)


def _input_renamed(doc: dict) -> dict:
    _rename_key(doc["nodes"]["a"]["inputs"], "energy", "shift")
    _rename_key(
        doc["nodes"]["p"]["subgraph"]["nodes"]["s"]["inputs"], "energy", "shift"
    )
    doc["edges"][0]["targetHandle"] = "shift"  # a → b
    doc["nodes"]["p"]["subgraph"]["edges"][0]["targetHandle"] = "shift"  # s → t
    return doc


def _output_renamed(doc: dict) -> dict:
    nodes = doc["nodes"]
    nodes["a"]["outputs"] = nodes["b"]["outputs"] = ["total"]
    doc["edges"][0]["sourceHandle"] = "total"  # a → b
    doc["edges"][1]["sourceHandle"] = "total"  # b → c
    pair = nodes["p"]
    for entry in pair["subgraph"]["nodes"].values():
        entry["outputs"] = ["total"]
    pair["subgraph"]["edges"][0]["sourceHandle"] = "total"
    pair["output_boundaries"]["energy"]["internal_port"] = "total"
    pair["exposed_output_map"]["energy"] = ["t", "total"]
    pair["output_aliases"]["energy"] = ["t", "total"]
    return doc


def _group_input_renamed(doc: dict) -> dict:
    pair = doc["nodes"]["p"]
    for key in (
        "input_ports",
        "input_boundaries",
        "exposed_input_map",
        "input_aliases",
        "factory_inputs",
        "factory_defaults",
    ):
        _rename_key(pair[key], "structure", "material")
    pair["input_boundaries"]["material"]["group_port_name"] = "material"
    return doc


def _group_retyped(doc: dict) -> dict:
    pair = doc["nodes"]["p"]
    pair["type"] = "mignodes.bar.Couple"
    pair["factory_name"] = "Couple"
    pair["factory_module"] = "mignodes.bar"
    return doc


def _port_list_renamed(doc: dict) -> dict:
    _rename_key(doc["nodes"]["j"]["portlists"], "items", "tasks")
    return doc


JSON_CASES = {
    "node type": (
        lambda p: rename_node_type(*RETYPE_MOVE, targets=[p]),
        {"static": "mignodes.bar.AseStatic"},
        _retyped,
    ),
    "node type of a group": (
        lambda p: rename_node_type(
            "mignodes.foo.Pair", "mignodes.bar.Couple", targets=[p]
        ),
        {"pair": "mignodes.bar.Couple"},
        _group_retyped,
    ),
    "input port": (
        lambda p: rename_port("mignodes.foo.Static", "energy", "shift", targets=[p]),
        {"inp": "shift"},
        _input_renamed,
    ),
    "output port": (
        lambda p: rename_port(
            "mignodes.foo.Static", "energy", "total", is_input=False, targets=[p]
        ),
        {"out": "total"},
        _output_renamed,
    ),
    "port list": (
        lambda p: rename_port("mignodes.foo.Join", "items", "tasks", targets=[p]),
        {"items": "tasks"},
        _port_list_renamed,
    ),
    "input port of a group": (
        lambda p: rename_port(
            "mignodes.foo.Pair", "structure", "material", targets=[p]
        ),
        {"pair_inp": "material"},
        _group_input_renamed,
    ),
}


@pytest.mark.parametrize("case", JSON_CASES.values(), ids=JSON_CASES)
def test_rename_rewrites_exactly_the_references_in_a_document(tmp_path, library, case):
    rename, renamed_library, expected = case
    library()
    path, doc = _saved(tmp_path)

    report = rename(path)

    assert report.errors == []
    assert json.loads(path.read_text()) == expected(copy.deepcopy(doc))
    assert [c.file for c in report.changes] == [str(path)]
    library(**renamed_library)
    Graph.load(str(path))


def test_a_group_input_is_renamed_where_the_group_lists_it_by_name(tmp_path, library):
    library()
    path, doc = _saved(tmp_path)
    pair = doc["nodes"]["p"]
    pair["omitted"] = [
        "factory_inputs.structure",
        "factory_defaults.structure",
        "factory_inputs.structured",
    ]
    pair["input_ports"]["structure_0"] = {
        **pair["input_ports"]["structure"],
        "portlist_parent": "structure",
    }
    path.write_text(json.dumps(doc))

    report = rename_port("mignodes.foo.Pair", "structure", "material", targets=[path])

    expected = _group_input_renamed(copy.deepcopy(doc))
    pair = expected["nodes"]["p"]
    pair["omitted"] = [
        "factory_inputs.material",
        "factory_defaults.material",
        "factory_inputs.structured",
    ]
    pair["input_ports"]["structure_0"]["portlist_parent"] = "material"
    assert report.errors == []
    assert json.loads(path.read_text()) == expected


def test_a_version_1_document_is_written_back_in_the_current_version(tmp_path, library):
    v1 = {
        "format": "aiflow.graph",
        "version": 1,
        "label": "wf",
        "description": "",
        "force_module_reload": None,
        "nodes": {
            "a": {
                "type": "mignodes.foo.Static",
                "label": "a",
                "inputs": {
                    "structure": {"value": "mignodes.foo.Static"},
                    "energy": {"value": 1.0},
                },
                "expanded": False,
            },
            "b": {
                "type": "mignodes.foo.Static",
                "label": "b",
                "inputs": {},
                "expanded": False,
            },
        },
        "edges": [
            {
                "source": "a",
                "sourceHandle": "energy",
                "target": "b",
                "targetHandle": "energy",
            }
        ],
    }
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(v1))

    report = rename_node_type(*RETYPE_MOVE, targets=[path])

    expected = upgrade(v1)
    for entry in expected["nodes"].values():
        entry["type"] = "mignodes.bar.AseStatic"
    assert report.errors == []
    assert json.loads(path.read_text()) == expected
    library(static="mignodes.bar.AseStatic")
    Graph.load(str(path))


def test_json_files_that_are_not_documents_are_left_alone(tmp_path):
    files = {
        "data.json": '{"type": "mignodes.foo.Static"}',
        "broken.json": "{mignodes.foo.Static",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)

    report = rename_node_type(*RETYPE_MOVE, targets=[tmp_path])

    assert report.changes == report.errors == []
    assert {name: (tmp_path / name).read_text() for name in files} == files
