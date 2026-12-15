"""Renames rewrite exactly the references in the database: the rows of the
renamed node's class, connections to its outputs, and group definitions
(documents, transformed as ``tests/unit/core/test_migration.py`` checks for
files).  On ``PostgreSQLInstanceDatabase`` over SQLite."""

import copy
import dataclasses
import json
from pathlib import Path

import pytest

from aiflow.core.graph_format import group_to_dict, upgrade
from aiflow.core.migration import rename_node_type, rename_port
from fixtures.rename_library import forget_library, install_library

pytest.importorskip("sqlalchemy")

from aiflow.database import PostgreSQLInstanceDatabase  # noqa: E402
from aiflow.database.instance_database.PostgreSQLInstanceDatabase import (  # noqa: E402
    NodeData,
)

STATIC = ("mignodes.foo", "Static")


def _row(hash, module_qualname, inputs, connected=(), definition=None):
    module, qualname = module_qualname
    return NodeData(
        hash=hash,
        qualname=qualname,
        module=module,
        version="0",
        connected_inputs=list(connected),
        inputs=inputs,
        outputs=["energy"],
        output_path=None,
        definition=definition,
    )


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A database holding a chain static → next → other, a node of a
    same-named class from another module, and a group of two ``Static``."""
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    install_library(tmp_path / "lib")
    from mignodes.foo import Pair

    pair = json.dumps(group_to_dict(Pair(structure="Static")))
    db = PostgreSQLInstanceDatabase(f"sqlite:///{tmp_path / 'db.sqlite'}")
    db.init()
    for row in [
        _row("static", STATIC, {"structure": "Static", "energy": 1.0}),
        _row("next", STATIC, {"energy": "static@energy"}, ["energy"]),
        _row(
            "other",
            ("mignodes.foo", "Other"),
            {"structure": "energy", "energy": "next@energy"},
            ["energy"],
        ),
        _row("foreign", ("othernodes", "Static"), {"energy": 1.0}),
        _row("pair", ("mignodes.foo", "Pair"), {}, definition=pair),
    ]:
        db.create(row)
    yield db
    forget_library()


def _rows(db) -> dict:
    return {
        h: dataclasses.asdict(db.read(h))
        for h in ("static", "next", "other", "foreign", "pair")
    }


def _definition(row: dict, edit) -> None:
    doc = json.loads(row["definition"])
    edit(doc, doc["subgraph"]["nodes"])
    row["definition"] = json.dumps(doc)


def _retyped(rows):
    for h in ("static", "next"):
        rows[h].update(module="mignodes.bar", qualname="AseStatic")

    def edit(doc, children):
        for child in children.values():
            child["type"] = "mignodes.bar.AseStatic"

    _definition(rows["pair"], edit)
    return {"static", "next", "pair"}


def _input_renamed(rows):
    rows["static"]["inputs"] = {"structure": "Static", "shift": 1.0}
    rows["next"]["inputs"] = {"shift": "static@energy"}
    rows["next"]["connected_inputs"] = ["shift"]

    def edit(doc, children):
        children["s"]["inputs"]["shift"] = children["s"]["inputs"].pop("energy")
        doc["subgraph"]["edges"][0]["targetHandle"] = "shift"

    _definition(rows["pair"], edit)
    return {"static", "next", "pair"}


def _output_renamed(rows):
    rows["static"]["outputs"] = rows["next"]["outputs"] = ["total"]
    rows["next"]["inputs"] = {"energy": "static@total"}
    rows["other"]["inputs"] = {"structure": "energy", "energy": "next@total"}

    def edit(doc, children):
        for child in children.values():
            child["outputs"] = ["total"]
        doc["subgraph"]["edges"][0]["sourceHandle"] = "total"
        doc["output_boundaries"]["energy"]["internal_port"] = "total"
        doc["exposed_output_map"]["energy"] = ["t", "total"]
        doc["output_aliases"]["energy"] = ["t", "total"]

    _definition(rows["pair"], edit)
    return {"static", "next", "other", "pair"}


CASES = {
    "node type": (
        lambda db, dry: rename_node_type(
            "mignodes.foo.Static",
            "mignodes.bar.AseStatic",
            targets=[],
            db=db,
            dry_run=dry,
        ),
        _retyped,
    ),
    "input port": (
        lambda db, dry: rename_port(
            "mignodes.foo.Static", "energy", "shift", targets=[], db=db, dry_run=dry
        ),
        _input_renamed,
    ),
    "output port": (
        lambda db, dry: rename_port(
            "mignodes.foo.Static",
            "energy",
            "total",
            is_input=False,
            targets=[],
            db=db,
            dry_run=dry,
        ),
        _output_renamed,
    ),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_rename_rewrites_exactly_the_references_in_the_database(db, case):
    rename, expected = case
    rows = _rows(db)
    changed = expected(new := copy.deepcopy(rows))

    dry = rename(db, True)
    assert _rows(db) == rows

    report = rename(db, False)

    assert report.errors == []
    assert _rows(db) == new
    assert sorted(c.file for c in report.changes) == sorted(f"db:{h}" for h in changed)
    assert [str(c) for c in dry.changes] == [str(c) for c in report.changes]


def test_a_version_1_definition_is_written_back_in_the_current_version(tmp_path):
    v1_path = Path(__file__).parents[1] / "core/data/graph_documents_v1"
    v1 = json.loads((v1_path / "group_document.json").read_text())
    db = PostgreSQLInstanceDatabase(f"sqlite:///{tmp_path / 'db.sqlite'}")
    db.init()
    db.create(
        _row("group", ("fixtures.nodes", "AddGroup"), {}, definition=json.dumps(v1))
    )

    report = rename_node_type(
        "fixtures.nodes.Add", "fixtures.nodes.Plus", targets=[], db=db
    )

    expected = upgrade(v1)
    expected["subgraph"]["nodes"]["add"]["type"] = "fixtures.nodes.Plus"
    assert report.errors == []
    assert json.loads(db.read("group").definition) == expected
