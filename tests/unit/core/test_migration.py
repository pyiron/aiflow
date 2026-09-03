"""Tests for core.migration — workflow file rename/migration utilities."""
import sys
import os
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "pyiron_core" / "src"))

from core.migration import (
    rename_node_type,
    rename_port,
    MigrationReport,
    ChangeRecord,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────


def _make_node_type_workflow(
    tmp_path: Path,
    module: str = "pyiron_nodes.foo",
    class_name: str = "Static",
    port_name: str = "structure",
    filename: str = "workflow.py",
) -> Path:
    """Write a minimal generated-style workflow .py file."""
    source = textwrap.dedent(f"""\
        from {module} import {class_name}
        from core import Workflow

        wf = Workflow("test")

        wf.node1 = {class_name}({port_name}="Al")
        wf.node2 = {class_name}(engine=wf.node1)
    """)
    p = tmp_path / filename
    p.write_text(source)
    return p


def _make_multi_import_workflow(
    tmp_path: Path,
    module: str = "pyiron_nodes.foo",
    class_names: list[str] = None,
    filename: str = "workflow.py",
) -> Path:
    if class_names is None:
        class_names = ["Static", "Other"]
    joined = ", ".join(class_names)
    source = textwrap.dedent(f"""\
        from {module} import {joined}
        from core import Workflow

        wf = Workflow("test")
        wf.a = {class_names[0]}()
        wf.b = {class_names[1]}()
    """)
    p = tmp_path / filename
    p.write_text(source)
    return p


# ─── rename_node_type: same module ───────────────────────────────────────────


def test_same_module_import_line_rewritten(tmp_path):
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    report = rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.foo.AseStatic",
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "from pyiron_nodes.foo import AseStatic" in text
    # Old bare "Static" name must not appear (AseStatic is the new name — substring check OK)
    import re
    assert not re.search(r"\bStatic\b", text)
    assert len(report.changes) > 0


def test_same_module_call_sites_renamed(tmp_path):
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.foo.AseStatic",
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "AseStatic(" in text
    # Instance labels (LHS) are NOT renamed
    assert "wf.node1" in text
    assert "wf.node2" in text


# ─── rename_node_type: cross-module ──────────────────────────────────────────


def test_cross_module_import_updated(tmp_path):
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.bar.AseStatic",
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "from pyiron_nodes.bar import AseStatic" in text
    # Old import line gone
    assert "from pyiron_nodes.foo import Static" not in text


def test_cross_module_same_name(tmp_path):
    """Moving a class to a new module without renaming it."""
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.bar.Static",
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "from pyiron_nodes.bar import Static" in text
    assert "from pyiron_nodes.foo import Static" not in text
    assert "Static(" in text  # call sites unchanged (same name)


def test_multi_import_sibling_preserved(tmp_path):
    """Only the renamed class is moved; sibling imports stay."""
    p = _make_multi_import_workflow(tmp_path, "pyiron_nodes.foo", ["Static", "Other"])
    rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.bar.AseStatic",
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    # Sibling stays in old import
    assert "from pyiron_nodes.foo import Other" in text
    # Renamed class gets new import
    assert "from pyiron_nodes.bar import AseStatic" in text
    # Old import line should not contain Static anymore
    assert "from pyiron_nodes.foo import Static" not in text


# ─── rename_node_type: dry_run ───────────────────────────────────────────────


def test_dry_run_does_not_write(tmp_path):
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    original = p.read_text()
    report = rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.foo.AseStatic",
        targets=[p],
        dry_run=True,
    )
    assert p.read_text() == original  # file unchanged
    assert len(report.changes) > 0   # report still populated


def test_unrelated_file_not_modified(tmp_path):
    """A file containing a different class is not touched."""
    source = textwrap.dedent("""\
        from pyiron_nodes.foo import Other
        from core import Workflow
        wf = Workflow("test")
        wf.x = Other()
    """)
    p = tmp_path / "workflow.py"
    p.write_text(source)
    original = source
    report = rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.foo.AseStatic",
        targets=[p],
        dry_run=False,
    )
    assert p.read_text() == original
    assert len(report.changes) == 0


# ─── rename_port ─────────────────────────────────────────────────────────────


def _make_port_workflow(tmp_path: Path) -> Path:
    source = textwrap.dedent("""\
        from pyiron_nodes.foo import Static, Other
        from core import Workflow

        wf = Workflow("test")
        wf.calc = Static(structure="Al", engine=None)
        wf.other = Other(structure="Cu")
        wf.next = Static(energy=wf.calc.outputs.energy)
        wf.calc.inputs.set_port_list("items", ["a", "b"])
    """)
    p = tmp_path / "workflow.py"
    p.write_text(source)
    return p


def test_rename_port_kwarg(tmp_path):
    p = _make_port_workflow(tmp_path)
    rename_port(
        "pyiron_nodes.foo.Static",
        "structure",
        "atoms",
        is_input=True,
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "atoms=" in text
    # The call with Other should NOT be changed
    assert 'Other(structure="Cu")' in text


def test_rename_port_does_not_affect_other_class(tmp_path):
    """Port rename on Static must not touch Other() calls."""
    p = _make_port_workflow(tmp_path)
    rename_port(
        "pyiron_nodes.foo.Static",
        "structure",
        "atoms",
        is_input=True,
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert 'Other(structure="Cu")' in text


def test_rename_port_restore_line(tmp_path):
    p = _make_port_workflow(tmp_path)
    rename_port(
        "pyiron_nodes.foo.Static",
        "items",
        "tasks",
        is_input=True,
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert 'set_port_list("tasks"' in text
    assert 'set_port_list("items"' not in text


def test_rename_port_dry_run(tmp_path):
    p = _make_port_workflow(tmp_path)
    original = p.read_text()
    report = rename_port(
        "pyiron_nodes.foo.Static",
        "structure",
        "atoms",
        is_input=True,
        targets=[p],
        dry_run=True,
    )
    assert p.read_text() == original
    assert len(report.changes) > 0


def test_rename_output_port(tmp_path):
    """Output port rename updates .outputs.old_port references."""
    source = textwrap.dedent("""\
        from pyiron_nodes.foo import Static
        from core import Workflow

        wf = Workflow("test")
        wf.calc = Static()
        wf.next = Static(energy=wf.calc.outputs.energy)
    """)
    p = tmp_path / "workflow.py"
    p.write_text(source)
    rename_port(
        "pyiron_nodes.foo.Static",
        "energy",
        "total_energy",
        is_input=False,
        targets=[p],
        dry_run=False,
    )
    text = p.read_text()
    assert "wf.calc.outputs.total_energy" in text
    assert "wf.calc.outputs.energy" not in text


# ─── MigrationReport helpers ─────────────────────────────────────────────────


def test_report_str(tmp_path):
    p = _make_node_type_workflow(tmp_path, "pyiron_nodes.foo", "Static")
    report = rename_node_type(
        "pyiron_nodes.foo.Static",
        "pyiron_nodes.foo.AseStatic",
        targets=[p],
        dry_run=True,
    )
    s = str(report)
    assert "change" in s


def test_invalid_path_returns_error():
    report = rename_node_type("NoModule", "pyiron_nodes.bar.New")
    assert len(report.errors) == 1
    assert "module.ClassName" in report.errors[0].lower() or "expected" in report.errors[0].lower()
