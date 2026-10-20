"""
Rename/migration utilities for aiflow workflow .py files and the database.

Public functions
----------------
rename_node_type(old_path, new_path, targets=None, db=None, dry_run=False)
    Rename a node class everywhere it is referenced in workflow files and the DB.

rename_port(node_path, old_port, new_port, is_input=True, targets=None, db=None, dry_run=False)
    Rename a port on a specific node type in workflow files and the DB.

Both functions return a MigrationReport listing every change made (or that
would be made when dry_run=True).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ─── Report types ────────────────────────────────────────────────────────────


@dataclass
class ChangeRecord:
    file: str
    description: str
    old: str
    new: str

    def __str__(self) -> str:
        return f"{self.file}: {self.description}"


@dataclass
class MigrationReport:
    changes: list[ChangeRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        parts = []
        if self.changes:
            parts.append(f"{len(self.changes)} change(s):")
            for c in self.changes:
                parts.append(f"  {c}")
        else:
            parts.append("No changes.")
        for e in self.errors:
            parts.append(f"  ERROR: {e}")
        return "\n".join(parts)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _split_path(dotted_path: str) -> tuple[str, str]:
    """Split 'a.b.ClassName' → ('a.b', 'ClassName')."""
    module, _, qualname = dotted_path.rpartition(".")
    if not module:
        raise ValueError(
            f"Expected 'module.ClassName', got {dotted_path!r}. "
            "Provide the fully-qualified dotted path."
        )
    return module, qualname


_SKIP_DIRS = frozenset(
    {"__pycache__", ".venv", "venv", "site-packages", ".git", "node_modules"}
)


def _discover_targets(targets: list[str | Path] | None) -> list[Path]:
    """Collect .py files from *targets* (or cwd when None)."""

    def _walk(root: Path) -> list[Path]:
        result = []
        for p in root.rglob("*.py"):
            if any(part in _SKIP_DIRS for part in p.parts):
                continue
            result.append(p)
        return result

    if targets is None:
        return _walk(Path.cwd())

    result = []
    for t in targets:
        p = Path(t)
        if p.is_dir():
            result.extend(_walk(p))
        elif p.suffix == ".py":
            result.append(p)
    return result


# ─── Python-file migration ────────────────────────────────────────────────────


def _migrate_py_node_type(
    path: Path,
    old_module: str,
    old_qualname: str,
    new_module: str,
    new_qualname: str,
    dry_run: bool,
) -> list[ChangeRecord]:
    """Rewrite one .py workflow file for a node-type rename."""
    try:
        source = path.read_text(encoding="utf-8")
    except Exception as exc:
        return [ChangeRecord(str(path), f"read error: {exc}", "", "")]

    original = source
    changes: list[ChangeRecord] = []
    path_str = str(path)

    # Fast exit: neither old name nor old module appears in the file
    if old_qualname not in source and old_module not in source:
        return changes

    # Step 1 — rename the class name everywhere (imports + call sites)
    if old_qualname != new_qualname:
        new_source = re.sub(
            r"\b" + re.escape(old_qualname) + r"\b", new_qualname, source
        )
        if new_source != source:
            changes.append(
                ChangeRecord(
                    path_str,
                    f"rename class {old_qualname!r} → {new_qualname!r}",
                    old_qualname,
                    new_qualname,
                )
            )
            source = new_source

    # Step 2 — update the import module if it changed
    # After step 1 the affected imports read: from old_module import new_qualname [, ...]
    if old_module != new_module:
        source, mod_changes = _update_import_module(
            source, old_module, new_module, new_qualname, path_str
        )
        changes.extend(mod_changes)

    if not dry_run and source != original:
        path.write_text(source, encoding="utf-8")

    return changes


def _update_import_module(
    source: str,
    old_module: str,
    new_module: str,
    qualname: str,
    path_str: str,
) -> tuple[str, list[ChangeRecord]]:
    """Move *qualname* from *old_module* import to *new_module* import."""
    changes: list[ChangeRecord] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source, changes

    lines = source.splitlines(keepends=True)

    # Find ImportFrom nodes for old_module that contain qualname
    old_import_info: list[tuple[int, list[str]]] = []  # (1-indexed lineno, all names)
    new_module_lineno: int | None = None
    new_module_names: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        node_module = node.module or ""
        names = [a.name for a in node.names]
        if node_module == old_module and qualname in names:
            old_import_info.append((node.lineno, names))
        if node_module == new_module:
            new_module_lineno = node.lineno
            new_module_names = list(names)

    if not old_import_info:
        return source, changes

    last_old_lineno = max(ln for ln, _ in old_import_info)

    # Rewrite each old import line
    for lineno, names in old_import_info:
        idx = lineno - 1
        old_line = lines[idx]
        remaining = [n for n in names if n != qualname]
        new_line = (
            f"from {old_module} import {', '.join(remaining)}\n" if remaining else ""
        )
        changes.append(
            ChangeRecord(
                path_str,
                f"update import for {qualname!r}: module {old_module!r} → {new_module!r}",
                old_line.rstrip(),
                new_line.rstrip(),
            )
        )
        lines[idx] = new_line

    # Add qualname to the new_module import (merge or insert)
    if new_module_lineno is not None:
        idx = new_module_lineno - 1
        merged_names = new_module_names + [qualname]
        new_line = f"from {new_module} import {', '.join(merged_names)}\n"
        changes.append(
            ChangeRecord(
                path_str,
                f"merge {qualname!r} into existing import from {new_module!r}",
                lines[idx].rstrip(),
                new_line.rstrip(),
            )
        )
        lines[idx] = new_line
    else:
        # Insert a new import line after the last modified old import
        new_import = f"from {new_module} import {qualname}\n"
        changes.append(
            ChangeRecord(
                path_str,
                f"add 'from {new_module} import {qualname}'",
                "",
                new_import.rstrip(),
            )
        )
        lines.insert(last_old_lineno, new_import)

    return "".join(lines), changes


def _migrate_py_port(
    path: Path,
    node_qualname: str,
    old_port: str,
    new_port: str,
    is_input: bool,
    dry_run: bool,
) -> list[ChangeRecord]:
    """Rewrite one .py workflow file for a port rename on a specific node class."""
    try:
        source = path.read_text(encoding="utf-8")
    except Exception as exc:
        return [ChangeRecord(str(path), f"read error: {exc}", "", "")]

    # Fast exit: the class name is not in the file at all
    if node_qualname not in source:
        return []

    original = source
    changes: list[ChangeRecord] = []
    path_str = str(path)

    # Step 1 — build {instance_label: class_name} from assignment lines
    instance_map: dict[str, str] = {}
    for m in re.finditer(
        r"(?m)^[ \t]*\w+\.(\w+)\s*=\s*(\w+)\s*\(",
        source,
    ):
        instance_map[m.group(1)] = m.group(2)
    affected_labels = {lbl for lbl, cls in instance_map.items() if cls == node_qualname}

    # Step 2 — rename kwargs in ClassName(old_port=...) call sites via AST
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    source_lines = source.splitlines()
    kwarg_positions: list[tuple[int, int]] = []  # (0-indexed line, col_offset)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = (
            func.id
            if isinstance(func, ast.Name)
            else (func.attr if isinstance(func, ast.Attribute) else None)
        )
        if func_name != node_qualname:
            continue
        for kw in node.keywords:
            if kw.arg == old_port:
                kwarg_positions.append((kw.lineno - 1, kw.col_offset))

    if kwarg_positions:
        expected = old_port + "="
        for line_idx, col_offset in sorted(kwarg_positions, reverse=True):
            line = source_lines[line_idx]
            if line[col_offset : col_offset + len(expected)] == expected:
                source_lines[line_idx] = (
                    line[:col_offset]
                    + new_port
                    + "="
                    + line[col_offset + len(expected) :]
                )
        changes.append(
            ChangeRecord(
                path_str,
                f"rename kwarg {old_port!r} → {new_port!r} in {node_qualname}() call(s)",
                old_port,
                new_port,
            )
        )
        source = "\n".join(source_lines)
        if original.endswith("\n") and not source.endswith("\n"):
            source += "\n"

    # Step 3 — rename .outputs.old_port references on known instances
    for label in sorted(affected_labels):
        pattern = (
            r"\b" + re.escape(label) + r"\.outputs\." + re.escape(old_port) + r"\b"
        )
        replacement = f"{label}.outputs.{new_port}"
        new_source = re.sub(pattern, replacement, source)
        if new_source != source:
            changes.append(
                ChangeRecord(
                    path_str,
                    f"rename {label}.outputs.{old_port!r} → {label}.outputs.{new_port!r}",
                    f"{label}.outputs.{old_port}",
                    f"{label}.outputs.{new_port}",
                )
            )
            source = new_source

    # Step 4 — rename string literals in restore lines for known instances
    for label in sorted(affected_labels):
        for method in ("inputs.add", "inputs.set_port_list"):
            old_str = f'.{method}("{old_port}"'
            new_str = f'.{method}("{new_port}"'
            label_pattern = re.compile(
                r"(?<=" + re.escape(label) + r")" + re.escape(old_str)
            )
            new_source = label_pattern.sub(new_str, source)
            if new_source != source:
                changes.append(
                    ChangeRecord(
                        path_str,
                        f"rename .{method}({old_port!r}, ...) on {label!r}",
                        old_str,
                        new_str,
                    )
                )
                source = new_source

    if not dry_run and source != original:
        path.write_text(source, encoding="utf-8")

    return changes


# ─── Database migration ───────────────────────────────────────────────────────


def _rewrite_type_in_definition(obj: Any, old_type: str, new_type: str) -> Any:
    """Recursively rewrite 'type' values in a parsed GroupNode definition."""
    if isinstance(obj, dict):
        return {
            k: (
                new_type
                if k == "type" and v == old_type
                else _rewrite_type_in_definition(v, old_type, new_type)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_rewrite_type_in_definition(item, old_type, new_type) for item in obj]
    return obj


def _rewrite_port_in_definition(
    obj: Any, old_port: str, new_port: str, is_input: bool
) -> Any:
    """Recursively rewrite port names in a parsed GroupNode definition."""
    if isinstance(obj, dict):
        result: dict = {}
        for k, v in obj.items():
            new_v = _rewrite_port_in_definition(v, old_port, new_port, is_input)
            # Rename keys in 'inputs' sub-dicts when migrating input ports
            if k == "inputs" and isinstance(v, dict) and is_input and old_port in v:
                new_v = {
                    (new_port if pk == old_port else pk): pv for pk, pv in new_v.items()
                }
            result[k] = new_v
        return result
    if isinstance(obj, list):
        return [
            _rewrite_port_in_definition(item, old_port, new_port, is_input)
            for item in obj
        ]
    # Scalar string values inside 'outputs' / 'connected_inputs' lists
    if isinstance(obj, str) and obj == old_port:
        return new_port
    return obj


def _migrate_db_node_type(
    db: Any,
    old_module: str,
    old_qualname: str,
    new_module: str,
    new_qualname: str,
    dry_run: bool,
) -> list[ChangeRecord]:
    changes: list[ChangeRecord] = []
    try:
        from sqlalchemy import select, update

        tbl = db.table
        with db.engine.connect() as conn:
            rows = conn.execute(
                select(tbl.c.hash, tbl.c.definition).where(
                    (tbl.c.qualname == old_qualname) & (tbl.c.module == old_module)
                )
            ).fetchall()

        old_full = f"{old_module}.{old_qualname}"
        new_full = f"{new_module}.{new_qualname}"

        for row in rows:
            h, definition = row.hash, row.definition

            new_def = definition
            if definition:
                try:
                    def_obj = json.loads(definition)
                    def_obj = _rewrite_type_in_definition(def_obj, old_full, new_full)
                    new_def = json.dumps(def_obj)
                except Exception:
                    pass

            changes.append(
                ChangeRecord(
                    f"db:{h}",
                    f"rename {old_qualname!r} → {new_qualname!r} in {old_module!r}",
                    old_full,
                    new_full,
                )
            )

            if not dry_run:
                with db.engine.begin() as conn:
                    conn.execute(
                        update(tbl)
                        .where(tbl.c.hash == h)
                        .values(
                            qualname=new_qualname,
                            module=new_module,
                            definition=new_def,
                        )
                    )
    except Exception as exc:
        changes.append(ChangeRecord("db", f"DB migration error: {exc}", "", ""))
    return changes


def _migrate_db_port(
    db: Any,
    node_module: str,
    node_qualname: str,
    old_port: str,
    new_port: str,
    is_input: bool,
    dry_run: bool,
) -> list[ChangeRecord]:
    changes: list[ChangeRecord] = []
    try:
        from sqlalchemy import select, update

        tbl = db.table
        with db.engine.connect() as conn:
            rows = conn.execute(
                select(
                    tbl.c.hash,
                    tbl.c.inputs,
                    tbl.c.outputs,
                    tbl.c.connected_inputs,
                    tbl.c.definition,
                ).where(
                    (tbl.c.qualname == node_qualname) & (tbl.c.module == node_module)
                )
            ).fetchall()

        for row in rows:
            h = row.hash
            inputs = row.inputs or {}
            outputs = row.outputs or []
            connected_inputs = row.connected_inputs or []
            definition = row.definition

            new_inputs = inputs
            new_outputs = outputs
            new_connected = connected_inputs
            new_def = definition
            modified = False

            if is_input and old_port in inputs:
                new_inputs = {
                    (new_port if k == old_port else k): v for k, v in inputs.items()
                }
                modified = True

            if not is_input and old_port in outputs:
                new_outputs = [new_port if v == old_port else v for v in outputs]
                modified = True

            if old_port in connected_inputs:
                new_connected = [
                    new_port if v == old_port else v for v in connected_inputs
                ]
                modified = True

            if definition:
                try:
                    def_obj = json.loads(definition)
                    def_obj = _rewrite_port_in_definition(
                        def_obj, old_port, new_port, is_input
                    )
                    new_def = json.dumps(def_obj)
                    if new_def != definition:
                        modified = True
                except Exception:
                    pass

            if modified:
                changes.append(
                    ChangeRecord(
                        f"db:{h}",
                        f"rename port {old_port!r} → {new_port!r} on {node_qualname}",
                        old_port,
                        new_port,
                    )
                )
                if not dry_run:
                    with db.engine.begin() as conn:
                        conn.execute(
                            update(tbl)
                            .where(tbl.c.hash == h)
                            .values(
                                inputs=new_inputs,
                                outputs=new_outputs,
                                connected_inputs=new_connected,
                                definition=new_def,
                            )
                        )
    except Exception as exc:
        changes.append(ChangeRecord("db", f"DB migration error: {exc}", "", ""))
    return changes


# ─── Public API ───────────────────────────────────────────────────────────────


def rename_node_type(
    old_path: str,
    new_path: str,
    targets: "list[str | Path] | None" = None,
    db: "Any | None" = None,
    dry_run: bool = False,
) -> MigrationReport:
    """Rename a node class in workflow .py files and optionally the database.

    Parameters
    ----------
    old_path:
        Fully-qualified class path before the rename,
        e.g. ``"pyiron_nodes.foo.StaticEnergy"``.
    new_path:
        New fully-qualified class path,
        e.g. ``"pyiron_nodes.bar.AseStatic"``.
    targets:
        List of ``.py`` files or directories to scan.
        Defaults to the current working directory (recursive).
    db:
        Optional ``InstanceDatabase`` instance (PostgreSQLInstanceDatabase).
        When given, database rows are also updated.
        Note: the ``hash`` primary key is **not** recomputed — existing cached
        results become unreachable under the new name.
    dry_run:
        When ``True``, return what would change without writing any files.
    """
    report = MigrationReport()
    try:
        old_module, old_qualname = _split_path(old_path)
        new_module, new_qualname = _split_path(new_path)
    except ValueError as exc:
        report.errors.append(str(exc))
        return report

    for path in _discover_targets(targets):
        try:
            report.changes.extend(
                _migrate_py_node_type(
                    path, old_module, old_qualname, new_module, new_qualname, dry_run
                )
            )
        except Exception as exc:
            report.errors.append(f"{path}: {exc}")

    if db is not None:
        try:
            report.changes.extend(
                _migrate_db_node_type(
                    db, old_module, old_qualname, new_module, new_qualname, dry_run
                )
            )
        except Exception as exc:
            report.errors.append(f"database: {exc}")

    return report


def rename_port(
    node_path: str,
    old_port: str,
    new_port: str,
    is_input: bool = True,
    targets: "list[str | Path] | None" = None,
    db: "Any | None" = None,
    dry_run: bool = False,
) -> MigrationReport:
    """Rename a port on a specific node type in workflow .py files and the database.

    Parameters
    ----------
    node_path:
        Fully-qualified class path of the node whose port is being renamed,
        e.g. ``"pyiron_nodes.foo.StaticEnergy"``.
    old_port:
        Current port name.
    new_port:
        New port name.
    is_input:
        ``True`` (default) for input ports, ``False`` for output ports.
    targets:
        List of ``.py`` files or directories to scan.
        Defaults to the current working directory (recursive).
    db:
        Optional ``InstanceDatabase`` instance.
    dry_run:
        When ``True``, return what would change without writing any files.
    """
    report = MigrationReport()
    try:
        node_module, node_qualname = _split_path(node_path)
    except ValueError as exc:
        report.errors.append(str(exc))
        return report

    for path in _discover_targets(targets):
        try:
            report.changes.extend(
                _migrate_py_port(
                    path, node_qualname, old_port, new_port, is_input, dry_run
                )
            )
        except Exception as exc:
            report.errors.append(f"{path}: {exc}")

    if db is not None:
        try:
            report.changes.extend(
                _migrate_db_port(
                    db,
                    node_module,
                    node_qualname,
                    old_port,
                    new_port,
                    is_input,
                    dry_run,
                )
            )
        except Exception as exc:
            report.errors.append(f"database: {exc}")

    return report
