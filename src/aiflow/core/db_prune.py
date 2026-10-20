"""Deleting a node from the instance database together with its dependencies.

The instance database is a single, content-addressed table with no foreign
keys: nothing in the database stops a delete from orphaning the rows that
pointed at the deleted one, and nothing records who pointed where.  The rules
therefore live here, as pure functions over plain row dicts, so that they can
be tested without a database and so the preview the GUI shows and the deletion
it performs are computed by the same code and cannot drift apart.

Content addressing is what makes this delicate.  An identical node is *one*
row, shared by every workflow that happens to contain it, so a dependency can
be reachable from the node being deleted and still be needed by an unrelated
workflow somewhere else in the table.  Nothing is removed without counting
references across every row, through every channel a reference can travel.

There are four such channels, and all four have to be read:

``inputs`` / ``connected_inputs``
    A connected input port is stored as the string ``"<hash>@<source port>"``.
``executor``
    Its own column, because the reserved ports (``store``, ``executor``,
    ``debug``) are stripped out of ``inputs`` before a row is written.
``definition`` → ``resource_provenance``
    Soft pointers (``source_hash``) that restore does not follow but that
    dangle just the same.
``master_hash``
    A back-pointer to the pre-execution copy of a node consumed as a value.

Deletion is only partly reversible: re-running a workflow re-inserts the
metadata, but the HDF5 outputs are gone for good.

Three kinds of thing are removed with a row, and only the first is small:

``<storage_path>/<hash>.hdf5`` and ``output_path``
    The stored outputs.
``<cache_directory>/<hash>/``
    The working directory of the compute job, if it ran on a queue.  This is
    where the size is — an MD run leaves its trajectory there — and nothing
    else ever cleans it up, so leaving it behind means the files become
    unreachable rather than gone.
``<cache_directory>/<hash>_i.h5``, ``_o.h5``, ``_history.json``, ``.failed-*``
    executorlib's handover files and whatever a Retry archived.  ``_o.h5`` in
    particular has to go: while it is there the engine will happily collect a
    result for a node that no longer exists in the table.
"""

from __future__ import annotations

import json
import pathlib

__all__ = [
    "dependencies_of",
    "dependency_closure",
    "referrer_index",
    "cache_entries_of",
    "plan_deletion",
    "execute_deletion",
    "format_deletion_plan",
    "format_deletion_result",
    "human_bytes",
]

#: Shortest string accepted as a hash in a ``"<hash>@<port>"`` reference.
#: Mirrors the heuristic the writer uses when it decides which inputs are
#: connected, so that reader and writer agree on what looks like a reference.
HASH_MIN_LEN = 40

#: Statuses that describe a run which has not finished.  The upstream graph of
#: such a row is its only crash-recovery record, so it is never collected as a
#: dependency of something else.
UNFINISHED_STATUS = ("Submitted", "Pending")


# --------------------------------------------------------------------------- #
#  Reading references out of a row                                            #
# --------------------------------------------------------------------------- #


def _hash_of(row) -> str:
    return str(row.get("hash") or "")


def _hash_ref(value) -> "str | None":
    """The hash a connected-input value points at, or None.

    Input values are a mix of literals and ``"<hash>@<port>"`` references, and
    a plain string value can superficially look like the latter — hence the
    length check rather than a bare ``"@" in value``.
    """
    if not isinstance(value, str):
        return None
    head, sep, _ = value.rpartition("@")
    if not sep or len(head) < HASH_MIN_LEN:
        return None
    return head


def _provenance_hashes(definition) -> set:
    """Hashes recorded in a row's resource provenance, if it has any."""
    if not definition:
        return set()
    try:
        data = json.loads(definition)
    except (TypeError, ValueError):
        return set()
    if not isinstance(data, dict):
        return set()
    provenance = data.get("resource_provenance") or {}
    if not isinstance(provenance, dict):
        return set()
    return {
        str(entry["source_hash"])
        for entry in provenance.values()
        if isinstance(entry, dict) and entry.get("source_hash")
    }


def dependencies_of(row) -> set:
    """Every row *row* needs in order to be restored.

    ``master_hash`` is deliberately *not* followed here.  Nothing reads it back
    on restore and it points at a pre-execution copy, so following it would
    pull unrelated history into the closure.  It is still counted as an inbound
    reference by :func:`referrer_index`, so a row that something points back to
    is never removed.
    """
    deps = set()
    inputs = row.get("inputs") or {}
    if isinstance(inputs, dict):
        for name in row.get("connected_inputs") or []:
            ref = _hash_ref(inputs.get(name))
            if ref:
                deps.add(ref)
    if row.get("executor"):
        deps.add(str(row["executor"]))
    deps |= _provenance_hashes(row.get("definition"))
    deps.discard(_hash_of(row))
    return deps


def _outbound_refs(row) -> set:
    """Every hash *row* mentions, through any channel.

    Wider than :func:`dependencies_of`: it includes ``master_hash`` and scans
    *all* input values rather than only those listed in ``connected_inputs``.
    This is the set used to count inbound references, where missing one would
    mean deleting a row somebody still needs — so it errs towards finding too
    many.
    """
    refs = set()
    inputs = row.get("inputs") or {}
    if isinstance(inputs, dict):
        for value in inputs.values():
            ref = _hash_ref(value)
            if ref:
                refs.add(ref)
    for column in ("executor", "master_hash"):
        if row.get(column):
            refs.add(str(row[column]))
    refs |= _provenance_hashes(row.get("definition"))
    refs.discard(_hash_of(row))
    return refs


def referrer_index(rows) -> dict:
    """Map every hash to the hashes of the rows that point at it.

    Built in one pass because the fixed point below asks "who still needs
    this?" repeatedly, and the table is read whole anyway.
    """
    index: dict = {}
    for row in rows:
        source = _hash_of(row)
        for target in _outbound_refs(row):
            index.setdefault(target, set()).add(source)
    return index


def dependency_closure(rows_by_hash, root) -> set:
    """Every row reachable from *root* by following dependencies, *root* aside.

    Rows missing from *rows_by_hash* are skipped: a dangling reference is a
    pre-existing inconsistency, not a reason to refuse to delete anything.
    """
    root = str(root)
    seen: set = set()
    stack = [root]
    while stack:
        row = rows_by_hash.get(stack.pop())
        if row is None:
            continue
        for dep in dependencies_of(row):
            if dep != root and dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


# --------------------------------------------------------------------------- #
#  Planning                                                                   #
# --------------------------------------------------------------------------- #


def _label(row) -> str:
    return str(row.get("qualname") or "") or _hash_of(row)[:12]


def _named(row) -> str:
    """*row* identified unambiguously, for prose that has no hash column.

    Qualnames repeat heavily — the same node computed from different inputs is
    a different row with the same name — so "still used by Lammps" on its own
    can name a row that is itself in the delete list, which reads as a
    contradiction.  The hash is what tells them apart.
    """
    return f"{_label(row)} ({_hash_of(row)[:12]})"


def _keep_reason(row, *, owner) -> "str | None":
    """Why this dependency must survive regardless of who references it."""
    status = str(row.get("status") or "")
    if status in UNFINISHED_STATUS:
        return f"still {status.lower()} — it is its own recovery record"
    row_user = str(row.get("user") or "")
    if owner and row_user and row_user != owner:
        return f"owned by {row_user}"
    return None


def _output_files(row, storage_path) -> list:
    """The output files belonging to *row*.

    Both the recorded ``output_path`` and the content-addressed default
    location: the engine probes the latter directly when it looks for a cache
    hit, so a file left behind there makes a deleted node still look cached.
    That is the one that bites.
    """
    paths = []
    recorded = row.get("output_path")
    if recorded:
        paths.append(pathlib.Path(str(recorded)))
    if storage_path:
        paths.append(pathlib.Path(str(storage_path)) / f"{_hash_of(row)}.hdf5")
    out, seen = [], set()
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _cache_directory(row, by_hash) -> str:
    """Where the queue wrote this row's files, according to the table.

    The trail :func:`aiflow.core.remote_cache.cache_directory_for` follows, read out
    of the rows already in hand rather than by querying the database again:
    the row's ``executor`` column holds the hash of the executor node, and
    that node's own row carries ``cache_directory`` among its inputs.

    ``""`` when the chain cannot be followed, which is the normal answer — a
    node that never ran on a cluster has no cache directory.
    """
    executor = by_hash.get(str(row.get("executor") or ""))
    if executor is None:
        return ""
    inputs = executor.get("inputs") or {}
    if not isinstance(inputs, dict):
        return ""
    configured = str(inputs.get("cache_directory") or "")
    if not configured:
        return ""
    try:
        from aiflow.core.remote_cache import resolve_cache_directory
    except ImportError:  # pragma: no cover - core always ships it
        return configured
    return resolve_cache_directory(configured)


def _entry_size(path) -> int:
    """Bytes held by *path*, counting a directory's contents.  0 if unreadable.

    Only ever used to tell the user what they are about to free, so an
    unreadable corner is worth understating rather than refusing over.
    """
    try:
        if path.is_file():
            return path.stat().st_size
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    except OSError:
        return 0


def cache_entries_of(row, by_hash) -> list:
    """The working directory and queue-cache files belonging to *row*.

    executorlib names everything it writes for one task after the cache key,
    which is the node hash: the working directory ``<hash>/``, the ``_i.h5``
    and ``_o.h5`` handed to and from the compute job, the ``_history.json`` of
    past attempts, and any ``<hash>.failed-<jobid>/`` that a Retry moved
    aside.  One glob therefore finds them all, and will keep finding them if
    another sidecar is added later — a 64-character hash cannot be the prefix
    of a different key.

    Files come before directories so that a removal interrupted part-way has
    already taken ``_o.h5`` with it: a leftover working directory is waste,
    whereas a leftover ``_o.h5`` is a result the engine would still collect
    for a node that no longer has a row.

    Returns ``[{"path", "is_dir", "bytes"}]``.
    """
    cache_directory = _cache_directory(row, by_hash)
    node_hash = _hash_of(row)
    if not cache_directory or not node_hash:
        return []
    try:
        found = sorted(pathlib.Path(cache_directory).glob(f"{node_hash}*"))
    except OSError:
        return []
    entries = [
        {"path": str(p), "is_dir": p.is_dir(), "bytes": _entry_size(p)} for p in found
    ]
    entries.sort(key=lambda e: (e["is_dir"], e["path"]))
    return entries


def plan_deletion(rows, root, *, storage_path=None, owner=None) -> dict:
    """Work out what deleting *root* may take with it.

    *rows* must be every row of the table — reference counting over a subset
    would happily delete a node an unseen workflow depends on.

    A dependency is removed only when every row pointing at it is itself being
    removed.  That is decided by iterating to a fixed point, because freeing
    one row can leave the next with no referrers left.

    *root* itself is always scheduled for deletion: it is what the user asked
    for.  Its status only produces a warning, so that a node whose job is
    still in the queue can be cleared out deliberately — unlike its
    dependencies, which are collateral and are kept whenever in doubt.

    Returns a plan dict with ``delete``, ``kept``, ``files`` and ``warnings``,
    suitable both for :func:`format_deletion_plan` and
    :func:`execute_deletion`.
    """
    rows = [dict(row) for row in rows]
    by_hash = {_hash_of(row): row for row in rows}
    root = str(root)
    if root not in by_hash:
        raise KeyError(f"no row with hash {root!r}")

    index = referrer_index(rows)
    delete = {root}
    kept: dict = {}
    candidates = dependency_closure(by_hash, root)

    changed = True
    while changed:
        changed = False
        for candidate in sorted(candidates - delete):
            row = by_hash.get(candidate)
            if row is None:
                continue
            reason = _keep_reason(row, owner=owner)
            if reason:
                kept[candidate] = reason
                continue
            outside = index.get(candidate, set()) - delete
            if outside:
                names = sorted({_named(by_hash[h]) for h in outside if h in by_hash})
                shown = ", ".join(names[:2]) or f"{len(outside)} row(s)"
                more = f" and {len(names) - 2} more" if len(names) > 2 else ""
                kept[candidate] = f"still used by {shown}{more}"
                continue
            delete.add(candidate)
            kept.pop(candidate, None)
            changed = True

    warnings = []
    root_status = str(by_hash[root].get("status") or "")
    if root_status in UNFINISHED_STATUS:
        warnings.append(
            f"'{_label(by_hash[root])}' is still {root_status.lower()}. Deleting it "
            "discards the only record of that run, so a result the job writes "
            "later can no longer be collected — and the working directory goes "
            "with it, which is the directory a job still on the queue is writing "
            "into. Cancel the job first if it has not finished."
        )
    root_user = str(by_hash[root].get("user") or "")
    if owner and root_user and root_user != owner:
        warnings.append(
            f"'{_label(by_hash[root])}' belongs to {root_user}, not {owner}."
        )

    # A file is only ever removed when no surviving row claims it: the store is
    # content-addressed, so two rows can legitimately name the same file.
    surviving = {
        str(row.get("output_path"))
        for h, row in by_hash.items()
        if h not in delete and row.get("output_path")
    }
    entries, files, cache = [], [], []
    for h in [root] + sorted(delete - {root}):
        row = by_hash[h]
        own = [p for p in _output_files(row, storage_path) if str(p) not in surviving]
        files += own
        # No "claimed by a survivor" check for these: unlike ``output_path``,
        # which two rows can legitimately name, the cache key *is* the hash, so
        # these files belong to this row and to no other.
        own_cache = cache_entries_of(row, by_hash)
        cache += own_cache
        entries.append(
            {
                "hash": h,
                "label": _label(row),
                "name": _named(row),
                "module": str(row.get("module") or ""),
                "status": str(row.get("status") or ""),
                "user": str(row.get("user") or ""),
                "is_root": h == root,
                "files": [str(p) for p in own],
                "cache": own_cache,
            }
        )

    return {
        "root": root,
        "delete": entries,
        "kept": [
            {"hash": h, "label": _label(by_hash[h]), "reason": reason}
            for h, reason in sorted(kept.items(), key=lambda kv: _label(by_hash[kv[0]]))
        ],
        "files": [str(p) for p in files],
        "cache": cache,
        "cache_bytes": sum(entry["bytes"] for entry in cache),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
#  Carrying it out                                                            #
# --------------------------------------------------------------------------- #


def execute_deletion(db, plan) -> dict:
    """Delete the rows in *plan*, with their output files and queue cache.

    The files go before the row, deliberately.  A row deleted while its output
    file or its ``_o.h5`` survives leaves the engine believing the node is
    still cached, which is worse than the reverse: a file left behind with no
    row is merely waste.  So anything that cannot be removed cancels that
    row's deletion and is reported instead.

    Returns ``{"deleted", "files", "cache", "freed", "errors"}``, where
    ``freed`` is the bytes the cache entries were holding — for a queue run
    that is essentially all of it.
    """
    import shutil

    deleted, removed_files, removed_cache, freed, errors = [], [], [], 0, []
    for entry in plan["delete"]:
        failed = False
        for name in entry["files"]:
            path = pathlib.Path(name)
            try:
                path.unlink()
                removed_files.append(name)
            except FileNotFoundError:
                pass
            except OSError as error:
                errors.append(f"{entry['name']}: cannot remove {name}: {error}")
                failed = True
        for cached in entry.get("cache") or []:
            path = pathlib.Path(cached["path"])
            try:
                if cached["is_dir"]:
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except FileNotFoundError:
                continue
            except OSError as error:
                errors.append(
                    f"{entry['name']}: cannot remove {cached['path']}: {error}"
                )
                failed = True
                continue
            removed_cache.append(cached["path"])
            freed += cached["bytes"]
        if failed:
            continue
        try:
            db.delete(entry["hash"])
            deleted.append(entry["name"])
        except Exception as error:  # noqa: BLE001 - reported, not raised
            errors.append(f"{entry['name']}: {error}")
    return {
        "deleted": deleted,
        "files": removed_files,
        "cache": removed_cache,
        "freed": freed,
        "errors": errors,
    }


# --------------------------------------------------------------------------- #
#  Showing it                                                                 #
# --------------------------------------------------------------------------- #


def human_bytes(size: int) -> str:
    """``1.4 GB``.  Plain enough to read in a confirmation dialog."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if size >= scale:
            return f"{size / scale:.1f} {unit}"
    return f"{size} B"


def format_deletion_plan(plan) -> str:
    """Render a plan from :func:`plan_deletion` as markdown.

    Written for someone deciding whether to go ahead, so it leads with the
    count and with how much disk is involved, names every row that would go,
    and says why each dependency that stays is staying — a kept row is the
    interesting case, not a failure.
    """
    entries = plan["delete"]
    root = next((e for e in entries if e["is_root"]), None)
    name = f"'{root['label']}'" if root else "node"
    extra = len(entries) - 1
    cache = plan.get("cache") or []

    lines = [f"## Delete {name}", ""]
    if extra:
        lines.append(
            f"Removes **{len(entries)} rows**: {name} and **{extra}** "
            f"{'dependency' if extra == 1 else 'dependencies'} nothing else uses."
        )
    else:
        lines.append(f"Removes **{name}** only — every dependency is still in use.")
    if cache:
        lines.append("")
        lines.append(
            f"The working directories and queue cache files of these rows go "
            f"with them — **{len(cache)} entr"
            f"{'y' if len(cache) == 1 else 'ies'}, "
            f"{human_bytes(plan.get('cache_bytes', 0))}**."
        )
    lines.append("")

    for warning in plan["warnings"]:
        lines += [f"> ⚠️ {warning}", ""]

    lines += ["| | Node | Module | Hash |", "|:--|:--|:--|:--|"]
    for entry in entries:
        marker = "**target**" if entry["is_root"] else "dep"
        lines.append(
            f"| {marker} | {entry['label']} | `{entry['module']}` | "
            f"`{entry['hash'][:12]}` |"
        )
    lines.append("")

    if plan["kept"]:
        lines += [
            f"**Kept ({len(plan['kept'])})** — reachable, but still needed:",
            "",
            "| Node | Hash | Why |",
            "|:--|:--|:--|",
        ]
        lines += [
            f"| {k['label']} | `{k['hash'][:12]}` | {k['reason']} |"
            for k in plan["kept"]
        ]
        lines.append("")

    files = plan["files"]
    if files:
        shown = files[:10]
        lines += [
            f"**Output files to be removed ({len(files)})** — these are not "
            "recoverable:",
            "",
        ]
        lines += [f"- `{name}`" for name in shown]
        if len(files) > len(shown):
            lines.append(f"- … and {len(files) - len(shown)} more")
        lines.append("")
    else:
        lines += ["No output files to remove.", ""]

    if cache:
        shown = cache[:10]
        lines += [
            f"**Working directory and queue cache to be removed "
            f"({len(cache)}, {human_bytes(plan.get('cache_bytes', 0))})** — the "
            "job's own files: its trajectory and logs, the `_i.h5`/`_o.h5` it "
            "exchanged with the queue, and any archived failed attempt. Nothing "
            "else cleans these up, and they are not recoverable:",
            "",
        ]
        lines += [
            f"- `{entry['path']}`{'/' if entry['is_dir'] else ''} "
            f"({human_bytes(entry['bytes'])})"
            for entry in shown
        ]
        if len(cache) > len(shown):
            lines.append(f"- … and {len(cache) - len(shown)} more")
        lines.append("")

    return "\n".join(lines)


def format_deletion_result(result, *, dropped=0) -> str:
    """Render the outcome of :func:`execute_deletion` as markdown.

    A deletion leaves nothing on screen to look at, so without this the panel
    would still be showing the plan and there would be no way to tell whether
    anything happened. It replaces the plan, so it has to say what became of
    every part of it, including the rows that were deliberately spared.
    """
    deleted, files, errors = result["deleted"], result["files"], result["errors"]
    cache, freed = result.get("cache") or [], result.get("freed", 0)

    if deleted:
        lines = [
            f"## Deleted {len(deleted)} row"
            f"{'' if len(deleted) == 1 else 's'}",
            "",
        ]
        lines += [f"- {name}" for name in deleted]
        lines.append("")
        if files:
            lines += [
                f"Removed {len(files)} output file"
                f"{'' if len(files) == 1 else 's'}.",
                "",
            ]
        if cache:
            lines += [
                f"Removed {len(cache)} working-directory and queue cache "
                f"entr{'y' if len(cache) == 1 else 'ies'}, freeing "
                f"{human_bytes(freed)}.",
                "",
            ]
    else:
        lines = ["## Nothing was deleted", ""]

    if dropped:
        lines += [
            f"> ℹ️ {dropped} row{'' if dropped == 1 else 's'} in the plan "
            "turned out to be needed after it was shown, and were left alone.",
            "",
        ]

    if errors:
        lines += [f"**{len(errors)} problem(s):**", ""]
        lines += [f"- {error}" for error in errors]
        lines.append("")

    return "\n".join(lines)
