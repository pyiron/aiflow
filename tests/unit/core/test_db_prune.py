"""
Unit tests for dependency-aware deletion from the instance database.

The table is content-addressed and has no foreign keys, so every safety
property here is one the application has to provide: a node shared by two
workflows must survive the deletion of either, and a reference through any of
the four channels counts.  These tests pin that behaviour down on plain row
dicts, no database involved.
"""

import json

import pytest

from aiflow.core.db_prune import (
    dependencies_of,
    dependency_closure,
    execute_deletion,
    format_deletion_plan,
    format_deletion_result,
    plan_deletion,
    referrer_index,
)


def h(name: str) -> str:
    """A hash-shaped stand-in; the real ones are 64 hex characters."""
    return name * (64 // len(name)) + name[: 64 % len(name)]


def row(
    name,
    *,
    deps=(),
    executor=None,
    master=None,
    provenance=(),
    status=None,
    user="me",
    output_path=None,
    qualname=None,
):
    """One table row, with *deps* wired as connected inputs."""
    inputs = {f"in{i}": f"{h(d)}@out" for i, d in enumerate(deps)}
    definition = None
    if provenance:
        definition = json.dumps(
            {
                "resource_provenance": {
                    f"p{i}": {"source_hash": h(p)} for i, p in enumerate(provenance)
                }
            }
        )
    return {
        "hash": h(name),
        "qualname": qualname or name.capitalize(),
        "module": "pyiron_nodes.test",
        "inputs": inputs,
        "connected_inputs": list(inputs),
        "executor": h(executor) if executor else None,
        "master_hash": h(master) if master else None,
        "definition": definition,
        "status": status,
        "user": user,
        "output_path": output_path,
    }


def hashes(plan):
    return [e["hash"] for e in plan["delete"]]


def kept(plan):
    return {k["hash"]: k["reason"] for k in plan["kept"]}


# --------------------------------------------------------------------------- #
#  Reading references                                                         #
# --------------------------------------------------------------------------- #


def test_connected_inputs_are_dependencies():
    assert dependencies_of(row("a", deps=["b", "c"])) == {h("b"), h("c")}


def test_a_literal_input_is_not_mistaken_for_a_reference():
    r = row("a")
    r["inputs"] = {"element": "Al@home", "n": 3}
    r["connected_inputs"] = ["element", "n"]

    # "Al" is far too short to be a hash, so neither value is a reference.
    assert dependencies_of(r) == set()


def test_the_executor_is_a_dependency_even_though_it_has_its_own_column():
    assert dependencies_of(row("a", executor="e")) == {h("e")}


def test_resource_provenance_hashes_are_dependencies():
    assert dependencies_of(row("a", provenance=["s"])) == {h("s")}


def test_a_broken_definition_is_ignored_rather_than_raising():
    r = row("a")
    r["definition"] = "{not json"

    assert dependencies_of(r) == set()


def test_master_hash_is_not_followed_but_is_counted():
    r = row("a", master="m")

    # Not a dependency: nothing reads it back when restoring.
    assert dependencies_of(r) == set()
    # But it is an inbound reference, so m cannot be collected under a.
    assert referrer_index([r])[h("m")] == {h("a")}


def test_closure_survives_a_dangling_reference():
    rows = {h("a"): row("a", deps=["gone"])}

    assert dependency_closure(rows, h("a")) == {h("gone")}


# --------------------------------------------------------------------------- #
#  What goes and what stays                                                   #
# --------------------------------------------------------------------------- #


def test_a_lone_node_takes_nothing_with_it():
    plan = plan_deletion([row("a")], h("a"))

    assert hashes(plan) == [h("a")]
    assert plan["kept"] == []


def test_an_unshared_chain_goes_entirely():
    rows = [row("a", deps=["b"]), row("b", deps=["c"]), row("c")]

    plan = plan_deletion(rows, h("a"))

    assert set(hashes(plan)) == {h("a"), h("b"), h("c")}
    assert plan["delete"][0]["is_root"] is True


def test_a_dependency_another_workflow_uses_is_kept():
    # b is shared: deleting a must not break the workflow ending in d.
    rows = [row("a", deps=["b"]), row("b"), row("d", deps=["b"])]

    plan = plan_deletion(rows, h("a"))

    assert hashes(plan) == [h("a")]
    # The referrer is named with its hash: qualnames repeat across rows.
    assert kept(plan)[h("b")] == f"still used by D ({h('d')[:12]})"


def test_freeing_one_row_frees_what_only_it_referenced():
    # c is referenced by both a and b, and b only by a.  c can only be seen to
    # be collectable after b has been — that is the fixed point.
    rows = [row("a", deps=["b", "c"]), row("b", deps=["c"]), row("c")]

    plan = plan_deletion(rows, h("a"))

    assert set(hashes(plan)) == {h("a"), h("b"), h("c")}


def test_an_executor_chain_is_collected_too():
    rows = [
        row("a", executor="slurm"),
        row("slurm", deps=["settings"]),
        row("settings"),
    ]

    plan = plan_deletion(rows, h("a"))

    assert set(hashes(plan)) == {h("a"), h("slurm"), h("settings")}


def test_an_executor_shared_with_another_node_is_kept():
    rows = [row("a", executor="slurm"), row("slurm"), row("d", executor="slurm")]

    plan = plan_deletion(rows, h("a"))

    assert hashes(plan) == [h("a")]
    assert h("slurm") in kept(plan)


def test_an_unfinished_dependency_is_kept_as_its_own_recovery_record():
    rows = [row("a", deps=["b"]), row("b", status="Submitted")]

    plan = plan_deletion(rows, h("a"))

    assert hashes(plan) == [h("a")]
    assert "still submitted" in kept(plan)[h("b")]


def test_an_unfinished_dependency_also_protects_what_it_needs():
    rows = [row("a", deps=["b"]), row("b", deps=["c"], status="Submitted"), row("c")]

    plan = plan_deletion(rows, h("a"))

    # c stays because b stays and b still points at it.
    assert hashes(plan) == [h("a")]
    assert set(kept(plan)) == {h("b"), h("c")}


def test_another_users_dependency_is_left_alone():
    rows = [row("a", deps=["b"]), row("b", user="colleague")]

    plan = plan_deletion(rows, h("a"), owner="me")

    assert hashes(plan) == [h("a")]
    assert kept(plan)[h("b")] == "owned by colleague"


def test_ownership_is_only_checked_when_an_owner_is_given():
    rows = [row("a", deps=["b"]), row("b", user="colleague")]

    plan = plan_deletion(rows, h("a"))

    assert set(hashes(plan)) == {h("a"), h("b")}


def test_the_target_itself_goes_whatever_its_status():
    # Unlike a dependency, the target was asked for by name — it is deleted,
    # and the risk is reported instead of silently refused.
    plan = plan_deletion([row("a", status="Submitted")], h("a"))

    assert hashes(plan) == [h("a")]
    assert any("still submitted" in w for w in plan["warnings"])


def test_deleting_another_users_node_is_flagged():
    plan = plan_deletion([row("a", user="colleague")], h("a"), owner="me")

    assert any("belongs to colleague" in w for w in plan["warnings"])


def test_an_unknown_hash_is_an_error():
    with pytest.raises(KeyError):
        plan_deletion([row("a")], h("zz"))


def test_a_reference_cycle_terminates():
    rows = [row("a", deps=["b"]), row("b", deps=["a"])]

    plan = plan_deletion(rows, h("a"))

    assert hashes(plan) == [h("a"), h("b")]


# --------------------------------------------------------------------------- #
#  Output files                                                              #
# --------------------------------------------------------------------------- #


def test_both_the_recorded_and_the_default_output_file_are_listed(tmp_path):
    rows = [row("a", output_path=str(tmp_path / "recorded.hdf5"))]

    plan = plan_deletion(rows, h("a"), storage_path=tmp_path)

    assert str(tmp_path / "recorded.hdf5") in plan["files"]
    # The content-addressed location matters even when output_path is set: the
    # engine probes it directly for a cache hit.
    assert str(tmp_path / f"{h('a')}.hdf5") in plan["files"]


def test_a_file_a_surviving_row_claims_is_not_removed(tmp_path):
    shared = str(tmp_path / "shared.hdf5")
    rows = [
        row("a", deps=["b"], output_path=shared),
        row("b", output_path=shared),
        row("d", deps=["b"]),  # keeps b alive
    ]

    plan = plan_deletion(rows, h("a"), storage_path=tmp_path)

    assert hashes(plan) == [h("a")]
    assert shared not in plan["files"]


def test_execute_removes_the_file_before_the_row(tmp_path):
    output = tmp_path / "out.hdf5"
    output.write_bytes(b"x")
    rows = [row("a", output_path=str(output))]
    plan = plan_deletion(rows, h("a"))
    calls = []

    class FakeDB:
        def delete(self, node_hash):
            # The file must already be gone by the time the row is: the
            # reverse order would leave the node looking cached.
            assert not output.exists()
            calls.append(node_hash)

    result = execute_deletion(FakeDB(), plan)

    assert calls == [h("a")]
    assert result["deleted"] == [f"A ({h('a')[:12]})"]
    assert result["files"] == [str(output)]
    assert result["errors"] == []


def test_a_file_that_cannot_be_removed_cancels_that_row(tmp_path):
    rows = [row("a", output_path=str(tmp_path / "out.hdf5"))]
    plan = plan_deletion(rows, h("a"))

    class FakeDB:
        def delete(self, node_hash):
            raise AssertionError("must not be reached")

    # Point at a directory: unlink on it raises OSError, not FileNotFoundError.
    plan["delete"][0]["files"] = [str(tmp_path)]

    result = execute_deletion(FakeDB(), plan)

    assert result["deleted"] == []
    assert len(result["errors"]) == 1
    assert "cannot remove" in result["errors"][0]


def test_a_missing_file_is_not_an_error(tmp_path):
    rows = [row("a", output_path=str(tmp_path / "never_written.hdf5"))]
    plan = plan_deletion(rows, h("a"))

    class FakeDB:
        def delete(self, node_hash):
            pass

    result = execute_deletion(FakeDB(), plan)

    assert result["deleted"] == [f"A ({h('a')[:12]})"]
    assert result["errors"] == []


def test_a_failing_row_does_not_stop_the_rest(tmp_path):
    rows = [row("a", deps=["b"]), row("b")]
    plan = plan_deletion(rows, h("a"))

    class FakeDB:
        def delete(self, node_hash):
            if node_hash == h("a"):
                raise RuntimeError("connection lost")

    result = execute_deletion(FakeDB(), plan)

    assert result["deleted"] == [f"B ({h('b')[:12]})"]
    assert "connection lost" in result["errors"][0]


# --------------------------------------------------------------------------- #
#  The preview                                                                #
# --------------------------------------------------------------------------- #


def test_the_preview_names_everything_that_would_go():
    rows = [
        row("a", deps=["b", "kept"]),
        row("b"),
        row("kept"),
        row("other", deps=["kept"], qualname="Other"),
    ]
    plan = plan_deletion(rows, h("a"))

    text = format_deletion_plan(plan)

    assert "## Delete 'A'" in text
    assert "**2 rows**" in text
    assert h("b")[:12] in text
    assert "**target**" in text
    # The kept dependency is explained, not silently dropped.
    assert "Kept (1)" in text
    assert f"still used by Other ({h('other')[:12]})" in text


def test_the_preview_says_so_when_nothing_else_can_go():
    plan = plan_deletion([row("a", deps=["b"]), row("b"), row("d", deps=["b"])], h("a"))

    text = format_deletion_plan(plan)

    assert "every dependency is still in use" in text


def test_the_preview_carries_the_warnings_and_the_file_list(tmp_path):
    rows = [row("a", status="Submitted", output_path=str(tmp_path / "o.hdf5"))]
    plan = plan_deletion(rows, h("a"), storage_path=tmp_path)

    text = format_deletion_plan(plan)

    assert "⚠️" in text
    assert "not\nrecoverable" in text or "not recoverable" in text
    assert "o.hdf5" in text


# --------------------------------------------------------------------------- #
#  The outcome                                                                #
# --------------------------------------------------------------------------- #


def test_the_outcome_names_every_row_that_went():
    result = {"deleted": ["A (aaa)", "B (bbb)"], "files": ["o.hdf5"], "errors": []}

    text = format_deletion_result(result)

    assert "## Deleted 2 rows" in text
    assert "- A (aaa)" in text
    assert "Removed 1 output file." in text


def test_the_outcome_is_explicit_when_nothing_went():
    # The deletion is what cleared the plan off the screen, so "nothing
    # happened" has to be stated rather than left to be inferred.
    text = format_deletion_result({"deleted": [], "files": [], "errors": []})

    assert "## Nothing was deleted" in text


def test_the_outcome_mentions_spared_rows_and_problems():
    result = {"deleted": ["A (aaa)"], "files": [], "errors": ["B (bbb): locked"]}

    text = format_deletion_result(result, dropped=2)

    assert "2 rows in the plan turned out to be needed" in text
    assert "B (bbb): locked" in text


# --------------------------------------------------------------------------- #
#  The working directory and the queue cache                                  #
# --------------------------------------------------------------------------- #


def executor_row(name, cache_directory):
    """An executor row carrying the cache directory its jobs wrote into."""
    r = row(name, qualname="SlurmExecutor")
    r["inputs"] = {"cache_directory": str(cache_directory)}
    r["connected_inputs"] = []
    return r


def write_queue_cache(cache_directory, node_hash, *, trajectory=b"x" * 500):
    """The files executorlib and a compute job leave behind for one task."""
    work = cache_directory / node_hash
    work.mkdir(parents=True)
    (work / "dump.out").write_bytes(trajectory)
    (work / "log.lammps").write_bytes(b"y" * 100)
    (cache_directory / f"{node_hash}_i.h5").write_bytes(b"i" * 10)
    (cache_directory / f"{node_hash}_o.h5").write_bytes(b"o" * 20)
    (cache_directory / f"{node_hash}_history.json").write_bytes(b"[]")
    return work


def test_the_working_directory_and_the_h5_files_are_in_the_plan(tmp_path):
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    work = write_queue_cache(cache, h("a"))

    plan = plan_deletion(rows, h("a"))

    listed = {entry["path"] for entry in plan["cache"]}
    assert str(work) in listed
    assert str(cache / f"{h('a')}_i.h5") in listed
    assert str(cache / f"{h('a')}_o.h5") in listed
    assert str(cache / f"{h('a')}_history.json") in listed
    # 500 + 100 in the directory, 10 + 20 + 2 beside it.
    assert plan["cache_bytes"] == 632


def test_an_archived_failed_attempt_goes_too(tmp_path):
    """Retry moves the dead job's directory aside; deleting the row is the
    only thing that ever clears those away."""
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    write_queue_cache(cache, h("a"))
    archived = cache / f"{h('a')}.failed-22922074"
    archived.mkdir()
    (archived / "error.out").write_bytes(b"oom")

    plan = plan_deletion(rows, h("a"))

    assert str(archived) in {entry["path"] for entry in plan["cache"]}


def test_the_h5_files_are_removed_before_the_directories(tmp_path):
    """An interrupted removal must not leave an ``_o.h5`` behind: the engine
    would still collect a result for a node with no row."""
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    write_queue_cache(cache, h("a"))

    plan = plan_deletion(rows, h("a"))

    kinds = [entry["is_dir"] for entry in plan["cache"]]
    assert kinds == sorted(kinds)  # False (files) before True (directories)


def test_a_node_that_never_ran_on_a_queue_has_no_cache_entries(tmp_path):
    plan = plan_deletion([row("a")], h("a"), storage_path=tmp_path)

    assert plan["cache"] == []
    assert plan["cache_bytes"] == 0


def test_an_executor_with_no_cache_directory_is_not_followed(tmp_path):
    rows = [row("a", executor="e"), row("e", qualname="ProcessPoolExecutor")]

    plan = plan_deletion(rows, h("a"))

    assert plan["cache"] == []


def test_execute_removes_the_whole_working_directory(tmp_path):
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    work = write_queue_cache(cache, h("a"))
    plan = plan_deletion(rows, h("a"))
    seen = []

    class FakeDB:
        def delete(self, node_hash):
            if node_hash == h("a"):
                # Same ordering rule as the output file: nothing the engine
                # could read as a cache hit may outlive the row.
                assert not work.exists()
                assert not (cache / f"{h('a')}_o.h5").exists()
            seen.append(node_hash)

    result = execute_deletion(FakeDB(), plan)

    assert h("a") in seen
    assert result["errors"] == []
    assert result["freed"] == 632
    assert len(result["cache"]) == 4
    assert not work.exists()
    assert not (cache / f"{h('a')}_i.h5").exists()


def test_a_cache_entry_that_cannot_be_removed_cancels_that_row(tmp_path):
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    write_queue_cache(cache, h("a"))
    plan = plan_deletion(rows, h("a"))
    # A plain file described as a directory: rmtree on it raises NotADirectoryError.
    plan["delete"][0]["cache"] = [
        {"path": str(cache / f"{h('a')}_o.h5"), "is_dir": True, "bytes": 20}
    ]

    class FakeDB:
        def delete(self, node_hash):
            assert node_hash != h("a")

    result = execute_deletion(FakeDB(), plan)

    assert f"A ({h('a')[:12]})" not in result["deleted"]
    assert any("cannot remove" in e for e in result["errors"])


def test_a_cache_entry_already_gone_is_not_an_error(tmp_path):
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    write_queue_cache(cache, h("a"))
    plan = plan_deletion(rows, h("a"))
    import shutil

    shutil.rmtree(cache / h("a"))

    class FakeDB:
        def delete(self, node_hash):
            pass

    result = execute_deletion(FakeDB(), plan)

    assert result["errors"] == []
    assert f"A ({h('a')[:12]})" in result["deleted"]


def test_the_preview_says_the_working_directory_goes_and_how_big_it_is(tmp_path):
    """The whole reason for asking first: an MD row can be holding gigabytes."""
    cache = tmp_path / "cache"
    rows = [row("a", executor="e"), executor_row("e", cache)]
    write_queue_cache(cache, h("a"), trajectory=b"x" * 2_300_000)

    text = format_deletion_plan(plan_deletion(rows, h("a")))

    assert "working directories and queue cache files" in text
    assert "2.3 MB" in text
    assert f"{h('a')}_o.h5" in text
    assert "not recoverable" in text


def test_the_outcome_says_how_much_was_freed():
    result = {
        "deleted": ["A (aaa)"],
        "files": [],
        "cache": ["/cache/aaa", "/cache/aaa_o.h5"],
        "freed": 2_300_000_000,
        "errors": [],
    }

    text = format_deletion_result(result)

    assert "Removed 2 working-directory and queue cache entries" in text
    assert "2.3 GB" in text
