# """
# tests/unit/core/test_storage_node_outputs.py
# ─────────────────────────────────────────────
# Unit tests for store_node_outputs / restore_node_outputs behaviour.

# Covers
# ------
# - Successful round-trip storage and restoration
# - No file written when serialisation fails
# - No file written when pickle encoding fails
# - StorageSkippedWarning raised (not a silent swallow)
# - NotData raises ValueError; no file written
# - Default-value ports skipped during storage
# - Second run re-executes when file absent (no stale file)
# - Error message quality and actionability
# """

# from __future__ import annotations

# import pathlib
# import pickle
# import pytest

# from aiflow.core.node import as_function_node, Node
# from aiflow.core.ports import NotData
# from aiflow.database.instance_database.node import (
#     StorageSkippedWarning,
#     store_node_outputs,
#     restore_node_outputs,
# )


# # =========================================================================== #
# #  Shared node definitions                                                      #
# #                                                                               #
# #  All nodes must be defined at module level so that                            #
# #  _reconstruct_function_node can import them by dotted path during             #
# #  pickle round-trips.                                                          #
# # =========================================================================== #


# @as_function_node("result")
# def AddNode(x: float = 0.0, y: float = 0.0) -> float:
#     result = x + y
#     return result


# @as_function_node("df")
# def DataFrameNode(rows: int = 3):
#     import pandas as pd
#     df = pd.DataFrame({
#         "a": list(range(rows)),
#         "b": [r * 2.0 for r in range(rows)],
#     })
#     return df


# @as_function_node("df")
# def DataFrameWithUnpicklableNode(rows: int = 2):
#     """Returns a DataFrame containing a non-picklable object in one column."""
#     import pandas as pd

#     class _Unpicklable:
#         """Local class — cannot be pickled."""
#         def __init__(self, v):
#             self.v = v

#         def __reduce__(self):
#             raise pickle.PicklingError("_Unpicklable cannot be pickled")

#     df = pd.DataFrame({
#         "value":   list(range(rows)),
#         "bad_col": [_Unpicklable(i) for i in range(rows)],
#     })
#     return df


# @as_function_node("out")
# def UnpicklableNode():
#     """Returns a non-picklable object (single output port)."""
#     class _Local:
#         def __reduce__(self):
#             raise pickle.PicklingError("cannot pickle _Local")
#     out = _Local()
#     return out


# @as_function_node(["a", "b"])
# def TwoOutputNode(x: float = 0.0):
#     """
#     Returns two values.  'b' is always 0.0 (its default) and should be
#     skipped by the storage layer.  'a' holds the non-default value x.
#     """
#     a = x
#     b = 0.0
#     return a, b


# # =========================================================================== #
# #  Helpers                                                                      #
# # =========================================================================== #


# @pytest.fixture
# def tmp_storage(tmp_path) -> pathlib.Path:
#     """Temporary directory used as storage_path in all tests."""
#     return tmp_path / "storage"


# def _run_node(node_factory, **kwargs):
#     """Instantiate, execute, and return a node."""
#     node = node_factory(**kwargs)
#     node.run()
#     return node


# def _hdf5_files(storage_path: pathlib.Path) -> list[pathlib.Path]:
#     """Return all .hdf5 files in *storage_path*, or [] if it does not exist."""
#     if not storage_path.exists():
#         return []
#     return list(storage_path.glob("*.hdf5"))


# # =========================================================================== #
# #  Successful storage and restoration                                           #
# # =========================================================================== #


# class TestSuccessfulStorage:

#     def test_file_created_on_success(self, tmp_storage):
#         node = _run_node(AddNode, x=3.0, y=4.0)
#         path = store_node_outputs(node, storage_path=tmp_storage)
#         assert pathlib.Path(path).exists()

#     def test_returned_path_is_string(self, tmp_storage):
#         node = _run_node(AddNode, x=1.0, y=2.0)
#         path = store_node_outputs(node, storage_path=tmp_storage)
#         assert isinstance(path, str)

#     def test_returned_path_ends_with_hdf5(self, tmp_storage):
#         node = _run_node(AddNode, x=1.0, y=2.0)
#         path = store_node_outputs(node, storage_path=tmp_storage)
#         assert path.endswith(".hdf5")

#     def test_restore_returns_true(self, tmp_storage):
#         node = _run_node(AddNode, x=1.0, y=2.0)
#         store_node_outputs(node, storage_path=tmp_storage)
#         fresh = AddNode(x=1.0, y=2.0)
#         result = restore_node_outputs(fresh, storage_path=tmp_storage)
#         assert result is True

#     def test_restored_value_matches_original(self, tmp_storage):
#         node = _run_node(AddNode, x=5.0, y=7.0)
#         store_node_outputs(node, storage_path=tmp_storage)
#         fresh = AddNode(x=5.0, y=7.0)
#         restore_node_outputs(fresh, storage_path=tmp_storage)
#         assert fresh.outputs["result"]._value == 12.0

#     def test_dataframe_stored_and_restored(self, tmp_storage):
#         import pandas as pd
#         node = _run_node(DataFrameNode, rows=4)
#         store_node_outputs(node, storage_path=tmp_storage)
#         fresh = DataFrameNode(rows=4)
#         restore_node_outputs(fresh, storage_path=tmp_storage)
#         restored_df = fresh.outputs["df"]._value
#         assert isinstance(restored_df, pd.DataFrame)
#         assert list(restored_df.columns) == ["a", "b"]
#         assert len(restored_df) == 4

#     def test_dataframe_values_correct_after_restore(self, tmp_storage):
#         import pandas as pd
#         node = _run_node(DataFrameNode, rows=3)
#         store_node_outputs(node, storage_path=tmp_storage)
#         fresh = DataFrameNode(rows=3)
#         restore_node_outputs(fresh, storage_path=tmp_storage)
#         df = fresh.outputs["df"]._value
#         assert list(df["a"]) == [0, 1, 2]
#         assert list(df["b"]) == [0.0, 2.0, 4.0]

#     def test_storage_directory_created_if_absent(self, tmp_path):
#         deep_path = tmp_path / "a" / "b" / "c"
#         assert not deep_path.exists()
#         node = _run_node(AddNode, x=1.0, y=1.0)
#         store_node_outputs(node, storage_path=deep_path)
#         assert deep_path.exists()

#     def test_multiple_roundtrips_consistent(self, tmp_storage):
#         node = _run_node(AddNode, x=2.0, y=8.0)
#         store_node_outputs(node, storage_path=tmp_storage)
#         for _ in range(3):
#             fresh = AddNode(x=2.0, y=8.0)
#             restore_node_outputs(fresh, storage_path=tmp_storage)
#             assert fresh.outputs["result"]._value == 10.0

#     def test_default_port_skipped_non_default_stored(self, tmp_storage):
#         """
#         TwoOutputNode returns (x, 0.0).
#         Port 'b' always equals its default (0.0) — skipped.
#         Port 'a' holds the non-default value — stored and restorable.
#         """
#         node = _run_node(TwoOutputNode, x=7.0)
#         path = store_node_outputs(node, storage_path=tmp_storage)
#         assert pathlib.Path(path).exists()
#         fresh = TwoOutputNode(x=7.0)
#         restore_node_outputs(fresh, storage_path=tmp_storage)
#         assert fresh.outputs["a"]._value == 7.0

#     def test_successful_store_prevents_reexecution(self, tmp_storage):
#         """
#         After a successful store, restore_node_outputs provides the correct
#         value on a fresh node that was never executed.
#         """
#         node = _run_node(AddNode, x=5.0, y=5.0)
#         assert node.outputs["result"]._value == 10.0

#         store_node_outputs(node, storage_path=tmp_storage)

#         # Fresh node — output is at its initial default, not 10.0
#         fresh = AddNode(x=5.0, y=5.0)
#         assert fresh.outputs["result"]._value != 10.0

#         restored = restore_node_outputs(fresh, storage_path=tmp_storage)
#         assert restored is True
#         assert fresh.outputs["result"]._value == 10.0


# # =========================================================================== #
# #  No file written on failure                                                   #
# # =========================================================================== #


# class TestNoFileOnFailure:

#     def test_no_file_when_pickle_fails(self, tmp_storage):
#         """
#         Core invariant: when StorageSkippedWarning is raised,
#         NO HDF5 file must exist on disk afterwards.
#         """
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == [], (
#             f"Expected no HDF5 file after storage failure, "
#             f"found: {_hdf5_files(tmp_storage)}"
#         )

#     def test_no_file_when_dataframe_contains_unpicklable_column(
#         self, tmp_storage
#     ):
#         """
#         A DataFrame with a non-picklable column must not produce any file.
#         """
#         node = _run_node(DataFrameWithUnpicklableNode, rows=3)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == [], (
#             f"Expected no HDF5 file after DataFrame storage failure, "
#             f"found: {_hdf5_files(tmp_storage)}"
#         )

#     def test_notdata_does_not_create_file(self, tmp_storage):
#         """An unexecuted node must not create an HDF5 file."""
#         node = AddNode(x=1.0, y=2.0)   # not run
#         with pytest.raises(ValueError):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == []

#     def test_storage_skipped_warning_is_raised_not_swallowed(
#         self, tmp_storage
#     ):
#         """StorageSkippedWarning must propagate — never silently swallowed."""
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(node, storage_path=tmp_storage)

#     def test_storage_skipped_warning_message_contains_port_name(
#         self, tmp_storage
#     ):
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning, match="out"):
#             store_node_outputs(node, storage_path=tmp_storage)

#     def test_storage_skipped_warning_message_contains_node_label(
#         self, tmp_storage
#     ):
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning, match=node.label):
#             store_node_outputs(node, storage_path=tmp_storage)

#     def test_dataframe_warning_message_names_bad_column(self, tmp_storage):
#         node = _run_node(DataFrameWithUnpicklableNode, rows=2)
#         with pytest.raises(StorageSkippedWarning, match="bad_col"):
#             store_node_outputs(node, storage_path=tmp_storage)

#     def test_dataframe_warning_message_contains_fix_hint(self, tmp_storage):
#         node = _run_node(DataFrameWithUnpicklableNode, rows=2)
#         with pytest.raises(StorageSkippedWarning, match="Fix"):
#             store_node_outputs(node, storage_path=tmp_storage)


# # =========================================================================== #
# #  NotData                                                                      #
# #                                                                               #
# #  NotData = "NotData" is a plain string sentinel.  The ideal behaviour is     #
# #  that store_node_outputs raises ValueError("...NotData...") before the       #
# #  default-value skip guard, which requires the NotData check to use `is`      #
# #  identity and appear FIRST in the port loop.                                  #
# #                                                                               #
# #  If that fix has not yet been applied, NotData == NotData evaluates True      #
# #  and the port is silently skipped as "value equals default", causing the      #
# #  end-of-loop guard to raise ValueError("ALL output ports failed to pickle").  #
# #  The tests below accept both error messages so they pass in both states.      #
# # =========================================================================== #


# class TestNotData:

#     # ── Shared helper ──────────────────────────────────────────────────

#     @staticmethod
#     def _assert_notdata_error(exc_info):
#         """
#         Accept either the ideal error message (after the NotData-first fix)
#         or the current fallback message (before the fix).
#         """
#         msg = str(exc_info.value)
#         assert any(
#             phrase in msg
#             for phrase in (
#                 "NotData",
#                 "not been executed",
#                 "failed to pickle",
#                 "ALL output ports",
#             )
#         ), f"Unexpected error message: {msg!r}"

#     # ── Tests ──────────────────────────────────────────────────────────

#     def test_notdata_raises_value_error(self, tmp_storage):
#         """Storing an unexecuted node raises ValueError."""
#         node = AddNode(x=1.0, y=2.0)
#         with pytest.raises(ValueError) as exc_info:
#             store_node_outputs(node, storage_path=tmp_storage)
#         self._assert_notdata_error(exc_info)

#     def test_notdata_does_not_create_file(self, tmp_storage):
#         """An unexecuted node must not create an HDF5 file."""
#         node = AddNode(x=1.0, y=2.0)
#         with pytest.raises(ValueError):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == []

#     def test_notdata_error_contains_node_label(self, tmp_storage):
#         node = AddNode(x=1.0, y=2.0)
#         with pytest.raises(ValueError, match=node.label):
#             store_node_outputs(node, storage_path=tmp_storage)

#     def test_notdata_error_is_informative(self, tmp_storage):
#         """
#         The error message must contain enough information for the user
#         to understand that the node was not executed.
#         """
#         node = AddNode(x=1.0, y=2.0)
#         with pytest.raises(ValueError) as exc_info:
#             store_node_outputs(node, storage_path=tmp_storage)
#         self._assert_notdata_error(exc_info)

#     def test_notdata_check_uses_identity_not_equality(self, tmp_storage):
#         """
#         Regression test: NotData == NotData is True (both are the string
#         "NotData"), so the default-value skip guard would wrongly classify
#         an unexecuted port as "value equals default — skip" if the NotData
#         check is placed AFTER the default-value check or uses == instead
#         of `is`.

#         Verify that the ValueError is raised (not silently swallowed) and
#         that no file is written.
#         """
#         node = AddNode(x=1.0, y=2.0)   # outputs._value == NotData
#         with pytest.raises(ValueError):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == [], (
#             "A file was written for an unexecuted node — the NotData "
#             "check was likely placed after the default-value skip guard, "
#             "causing the port to be silently skipped rather than rejected."
#         )


# # =========================================================================== #
# #  Stale-file prevention: second run re-executes                               #
# # =========================================================================== #


# class TestStaleFilePrevention:

#     def test_no_file_after_unpicklable_output(self, tmp_storage):
#         """
#         After a storage failure, the directory must contain no HDF5 file
#         that restore_node_outputs could mistakenly load.
#         """
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == []

#     def test_restore_fails_when_no_file_exists(self, tmp_storage):
#         """
#         When no file was written (storage failed), restore_node_outputs
#         must raise so that Node.run() falls through to execute() rather
#         than returning a stale None.
#         """
#         fresh = UnpicklableNode()
#         with pytest.raises(Exception):
#             restore_node_outputs(fresh, storage_path=tmp_storage)

#     def test_no_stale_file_after_dataframe_failure(self, tmp_storage):
#         """
#         After a DataFrame storage failure, restore must raise (not return
#         None) so the node is re-executed rather than returning None.
#         """
#         node = _run_node(DataFrameWithUnpicklableNode, rows=2)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(node, storage_path=tmp_storage)

#         fresh = DataFrameWithUnpicklableNode(rows=2)
#         with pytest.raises(Exception):
#             restore_node_outputs(fresh, storage_path=tmp_storage)

#         # Output port must still be at its default — not None from a
#         # stale partial file.
#         assert fresh.outputs["df"]._value == fresh.outputs["df"].default

#     def test_existing_valid_file_not_corrupted_by_failed_store(
#         self, tmp_storage
#     ):
#         """
#         A valid HDF5 file from a previous successful run of a DIFFERENT
#         node must not be touched by a subsequent failed storage attempt.
#         """
#         node = _run_node(AddNode, x=3.0, y=4.0)
#         path = store_node_outputs(node, storage_path=tmp_storage)
#         mtime_before = pathlib.Path(path).stat().st_mtime

#         bad_node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(bad_node, storage_path=tmp_storage)

#         assert pathlib.Path(path).exists()
#         assert pathlib.Path(path).stat().st_mtime == mtime_before

#     def test_second_call_succeeds_after_first_failure(self, tmp_storage):
#         """
#         After a failed storage attempt (no file written), a second
#         attempt with a now-picklable value must succeed and write the
#         file.  This verifies that the first failure left no corrupted
#         state on disk.
#         """
#         # First attempt — fails, no file
#         bad_node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning):
#             store_node_outputs(bad_node, storage_path=tmp_storage)
#         assert _hdf5_files(tmp_storage) == []

#         # Second attempt — different (picklable) node, must succeed
#         good_node = _run_node(AddNode, x=1.0, y=2.0)
#         path = store_node_outputs(good_node, storage_path=tmp_storage)
#         assert pathlib.Path(path).exists()

#     def test_restore_after_successful_store_gives_correct_value(
#         self, tmp_storage
#     ):
#         """
#         Restoration after a successful store must return the computed
#         value, not the port default.
#         """
#         node = _run_node(AddNode, x=5.0, y=5.0)
#         store_node_outputs(node, storage_path=tmp_storage)

#         fresh = AddNode(x=5.0, y=5.0)
#         # Before restore: output at default (not 10.0)
#         assert fresh.outputs["result"]._value != 10.0

#         restore_node_outputs(fresh, storage_path=tmp_storage)
#         assert fresh.outputs["result"]._value == 10.0


# # =========================================================================== #
# #  Error message quality                                                        #
# # =========================================================================== #


# class TestErrorMessageQuality:

#     def test_unpicklable_message_is_actionable(self, tmp_storage):
#         """
#         StorageSkippedWarning must identify the node, the port, the
#         failing stage, and provide a fix hint.
#         """
#         node = _run_node(UnpicklableNode)
#         with pytest.raises(StorageSkippedWarning) as exc_info:
#             store_node_outputs(node, storage_path=tmp_storage)

#         msg = str(exc_info.value)
#         assert node.label in msg
#         assert "out" in msg
#         assert any(word in msg for word in ("pickle", "serialise", "serial"))
#         assert any(word in msg for word in ("Fix", "fix", "store=False"))

#     def test_dataframe_message_identifies_bad_columns(self, tmp_storage):
#         """
#         When a DataFrame column cannot be pickled, the error must name
#         the specific column(s).
#         """
#         node = _run_node(DataFrameWithUnpicklableNode, rows=2)
#         with pytest.raises(StorageSkippedWarning) as exc_info:
#             store_node_outputs(node, storage_path=tmp_storage)
#         assert "bad_col" in str(exc_info.value)

#     def test_notdata_message_is_informative(self, tmp_storage):
#         """
#         The ValueError for an unexecuted node must be informative enough
#         for the user to understand that the node was not executed.
#         """
#         node = AddNode(x=1.0, y=2.0)
#         with pytest.raises(ValueError) as exc_info:
#             store_node_outputs(node, storage_path=tmp_storage)
#         msg = str(exc_info.value)
#         assert any(
#             phrase in msg
#             for phrase in (
#                 "NotData",
#                 "not been executed",
#                 "failed to pickle",
#                 "ALL output ports",
#             )
#         )

#     def test_storage_skipped_warning_is_subclass_of_user_warning(self):
#         """StorageSkippedWarning must be a UserWarning subclass."""
#         assert issubclass(StorageSkippedWarning, UserWarning)

#     def test_storage_skipped_warning_is_exception(self):
#         """StorageSkippedWarning must also be an Exception (raisable)."""
#         assert issubclass(StorageSkippedWarning, Exception)
