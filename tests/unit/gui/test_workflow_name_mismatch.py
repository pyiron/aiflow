import pathlib

from aiflow.core.graph import Graph
from aiflow.gui.flow_widget import _workflow_name_mismatch


def test_matching_name_gives_no_warning():
    assert (
        _workflow_name_mismatch(pathlib.Path("a/my_wf.py"), Graph(label="my_wf"))
        is None
    )


def test_mismatch_names_both_and_the_fix():
    msg = _workflow_name_mismatch(pathlib.Path("a/my_wf.py"), Graph(label="other"))
    assert "other" in msg and "my_wf.py" in msg and 'Workflow("my_wf")' in msg


def test_json_files_are_not_checked():
    assert _workflow_name_mismatch(pathlib.Path("a/x.json"), Graph(label="y")) is None
