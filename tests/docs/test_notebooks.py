"""The example notebooks in docs/notebooks run from top to bottom."""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).parents[2]
NOTEBOOKS = sorted((ROOT / "docs" / "notebooks").glob("*.ipynb"))


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_example_notebook_runs(notebook, tmp_path, monkeypatch):
    # The kernel imports this checkout's aiflow, as pytest does (pythonpath =
    # src), and writes its files, aiflow's storage included, below tmp_path.
    pythonpath = os.pathsep.join(
        filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
    )
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    monkeypatch.setenv("HOME", str(tmp_path))
    nb = nbformat.read(notebook, as_version=4)
    NotebookClient(
        nb, timeout=600, resources={"metadata": {"path": tmp_path}}
    ).execute()
