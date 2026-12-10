"""aiflow names no node library: not in code, prompts, the GUI or the docs.

aiflow is library-agnostic: a node library registers itself under the
``aiflow.node_libraries`` entry point, or the user names it in the settings.
A library's name in aiflow's own text (an import, a placeholder, an install
line in the docs) ties aiflow to that library and goes stale when it is
renamed.  The scan reads every file of each scope, so it also catches what an
import check cannot see, such as an import inside a function or a name in a
prompt.  The built widget (``src/aiflow/gui/static``) is generated, not
written, and is skipped.

The rule spans the Python packages, the frontend and the docs, so it lives
here rather than under one package's tests.  That aiflow never *imports* a
node library is checked in ``tests/unit/ai/test_no_node_library_dependency.py``.
"""

import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]

#: Node libraries aiflow must never name, as imported.  They are matched in
#: every spelling pip accepts for the distribution (``aiflow-nodes``,
#: ``Aiflow.Nodes``, ...), so an install line is caught too.
NODE_LIBRARIES = ("aiflow_nodes", "pyiron_nodes")

#: What aiflow writes: its packages, the widget's sources, the docs.
SCOPES = ("src/aiflow", "frontend/js", "docs", "README.md")

#: Generated or installed files below a scope, not written by hand.
SKIPPED = (REPO / "src/aiflow/gui/static",)


def _files(scope: pathlib.Path) -> list[pathlib.Path]:
    if scope.is_file():
        return [scope]
    return [
        path
        for path in sorted(scope.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and not any(path.is_relative_to(skipped) for skipped in SKIPPED)
    ]


def _text(path: pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:  # an image: nothing written by hand
        return ""


@pytest.mark.parametrize("name", NODE_LIBRARIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_aiflow_does_not_name_a_node_library(scope, name):
    files = _files(REPO / scope)
    assert files, f"{scope} holds no files: has it moved?"
    spelled = re.compile(re.escape(name).replace("_", "[-_.]"), re.IGNORECASE)

    offenders = [
        f"{path.relative_to(REPO)}:{n}"
        for path in files
        for n, line in enumerate(_text(path).splitlines(), 1)
        if spelled.search(line)
    ]

    assert offenders == []
