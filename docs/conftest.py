"""Runs the Python snippets in the docs' Markdown pages.

Every ```python block in docs/**/*.md is a test (pytest-markdown-docs, marked
slow).  Mark a block ```{.python notest} to skip it, or ```{.python continuation}
to run it after the blocks before it on the same page.
"""

import os
import sys
import types

import pytest

# Not part of the plugin's documented API; pytest-markdown-docs is pinned.
from pytest_markdown_docs._runners import DefaultRunner, register_runner
from pytest_markdown_docs.plugin import MarkdownTextFile

from aiflow.core.config import paths


def pytest_collect_file(file_path, parent):
    # Collects the pages without --markdown-docs, which would also collect the
    # docstrings of every Python file in the test run.  The fence syntax is set
    # in pytest.ini (--markdown-docs-syntax=superfences).
    if file_path.suffix == ".md" and not parent.config.option.markdowndocs:
        return MarkdownTextFile.from_parent(parent, path=file_path)
    return None


def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("markdown-docs"):
            item.add_marker(pytest.mark.slow)


@register_runner(default=True)
class MainModuleRunner(DefaultRunner):
    """Runs a snippet as the `__main__` module, as a script or notebook would.

    Nodes a snippet defines are then importable by their module path
    (`__main__.<name>`), which storage and `Graph.save_as_code` rely on.
    """

    def runtest(self, test, args, **kwargs):
        main = types.ModuleType("__main__")
        main.__dict__.update(args, __name__="__main__")
        saved = sys.modules["__main__"]
        sys.modules["__main__"] = main
        try:
            super().runtest(test, main.__dict__, **kwargs)
        finally:
            sys.modules["__main__"] = saved


@pytest.fixture(autouse=True)
def _isolate_snippet(tmp_path, monkeypatch):
    # Snippets write files and set environment variables; keep both local.
    environ = dict(os.environ)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))  # the GUI's settings file
    for name in ("PYIRON_CORE_ROOT", "WORKFLOW_STORAGE", "DATA_STORAGE", "AI_STORAGE"):
        monkeypatch.setattr(paths, name, tmp_path / "pyiron_core_data" / name.lower())
    yield
    os.environ.clear()
    os.environ.update(environ)
