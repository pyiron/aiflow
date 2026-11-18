"""Runs the Python snippets in the docs' Markdown pages.

Every ```python block in docs/**/*.md is a test (pytest-markdown-docs, marked
slow).  Mark a block ```{.python notest} to skip it.  Mark it
```{.python continuation} to run it after the block before it, which runs after
the one before it if that is a continuation too, and so on; notest blocks are
left out of the chain.
"""

import os
import sys
import types
from pathlib import Path

import pytest

# Not part of the plugin's documented API; pytest-markdown-docs is pinned.
from pytest_markdown_docs._runners import DefaultRunner, register_runner
from pytest_markdown_docs.plugin import MarkdownTextFile

from aiflow.core import config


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


class SnippetTypeError(Exception):
    """A `TypeError` raised by a snippet.

    pytest-markdown-docs runs a snippet again when it raises `TypeError`,
    taking the error for a runner that doesn't accept `asyncio_runner`.
    """


@register_runner(default=True)
class MainModuleRunner(DefaultRunner):
    """Runs a snippet as the `__main__` script, as `python snippet.py` would.

    Nodes a snippet defines are then importable by their module path
    (`__main__.<name>`), which storage and `Graph.save_as_code` rely on, also
    in worker processes started with spawn or forkserver, which run the
    script's file again.
    """

    def runtest(self, test, args, **kwargs):
        script = Path.cwd() / "snippet.py"  # the cwd is the test's tmp_path
        script.write_text(test.source)
        main = types.ModuleType("__main__")
        main.__dict__.update(args, __name__="__main__", __file__=str(script))
        saved = sys.modules["__main__"]
        sys.modules["__main__"] = main
        try:
            super().runtest(test, main.__dict__, **kwargs)
        except TypeError as error:
            raise SnippetTypeError(f"TypeError: {error}").with_traceback(
                error.__traceback__
            ) from None
        finally:
            sys.modules["__main__"] = saved


_STORAGE_PATHS = ("PYIRON_CORE_ROOT", "WORKFLOW_STORAGE", "DATA_STORAGE", "AI_STORAGE")


@pytest.fixture(autouse=True)
def _isolate_snippet(tmp_path, monkeypatch):
    # Snippets write files and set environment variables; keep both local.
    # HOME holds the GUI's settings file and aiflow's storage paths, which are
    # set up for it as on a fresh install.
    monkeypatch.chdir(tmp_path)
    environ = dict(os.environ)
    os.environ["HOME"] = str(tmp_path)
    for name in _STORAGE_PATHS:
        monkeypatch.setattr(config.paths, name, getattr(config.paths, name))
    config._load_paths()
    for name in _STORAGE_PATHS:
        getattr(config.paths, name).mkdir(parents=True, exist_ok=True)
    yield
    os.environ.clear()
    os.environ.update(environ)
