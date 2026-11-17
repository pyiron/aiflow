"""The names ``aiflow`` exports at the top level: its public API."""

import subprocess
import sys

import pytest

import aiflow
import aiflow.core

PUBLIC_NAMES = [
    "Workflow",
    "as_function_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
]


def test_the_top_level_exports_exactly_the_public_api():
    assert sorted(aiflow.__all__) == PUBLIC_NAMES


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_a_public_name_is_the_core_object_itself(name):
    """An alias, not a copy: ``isinstance`` checks and the decorator-name
    detection see the same object whichever way it was imported."""
    assert getattr(aiflow, name) is getattr(aiflow.core, name)


def test_a_star_import_brings_in_the_public_api():
    namespace = {}
    exec("from aiflow import *", namespace)

    assert sorted(k for k in namespace if not k.startswith("__")) == PUBLIC_NAMES


def test_public_names_are_listed_by_dir():
    assert set(PUBLIC_NAMES) <= set(dir(aiflow))


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        aiflow.no_such_name  # noqa: B018


def test_the_package_has_no_version_attribute():
    """The node hash records the top-level package's ``__version__``; one here
    would invalidate every cached result on each release."""
    assert not hasattr(aiflow, "__version__")


def test_importing_the_package_imports_no_subpackage():
    """``import aiflow.database`` must not drag in the engine, and the public
    names cost nothing until one is used."""
    code = (
        "import sys, aiflow\n"
        "print(sorted(m for m in sys.modules if m.startswith('aiflow.')))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout

    assert out.strip() == "[]"
