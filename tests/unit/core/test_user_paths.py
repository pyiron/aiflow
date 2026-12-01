"""Paths a user supplies: ``~`` is the home directory.

Python does not expand ``~`` the way a shell does, so ``Path("~/x")`` is a
relative path to a directory named ``~``.  Every path a user types or passes in
goes through :func:`aiflow.core.paths.expand_user_path` where it is used; this
is its contract.  ``resolve_cache_directory`` is tested too, because it decides
between the home directory, the data storage and an absolute path, and a
cache directory that ends up in a directory named ``~`` goes unnoticed.
"""

import pathlib

import pytest

from aiflow.core.paths import expand_user_path
from aiflow.core.remote_cache import resolve_cache_directory
from aiflow.core.settings import storage_paths


@pytest.mark.parametrize("given", ["~/x", pathlib.Path("~/x")], ids=["str", "Path"])
def test_expand_user_path_expands_the_home_directory(_isolated_settings, given):
    assert expand_user_path(given) == _isolated_settings / "x"


@pytest.mark.parametrize("given", ["/abs/x", "rel/x", "./x", "a~/x"])
def test_expand_user_path_leaves_other_paths_alone(given):
    assert expand_user_path(given) == pathlib.Path(given)


def test_a_cache_directory_is_home_storage_anchored_or_absolute(_isolated_settings):
    anchored = storage_paths().data / "executorlib_cache" / "cache"

    assert pathlib.Path(resolve_cache_directory("~/cache")) == (
        _isolated_settings / "cache"
    )
    assert pathlib.Path(resolve_cache_directory("./cache")) == anchored
    assert resolve_cache_directory("/abs/cache") == "/abs/cache"
