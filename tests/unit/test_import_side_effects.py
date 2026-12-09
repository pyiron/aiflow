"""Importing aiflow writes nothing: no config file, no storage directory.

Settings are read and directories created when they are used, never at import,
so a read-only home directory is no reason for an import to fail and a fresh
install leaves nothing behind until it does something.
"""

import os
import pathlib
import subprocess
import sys

import pytest

#: Each importable package, with a module of the extra it needs (``None``: none).
PACKAGES = {
    "aiflow": None,
    "aiflow.core": None,
    "aiflow.core.stdlib": None,
    "aiflow.database": None,
    "aiflow.discovery.index": "sim_atlas_toolkit",
    "aiflow.ai": "keyring",
    "aiflow.gui": "anywidget",
}


@pytest.fixture(params=["writable", "read-only"])
def empty_home(request, tmp_path):
    """An empty home directory.  Read-only, a write fails loudly; writable, a
    write whose failure the import would swallow still leaves a file behind."""
    home = tmp_path / "home"
    home.mkdir()
    if request.param == "read-only":
        home.chmod(0o555)
    yield home
    home.chmod(0o755)


@pytest.mark.slow
@pytest.mark.parametrize("package", PACKAGES)
def test_importing_a_package_leaves_an_empty_home_untouched(
    package, empty_home, tmp_path
):
    # A path left relative, such as an unexpanded ``~/...``, would land in the
    # working directory instead.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    if PACKAGES[package]:
        pytest.importorskip(PACKAGES[package])
    import aiflow

    src = str(pathlib.Path(aiflow.__file__).parents[1])
    # Without XDG_* variables, per-user files default to locations under HOME,
    # so a write to any of them shows up there.
    env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")}
    env.update(HOME=str(empty_home), PYTHONPATH=src)
    out = subprocess.run(
        [sys.executable, "-c", f"import {package}"],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
    )

    assert out.returncode == 0, out.stderr
    assert out.stderr == ""
    assert list(empty_home.iterdir()) == []
    assert list(cwd.iterdir()) == []
