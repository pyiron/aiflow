"""
NGL.js for the nglview viewer comes from the package's ``static/`` directory,
where the frontend build copies it, so an installed wheel finds it too.
"""

import pytest

from aiflow.gui import gui_utilities


@pytest.fixture
def ngl_js_path(tmp_path, monkeypatch):
    path = tmp_path / "static" / "ngl.js"
    monkeypatch.setattr(gui_utilities, "_NGL_JS", path)
    monkeypatch.setattr(gui_utilities, "_NGL_JS_SOURCE", None)
    return path


def test_ngl_js_is_read_from_the_package_static_directory():
    assert gui_utilities._NGL_JS.parent.name == "static"
    assert gui_utilities._NGL_JS.parent.parent.name == "gui"


def test_ngl_js_is_read_and_cached(ngl_js_path):
    ngl_js_path.parent.mkdir()
    ngl_js_path.write_text("var NGL = {};", encoding="utf-8")
    assert gui_utilities._get_ngl_js() == "var NGL = {};"
    ngl_js_path.unlink()
    assert gui_utilities._get_ngl_js() == "var NGL = {};"


def test_missing_ngl_js_returns_none(ngl_js_path):
    assert gui_utilities._get_ngl_js() is None
