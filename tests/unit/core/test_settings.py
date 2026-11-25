"""The config file: sections round-trip, none is lost, and storage paths follow
the settings at the moment they are used.  That every package writes only its
own section, and that nobody else can read the file, is tested over all the
writers in ``tests/unit/test_config_file_writers.py``.

Every test runs with ``HOME`` pointing at an empty directory (see
``tests/unit/conftest.py``), so the config file is the test's own.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from aiflow.core import settings

# ---------------------------------------------------------------------------
# R2: a saved section reads back unchanged, and saving one never loses another
# ---------------------------------------------------------------------------

#: Section names and JSON values a section can hold, including the awkward ones.
_SECTIONS = {
    "core": {"root": "~/data", "workflows": None, "data": "/abs/path", "ai": None},
    "secrets": {"openai/api_key": "sk-ünïcödé", "aiflow-db/u@h:5432/d": " pw "},
    "gui": {
        "layout": {"flow_widget_width": 1200, "flow_widget_height": 800},
        "debug": False,
        "force_module_reload": None,
        "extra_workflow_paths": ["/a", "/b"],
    },
    "CONTROL_SETTINGS": {"nested": {"deeper": [1, 2.5, -3e-12, True, None, "x"]}},
    "": {"": ""},
    "name with spaces/and slashes": {"big": 2**70, "neg": -1, "list": []},
    "ünïcödé ☃": {"emoji 🚀": "value\nwith\nnewlines\tand\x00nul"},
    "empty": {},
}


@pytest.mark.parametrize("name", _SECTIONS, ids=repr)
def test_a_saved_section_reads_back_unchanged(name):
    settings.save_section(name, _SECTIONS[name])

    assert settings.load_section(name) == _SECTIONS[name]
    assert json.loads(settings.config_path().read_text())[name] == _SECTIONS[name]


def test_saving_one_section_never_loses_another():
    """Each section is saved, then each is overwritten in turn; after every
    save, every section holds what was last saved to it."""
    settings.config_path().write_text(json.dumps({"OLD_LAYOUT": {"kept": True}}))
    expected = {"OLD_LAYOUT": {"kept": True}}
    for name, values in _SECTIONS.items():
        settings.save_section(name, values)
        expected[name] = values
    for name in _SECTIONS:
        expected[name] = {"replaced": name}
        settings.save_section(name, expected[name])

        assert {n: settings.load_section(n) for n in expected} == expected
        assert json.loads(settings.config_path().read_text()) == expected


@pytest.mark.slow
def test_concurrent_saves_from_two_processes_lose_no_section():
    """Two processes saving different sections at the same time: without a
    lock around the read-modify-write, one overwrites what the other added."""
    count = 150
    code = (
        "import sys\n"
        "from aiflow.core.settings import save_section\n"
        f"for i in range({count}):\n"
        "    save_section(f'{sys.argv[1]}{i}', {'i': i})\n"
    )
    src = str(pathlib.Path(settings.__file__).parents[2])
    env = {**os.environ, "PYTHONPATH": src}
    processes = [
        subprocess.Popen([sys.executable, "-c", code, prefix], env=env)
        for prefix in ("a", "b")
    ]
    assert [p.wait(timeout=120) for p in processes] == [0, 0]

    for prefix in ("a", "b"):
        for i in range(count):
            assert settings.load_section(f"{prefix}{i}") == {"i": i}, (prefix, i)


@pytest.mark.parametrize(
    "content",
    ["{not json", "[1, 2]", '{"gui": {'],
    ids=["malformed", "not-an-object", "truncated"],
)
def test_an_invalid_file_reads_as_empty_and_is_not_overwritten(content):
    """A hand-edited file with a typo must not be replaced by one section."""
    path = settings.config_path()
    path.write_text(content)

    with pytest.warns(UserWarning):
        assert settings.load_section("gui") == {}
    with pytest.raises(OSError):
        settings.save_section("gui", {"debug": True})
    assert path.read_text() == content


@pytest.mark.parametrize("content", ["", "  \n"], ids=["empty", "blank"])
def test_an_empty_file_is_treated_as_absent(content):
    """A zero-byte file, as a crash during an older non-atomic write left."""
    settings.config_path().write_text(content)

    assert settings.load_section("gui") == {}
    settings.save_section("gui", {"debug": True})
    assert settings.load_section("gui") == {"debug": True}


def test_a_section_that_is_not_a_dict_reads_as_empty():
    settings.config_path().write_text(json.dumps({"gui": [1, 2], "ai": "x"}))

    assert settings.load_section("gui") == {}
    assert settings.load_section("ai") == {}


def test_saving_into_a_symlinked_config_file_keeps_the_link(tmp_path):
    """Dotfile managers keep the real file elsewhere and link it into HOME."""
    target = tmp_path / "dotfiles" / "aiflow.json"
    target.parent.mkdir()
    target.write_text(json.dumps({"other": {"kept": True}}))
    settings.config_path().symlink_to(target)

    settings.save_section("gui", {"debug": True})

    assert settings.config_path().is_symlink()
    assert json.loads(target.read_text()) == {
        "other": {"kept": True},
        "gui": {"debug": True},
    }


# ---------------------------------------------------------------------------
# R5 (resolution): storage paths follow the settings at the moment of use
# ---------------------------------------------------------------------------

_CHILDREN = {"workflows": "workflows", "data": ".storage", "ai": "ai_storage"}


def _expected(root: pathlib.Path, **explicit: pathlib.Path) -> settings.StoragePaths:
    children = {key: root / name for key, name in _CHILDREN.items()}
    return settings.StoragePaths(root=root, **{**children, **explicit})


def test_without_settings_everything_lies_under_the_default_root():
    root = pathlib.Path.home() / "pyiron_core_data"

    assert settings.storage_paths() == _expected(root)


def test_unset_children_lie_under_the_configured_root(configured_storage_root):
    root = configured_storage_root.root

    assert root != pathlib.Path.home() / "pyiron_core_data"
    assert configured_storage_root == _expected(root)


@pytest.mark.parametrize("child", _CHILDREN)
def test_an_explicit_child_overrides_only_itself(child, tmp_path):
    settings.save_section("core", {"root": str(tmp_path), child: str(tmp_path / "x")})

    assert settings.storage_paths() == _expected(tmp_path, **{child: tmp_path / "x"})


@pytest.mark.parametrize("key", ["root", *_CHILDREN])
def test_a_tilde_is_expanded(key):
    settings.save_section("core", {key: "~/somewhere"})

    assert getattr(settings.storage_paths(), key) == pathlib.Path.home() / "somewhere"


def test_a_change_to_the_settings_applies_at_the_next_call(tmp_path):
    settings.save_section("core", {"root": str(tmp_path / "first")})
    assert settings.storage_paths() == _expected(tmp_path / "first")

    settings.save_section("core", {"root": str(tmp_path / "second")})

    assert settings.storage_paths() == _expected(tmp_path / "second")


def test_resolving_storage_paths_creates_nothing(configured_storage_root):
    for path in vars(configured_storage_root).values():
        assert not path.exists()
