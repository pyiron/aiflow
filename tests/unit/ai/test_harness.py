"""The harness interface: :meth:`Policy.check`, :class:`Usage` and the lookup.

The rules every harness keeps are in ``contracts/harness.py``, run here on the
scripted harness of ``fixtures/fake_harness.py``.
"""

import dataclasses
import importlib.metadata
import logging
import pathlib

import pytest

from aiflow.ai.harness import (
    ENTRY_POINT_GROUP,
    Policy,
    Usage,
    available_harnesses,
    get_harness,
)
from contracts.harness import *  # noqa: F403  (the suite, run on the fake harness)
from contracts.harness import PATH_CASES, layout
from fixtures.fake_harness import FakeDriver, search

HARNESSES = {"fake": FakeDriver}


# ---------------------------------------------------------------------------
# Policy.check: the one place that decides file access
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", PATH_CASES, ids=lambda c: c.id)
def test_policy_allows_access_only_inside_its_roots(case):
    lay = layout(pathlib.Path.home())
    policy = lay.policy()
    path = case.resolve(lay)
    reasons = {policy.check(case.op, path), policy.check(case.op, pathlib.Path(path))}
    assert len(reasons) == 1, "a str and a Path must get the same answer"
    (reason,) = reasons
    assert isinstance(reason, str)
    assert (reason == "") is case.allowed, reason


def test_policy_refuses_what_it_cannot_judge(tmp_path):
    policy = Policy(workspace=tmp_path)
    assert policy.check("read", "a\0b")
    assert policy.check("read", "~aiflow_no_such_user/x")
    assert policy.check("search", "~aiflow_no_such_user/*")
    assert policy.check("execute", "file.txt")  # not a file operation


def test_policy_without_readable_roots_reads_only_its_workspace(tmp_path):
    lay = layout(tmp_path)
    policy = Policy(workspace=lay.ws)
    assert policy.check("read", lay.ws / "file.txt") == ""
    assert policy.check("read", lay.lib / "doc.md")
    assert policy.check("search", f"{lay.lib}/*")


def test_policy_roots_are_resolved_too(tmp_path):
    """A root given through a symlink, ``..`` or ``~`` is the directory it leads to."""
    lay = layout(tmp_path)
    (tmp_path / "ws_link").symlink_to(lay.ws)
    for workspace in (tmp_path / "ws_link", tmp_path / "ws" / "sub" / ".."):
        policy = Policy(workspace=workspace)
        assert policy.check("write", lay.ws / "file.txt") == ""
        assert policy.check("write", lay.out / "secret.txt")
    (tmp_path / "lib_link").symlink_to(lay.lib)
    for readable in (tmp_path / "lib_link", tmp_path / "ws" / ".." / "lib"):
        policy = Policy(workspace=lay.ws, readable=(lay.out / "none", readable))
        assert policy.check("read", lay.lib / "doc.md") == ""
        assert policy.check("write", lay.lib / "doc.md")
    home = layout(pathlib.Path.home())
    policy = Policy(workspace=pathlib.Path("~/ws"), readable=(pathlib.Path("~/lib"),))
    assert policy.check("read", home.lib / "doc.md") == ""
    assert policy.check("read", "~/lib/doc.md") == ""
    assert policy.check("write", home.ws / "file.txt") == ""
    assert policy.check("write", "file.txt") == ""


# ---------------------------------------------------------------------------
# The contract suite's search: what the fake harness and the oracles find
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern, found",
    [
        # No wildcard descends into a directory symlink: the layout's links
        # form cycles, and the real harnesses' searches don't follow them.
        (
            "ws/**/*",
            ["ws/dangling", "ws/file.txt", "ws/link_lib", "ws/link_out", "ws/sub"],
        ),
        ("ws/*/*", []),
        ("lib/**/*.md", ["lib/doc.md"]),
        ("ws/**/*.txt", ["ws/file.txt"]),
        # A directory the pattern names before its first wildcard is entered,
        # even through a symlink or ``..``.
        ("ws/link_lib/*.md", ["ws/link_lib/doc.md"]),
        ("out/link_in/f*.txt", ["out/link_in/file.txt"]),
        ("ws/sub/../*.txt", ["ws/sub/../file.txt"]),
        # Without a wildcard, the path itself if it exists.
        ("out/link_in/file.txt", ["out/link_in/file.txt"]),
        ("ws/sub/../file.txt", ["ws/sub/../file.txt"]),
        ("ws/dangling", ["ws/dangling"]),
        ("ws/missing.txt", []),
        # Braces are literal, as in glob.glob.
        ("ws/{file,sub}.txt", []),
    ],
)
def test_the_contract_search_does_not_descend_into_directory_symlinks(
    tmp_path, pattern, found
):
    lay = layout(tmp_path)
    results = search(str(lay.home / pattern))
    assert [str(pathlib.Path(p).relative_to(lay.home)) for p in results] == found


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------

FIELDS = [f.name for f in dataclasses.fields(Usage)]


@pytest.mark.parametrize("name", FIELDS)
def test_usage_adds_every_field(name):
    a, b = Usage(**{name: 2}), Usage(**{name: 3})
    assert getattr(a + b, name) == 5
    assert a + b == Usage(**{name: 5})
    assert (a, b) == (Usage(**{name: 2}), Usage(**{name: 3}))


@pytest.mark.parametrize(
    "name", [f.name for f in dataclasses.fields(Usage) if f.default is None]
)
def test_usage_unknown_plus_a_number_is_the_number(name):
    known, unknown = Usage(**{name: 3}), Usage()
    assert getattr(unknown, name) is None
    assert getattr(known + unknown, name) == 3
    assert getattr(unknown + known, name) == 3
    assert getattr(unknown + unknown, name) is None


def test_usage_sums_over_turns():
    turns = [Usage(tokens_in=1, cost_usd=0.5, turns=1), Usage(tokens_in=2, turns=1)]
    assert sum(turns, Usage()) == Usage(tokens_in=3, cost_usd=0.5, turns=2)


# ---------------------------------------------------------------------------
# Lookup through the entry point group
# ---------------------------------------------------------------------------


@pytest.fixture
def entry_points(monkeypatch):
    """Install the given ``{name: "module:attr"}`` as the group's entry points."""

    def install(eps):
        found = importlib.metadata.EntryPoints(
            [
                importlib.metadata.EntryPoint(name, value, ENTRY_POINT_GROUP)
                for name, value in eps.items()
            ]
            + [importlib.metadata.EntryPoint("other", "os:getcwd", "other.group")]
        )

        def fake(**params):
            return found.select(**params) if params else found

        monkeypatch.setattr(importlib.metadata, "entry_points", fake)

    return install


def test_lookup_offers_every_harness_that_loads(entry_points, caplog):
    entry_points(
        {
            "fake": "fixtures.fake_harness:FakeHarness",
            "missing_extra": "aiflow_no_such_package.harness:Harness",
            "missing_name": "fixtures.fake_harness:NoSuchHarness",
            "broken_factory": "fixtures.fake_harness:broken_harness",
        }
    )
    with caplog.at_level(logging.DEBUG, logger="aiflow.ai.harness"):
        harnesses = available_harnesses()
    assert list(harnesses) == ["fake"]
    assert harnesses["fake"].name == "fake"
    assert get_harness("fake").name == "fake"
    logged = {r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG}
    assert any("missing_extra" in m for m in logged)
    assert any("missing_name" in m for m in logged)
    assert any("broken_factory" in m for m in logged)


def test_get_harness_names_the_available_ones(entry_points):
    entry_points({"fake": "fixtures.fake_harness:FakeHarness"})
    with pytest.raises(KeyError, match="fake"):
        get_harness("nope")
    entry_points({})
    with pytest.raises(KeyError, match="none"):
        get_harness("fake")
