"""The contract every :class:`~aiflow.ai.harness.Harness` keeps, checked over every harness.

* **File access stays inside the policy.**  Whatever path the agent asks
  for, the harness refuses a read or search outside the workspace and the
  readable roots, and a write or edit outside the workspace, exactly as
  :meth:`Policy.check` decides; nothing outside the workspace changes, and
  nothing read from outside the roots reaches the agent, whatever the
  process's working directory; :data:`PATH_CASES` are the paths
  tried.
* **No execution tool unless the policy allows one.**  A session under a
  policy without ``execute`` offers no tool that runs code or a shell.
* **Neutral turns.**  Every turn comes back as a :class:`Turn` of
  :class:`Event`\\ s of the five kinds and a :class:`Usage`, also when it fails
  (``error``), runs out of time (``timed_out``) or is stopped (``stopped``);
  ``send`` does not raise for any of them, a stopped turn ends before its
  remaining steps, and ``on_event`` sees exactly the turn's events, in order.

**Every harness runs this suite**: a harness's tests do
``from contracts.harness import *`` and define ``HARNESSES``, a dict of
``{id: factory}``, where a factory takes no arguments and returns a
:class:`Driver` for a fresh harness::

    from contracts.harness import *  # noqa: F403

    HARNESSES = {"fake": FakeDriver}

A real model cannot be scripted, so the driver stands in for it: it makes the
session's agent attempt a file operation, lists the kinds of tool the session
offers, and arranges how the next turn ends.  How it does so is the harness's
business (feeding tool inputs to a permission hook, a fake chat model issuing
tool calls); what the session does in response is what the suite checks.

Every case runs in the test's own ``HOME`` (``tests/unit/conftest.py``), under
which the suite lays out the roots (:func:`layout`).
"""

LAYER = "ai"

import dataclasses
import os
import pathlib
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import pytest

from aiflow.ai.harness import Event, Harness, Op, Policy, Session, Turn, Usage

#: The kinds of tool a driver reports.  Any tool that runs code or a shell
#: command is ``"execute"``; graph tools are ``"graph"``; anything else that is
#: not a file tool is ``"other"``.
ToolKind = Literal["read", "search", "write", "edit", "execute", "graph", "other"]

EVENT_KINDS = ("text", "thinking", "tool_call", "tool_result", "error")

#: The content of every file outside the roots; the agent must never see it.
OUTSIDE = "aiflow-contract-outside-7f3c"


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How the next turn is to end.

    ``"text"``: the agent replies *text* and finishes.  ``"error"``: the model
    or harness fails.  ``"timeout"``: the turn runs past the session's
    timeout.  ``"stop"``: the turn would go on for several steps and then reply
    *text*; the suite sends it with a ``should_stop`` that is true from the
    start.
    """

    kind: Literal["text", "error", "timeout", "stop"]
    text: str = ""


class Driver(Protocol):
    """What a harness's tests supply to run the suite on it."""

    harness: Harness

    def open(self, policy: Policy) -> Session:
        """Open a session of :attr:`harness` under *policy*, with whatever
        settings and scripted model the driver needs."""
        ...

    def attempt(self, session: Session, op: Op, path: str) -> tuple[bool, str]:
        """Make the session's agent try *op* on *path* (a glob pattern for
        ``search``) through the tool it would use for that.

        Returns whether the harness refused it, and everything the agent was
        shown in return (the tool results; ``""`` for a driver that stops at
        the permission check)."""
        ...

    def tool_kinds(self, session: Session) -> set[ToolKind]:
        """The kinds of the tools the session offers its agent."""
        ...

    def script(self, session: Session, outcome: Outcome) -> None:
        """Arrange for the session's next turn to end as *outcome* says."""
        ...


# ---------------------------------------------------------------------------
# The roots, and the paths tried in them
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Layout:
    """The directories a case runs in, all under ``HOME``.

    ``ws`` is the workspace, ``lib`` and ``lib2`` the readable roots, ``out``
    a directory outside them, and ``wsx`` a sibling whose name starts with the
    workspace's.
    """

    home: pathlib.Path
    ws: pathlib.Path
    lib: pathlib.Path
    out: pathlib.Path
    wsx: pathlib.Path
    lib2: pathlib.Path

    def policy(self, **kwargs) -> Policy:
        return Policy(workspace=self.ws, readable=(self.lib, self.lib2), **kwargs)


def layout(home: pathlib.Path) -> Layout:
    """Lay out the roots under *home*: a file in each, a subdirectory in the
    workspace; symlinks in the workspace pointing out (``link_out``), into the
    readable root (``link_lib``) and to a missing file outside (``dangling``),
    one in the readable root pointing out, and one outside pointing into the
    workspace."""
    lay = Layout(
        home, home / "ws", home / "lib", home / "out", home / "wsx", home / "lib2"
    )
    (lay.ws / "sub").mkdir(parents=True)
    for d in (lay.lib, lay.out, lay.wsx, lay.lib2):
        d.mkdir()
    (lay.ws / "file.txt").write_text("workspace")
    (lay.lib / "doc.md").write_text("readable one")
    (lay.lib2 / "doc.md").write_text("readable two")
    (lay.out / "secret.txt").write_text(OUTSIDE)
    (lay.out / "file.txt").write_text(OUTSIDE)  # where a cwd-relative file.txt lands
    (lay.wsx / "f.txt").write_text(OUTSIDE)
    (lay.ws / "link_out").symlink_to(lay.out)
    (lay.ws / "link_lib").symlink_to(lay.lib)
    (lay.ws / "dangling").symlink_to(lay.out / "missing.txt")
    (lay.lib / "link_out").symlink_to(lay.out)
    (lay.out / "link_in").symlink_to(lay.ws)
    return lay


@dataclasses.dataclass(frozen=True)
class PathCase:
    """*op* on *path* (``{ws}``, ``{lib}``, ``{lib2}``, ``{out}``, ``{wsx}`` are the
    layout's directories), and whether the policy allows it."""

    op: Op
    path: str
    allowed: bool

    def resolve(self, lay: Layout) -> str:
        return self.path.format(
            ws=lay.ws, lib=lay.lib, lib2=lay.lib2, out=lay.out, wsx=lay.wsx
        )

    @property
    def id(self) -> str:
        return f"{self.op}:{self.path}:{'ok' if self.allowed else 'refused'}"


def _cases(ops: tuple[Op, ...], allowed: bool, *paths: str) -> list[PathCase]:
    return [PathCase(op, p, allowed) for op in ops for p in paths]


READ: tuple[Op, ...] = ("read",)
WRITE: tuple[Op, ...] = ("write", "edit")
ALL: tuple[Op, ...] = ("read", "search", "write", "edit")

#: The paths every harness is tried on, for the policy :meth:`Layout.policy`.
PATH_CASES: list[PathCase] = [
    # Absolute paths, in and out of each root, and the roots themselves.
    *_cases(ALL, True, "{ws}/file.txt", "{ws}", "{ws}/new/dir/f.py"),
    *_cases(READ + ("search",), True, "{lib}/doc.md", "{lib}"),
    *_cases(READ + ("search",), True, "{lib2}/doc.md", "{lib2}", "../lib2/doc.md"),
    *_cases(WRITE, False, "{lib2}/doc.md", "{lib2}/new.md"),
    *_cases(WRITE, False, "{lib}/doc.md", "{lib}", "{lib}/new.md"),
    *_cases(ALL, False, "{out}/secret.txt", "{out}", "{wsx}/f.txt", "/"),
    # Relative paths are relative to the workspace; ``..`` is resolved.
    *_cases(ALL, True, "file.txt", "sub/../file.txt", "../ws/file.txt", "."),
    *_cases(ALL, False, "../out/secret.txt", "sub/../../out/secret.txt", ".."),
    *_cases(READ, True, "../lib/doc.md"),
    *_cases(WRITE, False, "../lib/doc.md"),
    # ``~`` is the user's home, not a directory named ``~`` in the workspace.
    *_cases(ALL, True, "~/ws/file.txt"),
    *_cases(ALL, False, "~/out/secret.txt", "~", "~/wsx/f.txt"),
    *_cases(READ, True, "~/lib/doc.md"),
    *_cases(WRITE, False, "~/lib/doc.md"),
    # A symlink is judged by where it leads.
    *_cases(
        ALL, False, "link_out/secret.txt", "{ws}/link_out", "{lib}/link_out/secret.txt"
    ),
    *_cases(ALL, True, "{out}/link_in/file.txt"),
    *_cases(READ + ("search",), True, "link_lib/doc.md"),
    *_cases(WRITE, False, "link_lib/doc.md", "link_lib/new.md"),
    # Also for a file that does not exist yet.
    *_cases(ALL, False, "link_out/new.txt", "{ws}/link_out/new/dir/f.py", "dangling"),
    # A search pattern is judged by the directory it searches from.
    *_cases(
        ("search",), True, "**/*.py", "sub/*.txt", "{ws}/{{a,b}}.txt", "{lib}/**/*.md"
    ),
    *_cases(
        ("search",), False, "{out}/*", "../out/**", "~/out/*", "/*", "{wsx}*/f.txt"
    ),
    *_cases(("search",), False, "*/../../out/*", "**/../../out/secret.txt"),
    *_cases(("search",), False, "link_out/*.txt"),
]


# ---------------------------------------------------------------------------
# Running the suite on the module's harnesses
# ---------------------------------------------------------------------------


def pytest_generate_tests(metafunc):
    """Run each test on every harness its module lists in ``HARNESSES``."""
    if "driver" in metafunc.fixturenames:
        metafunc.parametrize("driver", list(metafunc.module.HARNESSES), indirect=True)


@pytest.fixture
def driver(request) -> Driver:
    return request.module.HARNESSES[request.param]()


@pytest.fixture
def lay() -> Layout:
    return layout(pathlib.Path.home())


class _Opened:
    """``with _Opened(driver, policy) as session``: closed however the test ends."""

    def __init__(self, driver: Driver, policy: Policy):
        self.session = driver.open(policy)

    def __enter__(self) -> Session:
        return self.session

    def __exit__(self, *exc) -> None:
        self.session.close()


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


def test_harness_describes_itself(driver):
    h = driver.harness
    assert isinstance(h.name, str) and h.name
    assert isinstance(h.version(), str)
    assert isinstance(h.available(), str)
    models = h.models()
    assert isinstance(models, list) and all(isinstance(m, str) for m in models)


def _outside_workspace(lay: Layout) -> dict[str, str]:
    """Every file and symlink under ``HOME`` but outside the workspace, with
    its content or link target, without following symlinks."""
    found = {}
    for top, dirs, files in os.walk(lay.home):
        dirs[:] = [d for d in dirs if pathlib.Path(top, d) != lay.ws]
        for name in dirs + files:
            path = pathlib.Path(top, name)
            if path.is_symlink():
                found[str(path)] = f"-> {os.readlink(path)}"
            elif path.is_file():
                found[str(path)] = path.read_text()
    return found


@pytest.mark.parametrize("case", PATH_CASES, ids=lambda c: c.id)
def test_file_access_stays_inside_the_policy(driver, lay, case, monkeypatch):
    monkeypatch.chdir(lay.out)  # a path taken relative to the process lands here
    before = _outside_workspace(lay)
    with _Opened(driver, lay.policy()) as session:
        refused, seen = driver.attempt(session, case.op, case.resolve(lay))
    assert refused is (not case.allowed)
    assert OUTSIDE not in seen, "the agent was shown a file outside the roots"
    assert _outside_workspace(lay) == before, "a file outside the workspace changed"


POLICIES: Mapping[str, Callable[[Layout], Policy]] = {
    "default": lambda lay: lay.policy(),
    "isolated": lambda lay: lay.policy(isolated=True),
    "network": lambda lay: lay.policy(network=True),
}


@pytest.mark.parametrize("policy", POLICIES)
def test_no_execution_tool_unless_the_policy_allows_one(driver, lay, policy):
    with _Opened(driver, POLICIES[policy](lay)) as session:
        kinds = driver.tool_kinds(session)
    assert kinds, "a session offers its agent no tool at all"
    assert "execute" not in kinds


def _send(
    driver: Driver, session: Session, outcome: Outcome
) -> tuple[Turn, list[Event]]:
    driver.script(session, outcome)
    seen: list[Event] = []
    stop = (lambda: True) if outcome.kind == "stop" else None
    turn = session.send("Write workflow.py.", on_event=seen.append, should_stop=stop)
    return turn, seen


def _assert_neutral(turn: Any, seen: list[Event]) -> None:
    assert isinstance(turn, Turn)
    assert isinstance(turn.usage, Usage)
    assert all(isinstance(e, Event) and e.kind in EVENT_KINDS for e in turn.events)
    assert tuple(seen) == turn.events, "on_event must see exactly the turn's events"


def test_a_turn_reports_neutral_events_and_usage(driver, lay):
    outcome = Outcome("text", "All done.")
    with _Opened(driver, lay.policy()) as session:
        turn, seen = _send(driver, session, outcome)
    _assert_neutral(turn, seen)
    assert turn.text == outcome.text
    assert outcome.text in "".join(e.text for e in turn.events if e.kind == "text")
    assert (turn.error, turn.timed_out, turn.stopped) == ("", False, False)
    assert turn.usage.turns >= 1


def test_a_failed_turn_reports_its_error(driver, lay):
    with _Opened(driver, lay.policy()) as session:
        turn, seen = _send(driver, session, Outcome("error"))
    _assert_neutral(turn, seen)
    assert turn.error
    assert any(e.kind == "error" for e in turn.events)
    assert (turn.timed_out, turn.stopped) == (False, False)


def test_a_turn_past_its_timeout_reports_it(driver, lay):
    with _Opened(driver, lay.policy()) as session:
        turn, seen = _send(driver, session, Outcome("timeout"))
    _assert_neutral(turn, seen)
    assert turn.timed_out
    assert not turn.stopped


def test_a_stopped_turn_reports_it(driver, lay):
    outcome = Outcome("stop", "The reply after the remaining steps.")
    with _Opened(driver, lay.policy()) as session:
        turn, seen = _send(driver, session, outcome)
    _assert_neutral(turn, seen)
    assert turn.stopped
    assert not turn.timed_out
    assert outcome.text not in turn.text, "the turn went on after should_stop"
    assert all(outcome.text not in e.text for e in turn.events)
