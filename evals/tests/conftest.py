"""Fixtures shared by the evals tests.

No test may reach a real agent: :func:`harness` replaces every installed
harness with one scripted harness, under the default name and as ``fake``, so
a test that forgets to script its agent gets one that writes nothing, and
spends nothing.
"""

import dataclasses
import importlib
import pathlib
import threading

import pytest

UNIT_TESTS = pathlib.Path(__file__).resolve().parents[2] / "tests" / "unit"


@pytest.fixture(autouse=True)
def harness(monkeypatch):
    """The only harness the benchmark can find, as ``claude`` and as ``fake``.

    Set ``respond(session, prompt, n)`` to the :class:`Script` the *n*-th turn
    of the whole test plays (counted over every session), and ``problem`` to
    what ``available()`` reports.  ``Script`` and ``FileOp`` are the fake
    harness's own, for building replies.  The provider reports a model id of
    its own, ``reported(<requested model>)``, as a real one does.
    """
    monkeypatch.syspath_prepend(str(UNIT_TESTS))
    from aiflow.ai import harness as harness_module

    # Importable only once the line above has put ``tests/unit`` on the path.
    fake = importlib.import_module("fixtures.fake_harness")
    FakeHarness, FileOp, Script = fake.FakeHarness, fake.FileOp, fake.Script

    class ScriptedHarness(FakeHarness):
        def __init__(self):
            super().__init__()
            self.respond = None
            self.problem = ""
            self.turns = 0
            self._lock = threading.Lock()

        def available(self) -> str:
            return self.problem

        def open(self, policy, settings, tools=(), call_tool=None, env=None):
            session = super().open(policy, settings, tools, call_tool, env)
            send = session.send

            def scripted_send(prompt, **kwargs):
                with self._lock:
                    n, self.turns = self.turns, self.turns + 1
                if self.respond is not None and not session.queue:
                    session.script(self.respond(session, prompt, n) or Script())
                turn = send(prompt, **kwargs)
                return dataclasses.replace(turn, model_id=reported(turn.model_id))

            session.send = scripted_send
            return session

        @property
        def prompts(self) -> list[str]:
            return [p for s in self.sessions for p in s.prompts]

    def reported(model: str) -> str:
        return f"{model}-20250929"

    scripted = ScriptedHarness()
    scripted.Script, scripted.FileOp = Script, FileOp
    scripted.reported = reported
    monkeypatch.setattr(
        harness_module,
        "available_harnesses",
        lambda: {"claude": scripted, "fake": scripted},
    )
    return scripted


@pytest.fixture
def make_condition():
    """A factory of conditions with every field set, without reading anything
    from disk; keyword arguments replace fields."""
    from aiflow_evals.condition import RunCondition

    def make(**overrides):
        fields = {
            "harness": "claude",
            "harness_version": "claude-agent-sdk 1.0",
            "model": "sonnet",
            "effort": None,
            "prompt_sets": {
                "aiflow": ("assistant", "a" * 64),
                "scratch": ("scratch", "b" * 64),
            },
            "guides_sha256": "c" * 64,
            "task_text_sha256": "f" * 64,
            "library_sha256": "d" * 64,
            "policy": "aiflow: reads the library | scratch: reads the stack",
            "ladder_version": 2,
            "max_repairs": 3,
            "exec_timeout_s": 300,
            "agent_timeout_s": 1800,
            "budget_usd": 4.0,
            "run_variant": True,
            "run_optimize": False,
            "allow_reference_workflows": False,
        }
        return RunCondition(**{**fields, **overrides})

    return make
