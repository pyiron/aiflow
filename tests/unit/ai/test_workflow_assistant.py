"""The generate → validate → repair loop behind the GUI's AI panel.

Every test here drives the loop with a scripted fake backend, so what is under
test is the harness — how many repairs it spends, what it tells the user, when
it gives up, what it applies to the canvas — and never a model's output.  The
validation ladder itself is real: the fixtures are genuinely broken or genuinely
working workflow modules.
"""

import json
import pathlib
import re
import threading

import pytest

from aiflow.ai import settings as ai_settings
from aiflow.ai import workflow_assistant as wa
from aiflow.ai.settings import AssistantConfig
from aiflow.ai.workflow_assistant import Reply, run_assistant
from aiflow.core import settings
from fixtures.openai_endpoint import openai_endpoint

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


class ScriptedBackend:
    """Hands out prepared replies, one per turn, and records what it was asked."""

    def __init__(self, *replies):
        self.replies = [
            r if isinstance(r, Reply) else Reply(text="ok", code=r) for r in replies
        ]
        self.turn = 0
        self.repairs: list[tuple[str, str]] = []

    def _next(self) -> Reply:
        reply = self.replies[min(self.turn, len(self.replies) - 1)]
        self.turn += 1
        return reply

    def generate(self, task: str) -> Reply:
        self.task = task
        return self._next()

    def repair(self, stage: str, error: str) -> Reply:
        self.repairs.append((stage, error))
        return self._next()


class Recorder:
    """Collects ``emit`` calls the way the chat panel would render them."""

    def __init__(self):
        self.messages: list[tuple[str, str, dict]] = []

    def __call__(self, role, content, **extra):
        self.messages.append((role, content, extra))

    def text(self) -> str:
        return "\n".join(c for _, c, _ in self.messages)


CONSTRUCTS = AssistantConfig(verify="constructs", max_repairs=3)
EXECUTES = AssistantConfig(verify="executes", max_repairs=3)


# --------------------------------------------------------------------------- #
#  Self-healing                                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_a_workflow_that_passes_first_time_costs_no_repairs():
    backend = ScriptedBackend(fixture("good.py"))
    emit = Recorder()

    result = run_assistant("build something", EXECUTES, backend, emit=emit)

    assert result.stage == "complete"
    assert result.repair_cycles == 0
    assert backend.repairs == []
    assert "Attempt 0: passed." in emit.text()


@pytest.mark.slow
def test_broken_code_is_repaired_and_the_second_attempt_is_accepted():
    backend = ScriptedBackend(fixture("bad_syntax.py"), fixture("good.py"))
    emit = Recorder()

    result = run_assistant("build something", EXECUTES, backend, emit=emit)

    assert result.stage == "complete"
    assert result.repair_cycles == 1
    assert result.code == fixture("good.py")
    # The repair turn is told which tier failed, so it gets the right hint.
    assert backend.repairs[0][0] == "syntax"
    assert "Repair 1/3" in emit.text()


@pytest.mark.slow
def test_the_repair_turn_is_told_the_tier_that_actually_failed():
    backend = ScriptedBackend(fixture("runtime_error.py"), fixture("good.py"))

    run_assistant("build something", EXECUTES, backend)

    stage, error = backend.repairs[0]
    assert stage == "executes"
    assert "deliberate failure inside the node body" in error


def test_it_gives_up_at_the_repair_budget_and_reports_the_last_error():
    backend = ScriptedBackend(fixture("bad_syntax.py"))  # never improves
    emit = Recorder()
    config = AssistantConfig(verify="executes", max_repairs=2)

    result = run_assistant("build something", config, backend, emit=emit)

    assert result.repair_cycles == 2
    assert result.stage == "syntax_fail"
    assert not result.applied
    assert "Gave up after 2 repair cycles" in emit.text()
    # The user still gets the code, so nothing is silently thrown away — as a
    # code field the chat renders as a listing, not as fenced text.
    assert any(extra.get("code") for _, _, extra in emit.messages)


def test_zero_repairs_means_one_attempt_and_no_repair_turn():
    backend = ScriptedBackend(fixture("bad_syntax.py"))
    config = AssistantConfig(verify="executes", max_repairs=0)

    result = run_assistant("build something", config, backend)

    assert result.repair_cycles == 0
    assert backend.repairs == []
    assert result.stage == "syntax_fail"


def test_a_repair_turn_that_returns_no_code_stops_the_loop():
    backend = ScriptedBackend(
        fixture("bad_syntax.py"), Reply(text="I am not sure how to fix this.")
    )
    emit = Recorder()

    result = run_assistant("build something", EXECUTES, backend, emit=emit)

    assert result.repair_cycles == 1
    assert "produced no code" in emit.text()


# --------------------------------------------------------------------------- #
#  The verify switch                                                           #
# --------------------------------------------------------------------------- #


def test_verify_constructs_accepts_a_workflow_it_never_runs():
    # runtime_error.py builds and then fails in wf.run(); "check only" passes it.
    backend = ScriptedBackend(fixture("runtime_error.py"))
    emit = Recorder()

    result = run_assistant("build something", CONSTRUCTS, backend, emit=emit)

    assert result.stage == "complete"
    assert result.repair_cycles == 0
    assert "will not be run" in emit.text()


@pytest.mark.slow
def test_verify_executes_rejects_the_same_workflow():
    backend = ScriptedBackend(fixture("runtime_error.py"))
    config = AssistantConfig(verify="executes", max_repairs=0)

    assert run_assistant("build something", config, backend).stage == "executes_fail"


def test_verify_constructs_still_rejects_code_that_cannot_be_imported():
    backend = ScriptedBackend(fixture("no_wf.py"))
    config = AssistantConfig(verify="constructs", max_repairs=0)

    result = run_assistant("build something", config, backend)

    assert result.stage == "constructs_fail"


# --------------------------------------------------------------------------- #
#  Stopping                                                                    #
# --------------------------------------------------------------------------- #


def test_cancel_ends_the_loop_before_the_next_repair():
    cancel = threading.Event()
    cancel.set()
    backend = ScriptedBackend(fixture("bad_syntax.py"), fixture("good.py"))
    emit = Recorder()

    result = run_assistant(
        "build something", EXECUTES, backend, emit=emit, cancel=cancel
    )

    assert result.cancelled
    assert result.repair_cycles == 0
    assert backend.repairs == []
    assert "Stopped." in emit.text()


def test_a_cancelled_run_does_not_touch_the_canvas():
    class Canvas:
        calls = []

        def call(self, name, args=None):
            self.calls.append(name)
            return "applied"

    cancel = threading.Event()
    cancel.set()
    canvas = Canvas()
    # Fails first, so the loop reaches the cancel check before it could apply.
    backend = ScriptedBackend(fixture("bad_syntax.py"))

    result = run_assistant("x", EXECUTES, backend, ctx=canvas, cancel=cancel)

    assert result.cancelled
    assert canvas.calls == []


# --------------------------------------------------------------------------- #
#  Delivery                                                                    #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_a_passing_workflow_is_applied_to_the_canvas():
    class Canvas:
        def __init__(self):
            self.applied = None

        def call(self, name, args=None):
            assert name == "apply_workflow_code"
            self.applied = args["code"]
            return "Applied. The canvas now holds 2 nodes and 1 connections."

    canvas = Canvas()

    result = run_assistant(
        "x", EXECUTES, ScriptedBackend(fixture("good.py")), ctx=canvas
    )

    assert result.applied
    assert canvas.applied == fixture("good.py")


@pytest.mark.slow
def test_a_canvas_that_turns_the_workflow_down_gets_a_repair_turn():
    """The canvas is the last rung of the ladder, not an epilogue to it.

    It has its own importer, so code that validated as a file can still be
    rejected there — and that has to reach the model, which is the only thing
    that can fix it.
    """

    class PickyCanvas:
        def __init__(self):
            self.refusals = 0

        def call(self, name, args=None):
            if "from __future__" in args["code"]:
                self.refusals += 1
                return (
                    "Error: the code could not be turned into a graph. Check "
                    "the Log panel; the canvas is unchanged."
                )
            return "Applied. The canvas now holds 2 nodes and 1 connections."

    canvas = PickyCanvas()
    rejected = "from __future__ import annotations\n" + fixture("good.py")
    backend = ScriptedBackend(rejected, fixture("good.py"))
    emit = Recorder()

    result = run_assistant("x", EXECUTES, backend, ctx=canvas, emit=emit)

    assert canvas.refusals == 1
    assert result.repair_cycles == 1
    assert result.applied
    assert result.stage == "complete"
    # The model is told what actually went wrong, and where.
    assert backend.repairs[0][0] == "apply"
    assert "could not be turned into a graph" in backend.repairs[0][1]
    assert "failed at apply" in emit.text()


class ReloadCanvas:
    """A ctx that applies anything and reloads all but what it is told to refuse.

    Standing in for the real round trip, where the file is written from the
    graph: whatever the source leaned on but the graph does not carry is gone
    by the time it is read back.
    """

    def __init__(self, refuse: str = ""):
        self.refuse = refuse
        self.code = ""
        self.roundtrips = 0

    def call(self, name, args=None):
        self.code = args["code"]
        return "Applied. The canvas now holds 2 nodes and 1 connections."

    def roundtrip_canvas(self):
        self.roundtrips += 1
        if self.refuse and self.refuse in self.code:
            return f"NameError: name '{self.refuse}' is not defined"
        return ""


@pytest.mark.slow
def test_a_workflow_that_does_not_survive_being_stored_gets_a_repair_turn():
    """Storing loses whatever the graph does not carry, so the loop checks.

    The user meets the workflow again through the stored file; a workflow that
    only works before it has been saved is not finished.
    """
    canvas = ReloadCanvas(refuse="CONSTANT")
    backend = ScriptedBackend("CONSTANT = 1\n" + fixture("good.py"), fixture("good.py"))
    emit = Recorder()

    result = run_assistant("x", EXECUTES, backend, ctx=canvas, emit=emit)

    assert canvas.roundtrips == 2
    assert result.repair_cycles == 1
    assert result.stage == "complete"
    assert backend.repairs[0][0] == "reload"
    assert "is not defined" in backend.repairs[0][1]
    assert "failed at reload" in emit.text()


@pytest.mark.slow
def test_a_workflow_that_survives_being_stored_says_so():
    canvas = ReloadCanvas()
    emit = Recorder()

    result = run_assistant(
        "x", EXECUTES, ScriptedBackend(fixture("good.py")), ctx=canvas, emit=emit
    )

    assert result.stage == "complete"
    assert canvas.roundtrips == 1
    assert "Stored and read back" in emit.text()


@pytest.mark.slow
def test_a_canvas_filled_by_an_earlier_attempt_is_not_stored_again():
    """The round trip belongs to the code that was just applied, nothing else.

    A later attempt that never reaches the canvas has nothing new to store, and
    re-storing what is there would blame this workflow for the last one.
    """
    canvas = ReloadCanvas(refuse="CONSTANT")
    # Applies and fails the round trip; the repair then fails before the canvas.
    backend = ScriptedBackend(
        "CONSTANT = 1\n" + fixture("good.py"), fixture("bad_syntax.py")
    )

    result = run_assistant("x", EXECUTES, backend, ctx=canvas, emit=Recorder())

    assert result.stage == "syntax_fail"
    assert canvas.roundtrips == 1


@pytest.mark.slow
@pytest.mark.parametrize("answer", ["decline", "stop"])
def test_an_apply_the_user_did_not_approve_is_not_reported_as_applied(answer):
    from aiflow.ai.graph_tools import GraphToolContext
    from aiflow.ai.headless import WorkflowHost

    def confirm(pending):
        if answer == "decline":
            canvas.resolve(pending.id, False)
        else:
            canvas.cancel_all()

    # A canvas the user brought, so putting a workflow on it needs approval.
    host = WorkflowHost()
    host.add_node("aiflow.core.stdlib.utilities.Range", "mine")
    mine = host.graph
    canvas = GraphToolContext(host, confirm=confirm)

    result = run_assistant(
        "x", EXECUTES, ScriptedBackend(fixture("good.py")), ctx=canvas
    )

    assert result.stage == "complete"
    assert not result.applied
    assert host.graph is mine
    assert list(host.graph.nodes) == ["mine"]


class ToolCanvas:
    """A ctx whose ``apply_workflow_code`` behaves like the real one.

    Standing in for a model that delivers by calling the tool rather than by
    writing the file the prompt asks for.
    """

    def __init__(self):
        self.applied_code = ""
        self.canvas_written = False
        self.calls: list[str] = []

    def call(self, name, args=None):
        self.calls.append(name)
        if name == "apply_workflow_code":
            self.applied_code = args["code"]
            self.canvas_written = True
        return "Applied. The canvas now holds 2 nodes and 1 connections."


@pytest.mark.slow
def test_a_workflow_handed_over_by_tool_is_still_put_through_the_ladder():
    """The tool route is the one that skips the checks, so the loop reclaims it."""
    canvas = ToolCanvas()

    class ToolOnlyBackend:
        def generate(self, task):
            canvas.call("apply_workflow_code", {"code": fixture("runtime_error.py")})
            return Reply(text="Done — it is on your canvas.", code="")

        def repair(self, stage, error):
            self.repaired = (stage, error)
            return Reply(text="Fixed.", code=fixture("good.py"))

    backend = ToolOnlyBackend()
    result = run_assistant("x", EXECUTES, backend, ctx=canvas)

    assert result.stage == "complete"
    # Running it is exactly what the tool route never did.
    assert backend.repaired[0] == "executes"
    assert result.code == fixture("good.py")


@pytest.mark.slow
def test_a_turn_that_delivers_nothing_is_not_credited_with_the_one_before():
    canvas = ToolCanvas()

    class StopsTalking:
        def __init__(self):
            self.turns = 0

        def generate(self, task):
            canvas.call("apply_workflow_code", {"code": fixture("runtime_error.py")})
            return Reply(text="on the canvas", code="")

        def repair(self, stage, error):
            self.turns += 1
            return Reply(text="", code="")

    backend = StopsTalking()
    emit = Recorder()
    result = run_assistant("x", EXECUTES, backend, ctx=canvas, emit=emit)

    # Without clearing it, the stale applied code would be re-checked forever.
    assert backend.turns == 1
    assert result.stage == "executes_fail"
    assert "The repair turn produced no code." in emit.text()


@pytest.mark.slow
def test_the_canvas_is_not_called_untouched_when_a_tool_has_already_filled_it():
    canvas = ToolCanvas()

    class ToolOnlyBackend:
        def generate(self, task):
            canvas.call("apply_workflow_code", {"code": fixture("runtime_error.py")})
            return Reply(text="done", code="")

        def repair(self, stage, error):
            return Reply(text="", code="")

    emit = Recorder()
    run_assistant("x", EXECUTES, ToolOnlyBackend(), ctx=canvas, emit=emit)

    assert "the canvas holds it as the assistant left it" in emit.text()


def test_a_backend_that_produces_nothing_is_reported_not_raised():
    emit = Recorder()

    result = run_assistant(
        "x",
        EXECUTES,
        ScriptedBackend(Reply(text="", error="claude CLI not found")),
        emit=emit,
    )

    assert result.stage == "no_code"
    assert "claude CLI not found" in result.error
    assert "No workflow was produced" in emit.text()


@pytest.mark.slow
def test_each_attempt_is_snapshotted_for_later_inspection(tmp_path):
    backend = ScriptedBackend(fixture("bad_syntax.py"), fixture("good.py"))

    run_assistant("x", EXECUTES, backend, session_dir=tmp_path)

    assert (tmp_path / "workflow_attempt_0.py").read_text() == fixture("bad_syntax.py")
    assert (tmp_path / "workflow_attempt_1.py").read_text() == fixture("good.py")
    assert "SyntaxError" in (tmp_path / "error_attempt_0.txt").read_text()
    assert (tmp_path / "error_attempt_1.txt").read_text() == ""


# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #


def test_config_rejects_an_unknown_backend_mode_or_verify_level():
    for bad in ({"backend": "telepathy"}, {"mode": "improvise"}, {"verify": "vibes"}):
        with pytest.raises(ValueError):
            AssistantConfig(**bad)


def test_config_from_dict_drops_unknown_keys_and_repairs_bad_values():
    config = AssistantConfig.from_dict(
        {"backend": "openai", "verify": "vibes", "max_repairs": 5, "colour": "blue"}
    )

    assert config.backend == "openai"  # kept
    assert config.verify == "executes"  # invalid → default
    assert config.max_repairs == 5  # kept
    assert not hasattr(config, "colour")  # dropped


def test_config_round_trips_through_a_dict():
    config = AssistantConfig(backend="openai", mode="edit", verify="constructs")

    assert AssistantConfig.from_dict(config.to_dict()) == config


def test_a_negative_repair_budget_is_clamped():
    assert AssistantConfig(max_repairs=-3).max_repairs == 0


def test_config_falls_back_to_defaults_when_there_is_no_settings_file():
    assert ai_settings.load_config() == AssistantConfig()
    assert ai_settings.get_api_base() == ai_settings.DEFAULT_API_BASE


def test_config_and_endpoint_are_saved_and_read_back_without_losing_each_other():
    """Both live in the ``ai`` section; saving one must keep the other."""
    config = AssistantConfig(backend="openai", mode="edit", max_repairs=1)
    url = "https://llm.example.org/v1"

    ai_settings.save_config(config)
    ai_settings.set_api_base(url)
    assert (ai_settings.load_config(), ai_settings.get_api_base()) == (config, url)

    changed = AssistantConfig(model="opus")
    ai_settings.save_config(changed)
    assert (ai_settings.load_config(), ai_settings.get_api_base()) == (changed, url)

    ai_settings.set_api_base("")
    assert (ai_settings.load_config(), ai_settings.get_api_base()) == (
        changed,
        ai_settings.DEFAULT_API_BASE,
    )


def test_a_saved_endpoint_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE", "https://from-env.example.org/v1")
    assert ai_settings.get_api_base() == "https://from-env.example.org/v1"

    ai_settings.set_api_base("https://saved.example.org/v1")
    assert ai_settings.get_api_base() == "https://saved.example.org/v1"


# --------------------------------------------------------------------------- #
#  The Claude Code backend                                                     #
# --------------------------------------------------------------------------- #
#
#  The CLI is replaced, but everything around it is real — including how the
#  reply object is read, which is the part that only shows up at runtime.


@pytest.fixture
def fake_claude(monkeypatch):
    """Stands in for the CLI and records how it was called."""
    from aiflow.ai import claude_cli
    from aiflow.ai.claude_cli import ClaudeRun

    calls = []

    def run_claude_code(prompt, workdir, **kwargs):
        calls.append({"prompt": prompt, "workdir": pathlib.Path(workdir), **kwargs})
        # The agent's deliverable is the file it leaves behind, not its reply.
        (pathlib.Path(workdir) / "workflow.py").write_text(
            'from aiflow.core import Workflow\nwf = Workflow("demo")\n'
        )
        return ClaudeRun(text="Built it.", session_id="s-1", cost_usd=0.12)

    monkeypatch.setattr(claude_cli, "run_claude_code", run_claude_code)
    return calls


def test_the_agents_reply_and_its_file_both_come_back(tmp_path, fake_claude):
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    backend = ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path)
    reply = backend.generate("build something")

    assert reply.text == "Built it."
    assert 'wf = Workflow("demo")' in reply.code
    assert reply.error == ""
    assert reply.cost_usd == 0.12


def test_a_repair_turn_continues_the_same_session(tmp_path, fake_claude):
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    backend = ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path)
    backend.generate("build something")
    backend.repair("executes_fail", "ValueError: bad port")

    assert fake_claude[0]["resume"] is None
    assert fake_claude[1]["resume"] == "s-1"  # it still remembers what it wrote
    assert "bad port" in fake_claude[1]["prompt"]


def test_edit_mode_hands_the_agent_the_current_canvas_to_change(tmp_path, fake_claude):
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    current = 'from aiflow.core import Workflow\nwf = Workflow("mine")\n'
    backend = ClaudeCodeBackend(
        AssistantConfig(mode="edit"), workdir=tmp_path, current_code=current
    )
    backend.generate("add a sweep")

    # It is both in the prompt and on disk, so the agent edits rather than rewrites.
    assert 'Workflow("mine")' in fake_claude[0]["prompt"]
    assert (tmp_path / "workflow.py").read_text() != ""


def test_the_node_index_is_seeded_next_to_the_workflow(
    tmp_path, fake_claude, toy_library
):
    from aiflow.ai.node_library import NODE_INDEX_NAME, resolve_library
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    library = resolve_library(toy_library)
    backend = ClaudeCodeBackend(
        AssistantConfig(), workdir=tmp_path / "w", library=library
    )
    backend.generate("x")

    index = (tmp_path / "w" / NODE_INDEX_NAME).read_text()
    assert "## toy_nodes.structure" in index and "Bulk(" in index
    # The agent may read the library, and is pointed at it and at the index.
    assert str(toy_library) in fake_claude[0]["add_dirs"]
    assert NODE_INDEX_NAME in fake_claude[0]["prompt"]
    assert "importable as `toy_nodes`" in fake_claude[0]["prompt"]


def test_the_guides_ship_inside_the_package():
    # The agent is told to read these paths, so they must exist in an
    # installed wheel too, not only in a source checkout.
    package = pathlib.Path(wa.__file__).resolve().parents[1]
    for guide in (wa.WORKFLOW_GUIDE, wa.WORKFLOW_OPT_GUIDE):
        assert guide.is_file()
        assert guide.is_relative_to(package)


def test_without_a_node_library_the_agent_writes_its_own_nodes(tmp_path, fake_claude):
    """No library is a supported setup: nothing is seeded or pointed at."""
    from aiflow.ai.node_library import NODE_INDEX_NAME
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    backend = ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path, library=None)
    backend.generate("x")
    backend.repair("executes_fail", "boom")

    assert not (tmp_path / NODE_INDEX_NAME).exists()
    generate, repair = (call["prompt"] for call in fake_claude)
    assert NODE_INDEX_NAME not in generate and NODE_INDEX_NAME not in repair
    assert "No node library is configured" in generate
    assert "write every node the workflow needs yourself" in generate
    assert fake_claude[0]["add_dirs"] == (str(wa.GUIDES_DIR),)


def test_the_library_guide_is_handed_to_the_agent(tmp_path, fake_claude, toy_library):
    from aiflow.ai.node_library import NodeLibrary
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    guide = tmp_path / "guides" / "toy_guide.md"
    guide.parent.mkdir()
    guide.write_text("# toy nodes\n")
    library = NodeLibrary(
        name="toy_nodes", root=toy_library, guide=guide, description="toy physics"
    )

    ClaudeCodeBackend(
        AssistantConfig(), workdir=tmp_path / "w", library=library
    ).generate("x")

    assert str(guide) in fake_claude[0]["prompt"]
    assert "toy physics" in fake_claude[0]["prompt"]
    assert str(guide.parent) in fake_claude[0]["add_dirs"]


def test_the_graph_tools_are_offered_only_when_the_bridge_is_up(tmp_path, fake_claude):
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path).generate("x")
    assert fake_claude[0]["allowed_tools"] is None

    config_file = tmp_path / "mcp.json"
    ClaudeCodeBackend(
        AssistantConfig(),
        workdir=tmp_path,
        mcp_config=config_file,
        env={"AIFLOW_TOOL_SOCKET": "/tmp/s"},
    ).generate("x")
    assert fake_claude[1]["mcp_config"] == config_file
    assert fake_claude[1]["allowed_tools"] == "mcp__aiflow"
    assert fake_claude[1]["env"] == {"AIFLOW_TOOL_SOCKET": "/tmp/s"}


def test_a_failed_run_is_reported_as_an_error_not_as_a_reply(tmp_path, monkeypatch):
    from aiflow.ai import claude_cli
    from aiflow.ai.claude_cli import ClaudeRun
    from aiflow.ai.workflow_assistant import ClaudeCodeBackend

    monkeypatch.setattr(
        claude_cli,
        "run_claude_code",
        lambda *a, **k: ClaudeRun(
            is_error=True, error="`claude` CLI not found on PATH"
        ),
    )

    reply = ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path).generate("x")

    assert "not found on PATH" in reply.error
    assert reply.code == ""


def test_a_claude_run_carries_every_field_the_backend_reads():
    """Guards the field names, which no amount of stubbing can check."""
    from aiflow.ai.claude_cli import ClaudeRun

    run = ClaudeRun()
    for attribute in ("text", "session_id", "cost_usd", "is_error", "error"):
        assert hasattr(run, attribute)


# --------------------------------------------------------------------------- #
#  Model / backend pairing                                                     #
# --------------------------------------------------------------------------- #


def test_switching_engine_does_not_carry_the_other_engine_s_model_along():
    """One settings file serves both engines, so the model has to be adapted.

    Sending "sonnet" to an OpenAI-compatible endpoint (or a GPT model name to
    Claude Code) is a 404 the user cannot do anything about.
    """
    assert (
        wa._model_for(AssistantConfig(backend="openai", model="sonnet"))
        == ai_settings.DEFAULT_OPENAI_MODEL
    )
    assert (
        wa._model_for(
            AssistantConfig(backend="claude_code", model="openai-gpt-oss-120b")
        )
        == "sonnet"
    )


def test_a_model_the_backend_can_use_is_passed_through_untouched():
    assert (
        wa._model_for(AssistantConfig(backend="openai", model="gpt-4o-mini"))
        == "gpt-4o-mini"
    )
    assert (
        wa._model_for(AssistantConfig(backend="claude_code", model="claude-opus-5"))
        == "claude-opus-5"
    )


def test_an_empty_model_falls_back_to_the_backend_s_default():
    assert wa._model_for(AssistantConfig(backend="claude_code", model="")) == "sonnet"
    assert (
        wa._model_for(AssistantConfig(backend="openai", model=""))
        == ai_settings.DEFAULT_OPENAI_MODEL
    )


def test_the_claude_model_list_is_known_without_asking_anyone(monkeypatch):
    """Opening the panel must not cost a network call."""
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kw: pytest.fail("the Claude list is fixed; nothing to fetch"),
    )
    assert "sonnet" in wa.available_models("claude_code")


def test_the_openai_model_list_is_fetched_only_when_asked_for(monkeypatch):
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr("openai.OpenAI", openai_endpoint(["qwen3-32b", "a-model"]))

    # Without a refresh the panel gets the default, not the endpoint's list.
    assert wa.available_models("openai") == [ai_settings.DEFAULT_OPENAI_MODEL]
    assert wa.available_models("openai", refresh=True) == ["a-model", "qwen3-32b"]
    # Cached: the next open shows the fetched list without asking again.
    assert wa.available_models("openai") == ["a-model", "qwen3-32b"]


def test_a_model_the_engine_lists_is_reported_as_available():
    verdict = wa.check_model(AssistantConfig(backend="claude_code", model="opus"))

    assert verdict["status"] == "ok"
    assert verdict["effective"] == "opus"
    # The panel is one round trip behind the typing and has to spot a stale answer.
    assert verdict["model"] == "opus" and verdict["backend"] == "claude_code"


def test_a_silent_substitution_is_the_one_thing_always_worth_reporting():
    """`_model_for` swaps a model the engine cannot use; saying so is the point."""
    verdict = wa.check_model(AssistantConfig(backend="claude_code", model="gpt-4o"))

    assert verdict["status"] == "replaced"
    assert verdict["effective"] == "sonnet"
    assert "gpt-4o" in verdict["message"] and "sonnet" in verdict["message"]


def test_an_empty_model_says_which_one_will_stand_in_for_it():
    assert wa.check_model(AssistantConfig(model=""))["status"] == "replaced"


def test_a_full_claude_id_is_unchecked_rather_than_called_wrong(monkeypatch):
    """Claude Code has no models endpoint, so there is nothing to check against.

    A hardcoded list of full ids would go stale and start calling working
    models invalid, which is worse than admitting the limit.
    """
    verdict = wa.check_model(
        AssistantConfig(backend="claude_code", model="claude-haiku-4-5-20251001")
    )

    assert verdict["status"] == "unchecked"
    assert verdict["effective"] == "claude-haiku-4-5-20251001"


def test_a_model_the_endpoint_has_listed_and_does_not_have_is_invalid(monkeypatch):
    """Once the endpoint has enumerated what it serves, absence is an answer."""
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr("openai.OpenAI", openai_endpoint(["qwen3-32b"]))
    config = AssistantConfig(backend="openai", model="gpt-4o-mini")

    # Before the list is fetched there is nothing to be sure about.
    assert wa.check_model(config)["status"] == "unchecked"

    wa.available_models("openai", refresh=True)
    verdict = wa.check_model(config)
    assert verdict["status"] == "invalid"
    assert "gpt-4o-mini" in verdict["message"]
    assert (
        wa.check_model(AssistantConfig(backend="openai", model="qwen3-32b"))["status"]
        == "ok"
    )


def test_a_failed_model_lookup_is_reported_rather_than_swallowed(monkeypatch):
    """The user clicked refresh, so they get to hear why it did not work."""
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr(
        "openai.OpenAI", openai_endpoint(error=RuntimeError("no api key"))
    )

    with pytest.raises(RuntimeError, match="no api key"):
        wa.available_models("openai", refresh=True)
    assert wa.available_models("openai") == [ai_settings.DEFAULT_OPENAI_MODEL]


# --------------------------------------------------------------------------- #
#  Session directory                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "subdirectory, write",
    [
        pytest.param("sessions", lambda: wa._session_dir(), id="session"),
        pytest.param(
            "conversations",
            lambda: wa.save_conversation("chat", [{"content": "hi"}]),
            id="conversation",
        ),
    ],
)
def test_the_assistant_writes_under_the_storage_root_configured_now(
    subdirectory, write, configured_storage_root, tmp_path
):
    """Read at every use: a root changed in this process is the one used."""
    assert write().parent == configured_storage_root.ai / subdirectory

    settings.save_section("core", {"root": str(tmp_path / "moved")})

    written = write()
    assert written.exists()
    assert written.parent == tmp_path / "moved" / "ai_storage" / subdirectory


def test_two_runs_in_the_same_second_get_their_own_directories():
    first, second = wa._session_dir(), wa._session_dir()

    assert first != second


# --------------------------------------------------------------------------- #
#  Code extraction                                                             #
# --------------------------------------------------------------------------- #


def test_the_workflow_block_is_picked_out_of_a_chatty_reply():
    reply = (
        "Here is a helper first:\n"
        "```python\nimport numpy as np\n```\n"
        "and the workflow:\n"
        '```python\nfrom aiflow.core import Workflow\nwf = Workflow("demo")\n```\n'
        "Hope that helps!"
    )

    code = wa._extract_code(reply)

    assert code.startswith("from aiflow.core import Workflow")
    assert "numpy" not in code


def test_prose_that_merely_mentions_a_workflow_is_not_treated_as_code():
    assert wa._extract_code("You should write wf = Workflow('demo') yourself.") == ""


def test_an_unlabelled_fence_still_counts():
    assert wa._extract_code("```\nwf = 1\n```") == "wf = 1"


def test_one_line_error_shows_the_exception_not_the_first_frame():
    error = 'Traceback (most recent call last):\n  File "x.py", line 1\nValueError: bad port\n'

    assert wa._one_line(error) == "ValueError: bad port"
    assert wa._one_line("") == "no error message"


# --------------------------------------------------------------------------- #
#  Progress: what the user sees while the agent works                          #
# --------------------------------------------------------------------------- #


def test_a_tool_call_is_described_by_the_thing_it_acts_on():
    """`Read(NODE_INDEX.md)` says more than `Read` and far less than the JSON."""
    lines = wa.describe_stream_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Let me look at the node index."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Read",
                        "input": {"file_path": "NODE_INDEX.md"},
                    },
                ]
            },
        }
    )

    assert lines[0] == ("Let me look at the node index.", {})
    assert lines[1][0] == "Read(NODE_INDEX.md)"
    assert lines[1][1] == {"tool": "Read", "status": "running"}


def test_thinking_blocks_are_shown_and_long_ones_are_trimmed():
    lines = wa.describe_stream_event(
        {
            "type": "assistant",
            "message": {"content": [{"type": "thinking", "thinking": "x" * 5000}]},
        }
    )

    assert len(lines) == 1
    assert len(lines[0][0]) <= 800
    assert lines[0][0].endswith("…")


def test_a_failing_tool_is_reported_under_the_name_that_failed():
    names: dict = {}
    wa.describe_stream_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "t7", "name": "add_edge", "input": {}}
                ]
            },
        },
        names,
    )

    lines = wa.describe_stream_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t7",
                        "is_error": True,
                        "content": "no output port 'atoms'",
                    }
                ]
            },
        },
        names,
    )

    assert lines == [
        (
            "add_edge failed: no output port 'atoms'",
            {"tool": "add_edge", "status": "error"},
        )
    ]


def test_a_successful_tool_result_is_not_repeated_back():
    """The tool line already said it; the result is usually a wall of text."""
    lines = wa.describe_stream_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t7",
                        "content": "…600 lines of node index…",
                    }
                ]
            },
        }
    )

    assert lines == []


def test_the_final_result_event_is_left_to_the_loop_to_report():
    assert wa.describe_stream_event({"type": "result", "subtype": "success"}) == []


def test_the_backend_streams_its_progress_into_the_chat(tmp_path, fake_claude):
    """With a chat attached the agent narrates; without one it stays quiet."""
    seen = []
    backend = wa.ClaudeCodeBackend(
        AssistantConfig(),
        workdir=tmp_path,
        emit=lambda role, content, **extra: seen.append((role, content)),
    )
    backend.generate("build something")

    listener = fake_claude[0]["on_event"]
    assert listener is not None
    listener(
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Reading the index."}]},
        }
    )
    assert ("thinking", "Reading the index.") in seen

    quiet = wa.ClaudeCodeBackend(AssistantConfig(), workdir=tmp_path)
    quiet.generate("build something")
    assert fake_claude[1]["on_event"] is None


def test_stop_reaches_the_agent_while_it_is_still_talking(tmp_path, fake_claude):
    """A run that stops between turns is minutes too late for a 15-minute turn."""
    cancel = threading.Event()
    wa.ClaudeCodeBackend(
        AssistantConfig(), workdir=tmp_path, emit=lambda *a, **k: None, cancel=cancel
    ).generate("x")

    should_stop = fake_claude[0]["should_stop"]
    assert should_stop() is False
    cancel.set()
    assert should_stop() is True


# --------------------------------------------------------------------------- #
#  Saved conversations                                                         #
# --------------------------------------------------------------------------- #


@pytest.fixture
def ai_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(wa, "_ai_storage", lambda: tmp_path)
    return tmp_path


def test_a_conversation_survives_a_round_trip(ai_storage):
    messages = [
        {"id": "1", "role": "user", "content": "bulk energy of aluminium"},
        {"id": "2", "role": "assistant", "content": "Done."},
    ]

    path = wa.save_conversation("al energy", messages, AssistantConfig(mode="edit"))

    assert path.name == "al energy.json"
    loaded = wa.load_conversation("al energy")
    assert loaded["messages"] == messages
    assert loaded["config"]["mode"] == "edit"  # reloading restores the setup
    assert loaded["saved"]


def test_the_newest_conversation_is_offered_first(ai_storage):
    import os

    wa.save_conversation("older", [{"content": "a"}])
    wa.save_conversation("newer", [{"content": "b"}])
    # mtime resolution is coarser than the two calls above.
    os.utime(ai_storage / "conversations" / "older.json", (1, 1))

    assert wa.list_conversations() == ["newer", "older"]


def test_no_conversations_yet_is_an_empty_list_not_an_error(ai_storage):
    assert wa.list_conversations() == []


def test_a_name_from_a_text_box_cannot_escape_the_conversations_directory(ai_storage):
    path = wa.save_conversation("../../etc/passwd", [{"content": "x"}])

    assert path.parent == ai_storage / "conversations"
    assert wa.list_conversations() == [path.stem]


def test_loading_a_conversation_that_is_not_there_says_so(ai_storage):
    with pytest.raises(FileNotFoundError):
        wa.load_conversation("never saved")


# --------------------------------------------------------------------------- #
#  The history of past sessions                                                #
# --------------------------------------------------------------------------- #


def chat(*codes: str) -> list[dict]:
    """A transcript that produced the given workflow listings, in order."""
    messages: list[dict] = [{"role": "user", "content": "build me something"}]
    for i, code in enumerate(codes):
        messages.append({"role": "tool", "content": f"step {i}", "code": code})
    return messages


def test_a_history_row_says_what_was_asked_and_what_came_of_it(ai_storage):
    wa.save_conversation("a session", chat("wf = 1", "wf = 2"))

    (entry,) = wa.conversation_entries()

    assert entry["name"] == "a session"
    assert entry["title"] == "build me something"
    assert (entry["messages"], entry["workflows"]) == (3, 2)


def test_the_same_workflow_twice_running_is_one_version(ai_storage):
    # The assistant re-applying what is already on the canvas must not look
    # like progress: the chat panel numbers these the same way.
    versions = wa.conversation_versions(chat("wf = 1", "wf = 1", "wf = 2"))

    assert [v["version"] for v in versions] == [1, 2]
    assert [v["code"] for v in versions] == ["wf = 1", "wf = 2"]


def test_a_session_whose_title_was_never_written_falls_back_to_the_prompt(
    ai_storage,
):
    # Chats saved before titles existed still have to list as something.
    path = ai_storage / "conversations" / "old format.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "an old question"}]}),
        encoding="utf-8",
    )

    (entry,) = wa.conversation_entries()

    assert entry["title"] == "an old question"


def test_one_unreadable_file_does_not_take_the_whole_history_with_it(ai_storage):
    wa.save_conversation("a good one", chat("wf = 1"))
    (ai_storage / "conversations" / "broken.json").write_text("{{{", encoding="utf-8")

    assert [e["name"] for e in wa.conversation_entries()] == ["a good one"]


def test_re_saving_a_chat_keeps_the_age_it_started_at(ai_storage):
    wa.save_conversation("ongoing", chat(), title="first")
    created = wa.load_conversation("ongoing")["created"]

    wa.save_conversation("ongoing", chat("wf = 1"), title="first")

    # When the session started is what orders the history; when it was last
    # appended to is a different question and has its own field.
    assert wa.load_conversation("ongoing")["created"] == created


def test_deleting_a_chat_takes_its_working_directory_with_it(ai_storage):
    session = ai_storage / "sessions" / "20261007-120000"
    session.mkdir(parents=True)
    (session / "NODE_INDEX.md").write_text("…", encoding="utf-8")
    wa.save_conversation("done with", chat("wf = 1"), session_dir=str(session))

    removed = wa.delete_conversation("done with")

    assert wa.conversation_entries() == []
    assert not session.exists()
    assert removed["session_dir"] == str(session)


def test_a_session_directory_outside_the_storage_is_left_alone(ai_storage, tmp_path):
    # The path comes out of a JSON file a user could have edited by hand; the
    # delete button must not become rm -rf on whatever it names.
    elsewhere = tmp_path / "not_a_session"
    elsewhere.mkdir()
    wa.save_conversation("tampered", chat(), session_dir=str(elsewhere))

    removed = wa.delete_conversation("tampered")

    assert elsewhere.exists()
    assert removed["session_dir"] == ""


def test_deleting_a_chat_that_is_already_gone_says_so(ai_storage):
    with pytest.raises(FileNotFoundError):
        wa.delete_conversation("never existed")


def test_an_autosave_name_carries_the_time_and_the_question(ai_storage):
    name = wa.auto_conversation_name("bulk energy of aluminium please")

    # The stamp matches the scratch directories', so a chat and the run behind
    # it sit next to each other in a directory listing.
    assert re.match(r"^\d{8}-\d{6} bulk energy of aluminium please$", name)


def test_an_autosave_name_for_a_chat_with_no_prompt_is_still_usable(ai_storage):
    assert re.match(r"^\d{8}-\d{6}$", wa.auto_conversation_name(""))


def test_the_workflows_of_one_chat_can_be_fetched_by_name(ai_storage):
    wa.save_conversation("two versions", chat("wf = 1", "wf = 2"))

    assert [v["version"] for v in wa.conversation_workflows("two versions")] == [1, 2]


def test_a_workflow_only_the_workdir_has_still_counts(ai_storage):
    # On the Claude Code path the agent writes workflow.py itself rather than
    # calling a graph tool, so for a chat recorded before the listing was
    # echoed into the transcript this file is the only copy there is.
    session = ai_storage / "sessions" / "20261007-111020"
    session.mkdir(parents=True)
    (session / "workflow.py").write_text("wf = 1\n", encoding="utf-8")
    wa.save_conversation("claude built it", chat(), session_dir=str(session))

    (entry,) = wa.conversation_entries()

    assert entry["workflows"] == 1
    assert wa.conversation_workflows("claude built it")[0]["code"] == "wf = 1\n"


def test_the_transcript_wins_over_the_workdir_when_it_has_the_listings(ai_storage):
    session = ai_storage / "sessions" / "20261007-111020"
    session.mkdir(parents=True)
    (session / "workflow.py").write_text("the last one\n", encoding="utf-8")
    wa.save_conversation(
        "every version", chat("wf = 1", "wf = 2"), session_dir=str(session)
    )

    # The transcript holds the whole version history; the file only ever holds
    # the final attempt, so it is a fallback and not a supplement.
    assert len(wa.conversation_workflows("every version")) == 2


def test_an_empty_workflow_file_is_not_a_workflow(ai_storage):
    session = ai_storage / "sessions" / "20261007-111020"
    session.mkdir(parents=True)
    (session / "workflow.py").write_text("   \n", encoding="utf-8")
    wa.save_conversation("nothing came of it", chat(), session_dir=str(session))

    assert wa.conversation_entries()[0]["workflows"] == 0


def test_a_chat_whose_workdir_is_gone_is_not_an_error(ai_storage):
    wa.save_conversation(
        "swept up", chat(), session_dir=str(ai_storage / "sessions" / "deleted")
    )

    assert wa.conversation_entries()[0]["workflows"] == 0


# --------------------------------------------------------------------------- #
#  A whole session on a host without Jupyter                                   #
# --------------------------------------------------------------------------- #


def _session_on_a_plain_host(tmp_path, **config):
    from aiflow.ai import AssistantSession, WorkflowHost

    said = Recorder()
    host = WorkflowHost(workflow_dir=tmp_path, emit=said)
    config = AssistantConfig(verify="constructs", **config)
    return host, AssistantSession(host, config), said


def test_a_session_builds_its_workflow_on_any_host(tmp_path, monkeypatch):
    """``AssistantSession`` needs nothing of its host beyond ``AssistantHost``:
    on a ``WorkflowHost``, which has nothing else, the workflow still lands."""
    monkeypatch.setattr(
        wa, "make_backend", lambda *a, **k: ScriptedBackend(fixture("good.py"))
    )
    host, session, said = _session_on_a_plain_host(
        tmp_path, backend="openai", use_tools=False
    )

    attributes = set(vars(host))

    result = session.run("a grid and its sum")

    assert result.stage == "complete", said.text()
    # The session keeps its state to itself; nothing is written onto the host.
    assert set(vars(host)) == attributes
    assert session.ctx.host is host
    assert session.session_dir.is_dir()
    assert sorted(host.graph.nodes) == ["grid", "total"]
    assert not any(extra.get("status") == "error" for _, _, extra in said.messages)


def test_a_claude_code_session_serves_the_host_s_tools_while_it_runs(
    tmp_path, monkeypatch
):
    from aiflow.ai import claude_cli
    from aiflow.ai.claude_cli import ClaudeRun
    from aiflow.ai.tool_bridge import call_over_bridge

    seen = {}

    def run_claude_code(prompt, workdir, **kwargs):
        env = kwargs["env"]
        seen["env"] = env
        # The agent reaches the host's graph through the bridge …
        seen["during"] = call_over_bridge(
            "list_nodes",
            {},
            address=env["AIFLOW_TOOL_SOCKET"],
            token=env["AIFLOW_TOOL_TOKEN"],
        )
        (pathlib.Path(workdir) / "workflow.py").write_text(fixture("good.py"))
        return ClaudeRun(text="Done.", session_id="s-1")

    monkeypatch.setattr(claude_cli, "run_claude_code", run_claude_code)
    host, session, said = _session_on_a_plain_host(tmp_path, backend="claude_code")
    host.add_node("aiflow.core.stdlib.utilities.Range", "before")
    attributes = set(vars(host))

    result = session.run("a grid and its sum")

    assert result.stage == "complete", said.text()
    assert set(vars(host)) == attributes
    assert "before" in seen["during"]
    # … and not once the run is over.
    after = call_over_bridge(
        "list_nodes",
        {},
        address=seen["env"]["AIFLOW_TOOL_SOCKET"],
        token=seen["env"]["AIFLOW_TOOL_TOKEN"],
        connect_timeout=1,
    )
    assert after.startswith("Error: the aiflow canvas is not reachable"), after
