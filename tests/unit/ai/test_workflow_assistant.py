"""The workflow assistant behind the GUI's AI panel: ``AssistantSession``.

Every run here goes through a scripted harness (``fixtures/fake_harness.py``),
registered by replacing the harness lookup, so what is under test is the
session — which harness, prompts, policy and tools it runs the loop with, and
what it puts on the canvas — and never a model's output.  The loop itself is
tested in ``test_loop.py``.  The validation ladder is real: the fixtures are
genuinely broken or genuinely working workflow modules.
"""

import contextvars
import json
import pathlib
import re
import threading

import pytest

from aiflow.ai import AssistantSession, WorkflowHost
from aiflow.ai import settings as ai_settings
from aiflow.ai import workflow_assistant as wa
from aiflow.ai.graph_tools import TOOL_SPECS, GraphToolContext
from aiflow.ai.loop import (
    GUIDES_DIR,
    WORKFLOW_GUIDE,
    library_prompt_values,
    load_prompt_set,
)
from aiflow.ai.node_index import NODE_INDEX_NAME
from aiflow.ai.settings import AssistantConfig
from aiflow.ai.validation import STAGE_HINTS
from aiflow.core import settings
from aiflow.discovery import DiscoveryConfig, NodeDiscovery, NodeLibrary
from fixtures.fake_harness import FakeHarness, FileOp, Script

#: Stands in for the kernel's contextvars, such as ipykernel's ``shell_parent``.
KERNEL = contextvars.ContextVar("kernel")

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def write(code: str, text: str = "ok") -> Script:
    """A turn that writes *code* to ``workflow.py``."""
    return Script(text=text, ops=(FileOp("write", "workflow.py", code),))


class ScriptedHarness(FakeHarness):
    """A fake harness whose sessions play *scripts*, one per turn, and which
    remembers the ``call_tool`` it was opened with."""

    def __init__(self, *scripts: Script):
        super().__init__()
        self.scripts = scripts
        self.call_tool = None

    def open(self, policy, settings, tools=(), call_tool=None, env=None):
        session = super().open(policy, settings, tools, call_tool, env)
        session.script(*self.scripts)
        self.call_tool = call_tool
        return session


@pytest.fixture
def install(monkeypatch, register_node_libraries):
    """``install(**harnesses)`` makes exactly *harnesses* the installed ones.

    No node library plugin is registered either, so a session composes from
    the libraries it is given or from nothing.
    """
    register_node_libraries()

    def install(**harnesses):
        monkeypatch.setattr(
            "aiflow.ai.harness.available_harnesses", lambda: dict(harnesses)
        )

    install()
    return install


class Recorder:
    """Collects ``emit`` calls the way the chat panel would render them."""

    def __init__(self):
        self.messages: list[tuple[str, str, dict]] = []

    def __call__(self, role, content, **extra):
        self.messages.append((role, content, extra))

    def text(self) -> str:
        return "\n".join(c for _, c, _ in self.messages)


def session_on(host_dir, harness, install, discovery=None, **config):
    """An ``AssistantSession`` on a ``WorkflowHost``, configured to run on
    *harness*, reading the libraries of *discovery* (default: none).  A second
    harness is installed, and listed first, so a session that took any
    installed harness instead would take the wrong one."""
    install(decoy=FakeHarness(), fake=harness)
    said = Recorder()
    host = WorkflowHost(workflow_dir=host_dir, emit=said)
    config = AssistantConfig(**{"harness": "fake", "verify": "constructs", **config})
    return host, AssistantSession(host, config, discovery), said


def toy_discovery():
    """Discovery of the toy library (the ``toy_library`` fixture) alone."""
    return NodeDiscovery(DiscoveryConfig(libraries=("toy_nodes",)))


# --------------------------------------------------------------------------- #
#  A run: the configured harness, the assistant's prompts, the shared loop     #
# --------------------------------------------------------------------------- #


def test_a_session_runs_the_loop_on_the_configured_harness_and_fills_the_canvas(
    tmp_path, install, toy_library
):
    harness = ScriptedHarness(
        write(fixture("bad_syntax.py")), write(fixture("good.py"))
    )
    host, session, said = session_on(
        tmp_path, harness, install, toy_discovery(), model="m-1"
    )
    attributes = set(vars(host))

    result = session.run("a grid and its sum")

    assert result.stage == "complete", said.text()
    assert result.repair_cycles == 1 and result.applied
    assert sorted(host.graph.nodes) == ["grid", "total"]
    # The session keeps its state to itself; nothing is written onto the host.
    assert set(vars(host)) == attributes
    # One session, with the configured model and limits, working in the run's
    # directory.
    (agent,) = harness.sessions
    assert agent.closed
    assert agent.policy.workspace == session.session_dir
    assert (agent.settings.model, agent.settings.timeout_s) == (
        "m-1",
        session.config.agent_timeout_s,
    )
    assert agent.settings.budget_usd == session.config.max_budget_usd
    # The assistant's own prompts, for the discovered library.
    values = {
        **library_prompt_values([NodeLibrary("toy_nodes", toy_library, "configured")]),
        "timeout": str(session.config.exec_timeout_s),
    }
    prompts = load_prompt_set("assistant")
    assert agent.prompts[0] == prompts.render(
        "generate", task="a grid and its sum", **values
    )
    # The repair turn names the failed tier; only the error text is the
    # validator's own.
    head, tail = prompts.render(
        "repair",
        stage="syntax",
        stage_hint=STAGE_HINTS["syntax"],
        error="\0",
        **values,
    ).split("\0")
    assert agent.prompts[1].startswith(head) and agent.prompts[1].endswith(tail)


def test_edit_mode_starts_from_the_code_of_the_canvas(tmp_path, install):
    harness = ScriptedHarness(write(fixture("good.py")))
    host, session, said = session_on(tmp_path, harness, install, mode="edit")
    host.add_node("aiflow.core.stdlib.utilities.Range", "mine")
    canvas_code = GraphToolContext(host).call("get_workflow_code", {})

    result = session.run("add a sum")

    assert result.stage == "complete", said.text()
    (agent,) = harness.sessions
    values = {**library_prompt_values([]), "timeout": str(300)}
    assert agent.prompts[0] == load_prompt_set("assistant").render(
        "edit", task="add a sum", code=canvas_code, **values
    )


def test_edit_mode_on_an_empty_canvas_writes_a_new_workflow(tmp_path, install):
    harness = ScriptedHarness()  # writes nothing; only the prompt matters
    _, session, said = session_on(tmp_path, harness, install, mode="edit")

    session.run("a grid")

    (agent,) = harness.sessions
    assert "nothing to edit" in said.text()
    assert agent.prompts[0].startswith(
        load_prompt_set("assistant").templates["generate"][:40]
    )


@pytest.mark.parametrize("use_tools", [True, False])
def test_the_graph_tools_are_offered_only_when_enabled_and_act_on_the_host(
    tmp_path, install, use_tools
):
    harness = ScriptedHarness()
    host, session, _ = session_on(tmp_path, harness, install, use_tools=use_tools)
    host.add_node("aiflow.core.stdlib.utilities.Range", "before")

    session.run("x")

    (agent,) = harness.sessions
    if use_tools:
        assert agent.tools == TOOL_SPECS
        assert "before" in harness.call_tool("list_nodes", {})
    else:
        assert agent.tools == ()
        assert harness.call_tool is None


def test_a_graph_tool_runs_in_the_context_of_the_run_whatever_thread_calls_it(
    tmp_path, install
):
    """A harness calls tools from threads of its own, which start with an empty
    context; the kernel keeps what a widget update needs in contextvars."""
    seen = []

    class Canvas:
        graph = None
        canvas_written = False

        def call(self, name, args=None):
            seen.append(KERNEL.get("lost"))
            return "ok"

    harness = ScriptedHarness()
    _, session, _ = session_on(tmp_path, harness, install)
    session.ctx = Canvas()
    KERNEL.set("the run's")
    session.run("x")

    caller = threading.Thread(target=harness.call_tool, args=("list_nodes", {}))
    caller.start()
    caller.join()

    assert seen == ["the run's"]


def test_the_agent_reads_every_library_and_the_guides_and_writes_only_its_workspace(
    tmp_path, install, toy_library, monkeypatch
):
    other = tmp_path / "more" / "more_nodes"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(other.parent))
    discovery = NodeDiscovery(DiscoveryConfig(libraries=("toy_nodes", "more_nodes")))
    harness = ScriptedHarness()
    _, session, _ = session_on(tmp_path / "workflows", harness, install, discovery)

    session.run("x")

    policy = harness.sessions[0].policy
    index = session.session_dir / NODE_INDEX_NAME
    assert "Bulk(" in index.read_text()
    assert policy.readable == (toy_library, other, GUIDES_DIR), "and no other guide"
    for readable in (toy_library / "structure.py", other, WORKFLOW_GUIDE, index):
        assert policy.check("read", readable) == "", readable
    for refused in (toy_library / "structure.py", other, WORKFLOW_GUIDE):
        assert policy.check("write", refused) != "", refused
    assert policy.check("read", tmp_path / "elsewhere.txt") != ""
    assert policy.check("write", "workflow.py") == ""


def test_a_harness_that_cannot_run_is_reported_not_raised(tmp_path, install):
    host, session, said = session_on(tmp_path, ScriptedHarness(), install)
    decoy = FakeHarness()
    install(decoy=decoy)  # the configured harness is gone; another is not it

    result = session.run("x")

    assert decoy.sessions == []
    assert result.stage == "error"
    assert "The assistant failed" in said.text()
    assert "fake" in result.error


# --------------------------------------------------------------------------- #
#  Delivery: the canvas is the last rung of the ladder                         #
# --------------------------------------------------------------------------- #


class PickyCanvas:
    """A canvas that turns down code with a ``from __future__`` import, and
    stores and reads back all but code using *unstorable*.

    Standing in for the real canvas, which has its own importer, and for the
    real round trip, where the file is written from the graph: whatever the
    source leaned on but the graph does not carry is gone by the time it is
    read back.
    """

    canvas_written = False
    graph = None

    def __init__(self, unstorable: str = ""):
        self.unstorable = unstorable
        self.code = ""
        self.refusals = 0
        self.roundtrips = 0

    def call(self, name, args=None):
        assert name == "apply_workflow_code"
        if "from __future__" in args["code"]:
            self.refusals += 1
            return (
                "Error: the code could not be turned into a graph. Check "
                "the Log panel; the canvas is unchanged."
            )
        self.code = args["code"]
        return "Applied. The canvas now holds 2 nodes and 1 connections."

    def roundtrip_canvas(self):
        self.roundtrips += 1
        if self.unstorable and self.unstorable in self.code:
            return f"NameError: name '{self.unstorable}' is not defined"
        return ""


def run_on(canvas, tmp_path, install, *scripts):
    harness = ScriptedHarness(*scripts)
    _, session, said = session_on(tmp_path, harness, install, use_tools=False)
    session.ctx = canvas
    return session.run("x"), harness.sessions[0], said


def test_a_canvas_that_turns_the_workflow_down_gets_a_repair_turn(tmp_path, install):
    """Code that validated as a file can still be rejected by the canvas, and
    that has to reach the model, which is the only thing that can fix it."""
    canvas = PickyCanvas()
    rejected = "from __future__ import annotations\n" + fixture("good.py")

    result, agent, said = run_on(
        canvas, tmp_path, install, write(rejected), write(fixture("good.py"))
    )

    assert (canvas.refusals, result.repair_cycles) == (1, 1)
    assert result.stage == "complete" and result.applied
    assert "could not be turned into a graph" in agent.prompts[1]
    assert "failed at apply" in said.text()


def test_a_workflow_that_does_not_survive_being_stored_gets_a_repair_turn(
    tmp_path, install
):
    """The user meets the workflow again through the stored file; a workflow
    that only works before it has been saved is not finished."""
    canvas = PickyCanvas(unstorable="CONSTANT")

    result, agent, said = run_on(
        canvas,
        tmp_path,
        install,
        write("CONSTANT = 1\n" + fixture("good.py")),
        write(fixture("good.py")),
    )

    assert (canvas.roundtrips, result.repair_cycles) == (2, 1)
    assert result.stage == "complete"
    assert "is not defined" in agent.prompts[1]
    assert "failed at reload" in said.text()
    assert "Stored and read back" in said.text()


@pytest.mark.parametrize("answer", ["decline", "stop"])
def test_an_apply_the_user_did_not_approve_is_not_reported_as_applied(
    tmp_path, install, answer
):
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

    result, agent, _ = run_on(canvas, tmp_path, install, write(fixture("good.py")))

    assert result.stage == "complete"
    assert not result.applied
    assert len(agent.prompts) == 1  # a refusal by the user is not repaired
    assert host.graph is mine
    assert list(host.graph.nodes) == ["mine"]


@pytest.mark.parametrize(
    "written, fate",
    [
        (True, "The canvas holds what the assistant put there."),
        (False, "The canvas was left untouched."),
    ],
)
def test_a_run_that_gives_up_says_what_became_of_the_canvas(
    tmp_path, install, written, fate
):
    canvas = PickyCanvas()
    canvas.canvas_written = written  # as when a graph tool has filled it

    result, _, said = run_on(canvas, tmp_path, install, Script(text="no file"))

    assert result.stage != "complete"
    assert fate in said.text()


# --------------------------------------------------------------------------- #
#  Configuration                                                               #
# --------------------------------------------------------------------------- #


def test_config_rejects_an_unknown_mode_or_verify_level():
    for bad in ({"mode": "improvise"}, {"verify": "vibes"}):
        with pytest.raises(ValueError):
            AssistantConfig(**bad)


@pytest.mark.parametrize(
    "stored, harness, model",
    [
        pytest.param({"harness": "fake", "model": "m"}, "fake", "m", id="known"),
        pytest.param({"harness": "telepathy", "model": "m"}, "claude", "sonnet", id="unknown"),
        pytest.param({"backend": "claude_code", "model": "opus"}, "claude", "opus", id="old-claude_code"),
        pytest.param({"backend": "openai", "model": "openai-gpt-oss-120b"}, "claude", "sonnet", id="old-openai"),
        pytest.param({"harness": "claude", "model": "m"}, "claude", "m", id="default-not-installed"),
        pytest.param({"model": "m"}, "claude", "m", id="no-harness"),
        pytest.param({"harness": ["claude"], "model": "m"}, "claude", "m", id="not-a-name"),
        pytest.param({}, "claude", "sonnet", id="empty"),
    ],
)  # fmt: skip
def test_settings_naming_a_harness_that_is_not_installed_load_with_the_default(
    install, stored, harness, model
):
    """Settings files outlive the code that wrote them: an engine that is not
    installed, or one from before the harnesses, falls back to the default,
    and a model chosen for another engine does not come along (``claude_code``
    is what the ``claude`` harness was called before)."""
    install(fake=FakeHarness())

    config = AssistantConfig.from_dict({**stored, "mode": "edit"})

    assert (config.harness, config.model) == (harness, model)
    assert config.mode == "edit"  # the rest of the settings is kept


def test_config_from_dict_drops_unknown_keys_and_repairs_bad_values(install):
    config = AssistantConfig.from_dict(
        {"verify": "vibes", "max_repairs": 5, "colour": "blue"}
    )

    assert config.verify == "executes"  # invalid → default
    assert config.max_repairs == 5  # kept
    assert not hasattr(config, "colour")  # dropped


def test_config_round_trips_through_a_dict(install):
    install(fake=FakeHarness())
    config = AssistantConfig(
        harness="fake", model="m", mode="edit", verify="constructs"
    )

    assert AssistantConfig.from_dict(config.to_dict()) == config


def test_a_negative_repair_budget_is_clamped():
    assert AssistantConfig(max_repairs=-3).max_repairs == 0


def test_config_falls_back_to_defaults_when_there_is_no_settings_file(install):
    assert ai_settings.load_config() == AssistantConfig()
    assert ai_settings.get_api_base() == ai_settings.DEFAULT_API_BASE


def test_config_and_endpoint_are_saved_and_read_back_without_losing_each_other(
    install,
):
    """Both live in the ``ai`` section; saving one must keep the other."""
    install(fake=FakeHarness())
    config = AssistantConfig(harness="fake", model="m", mode="edit", max_repairs=1)
    url = "https://llm.example.org/v1"

    ai_settings.save_config(config)
    ai_settings.set_api_base(url)
    assert (ai_settings.load_config(), ai_settings.get_api_base()) == (config, url)

    changed = AssistantConfig(harness="fake", model="other")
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
#  Models                                                                      #
# --------------------------------------------------------------------------- #


def test_the_models_offered_are_the_harness_s_own(install):
    install(fake=FakeHarness())

    assert wa.available_models("fake") == ["fake-model"]


@pytest.mark.parametrize(
    "model, status, effective",
    [
        pytest.param("fake-model", "ok", "fake-model", id="listed"),
        pytest.param("fake-model-2026", "unchecked", "fake-model-2026", id="unlisted"),
        pytest.param("", "replaced", "fake-model", id="empty"),
    ],
)
def test_the_model_check_says_what_will_be_sent_and_how_sure_it_is(
    install, model, status, effective
):
    install(fake=FakeHarness())

    verdict = wa.check_model(AssistantConfig(harness="fake", model=model))

    assert (verdict["status"], verdict["effective"]) == (status, effective)
    # It says what it was reached for, so the panel can spot a stale answer.
    assert (verdict["harness"], verdict["model"]) == ("fake", model)


def test_a_harness_that_is_not_installed_fails_the_model_check(install):
    verdict = wa.check_model(AssistantConfig(harness="fake", model="m"))

    assert verdict["status"] == "invalid"
    assert "fake" in verdict["message"]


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


@pytest.mark.parametrize(
    "target",
    [
        "elsewhere",  # outside the storage
        "sessions_root",  # the root itself would take every other session along
        "sessions_root/other/..",  # resolves to the root
        "inside_a_session",  # below a session, not a session
    ],
)
def test_only_a_session_directory_is_ever_deleted(ai_storage, tmp_path, target):
    # The path comes out of a JSON file a user could have edited by hand; the
    # delete button must not become rm -rf on whatever it names.
    root = ai_storage / "sessions"
    (root / "other").mkdir(parents=True)
    (root / "mine" / "sub").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    named = {
        "elsewhere": tmp_path / "elsewhere",
        "sessions_root": root,
        "sessions_root/other/..": root / "other" / "..",
        "inside_a_session": root / "mine" / "sub",
    }[target]
    wa.save_conversation("tampered", chat(), session_dir=str(named))

    removed = wa.delete_conversation("tampered")

    assert (root / "other").exists() and (root / "mine" / "sub").exists()
    assert (tmp_path / "elsewhere").exists()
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
