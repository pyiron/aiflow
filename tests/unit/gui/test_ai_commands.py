"""The widget commands behind the AI chat panel.

These cover the boundary between the GUI and the assistant: that a request runs
off the kernel's main thread, that Stop reaches it, that a destructive tool's
confirmation makes it into the chat and back, and that the settings the control
bar sends are the ones the run uses.  The assistant itself is stubbed — its loop
is tested in ``tests/unit/ai/test_workflow_assistant.py``.
"""

import json
import pathlib
import threading
import time

import pytest

from aiflow.ai import settings as ai_settings
from aiflow.ai import workflow_assistant as wa
from aiflow.ai.settings import AssistantConfig
from aiflow.ai.workflow_assistant import AssistantResult
from fixtures.openai_endpoint import openai_endpoint


@pytest.fixture
def ai_storage(tmp_path, monkeypatch):
    """Somewhere throwaway for saved chats to live.

    Pulled in by the ``widget`` fixture rather than requested test by test: a
    chat is written to disk whenever a run finishes or the panel is cleared, so
    a test that forgot to redirect this would leave its fixtures lying around
    in the user's real ``AI_STORAGE``.
    """
    storage = tmp_path / "storage"
    monkeypatch.setattr(wa, "_ai_storage", lambda: storage)
    return storage


@pytest.fixture
def widget(tmp_path, monkeypatch, ai_storage, toy_library):
    """A widget whose assistant settings live in a throwaway config file.

    Its node library is the toy one (``tests/unit/fixtures/toy_nodes``).
    """
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    created = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(toy_library),
        flow_widget=ReactFlowWidget(),
    )
    yield created

    # A request runs on a background thread and writes the chat to disk as the
    # last thing it does.  A test that has made its assertions and returned may
    # still have that thread in flight; tearing down here would put the real
    # AI_STORAGE back underneath it, and the test's fixtures would land in the
    # user's own history.  So the fixture waits for it.
    thread = getattr(created, "_ai_thread", None)
    if thread is not None and thread.is_alive():
        if created._ai_cancel is not None:
            created._ai_cancel.set()
        thread.join(timeout=30)


def messages(widget) -> list[dict]:
    return json.loads(widget.flow_widget.ai_data or "[]")


def ai_state(widget) -> dict:
    return json.loads(widget.flow_widget.ai_state or "{}")


def wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------- #
#  Running a request                                                           #
# --------------------------------------------------------------------------- #


def test_a_request_runs_off_the_main_thread_and_reports_when_it_is_done(
    widget, monkeypatch
):
    ran_on = {}
    release = threading.Event()

    def fake(session, prompt, cancel=None):
        ran_on["thread"] = threading.current_thread().name
        ran_on["prompt"] = prompt
        release.wait(5)
        return AssistantResult(stage="complete")

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "build me a workflow"}))

    # The command returned while the work is still going.
    assert wait_for(lambda: "thread" in ran_on)
    assert ai_state(widget)["running"] is True
    assert ran_on["thread"] != threading.current_thread().name
    assert ran_on["prompt"] == "build me a workflow"

    release.set()
    assert wait_for(lambda: ai_state(widget).get("running") is False)


def test_the_prompt_is_echoed_into_the_chat_immediately(widget, monkeypatch):
    monkeypatch.setattr(
        wa.AssistantSession, "run", lambda *a, **k: AssistantResult(stage="complete")
    )

    widget.dispatch_command("ai_request", json.dumps({"prompt": "hello"}))

    assert messages(widget)[0]["role"] == "user"
    assert messages(widget)[0]["content"] == "hello"


def test_a_second_request_while_one_is_running_is_refused(widget, monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def fake(session, prompt, cancel=None):
        started.set()
        release.wait(5)
        return AssistantResult()

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "first"}))
    assert started.wait(5)
    widget.dispatch_command("ai_request", json.dumps({"prompt": "second"}))

    assert any("still working" in m["content"] for m in messages(widget))
    assert not any(m["content"] == "second" for m in messages(widget))
    release.set()


def test_an_empty_request_is_ignored(widget, monkeypatch):
    called = []
    monkeypatch.setattr(wa.AssistantSession, "run", lambda *a, **k: called.append(1))

    widget.dispatch_command("ai_request", json.dumps({"prompt": "   "}))

    assert called == []
    assert messages(widget) == []


def test_a_bare_string_payload_is_treated_as_the_prompt(widget, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        wa.AssistantSession,
        "run",
        lambda s, p, x=None: seen.setdefault("prompt", p) or AssistantResult(),
    )

    widget.dispatch_command("ai_request", "just some text")

    assert wait_for(lambda: seen.get("prompt") == "just some text")


def test_a_failing_assistant_is_reported_in_the_chat_not_raised(widget, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no API key")

    monkeypatch.setattr(wa.AssistantSession, "run", boom)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))

    assert wait_for(lambda: any("no API key" in m["content"] for m in messages(widget)))
    assert wait_for(lambda: ai_state(widget).get("running") is False)


# --------------------------------------------------------------------------- #
#  Settings                                                                    #
# --------------------------------------------------------------------------- #


def test_the_options_sent_with_the_request_become_the_config_it_runs_with(
    widget, monkeypatch
):
    seen = {}
    monkeypatch.setattr(
        wa.AssistantSession,
        "run",
        lambda s, p, x=None: seen.setdefault("config", s.config) or AssistantResult(),
    )
    # "edit" only survives over something to edit — see the canvas tests below.
    widget.add_node("toy_nodes.structure.Bulk", "cu")

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "x",
                "backend": "openai",
                "mode": "edit",
                "verify": "constructs",
                "max_repairs": 1,
            }
        ),
    )

    assert wait_for(lambda: "config" in seen)
    config = seen["config"]
    assert (config.backend, config.mode, config.verify, config.max_repairs) == (
        "openai",
        "edit",
        "constructs",
        1,
    )


def test_the_options_are_remembered_for_the_next_request(widget, monkeypatch):
    monkeypatch.setattr(wa.AssistantSession, "run", lambda *a, **k: AssistantResult())

    widget.dispatch_command(
        "ai_request", json.dumps({"prompt": "x", "verify": "constructs"})
    )
    assert wait_for(lambda: ai_state(widget).get("running") is False)

    assert ai_settings.load_config().verify == "constructs"


def test_ai_get_config_publishes_the_saved_settings(widget):
    ai_settings.save_config(AssistantConfig(backend="openai", max_repairs=2))

    widget.dispatch_command("ai_get_config", "")

    state = ai_state(widget)
    assert state["config"]["backend"] == "openai"
    assert state["config"]["max_repairs"] == 2
    assert state["running"] is False


def test_ai_set_config_saves_without_starting_a_run(widget):
    widget.dispatch_command("ai_set_config", json.dumps({"model": "opus"}))

    assert ai_settings.load_config().model == "opus"
    assert messages(widget) == []


def test_an_unreadable_config_payload_is_logged_not_raised(widget):
    widget.dispatch_command("ai_set_config", "{oops")

    assert ai_settings.load_config() == AssistantConfig()


# --------------------------------------------------------------------------- #
#  The Task setting follows the canvas                                         #
# --------------------------------------------------------------------------- #


def test_an_empty_canvas_opens_the_panel_on_new_workflow(widget):
    """There is nothing to edit, so offering "Edit current" is just a dead end."""
    ai_settings.save_config(AssistantConfig(mode="edit"))

    widget.dispatch_command("ai_get_config", "")

    assert ai_state(widget)["config"]["mode"] == "create"
    assert ai_settings.load_config().mode == "create"  # and it stays that way


def test_a_canvas_with_work_on_it_leaves_the_task_setting_alone(widget):
    """ "New workflow" over an existing canvas is a real choice, not a mistake."""
    ai_settings.save_config(AssistantConfig(mode="create"))
    widget.add_node("toy_nodes.structure.Bulk", "cu")

    widget.dispatch_command("ai_get_config", "")

    assert ai_state(widget)["config"]["mode"] == "create"


def test_a_request_on_an_empty_canvas_runs_as_a_new_workflow(widget, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        wa.AssistantSession,
        "run",
        lambda s, p, x=None: seen.setdefault("config", s.config) or AssistantResult(),
    )

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x", "mode": "edit"}))

    assert wait_for(lambda: "config" in seen)
    assert seen["config"].mode == "create"


def test_once_a_workflow_has_been_built_the_next_request_edits_it(widget, monkeypatch):
    def fake(session, prompt, cancel=None):
        session.host.add_node("toy_nodes.structure.Bulk", "al")
        return AssistantResult(stage="complete")

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x", "mode": "create"}))

    assert wait_for(lambda: ai_state(widget).get("running") is False)
    assert ai_state(widget)["config"]["mode"] == "edit"
    assert ai_settings.load_config().mode == "edit"


def test_a_run_that_built_nothing_stays_on_new_workflow(widget, monkeypatch):
    monkeypatch.setattr(
        wa.AssistantSession,
        "run",
        lambda *a, **k: AssistantResult(stage="executes_fail"),
    )

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x", "mode": "create"}))

    assert wait_for(lambda: ai_state(widget).get("running") is False)
    assert ai_state(widget)["config"]["mode"] == "create"


# --------------------------------------------------------------------------- #
#  The model combo box                                                         #
# --------------------------------------------------------------------------- #


def test_the_panel_opens_knowing_which_models_each_engine_offers(widget):
    widget.dispatch_command("ai_get_config", "")

    models = ai_state(widget)["models"]
    assert "sonnet" in models["claude_code"]
    assert models["openai"]  # at least the default


def test_listing_models_asks_the_engine_and_publishes_what_it_says(widget, monkeypatch):
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr("openai.OpenAI", openai_endpoint(["qwen3-32b"]))

    widget.dispatch_command("ai_list_models", json.dumps({"backend": "openai"}))

    assert wait_for(
        lambda: ai_state(widget).get("models", {}).get("openai") == ["qwen3-32b"]
    )


def test_a_model_lookup_that_fails_says_so_in_the_chat(widget, monkeypatch):
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr(
        "openai.OpenAI", openai_endpoint(error=RuntimeError("no api key"))
    )

    widget.dispatch_command("ai_list_models", json.dumps({"backend": "openai"}))

    # The state push is the last thing the thread does, so waiting on it means
    # the chat message that came before it has certainly landed too.
    assert wait_for(lambda: "models" in ai_state(widget))
    assert any("no api key" in m["content"] for m in messages(widget))
    # The engine that was not asked still answers from what it knows.
    assert "sonnet" in ai_state(widget)["models"]["claude_code"]


def test_an_unreadable_model_request_is_logged_not_raised(widget):
    widget.dispatch_command("ai_list_models", "{oops")

    assert messages(widget) == []


def test_choosing_a_model_gets_a_verdict_on_it_straight_back(widget):
    widget.dispatch_command("ai_set_config", json.dumps({"model": "opus"}))

    check = ai_state(widget)["model_check"]
    assert check["status"] == "ok"
    assert check["model"] == "opus"


def test_a_model_the_engine_will_swap_out_is_flagged_as_it_is_set(widget):
    widget.dispatch_command(
        "ai_set_config", json.dumps({"backend": "claude_code", "model": "gpt-4o"})
    )

    check = ai_state(widget)["model_check"]
    assert check["status"] == "replaced"
    assert check["effective"] == "sonnet"


def test_fetching_the_list_rechecks_the_model_against_it(widget, monkeypatch):
    """An authoritative list turns "cannot be checked" into a real answer."""
    monkeypatch.setattr(wa, "_openai_models", ())
    monkeypatch.setattr("openai.OpenAI", openai_endpoint(["qwen3-32b"]))
    widget.dispatch_command(
        "ai_set_config", json.dumps({"backend": "openai", "model": "gpt-4o-mini"})
    )
    assert ai_state(widget)["model_check"]["status"] == "unchecked"

    widget.dispatch_command("ai_list_models", json.dumps({"backend": "openai"}))

    assert wait_for(lambda: ai_state(widget)["model_check"]["status"] == "invalid")


# --------------------------------------------------------------------------- #
#  Stopping                                                                    #
# --------------------------------------------------------------------------- #


def test_stop_sets_the_cancel_event_the_assistant_watches(widget, monkeypatch):
    seen = {}
    stopped = threading.Event()

    def fake(session, prompt, cancel=None):
        seen["cancel"] = cancel
        cancel.wait(5)
        stopped.set()
        return AssistantResult(cancelled=True)

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))
    assert wait_for(lambda: "cancel" in seen)
    widget.dispatch_command("ai_stop", "")

    assert stopped.wait(5)
    assert wait_for(lambda: ai_state(widget).get("running") is False)


def test_stop_with_nothing_running_just_clears_the_state(widget):
    widget.dispatch_command("ai_stop", "")

    assert ai_state(widget)["running"] is False


def test_stop_releases_a_tool_waiting_for_confirmation(widget, monkeypatch):
    """A confirmation waits for an answer, so Stop has to be one."""

    outcome = {}

    def fake(session, prompt, cancel=None):
        ctx = session.ctx
        ctx.call("add_node", {"node_path": "toy_nodes.structure.Bulk", "label": "al"})
        outcome["result"] = ctx.call("clear_workflow", {})
        return AssistantResult()

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))
    assert wait_for(lambda: any(m["role"] == "confirm" for m in messages(widget)))

    widget.dispatch_command("ai_stop", "")

    assert wait_for(lambda: "result" in outcome)
    assert "the run was stopped" in outcome["result"]
    assert "al" in widget.graph.nodes
    # The question is closed in the chat too, so its buttons stop being live.
    assert wait_for(
        lambda: (
            [m["status"] for m in messages(widget) if m["role"] == "confirm"]
            == ["stopped"]
        )
    )


@pytest.mark.parametrize(
    "command, payload",
    [
        ("clearAI", ""),
        ("ai_new_conversation", ""),
        ("ai_load_conversation", "older"),
    ],
)
def test_stop_still_releases_a_tool_after_the_chat_changed(
    widget, monkeypatch, command, payload
):
    """Clearing, starting or opening a chat does not end the run, so Stop must
    still reach the question it is waiting on."""
    wa.save_conversation("older", [{"role": "user", "content": "before"}])
    outcome = {}

    def fake(session, prompt, cancel=None):
        outcome["session"] = session
        ctx = session.ctx
        ctx.call("add_node", {"node_path": "toy_nodes.structure.Bulk", "label": "al"})
        outcome["result"] = ctx.call("clear_workflow", {})
        return AssistantResult()

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))
    try:
        assert wait_for(lambda: any(m["role"] == "confirm" for m in messages(widget)))

        widget.dispatch_command(command, payload)
        widget.dispatch_command("ai_stop", "")

        assert wait_for(lambda: "result" in outcome, timeout=5)
        assert "the run was stopped" in outcome["result"]
        assert "al" in widget.graph.nodes
    finally:
        # A run Stop did not reach would wait for its answer forever.
        if "session" in outcome:
            outcome["session"].cancel_all()


def test_a_run_that_ends_releases_a_call_still_waiting_for_confirmation(
    widget, monkeypatch
):
    """The Claude Code agent's calls wait on threads of their own.

    When the agent dies (its time limit, a crash) the run ends, and a call it
    left waiting for the user must end with it rather than run on a late click.
    """

    outcome = {}

    def fake(session, prompt, cancel=None):
        ctx = session.ctx
        ctx.call("add_node", {"node_path": "toy_nodes.structure.Bulk", "label": "al"})

        def agent_call():
            outcome["result"] = ctx.call("clear_workflow", {})

        threading.Thread(target=agent_call, daemon=True).start()
        while not ctx.pending:
            time.sleep(0.01)
        return AssistantResult()  # the run is over; the call is still parked

    monkeypatch.setattr(wa.AssistantSession, "run", fake)

    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))

    assert wait_for(lambda: "result" in outcome)
    assert "the run was stopped" in outcome["result"]
    assert "al" in widget.graph.nodes
    assert wait_for(
        lambda: (
            [m["status"] for m in messages(widget) if m["role"] == "confirm"]
            == ["stopped"]
        )
    )


# --------------------------------------------------------------------------- #
#  Confirmation                                                                #
# --------------------------------------------------------------------------- #


def _confirming_widget(widget, monkeypatch, tool, args):
    """Start a run that immediately asks to run *tool*, and return its result box."""

    outcome = {}

    def fake(session, prompt, cancel=None):
        ctx = session.ctx
        outcome["result"] = ctx.call(tool, args)
        return AssistantResult()

    monkeypatch.setattr(wa.AssistantSession, "run", fake)
    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))
    return outcome


def test_a_destructive_tool_asks_in_the_chat_and_runs_once_approved(
    widget, monkeypatch
):
    widget.add_node("toy_nodes.structure.Bulk", "al")
    outcome = _confirming_widget(widget, monkeypatch, "delete_node", {"label": "al"})

    assert wait_for(lambda: any(m["role"] == "confirm" for m in messages(widget)))
    ask = next(m for m in messages(widget) if m["role"] == "confirm")
    assert ask["tool"] == "delete_node"
    assert json.loads(ask["toolArgs"]) == {"label": "al"}
    assert ask["status"] == "pending"
    assert "al" in widget.graph.nodes  # nothing happened yet

    widget.dispatch_command(
        "ai_confirm", json.dumps({"id": ask["pendingId"], "approve": True})
    )

    assert wait_for(lambda: "result" in outcome)
    assert "Deleted 'al'" in outcome["result"]
    assert "al" not in widget.graph.nodes
    # The chat message is marked, so the buttons stop being live.
    assert (
        next(m for m in messages(widget) if m["role"] == "confirm")["status"]
        == "approved"
    )


def test_declining_leaves_the_graph_alone_and_tells_the_model_so(widget, monkeypatch):
    widget.add_node("toy_nodes.structure.Bulk", "al")
    outcome = _confirming_widget(widget, monkeypatch, "delete_node", {"label": "al"})

    assert wait_for(lambda: any(m["role"] == "confirm" for m in messages(widget)))
    ask = next(m for m in messages(widget) if m["role"] == "confirm")

    widget.dispatch_command(
        "ai_confirm", json.dumps({"id": ask["pendingId"], "approve": False})
    )

    assert wait_for(lambda: "result" in outcome)
    assert "declined" in outcome["result"]
    assert "al" in widget.graph.nodes
    assert (
        next(m for m in messages(widget) if m["role"] == "confirm")["status"]
        == "declined"
    )


def test_confirming_an_unknown_id_is_logged_not_raised(widget):
    widget.dispatch_command("ai_confirm", json.dumps({"id": "ghost", "approve": True}))

    log = json.loads(widget.flow_widget.log_data or "[]")
    assert any("nothing waiting" in entry["message"] for entry in log)


# --------------------------------------------------------------------------- #
#  The real entry point                                                        #
# --------------------------------------------------------------------------- #
#
#  Everything above stubs AssistantSession.run.  These two drive the real one with
#  only the LLM replaced, which is what catches the wiring it does on the way in
#  — the session directory, the tool context, the bridge, the canvas update.


class ScriptedBackend:
    """Returns prepared code instead of calling a model."""

    def __init__(self, code: str):
        self.code = code
        self.task = ""

    def generate(self, task):
        from aiflow.ai.workflow_assistant import Reply

        self.task = task
        return Reply(text="here you go", code=self.code)

    def repair(self, stage, error):  # pragma: no cover - these fixtures pass
        from aiflow.ai.workflow_assistant import Reply

        return Reply(text="", code=self.code)


GOOD_WORKFLOW = (
    "from aiflow.core import Workflow\n"
    "from toy_nodes.structure import Bulk\n"
    "\n"
    'wf = Workflow("demo")\n'
    'wf.al = Bulk(name="Al", cubic=True)\n'
)


def test_a_full_request_reaches_the_canvas(widget, monkeypatch):
    import aiflow.ai.workflow_assistant as assistant

    backend = ScriptedBackend(GOOD_WORKFLOW)
    monkeypatch.setattr(assistant, "make_backend", lambda *a, **k: backend)

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "give me aluminium",
                "verify": "constructs",
                "backend": "openai",
                "use_tools": False,
            }
        ),
    )

    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=120)
    assert "give me aluminium" in backend.task
    assert "al" in widget.graph.nodes
    assert not any(m.get("status") == "error" for m in messages(widget))


def test_the_claude_code_path_runs_with_its_tool_bridge(widget, monkeypatch):
    """The default engine, end to end, with only the CLI replaced."""
    from aiflow.ai import claude_cli
    from aiflow.ai.claude_cli import ClaudeRun

    seen = {}

    def run_claude_code(prompt, workdir, **kwargs):
        seen["prompt"] = prompt
        seen["kwargs"] = kwargs
        (pathlib.Path(workdir) / "workflow.py").write_text(GOOD_WORKFLOW)
        return ClaudeRun(text="Done.", session_id="s-1")

    monkeypatch.setattr(claude_cli, "run_claude_code", run_claude_code)

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "give me aluminium",
                "backend": "claude_code",
                "verify": "constructs",
            }
        ),
    )

    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=120)
    assert "give me aluminium" in seen["prompt"]
    # The bridge was up, so the agent could have called graph tools …
    assert seen["kwargs"]["allowed_tools"] == "mcp__aiflow"
    assert "AIFLOW_TOOL_SOCKET" in seen["kwargs"]["env"]
    # … and it is taken down again when the run ends.
    from aiflow.ai.tool_bridge import call_over_bridge

    env = seen["kwargs"]["env"]
    after = call_over_bridge(
        "list_nodes",
        {},
        address=env["AIFLOW_TOOL_SOCKET"],
        token=env["AIFLOW_TOOL_TOKEN"],
        connect_timeout=1,
    )
    assert after.startswith("Error: the aiflow canvas is not reachable"), after
    assert "al" in widget.graph.nodes
    assert not any(m.get("status") == "error" for m in messages(widget))


def test_an_edit_request_shows_the_model_the_current_canvas(widget, monkeypatch):
    import aiflow.ai.workflow_assistant as assistant

    widget.add_node("toy_nodes.structure.Bulk", "cu")
    backend = ScriptedBackend(GOOD_WORKFLOW)
    seen = {}

    def make_backend(config, **kwargs):
        seen.update(kwargs)
        return backend

    monkeypatch.setattr(assistant, "make_backend", make_backend)

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "swap it for aluminium",
                "mode": "edit",
                "verify": "constructs",
                "backend": "openai",
                "use_tools": False,
            }
        ),
    )

    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=120)
    # The backend is handed the canvas as it stands, so the model changes that
    # workflow instead of guessing at one.
    assert "cu" in seen["current_code"]
    # Choosing "Edit current" and pressing Send is the approval; the result
    # lands without a second question.
    assert not any(m["role"] == "confirm" for m in messages(widget))
    assert "cu" not in widget.graph.nodes
    assert "al" in widget.graph.nodes


# --------------------------------------------------------------------------- #
#  Concurrency                                                                 #
# --------------------------------------------------------------------------- #


def test_gui_commands_and_the_assistant_do_not_edit_the_graph_at_once(
    widget, monkeypatch
):
    """The command lock is what keeps the two threads out of each other's way."""
    from aiflow.ai.graph_tools import GraphToolContext

    def fake(session, prompt, cancel=None):
        ctx = GraphToolContext(session.host, auto_approve=True)
        for i in range(15):
            ctx.call(
                "add_node",
                {"node_path": "toy_nodes.structure.Bulk", "label": f"ai{i}"},
            )
        return AssistantResult()

    monkeypatch.setattr(wa.AssistantSession, "run", fake)
    widget.dispatch_command("ai_request", json.dumps({"prompt": "x"}))

    for _ in range(15):
        widget.dispatch_command("add_node", "toy_nodes.structure.Bulk")

    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=60)
    labels = set(widget.graph.nodes)
    assert {f"ai{i}" for i in range(15)} <= labels
    # Every GUI node landed too — none was lost to a half-applied edit.
    assert len(labels) == 30


# --------------------------------------------------------------------------- #
#  Saving and loading the conversation                                         #
# --------------------------------------------------------------------------- #


def test_a_saved_conversation_comes_back_as_it_was(widget, ai_storage):
    widget._ai_emit("user", "bulk energy of aluminium")
    widget._ai_emit("thinking", "Reading the node index", tool="Read")
    widget._ai_emit("assistant", "Done.")
    written = messages(widget)

    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "al energy"}))
    widget.dispatch_command("clearAI", "")
    assert messages(widget) == []

    widget.dispatch_command("ai_load_conversation", json.dumps({"name": "al energy"}))

    assert messages(widget) == written


def test_saving_tells_the_user_where_it_went_and_offers_it_back(widget, ai_storage):
    widget._ai_emit("user", "a question")

    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "chat one"}))

    assert messages(widget)[-1]["content"] == "Saved as **chat one**."
    assert ai_state(widget)["conversations"] == ["chat one"]


def test_an_empty_chat_is_not_worth_saving(widget, ai_storage):
    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "nothing"}))

    assert messages(widget)[-1]["content"] == "There is nothing to save yet."
    assert wa.list_conversations() == []


def test_loading_a_conversation_that_is_gone_says_so_in_the_chat(widget, ai_storage):
    widget._ai_emit("user", "still here")

    widget.dispatch_command("ai_load_conversation", json.dumps({"name": "no such"}))

    # The chat the user has is left alone; only a message is added.
    assert messages(widget)[0]["content"] == "still here"
    assert "Could not load" in messages(widget)[-1]["content"]


def test_loading_restores_the_settings_the_conversation_was_held_under(
    widget, ai_storage
):
    wa.save_conversation(
        "an edit session",
        [{"id": "1", "role": "user", "content": "add a sweep"}],
        AssistantConfig(mode="edit", verify="constructs", backend="openai"),
    )

    widget.dispatch_command("ai_load_conversation", "an edit session")

    config = ai_state(widget)["config"]
    assert (config["mode"], config["verify"], config["backend"]) == (
        "edit",
        "constructs",
        "openai",
    )
    assert ai_settings.load_config().mode == "edit"  # and it is what the next run uses


def test_the_panel_is_told_which_conversations_it_can_offer(widget, ai_storage):
    wa.save_conversation("one", [{"content": "a"}])
    wa.save_conversation("two", [{"content": "b"}])

    widget.dispatch_command("ai_get_config", "")

    assert sorted(ai_state(widget)["conversations"]) == ["one", "two"]


def test_a_new_conversation_empties_the_panel_without_touching_the_saved_ones(
    widget, ai_storage
):
    widget._ai_emit("user", "something")
    wa.save_conversation("keep me", [{"content": "a"}])

    widget.dispatch_command("ai_new_conversation", "")

    assert messages(widget) == []
    # The chat that was on screen is put away rather than thrown away, and the
    # one already on disk is left exactly where it was.
    assert "keep me" in wa.list_conversations()
    assert len(wa.list_conversations()) == 2


# --------------------------------------------------------------------------- #
#  Showing the workflow, and going back to an earlier one                      #
# --------------------------------------------------------------------------- #

WORKFLOW = (
    "from aiflow.core import Workflow\n"
    "from toy_nodes.structure import Bulk\n"
    'wf = Workflow("demo")\n'
    'wf.al = Bulk(name="Al")\n'
)


# --------------------------------------------------------------------------- #
#  The history of past sessions                                                #
# --------------------------------------------------------------------------- #


@pytest.fixture
def finished_run(monkeypatch):
    """``ai_request`` that completes at once, so a run can be waited out."""
    monkeypatch.setattr(
        wa.AssistantSession, "run", lambda *a, **k: AssistantResult(stage="complete")
    )

    def run(widget, prompt: str):
        widget.dispatch_command("ai_request", json.dumps({"prompt": prompt}))
        assert wait_for(lambda: ai_state(widget).get("running") is False)

    return run


def test_a_finished_run_leaves_the_chat_on_disk_unasked(
    widget, ai_storage, finished_run
):
    finished_run(widget, "bulk energy of aluminium")

    (entry,) = ai_state(widget)["history"]
    assert entry["title"] == "bulk energy of aluminium"
    assert wa.load_conversation(entry["name"])["messages"] == messages(widget)


def test_a_second_run_grows_the_same_session_rather_than_starting_another(
    widget, ai_storage, finished_run
):
    finished_run(widget, "first question")
    finished_run(widget, "and a follow-up")

    assert len(wa.list_conversations()) == 1
    saved = wa.load_conversation(wa.list_conversations()[0])["messages"]
    assert [m["content"] for m in saved] == ["first question", "and a follow-up"]


def test_clearing_the_panel_puts_the_chat_in_the_history_rather_than_binning_it(
    widget, ai_storage, finished_run
):
    finished_run(widget, "worth keeping")

    widget.dispatch_command("clearAI", "")

    assert messages(widget) == []
    assert [e["title"] for e in wa.conversation_entries()] == ["worth keeping"]


def test_the_next_chat_after_a_clear_is_a_separate_session(
    widget, ai_storage, finished_run
):
    finished_run(widget, "the first one")
    widget.dispatch_command("clearAI", "")
    finished_run(widget, "an unrelated one")

    assert sorted(e["title"] for e in wa.conversation_entries()) == [
        "an unrelated one",
        "the first one",
    ]


def test_saving_by_hand_renames_the_session_instead_of_copying_it(
    widget, ai_storage, finished_run
):
    finished_run(widget, "needs a better name")

    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "al energy"}))

    # One session, under the name the user chose — not the autosaved one too.
    assert wa.list_conversations() == ["al energy"]
    assert ai_state(widget)["conversation"] == "al energy"


def test_saving_a_named_chat_again_keeps_the_name_it_already_had(
    widget, ai_storage, finished_run
):
    finished_run(widget, "a question")
    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "first name"}))

    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "a copy"}))

    # Renaming a timestamp nobody can read is tidying up; throwing away a name
    # the user chose is not, so the second save is a copy, not a move.
    assert sorted(wa.list_conversations()) == ["a copy", "first name"]


def test_the_saved_chat_remembers_the_directory_its_run_worked_in(
    widget, ai_storage, monkeypatch
):
    """The real assistant, so the session directory is a real one."""
    import aiflow.ai.workflow_assistant as assistant

    monkeypatch.setattr(
        assistant, "make_backend", lambda *a, **k: ScriptedBackend(GOOD_WORKFLOW)
    )

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "give me aluminium",
                "verify": "constructs",
                "backend": "openai",
                "use_tools": False,
            }
        ),
    )
    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=120)

    (entry,) = wa.conversation_entries()
    # Deleting the chat can only take the scratch directory with it if the two
    # were tied together when the chat was written.
    assert pathlib.Path(entry["session_dir"]).is_dir()
    assert pathlib.Path(entry["session_dir"]).parent == ai_storage / "sessions"


def test_the_panel_is_told_what_is_in_the_history(widget, ai_storage):
    wa.save_conversation("one", [{"role": "user", "content": "a"}], title="a")

    widget.dispatch_command("ai_history", "")

    assert [e["name"] for e in ai_state(widget)["history"]] == ["one"]


def test_deleting_a_session_drops_it_from_the_history_and_disk(widget, ai_storage):
    session = ai_storage / "sessions" / "20261007-120000"
    session.mkdir(parents=True)
    wa.save_conversation("done with", [{"content": "a"}], session_dir=str(session))

    widget.dispatch_command("ai_delete_conversation", json.dumps({"name": "done with"}))

    assert ai_state(widget)["history"] == []
    assert not session.exists()


def test_deleting_the_open_session_leaves_the_chat_on_screen_alone(
    widget, ai_storage, finished_run
):
    finished_run(widget, "a mistake")
    name = ai_state(widget)["conversation"]

    widget.dispatch_command("ai_delete_conversation", json.dumps({"name": name}))

    # The transcript outlives the file it was being written to — deleting from
    # the history is about the history, not about the chat in front of you.
    assert [m["content"] for m in messages(widget)] == ["a mistake"]
    assert ai_state(widget)["history"] == []
    assert ai_state(widget)["conversation"] == ""


def test_carrying_on_after_deleting_the_open_session_saves_one_chat_not_two(
    widget, ai_storage, finished_run
):
    finished_run(widget, "a mistake")
    widget.dispatch_command(
        "ai_delete_conversation",
        json.dumps({"name": ai_state(widget)["conversation"]}),
    )

    finished_run(widget, "carrying on")

    assert len(wa.list_conversations()) == 1


def test_deleting_something_that_is_gone_is_reported_not_raised(widget, ai_storage):
    widget.dispatch_command("ai_delete_conversation", json.dumps({"name": "no such"}))

    assert "Could not delete" in messages(widget)[-1]["content"]


def test_a_clear_out_removes_every_chat_it_was_handed(widget, ai_storage):
    for name in ("fruitless one", "fruitless two", "the good one"):
        wa.save_conversation(name, [{"role": "user", "content": name}])

    widget.dispatch_command(
        "ai_delete_conversation",
        json.dumps({"names": ["fruitless one", "fruitless two"]}),
    )

    assert [e["name"] for e in ai_state(widget)["history"]] == ["the good one"]
    assert "Removed 2 conversations" in messages(widget)[-1]["content"]


def test_one_chat_that_will_not_go_does_not_stop_the_rest(widget, ai_storage):
    wa.save_conversation("real", [{"role": "user", "content": "a"}])

    widget.dispatch_command(
        "ai_delete_conversation", json.dumps({"names": ["real", "imaginary"]})
    )

    assert wa.list_conversations() == []
    assert "Could not delete" in messages(widget)[-1]["content"]


def test_a_delete_that_names_nothing_is_logged_not_raised(widget, ai_storage):
    wa.save_conversation("untouched", [{"role": "user", "content": "a"}])

    widget.dispatch_command("ai_delete_conversation", json.dumps({"names": []}))

    assert wa.list_conversations() == ["untouched"]


def test_the_workflow_that_reaches_the_canvas_is_kept_in_the_chat(
    widget, ai_storage, monkeypatch
):
    """The assistant for real, so the listing travels the way it does in use."""
    import aiflow.ai.workflow_assistant as assistant

    monkeypatch.setattr(
        assistant, "make_backend", lambda *a, **k: ScriptedBackend(GOOD_WORKFLOW)
    )

    widget.dispatch_command(
        "ai_request",
        json.dumps(
            {
                "prompt": "give me aluminium",
                "verify": "constructs",
                "backend": "openai",
                "use_tools": False,
            }
        ),
    )
    assert wait_for(lambda: ai_state(widget).get("running") is False, timeout=120)

    # Without this the chat has no Restore button and the history no version
    # to reopen, however well the run went.
    applied = [m for m in messages(widget) if m.get("code")]
    assert applied, "the workflow that was applied left no listing in the chat"
    assert "Bulk" in applied[-1]["code"]
    assert ai_state(widget)["history"][0]["workflows"] == 1


def test_a_workflow_from_a_past_session_opens_as_its_own_tab(widget, ai_storage):
    wa.save_conversation(
        "last week",
        [
            {"role": "user", "content": "a question"},
            {"role": "tool", "content": "applied", "code": WORKFLOW},
        ],
    )
    opened = []
    widget._open_graph_in_new_tab = lambda graph, label=None: opened.append(
        (label, list(graph.nodes))
    )

    widget.dispatch_command(
        "ai_open_workflow", json.dumps({"name": "last week", "version": 1})
    )

    assert opened == [("last week v1", ["al"])]


def test_asking_for_a_version_that_is_not_there_says_so(widget, ai_storage):
    wa.save_conversation("last week", [{"role": "user", "content": "a question"}])

    widget.dispatch_command(
        "ai_open_workflow", json.dumps({"name": "last week", "version": 2})
    )

    assert "no workflow v2" in messages(widget)[-1]["content"]


def test_a_workflow_that_will_not_build_says_why_and_opens_nothing(widget, ai_storage):
    wa.save_conversation(
        "broken",
        [{"role": "tool", "content": "applied", "code": "wf = ("}],
    )
    opened = []
    widget._open_graph_in_new_tab = lambda *a, **k: opened.append(a)

    widget.dispatch_command(
        "ai_open_workflow", json.dumps({"name": "broken", "version": 1})
    )

    assert opened == []
    assert "could not be built" in messages(widget)[-1]["content"]


def test_the_panels_own_notices_stay_out_of_the_saved_transcript(widget, ai_storage):
    widget._ai_emit("user", "a question")
    widget.dispatch_command("ai_save_conversation", json.dumps({"name": "chat one"}))

    # "Saved as …" is feedback about the button, not part of the conversation;
    # without this the transcript grows a line every time it is written out.
    assert messages(widget)[-1]["content"] == "Saved as **chat one**."
    widget.dispatch_command("clearAI", "")
    assert [m["content"] for m in wa.load_conversation("chat one")["messages"]] == [
        "a question"
    ]


def test_a_workflow_in_a_tool_call_becomes_a_code_field_not_a_json_blob(widget):
    widget._ai_emit(
        "tool",
        "apply_workflow_code",
        tool="apply_workflow_code",
        toolArgs=json.dumps({"code": WORKFLOW, "note": "first try"}),
    )

    message = messages(widget)[-1]
    assert "wf.al = Bulk" in message["code"]
    # The code is gone from the arguments, so it is not shown twice.
    assert json.loads(message["toolArgs"]) == {"note": "first try"}


def test_the_code_reaches_the_chat_black_formatted(widget):
    widget._ai_emit(
        "tool",
        "apply_workflow_code",
        tool="apply_workflow_code",
        toolArgs=json.dumps({"code": "x   =   1\ny=[1,  2]\n"}),
    )

    assert messages(widget)[-1]["code"] == "x = 1\ny = [1, 2]\n"


def test_code_emitted_directly_is_formatted_too(widget):
    widget._ai_emit("assistant", "here it is", code="x   =   1\n")

    assert messages(widget)[-1]["code"] == "x = 1\n"


@pytest.mark.slow
def test_a_long_workflow_is_not_cut_off(widget):
    long_workflow = WORKFLOW + "".join(
        f'wf.n{i} = Bulk(name="Al")\n' for i in range(400)
    )

    widget._ai_emit(
        "confirm",
        "apply?",
        tool="apply_workflow_code",
        toolArgs=json.dumps({"code": long_workflow}),
        pendingId="p1",
        status="pending",
    )

    # The last line survives — the old 2000-character cap lost everything past
    # the first few nodes.
    assert 'wf.n399 = Bulk(name="Al")' in messages(widget)[-1]["code"]


def test_unparsable_code_still_reaches_the_chat(widget):
    widget._ai_emit(
        "tool", "apply", tool="apply", toolArgs=json.dumps({"code": "def broken(:\n"})
    )

    assert messages(widget)[-1]["code"] == "def broken(:\n"


def test_arguments_that_carry_no_code_are_left_alone(widget):
    widget._ai_emit(
        "tool", "delete_node", tool="delete_node", toolArgs=json.dumps({"label": "al"})
    )

    message = messages(widget)[-1]
    assert "code" not in message
    assert json.loads(message["toolArgs"]) == {"label": "al"}


def test_a_workflow_from_the_chat_can_be_put_back_on_the_canvas(widget):
    widget.dispatch_command("ai_apply_code", json.dumps({"code": WORKFLOW}))

    assert "al" in widget.graph.nodes
    assert messages(widget)[-1]["status"] == "ok"
    assert "Restored a workflow" in messages(widget)[-1]["content"]


def test_restoring_a_broken_version_says_so_and_leaves_the_canvas_alone(widget):
    widget.add_node("toy_nodes.structure.Bulk", "keep_me")

    widget.dispatch_command("ai_apply_code", json.dumps({"code": "this is not python"}))

    assert "keep_me" in widget.graph.nodes
    assert messages(widget)[-1]["status"] == "error"


def test_restoring_nothing_is_logged_not_raised(widget):
    widget.dispatch_command("ai_apply_code", json.dumps({"code": "   "}))

    log = json.loads(widget.flow_widget.log_data or "[]")
    assert any("no code in the payload" in entry["message"] for entry in log)


# --------------------------------------------------------------------------- #
#  Storing the canvas and reading it back                                      #
# --------------------------------------------------------------------------- #


DOCUMENTED_WORKFLOW = '"""What this workflow is for."""\n' + WORKFLOW


def test_a_stored_workflow_comes_back_with_its_description(widget, tmp_path):
    """The reloaded graph is what stays, which is how the description appears.

    ``apply_workflow_code`` alone leaves the description in the source and
    nowhere the user can see it.
    """
    widget._cmd_apply_workflow_code(DOCUMENTED_WORKFLOW)

    assert widget.roundtrip_workflow(tmp_path) == ""
    assert "al" in widget.graph.nodes
    assert widget.graph.description.startswith("What this workflow is for")
    shown = json.loads(widget.flow_widget.output_mime or "[]")
    assert any("What this workflow is for" in item["data"] for item in shown)


def test_storing_the_canvas_does_not_move_where_save_writes(widget, tmp_path):
    """The round trip uses scratch space; Save still means the user's folder."""
    widget._cmd_apply_workflow_code(WORKFLOW)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    widget.roundtrip_workflow(scratch)

    assert widget._loaded_from_path is None


def test_a_workflow_that_cannot_be_read_back_says_why_and_keeps_the_canvas(
    widget, tmp_path
):
    leans_on_module_state = (
        "from aiflow.core import Workflow, as_function_node\n"
        "\n_SCALE = 3\n"
        '\n@as_function_node("out")\n'
        "def Scaled(x: int = 1, scale: int = _SCALE):\n"
        "    out = x * scale\n"
        "    return out\n"
        '\nwf = Workflow("w")\n'
        "wf.s = Scaled(x=2)\n"
    )
    widget._cmd_apply_workflow_code(leans_on_module_state)

    failure = widget.roundtrip_workflow(tmp_path)

    assert "_SCALE" in failure and "not defined" in failure
    assert "s" in widget.graph.nodes
