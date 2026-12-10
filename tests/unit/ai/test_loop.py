"""The generate → validate → repair loop, driven by the scripted harness.

What is under test is the loop: how many turns it spends, what it tells each
turn, which file it judges, what it adds up and when it stops; never a model's
output.  Most tests judge with a stub ladder keyed on the file's text, so they
are fast; the few that need the real ladder use ``workflow_artifact``.
"""

import dataclasses
import functools
import operator
import pathlib
import re
import threading
import types

import pytest

from aiflow.ai import loop
from aiflow.ai.harness import HarnessSettings, Policy, Usage
from aiflow.ai.loop import (
    TEMPLATE_KINDS,
    WORKFLOW_GUIDE,
    Artifact,
    Followup,
    PromptSet,
    library_prompt_values,
    load_prompt_set,
    run_loop,
    workflow_artifact,
)
from aiflow.ai.validation import ValidationResult
from aiflow.discovery import NodeLibrary
from fixtures.fake_harness import FakeHarness, FileOp, Script

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"

PROMPTS = load_prompt_set("assistant")
VALUES = library_prompt_values([]) | {"timeout": "60"}


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


# --------------------------------------------------------------------------- #
#  A stub ladder and the scripts that feed the loop                            #
# --------------------------------------------------------------------------- #


def judge(path: pathlib.Path, stop_after: str) -> ValidationResult:
    """GOOD passes, anything else fails at ``executes``; C1 / C2 in the text
    stand for layout violations, UNMEASURED for a ladder that did not count."""
    text = path.read_text()
    if "GOOD" not in text:
        return ValidationResult(stage="executes_fail", error=f"boom in: {text}")
    if "UNMEASURED" in text:
        return ValidationResult(stage="complete", measured={"e": 1.0})
    return ValidationResult(
        stage="complete",
        c1_violations=1 if "C1" in text else 0,
        c2_violations=1 if "C2" in text else 0,
        measured={"e": 1.0},
    )


STUB = Artifact("workflow.py", judge)


def write(code: str, filename: str = "workflow.py", **kwargs) -> Script:
    return Script(text="ok", ops=(FileOp("write", filename, code),), **kwargs)


def bad(n: int = 0) -> str:
    """A failing file; each *n* is different, as a turn that changed something."""
    return f"BROKEN {n}"


class Recorder:
    """Collects ``emit`` calls the way the chat panel would render them."""

    def __init__(self):
        self.messages: list[tuple[str, str, dict]] = []

    def __call__(self, role, content, **extra):
        self.messages.append((role, content, extra))

    def text(self) -> str:
        return "\n".join(c for _, c, _ in self.messages)


def run(tmp_path, *scripts, artifact=STUB, max_repairs=3, stop_after="executes", **kw):
    """Run the loop against a session that plays *scripts*.

    Returns ``(result, session, emit)``.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    session = FakeHarness().open(Policy(workspace), HarnessSettings(model="m"))
    session.script(*scripts)
    kw.setdefault("emit", Recorder())
    result = run_loop(
        "build something",
        session,
        PROMPTS,
        artifact,
        workspace=workspace,
        max_repairs=max_repairs,
        stop_after=stop_after,
        values=VALUES,
        **kw,
    )
    return result, session, kw["emit"]


# --------------------------------------------------------------------------- #
#  Self-healing                                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_a_workflow_that_passes_first_time_costs_no_repairs(tmp_path):
    result, session, emit = run(
        tmp_path, write(fixture("good.py")), artifact=workflow_artifact(60)
    )

    assert result.stage == "complete"
    assert result.repair_cycles == 0
    assert len(session.prompts) == 1
    assert "Attempt 0: passed." in emit.text()


@pytest.mark.slow
def test_broken_code_is_repaired_and_the_repair_turn_is_told_the_failed_tier(tmp_path):
    result, session, emit = run(
        tmp_path,
        write(fixture("runtime_error.py")),
        write(fixture("good.py")),
        artifact=workflow_artifact(60),
    )

    assert result.stage == "complete"
    assert result.repair_cycles == 1
    assert result.code == fixture("good.py")
    assert "failed validation at the **executes** stage" in session.prompts[1]
    assert "deliberate failure inside the node body" in session.prompts[1]
    assert "Repair 1/3" in emit.text()


def test_it_gives_up_at_the_repair_budget_and_reports_the_last_error(tmp_path):
    result, session, emit = run(
        tmp_path, *[write(bad(n)) for n in range(5)], max_repairs=2
    )

    assert result.repair_cycles == 2
    assert result.stage == "executes_fail"
    assert "boom in: BROKEN 2" in result.error
    assert len(session.prompts) == 3  # one generate, two repairs
    assert "Gave up after 2 repair cycles" in emit.text()
    # The user still gets the code, as a field the chat renders as a listing.
    assert any(extra.get("code") == bad(2) for _, _, extra in emit.messages)


def test_zero_repairs_means_one_attempt_and_no_repair_turn(tmp_path):
    result, session, _ = run(tmp_path, write(bad()), write(bad(1)), max_repairs=0)

    assert result.repair_cycles == 0
    assert result.stage == "executes_fail"
    assert len(session.prompts) == 1


def test_a_repair_turn_that_writes_nothing_stops_the_loop(tmp_path):
    result, session, emit = run(tmp_path, write(bad()), Script(text="not sure"))

    assert result.stage == "no_file"
    assert result.repair_cycles == 1
    assert len(session.prompts) == 2
    assert "No workflow was produced" in emit.text()


@pytest.mark.parametrize(
    ("verify", "code", "stage"),
    [
        ("constructs", "runtime_error.py", "complete"),  # builds, fails only in run()
        ("executes", "runtime_error.py", "executes_fail"),
        ("constructs", "no_wf.py", "constructs_fail"),
    ],
)
@pytest.mark.slow
def test_stop_after_sets_how_deep_the_ladder_goes(tmp_path, verify, code, stage):
    result, _, emit = run(
        tmp_path,
        write(fixture(code)),
        artifact=workflow_artifact(60),
        stop_after=verify,
        max_repairs=0,
    )

    assert result.stage == stage
    assert ("will not be run" in emit.text()) == (verify == "constructs")


def test_the_edit_template_is_used_only_when_asked_for_and_there_is_a_file(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "workflow.py").write_text("GOOD canvas code")

    _, plain, _ = run(tmp_path, write("GOOD new"))
    assert "building an **aiflow** workflow" in plain.prompts[0]

    (ws / "workflow.py").write_text("GOOD canvas code")
    _, edited, _ = run(tmp_path, write("GOOD edited"), edit=True)
    assert "changing an **aiflow** workflow" in edited.prompts[0]
    assert "GOOD canvas code" in edited.prompts[0]

    (ws / "workflow.py").unlink()
    _, fresh, _ = run(tmp_path, write("GOOD new"), edit=True)
    assert "building an **aiflow** workflow" in fresh.prompts[0]


def test_each_attempt_is_snapshotted_for_later_inspection(tmp_path):
    snaps = tmp_path / "snaps"

    run(tmp_path, write(bad()), write("GOOD"), snapshot_dir=snaps)

    assert (snaps / "workflow_attempt_0.py").read_text() == bad()
    assert (snaps / "workflow_attempt_1.py").read_text() == "GOOD"
    assert "boom" in (snaps / "error_attempt_0.txt").read_text()
    assert (snaps / "error_attempt_1.txt").read_text() == ""


def test_the_agents_progress_reaches_the_chat(tmp_path):
    result, _, emit = run(tmp_path, write("GOOD"))

    assert result.stage == "complete"
    assert ("thinking", "write workflow.py", {}) in emit.messages
    assert ("assistant", "ok", {}) in emit.messages


# --------------------------------------------------------------------------- #
#  Delivery                                                                    #
# --------------------------------------------------------------------------- #


def test_a_passing_workflow_is_delivered_and_a_refused_delivery_is_repaired(tmp_path):
    delivered = []

    def deliver(code):
        delivered.append(code)
        return (
            ("apply_fail", "the canvas said no")
            if len(delivered) == 1
            else (
                "complete",
                "",
            )
        )

    result, session, _ = run(
        tmp_path, write("GOOD 1"), write("GOOD 2"), deliver=deliver
    )

    assert delivered == ["GOOD 1", "GOOD 2"]
    assert result.stage == "complete"
    assert result.repair_cycles == 1
    assert "failed validation at the **apply** stage" in session.prompts[1]
    assert "the canvas said no" in session.prompts[1]


def test_a_workflow_that_does_not_pass_is_never_delivered(tmp_path):
    delivered = []

    run(
        tmp_path,
        write(bad()),
        max_repairs=0,
        deliver=lambda code: delivered.append(code) or ("complete", ""),
    )

    assert delivered == []


# --------------------------------------------------------------------------- #
#  Stopping                                                                    #
# --------------------------------------------------------------------------- #


def test_cancel_ends_the_loop_before_the_next_repair(tmp_path):
    cancel = threading.Event()

    def judge_then_stop(path, stop_after):
        cancel.set()
        return judge(path, stop_after)

    result, session, emit = run(
        tmp_path,
        write(bad()),
        write("GOOD"),
        artifact=Artifact("workflow.py", judge_then_stop),
        cancel=cancel,
    )

    assert result.cancelled
    assert result.repair_cycles == 0
    assert len(session.prompts) == 1
    assert "Stopped." in emit.text()


def test_a_run_cancelled_before_it_starts_judges_and_delivers_nothing(tmp_path):
    cancel = threading.Event()
    cancel.set()
    judged, delivered = [], []

    result, session, _ = run(
        tmp_path,
        write("GOOD"),
        artifact=Artifact("workflow.py", lambda p, s: judged.append(p) or judge(p, s)),
        deliver=lambda code: delivered.append(code) or ("complete", ""),
        cancel=cancel,
    )

    assert result.cancelled
    assert judged == [] and delivered == []
    assert len(result.records) == len(session.prompts) == 1  # the stopped turn counts
    assert result.usage == Script().usage


# --------------------------------------------------------------------------- #
#  Optimize and follow-ups                                                     #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("code", "asked"),
    [("GOOD C1", True), ("GOOD C2", True), ("GOOD", False), ("GOOD UNMEASURED", False)],
)
def test_optimize_is_asked_only_for_a_measured_layout_violation(tmp_path, code, asked):
    result, session, _ = run(tmp_path, write(code), write("GOOD fixed"), optimize=True)

    assert (len(session.prompts) == 2) == asked
    assert result.code == ("GOOD fixed" if asked else code)
    if asked:
        assert "1 C1 violation" in session.prompts[1] or "1 C2" in session.prompts[1]


def test_optimize_is_not_asked_unless_enabled(tmp_path):
    _, session, _ = run(tmp_path, write("GOOD C1"))

    assert len(session.prompts) == 1


@pytest.mark.parametrize("outcome", ["breaks it", "writes nothing"])
def test_an_optimize_result_is_kept_only_if_it_still_passes(tmp_path, outcome):
    second = write(bad()) if outcome == "breaks it" else Script(text="done")

    result, _, _ = run(tmp_path, write("GOOD C1"), second, optimize=True)

    assert result.stage == "complete"
    assert result.code == "GOOD C1"
    assert (tmp_path / "ws" / "workflow.py").read_text() == "GOOD C1"


def test_a_followup_edits_the_workflow_that_passed_and_reports_its_own_verdict(
    tmp_path,
):
    other = Artifact("variant.py", judge)

    result, session, _ = run(
        tmp_path,
        write("GOOD"),
        write("GOOD copper", "variant.py"),
        write(bad(), "variant.py"),
        write("GOOD gold", "variant.py"),
        followups=[Followup("now for copper", other), Followup("now for gold", other)],
    )

    assert result.stage == "complete"
    assert [r.request for r in result.followup_results] == [
        "now for copper",
        "now for gold",
    ]
    copper, gold = result.followup_results
    assert (copper.stage, copper.code, copper.repair_cycles) == (
        "complete",
        "GOOD copper",
        0,
    )
    assert copper.measured == {"e": 1.0}
    assert (gold.stage, gold.error, gold.repair_cycles) == ("complete", "", 1)
    assert "now for copper" in session.prompts[1]
    assert "now for gold" in session.prompts[2]


def test_a_failing_followup_is_repaired_and_does_not_stop_the_next(tmp_path):
    result, session, _ = run(
        tmp_path,
        write("GOOD"),
        write(bad(1)),
        write(bad(2)),
        write("GOOD two"),
        followups=[Followup("one"), Followup("two")],
        max_repairs=1,
    )

    one, two = result.followup_results
    assert (one.stage, one.repair_cycles) == ("executes_fail", 1)
    assert one.measured == {}
    assert (two.stage, two.repair_cycles) == ("complete", 0)
    assert len(session.prompts) == 4
    assert result.stage == "complete"  # the main artifact's verdict is its own


def test_followups_wait_for_the_main_artifact_to_pass(tmp_path):
    result, session, _ = run(
        tmp_path, write(bad()), max_repairs=0, followups=[Followup("more")]
    )

    assert result.followup_results == []
    assert len(session.prompts) == 1


# --------------------------------------------------------------------------- #
#  R6: a run's usage is the sum of its turns                                   #
# --------------------------------------------------------------------------- #

U = [
    Usage(tokens_in=1, tokens_out=10, cost_usd=0.5, turns=1, seconds=1.0),
    Usage(tokens_in=2, tokens_out=20, cost_usd=None, turns=2, seconds=2.0),
    Usage(tokens_in=4, tokens_out=40, cost_usd=0.25, turns=3, seconds=4.0),
    Usage(tokens_in=8, tokens_out=80, tokens_cache_read=5, turns=1, seconds=8.0),
]
FOLLOWUP = [Followup("again")]

USAGE_RUNS = {
    "generate": ([write("GOOD", usage=U[0])], {}),
    "generate and repair": ([write(bad(), usage=U[0]), write("GOOD", usage=U[1])], {}),
    "generate and optimize": (
        [write("GOOD C1", usage=U[0]), write("GOOD", usage=U[1])],
        {"optimize": True},
    ),
    "an optimize turn that fails": (
        [write("GOOD C1", usage=U[0]), write(bad(), usage=U[1])],
        {"optimize": True},
    ),
    "generate, repair, optimize and followup": (
        [
            write(bad(), usage=U[0]),
            write("GOOD C1", usage=U[1]),
            write("GOOD", usage=U[2]),
            write("GOOD again", usage=U[3]),
        ],
        {"optimize": True, "followups": FOLLOWUP},
    ),
    "a turn that errors without a file": ([Script(error="down", usage=U[0])], {}),
    "a repair turn that times out": (
        [write(bad(), usage=U[0]), write("GOOD", usage=U[1], timed_out=True)],
        {},
    ),
    "a repair turn that writes nothing": (
        [write(bad(), usage=U[0]), Script(usage=U[1])],
        {},
    ),
    "a followup and its repair": (
        [
            write("GOOD", usage=U[0]),
            write(bad(), usage=U[1]),
            write("GOOD x", usage=U[2]),
        ],
        {"followups": FOLLOWUP},
    ),
    "an optimize turn that writes nothing": (
        [write("GOOD C1", usage=U[0]), Script(usage=U[1])],
        {"optimize": True},
    ),
    "a followup turn that errors": (
        [write("GOOD", usage=U[0]), Script(error="down", usage=U[1])],
        {"followups": FOLLOWUP},
    ),
}


@pytest.mark.parametrize("name", USAGE_RUNS)
def test_a_runs_usage_is_the_sum_of_its_turns(tmp_path, name):
    scripts, kwargs = USAGE_RUNS[name]

    result, session, _ = run(tmp_path, *scripts, **kwargs)

    assert len(result.records) == len(scripts)  # every turn is in the sum
    assert result.usage == functools.reduce(operator.add, [s.usage for s in scripts])


def test_usage_adds_up_field_by_field_and_keeps_unknown_costs_unknown(tmp_path):
    scripts, kwargs = USAGE_RUNS["generate, repair, optimize and followup"]

    result, _, _ = run(tmp_path, *scripts, **kwargs)

    assert result.usage == Usage(
        tokens_in=15,
        tokens_out=150,
        tokens_cache_read=5,
        cost_usd=0.75,
        turns=7,
        seconds=15.0,
    )
    assert run(tmp_path, Script(usage=U[1]))[0].usage.cost_usd is None


# --------------------------------------------------------------------------- #
#  R7: the loop judges only the artifact file                                  #
# --------------------------------------------------------------------------- #


def test_a_turn_that_writes_the_file_is_judged_on_it(tmp_path):
    result, _, _ = run(tmp_path, write("GOOD"))

    assert (result.stage, result.code) == ("complete", "GOOD")


def test_a_turn_that_writes_nothing_ends_the_run_with_no_file(tmp_path):
    result, _, _ = run(tmp_path, Script(text="I thought about it."))

    assert result.stage == "no_file"
    assert result.code == ""
    assert len(result.records) == 1
    assert result.records[0].stage == "no_file"


def test_a_turn_that_errors_without_a_file_ends_the_run_with_that_error(tmp_path):
    result, _, emit = run(tmp_path, Script(error="claude not found"))

    assert result.stage == "no_file"
    assert result.error == "claude not found"
    assert "claude not found" in emit.text()


def test_a_turn_that_writes_the_file_and_errors_is_still_judged_on_the_file(tmp_path):
    result, _, _ = run(tmp_path, write("GOOD", error="crashed after writing"))

    assert result.stage == "complete"


def _after(kind, last):
    """Scripts that reach a turn of *kind*, then *last* as that turn."""
    lead = {
        "generate": [],
        "repair": [write(bad())],
        "optimize": [write("GOOD C1")],
        "followup": [write("GOOD")],
    }[kind]
    kwargs = {
        "optimize": {"optimize": True},
        "followup": {"followups": FOLLOWUP},
    }.get(kind, {})
    return [*lead, last], kwargs


def _verdict(result, kind):
    return result.followup_results[0].stage if kind == "followup" else result.stage


@pytest.mark.parametrize("kind", ["generate", "repair", "optimize", "followup"])
@pytest.mark.parametrize(
    ("last", "judged"),
    [
        (Script(text="I thought about it."), False),
        (Script(error="down"), False),
        (Script(text="```python\nGOOD text\n```"), False),
        (write("GOOD done", error="crashed after writing"), True),
    ],
    ids=["silent", "error", "code in reply", "file and error"],
)
def test_every_kind_of_turn_is_judged_on_its_file_and_nothing_else(
    tmp_path, kind, last, judged
):
    scripts, kwargs = _after(kind, last)

    result, _, _ = run(tmp_path, *scripts, **kwargs)

    if kind == "optimize":
        # The main artifact passed before; a turn that left no file changes nothing.
        assert result.stage == "complete"
        assert result.code == ("GOOD done" if judged else "GOOD C1")
    else:
        assert _verdict(result, kind) == ("complete" if judged else "no_file")


def test_deliver_sees_every_kept_version_including_optimized_and_followup_ones(
    tmp_path,
):
    delivered = []

    run(
        tmp_path,
        write("GOOD C1"),
        write("GOOD fixed"),
        write("GOOD again"),
        write(bad()),  # a follow-up that never passes is not delivered
        optimize=True,
        followups=[Followup("again"), Followup("never")],
        max_repairs=0,
        deliver=lambda code: delivered.append(code) or ("complete", ""),
    )

    assert delivered == ["GOOD C1", "GOOD fixed", "GOOD again"]


@pytest.mark.parametrize("fence", ["```python\n{}\n```", "```\n{}\n```", "{}"])
def test_code_in_the_reply_text_is_never_the_workflow(tmp_path, fence):
    result, _, _ = run(tmp_path, Script(text=fence.format("GOOD")))

    assert result.stage == "no_file"
    assert result.code == ""


def test_a_file_left_by_an_earlier_turn_is_not_judged_again(tmp_path):
    judged = []

    result, _, _ = run(
        tmp_path,
        write(bad()),
        Script(text="fixed it, honest"),
        artifact=Artifact("workflow.py", lambda p, s: judged.append(1) or judge(p, s)),
    )

    assert result.stage == "no_file"
    assert len(judged) == 1


# --------------------------------------------------------------------------- #
#  Prompt sets                                                                 #
# --------------------------------------------------------------------------- #


def test_the_assistant_prompt_set_ships_every_template():
    assert PROMPTS.id == "assistant"
    assert set(PROMPTS.templates) == set(TEMPLATE_KINDS)


def test_the_guides_the_prompts_point_at_ship_inside_the_package():
    # The agent is told to read these paths, so they must exist in an
    # installed wheel too, not only in a source checkout.
    package = pathlib.Path(loop.__file__).resolve().parents[1]
    for guide in (loop.WORKFLOW_GUIDE, loop.WORKFLOW_OPT_GUIDE):
        assert guide.is_file()
        assert guide.is_relative_to(package)


def test_the_prompts_name_capabilities_not_a_harness_s_tools():
    for kind, text in PROMPTS.templates.items():
        for tool in ("Write tool", "Read tool", "Edit tool", "Grep", "Glob", "Bash"):
            assert tool not in text, f"{kind} names {tool}"


def test_a_set_loads_from_any_directory_and_takes_its_id_from_it(tmp_path):
    for kind in TEMPLATE_KINDS:
        (tmp_path / f"{kind}.md").write_text(f"{kind} {{x}}")

    loaded = PromptSet.from_directory(tmp_path)

    assert loaded.id == tmp_path.name
    assert loaded.render("repair", x="1") == "repair 1"
    assert PromptSet.from_directory(tmp_path, id="mine").id == "mine"


def test_a_directory_without_every_template_is_not_a_prompt_set(tmp_path):
    (tmp_path / "generate.md").write_text("only this")

    with pytest.raises(ValueError, match="lacks templates"):
        PromptSet.from_directory(tmp_path)


@pytest.mark.parametrize("kind", TEMPLATE_KINDS)
def test_the_digest_changes_with_the_text_of_any_template(kind):
    changed = dataclasses.replace(
        PROMPTS, templates={**PROMPTS.templates, kind: PROMPTS.templates[kind] + " "}
    )

    assert changed.sha256 != PROMPTS.sha256


def test_the_digest_is_stable_and_does_not_depend_on_load_order(tmp_path):
    for kind in reversed(TEMPLATE_KINDS):
        (tmp_path / f"{kind}.md").write_text(PROMPTS.templates[kind])

    assert PromptSet.from_directory(tmp_path).sha256 == PROMPTS.sha256
    assert load_prompt_set("assistant").sha256 == PROMPTS.sha256


def test_the_digest_tells_which_template_holds_which_text():
    swapped = dataclasses.replace(
        PROMPTS,
        templates={
            **PROMPTS.templates,
            "generate": PROMPTS.templates["edit"],
            "edit": PROMPTS.templates["generate"],
        },
    )

    assert swapped.sha256 != PROMPTS.sha256


def test_rendering_a_template_without_a_value_it_names_raises(tmp_path):
    with pytest.raises(ValueError, match="'task'"):
        PROMPTS.render("generate", **{k: v for k, v in VALUES.items()})
    assert "build it" in PROMPTS.render("generate", task="build it", **VALUES)
    with pytest.raises(KeyError):
        PROMPTS.render("nonsense")


def test_every_template_renders_with_what_the_loop_and_the_caller_supply(tmp_path):
    result, session, _ = run(
        tmp_path,
        write(bad()),
        write("GOOD C1"),
        write("GOOD"),
        write("GOOD again"),
        optimize=True,
        followups=FOLLOWUP,
        edit=True,
    )

    assert len(session.prompts) == 4 and result.stage == "complete"
    for prompt in session.prompts:
        assert "{" not in prompt.replace("{}", "")


# --------------------------------------------------------------------------- #
#  The library's part of the prompts                                           #
# --------------------------------------------------------------------------- #


def test_without_a_library_the_prompts_send_the_agent_nowhere_to_look():
    prompt = PROMPTS.render(
        "generate", task="t", **library_prompt_values([]), timeout="1"
    )

    assert "No node library is configured" in prompt
    assert "NODE_INDEX" not in prompt
    assert "8. No node library is configured: write every node" in prompt
    assert "create_node_in_library" not in prompt


def test_libraries_bring_the_index_and_their_locations_and_nothing_else(tmp_path):
    """Only a library's name and root reach the prompts, whatever else the
    library object carries: no library guide, no description."""
    first = NodeLibrary("toy_nodes", tmp_path / "toy_nodes", "plugin")
    guide = tmp_path / "toy_guide.md"
    second = types.SimpleNamespace(
        name="lab_nodes",
        root=tmp_path / "lab_nodes",
        writable=False,
        guide=guide,
        description="toy physics",
    )

    values = library_prompt_values([first, second]) | {"timeout": "1"}
    generate = PROMPTS.render("generate", task="t", **values)
    edit = PROMPTS.render("edit", task="t", code="c", **values)
    repair = PROMPTS.render(
        "repair", stage="executes", stage_hint="h", error="e", **values
    )

    for library in (first, second):
        assert f"`{library.root}`, importable as `{library.name}`" in generate
        assert f"`{library.name}`" in repair, "the traceback hint names it"
    for prompt in (generate, edit):
        assert "NODE_INDEX.md" in prompt
        assert str(guide) not in prompt and "toy physics" not in prompt
        paths = set(re.findall(r"`(/[^`]+)`", prompt))
        assert paths <= {str(WORKFLOW_GUIDE), str(first.root), str(second.root)}
    assert "8. Prefer existing library nodes" in generate
    assert "create_node_in_library" not in generate, "no library takes new nodes"
    assert "NODE_INDEX.md" in repair


def test_the_prompts_offer_saving_a_node_only_with_a_writable_library(tmp_path):
    custom = NodeLibrary("my_nodes", tmp_path / "my_nodes", "custom", writable=True)
    plugin = NodeLibrary("toy_nodes", tmp_path / "toy_nodes", "plugin")

    for libraries, offered in (([plugin], False), ([plugin, custom], True)):
        values = library_prompt_values(libraries) | {"timeout": "1"}
        prompt = PROMPTS.render("generate", task="t", **values)
        assert ("create_node_in_library" in prompt) == offered
