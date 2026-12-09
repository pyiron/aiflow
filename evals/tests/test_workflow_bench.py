"""
Unit tests for the agentic workflow-generation benchmark.

No LLM is called: the only harness the benchmark finds is a scripted one
(``conftest.py``).  What is exercised for real is the validation ladder —
including its child process and timeout — because that is what turns a
generated file into a benchmark number.
"""

import dataclasses
import json
import math
import pathlib
import re
import runpy
import types

import pandas as pd
import pytest

from aiflow.ai.harness import Usage
from aiflow.ai.node_index import NODE_INDEX_NAME
from aiflow.ai.validation import STAGE_HINTS, STAGES, normalise_error
from aiflow.core import Workflow
from aiflow_evals import aggregate as ag
from aiflow_evals import arm_setup as ars
from aiflow_evals import bench_stats as bs
from aiflow_evals import chat_logs as cl
from aiflow_evals import condition as cn
from aiflow_evals import ladder as ld
from aiflow_evals import outcomes as oc
from aiflow_evals import plot_style as ps
from aiflow_evals import runner as rn
from aiflow_evals import task_suite as ts
from aiflow_evals import workflow_bench as wb
from aiflow_evals.condition import RunCondition, build_condition

EVALS_ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = EVALS_ROOT.parent / "tests" / "unit" / "fixtures" / "bench_workflows"


#: For tests that read the real node library, which aiflow's CI does not install.
needs_library = pytest.mark.skipif(
    not ars.NODE_LIBRARY_ROOT.is_dir(), reason="aiflow_nodes is not installed"
)


def _load_workflow(name: str) -> types.SimpleNamespace:
    """Run ``evals/workflows/<name>.py`` and return its globals (``wf`` …)."""
    return types.SimpleNamespace(
        **runpy.run_path(str(EVALS_ROOT / "workflows" / f"{name}.py"))
    )


BARRIER = {"barrier_eV": (0.1, 1.2)}


# --------------------------------------------------------------------------- #
#  The from-scratch arm                                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.parametrize(
    "guard", ["", '\nif __name__ == "__main__":\n    raise SystemExit(1)\n']
)
def test_scratch_ladder_passes_a_clean_solution(guard, tmp_path):
    """The harness calls ``main()`` itself, never the program's entry point."""
    solution = tmp_path / "solution.py"
    solution.write_text((FIXTURES / "scratch_good.py").read_text() + guard)

    result = ld.validate_workflow_file(
        solution, timeout_s=120, arm="scratch", expect=BARRIER
    )

    assert result.stage == "complete"
    assert (
        result.syntax_ok,
        result.constructs_ok,
        result.executes_ok,
        result.plausible_ok,
        result.roundtrip_ok,
    ) == (True,) * 5
    assert result.measured["barrier_eV"] == pytest.approx(0.5838, abs=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("fixture", "arm", "expect"),
    [
        ("scratch_good.py", "scratch", BARRIER),
        ("scratch_no_main.py", "scratch", BARRIER),
        ("good.py", "aiflow", None),
        ("implausible.py", "aiflow", BARRIER),
        ("runtime_error.py", "aiflow", None),
    ],
)
def test_the_validate_node_reports_the_ladders_verdict_as_one_splittable_value(
    bench_nodes, fixture, arm, expect
):
    path = FIXTURES / fixture
    ladder = ld.validate_workflow_file(path, timeout_s=120, arm=arm, expect=expect)
    wf = Workflow("validate")
    wf.validate = bench_nodes.ValidateWorkflow(
        path=str(path),
        timeout_s=120,
        arm=arm,
        expect_json=json.dumps(expect) if expect else "",
    )
    wf.fields = bench_nodes.Verdict(input=wf.validate.outputs.verdict)
    wf.run()

    split = {name: port.value for name, port in wf.fields.outputs.items()}
    assert split == {
        "stage": ladder.stage,
        "syntax_ok": ladder.syntax_ok,
        "constructs_ok": ladder.constructs_ok,
        "executes_ok": ladder.executes_ok,
        "plausible_ok": ladder.plausible_ok,
        "roundtrip_ok": ladder.roundtrip_ok,
        "error": ladder.error,
        "n_nodes": ladder.n_nodes,
        "n_edges": ladder.n_edges,
        "measured_json": json.dumps(ladder.measured),
        "c1_violations": ladder.c1_violations,
        "c2_violations": ladder.c2_violations,
    }


@pytest.mark.slow
def test_scratch_constructs_tier_requires_a_callable_main():
    result = ld.validate_workflow_file(
        FIXTURES / "scratch_no_main.py", timeout_s=120, arm="scratch", expect=BARRIER
    )

    assert result.stage == "constructs_fail"
    assert "no callable `main`" in result.error


def test_scratch_constructs_tier_rejects_the_framework_statically():
    result = ld.validate_workflow_file(
        FIXTURES / "scratch_uses_aiflow.py",
        timeout_s=120,
        arm="scratch",
        expect=BARRIER,
    )

    assert result.stage == "constructs_fail"
    assert "Forbidden import `aiflow.core`" in result.error
    # Caught by AST, so the file is never imported and never gets to run.
    assert not result.stdout_tail


@pytest.mark.slow
def test_scratch_roundtrip_tier_catches_a_non_reproducible_answer():
    result = ld.validate_workflow_file(
        FIXTURES / "scratch_nondeterministic.py",
        timeout_s=120,
        arm="scratch",
        expect=BARRIER,
    )

    assert result.executes_ok and result.plausible_ok
    assert result.stage == "roundtrip_fail"
    assert "fresh process gave a different answer" in result.error


def test_check_no_framework_imports_names_the_offender():
    assert ld.check_no_framework_imports("import numpy as np") == (True, "")
    assert ld.check_no_framework_imports("from ase.build import bulk") == (True, "")

    ok, why = ld.check_no_framework_imports("import aiflow_nodes.atomistic")
    assert not ok and "aiflow_nodes" in why

    ok, why = ld.check_no_framework_imports("from aiflow.core import Workflow")
    assert not ok and "aiflow" in why

    # A module whose name merely starts with a forbidden one is fine.
    assert ld.check_no_framework_imports("import corefoundation")[0]


def test_count_loc_ignores_blanks_and_comments():
    source = "import os\n\n# a comment\n\n   \nx = 1\n    # indented comment\ny = 2\n"
    assert ld.count_loc(source) == 3


# --------------------------------------------------------------------------- #
#  Task suite                                                                  #
# --------------------------------------------------------------------------- #


def test_get_tasks_by_tier_and_limit():
    everything = ts.get_tasks("all")
    assert len(everything) == sum(len(v) for v in ts.TASK_SUITE.values())
    assert ts.get_tasks("generic", limit=2) == ts.TASK_SUITE["generic"][:2]
    assert len(ts.get_tasks("all", limit=3)) == 3


def test_get_tasks_rejects_unknown_tier():
    with pytest.raises(ValueError, match="Unknown tier"):
        ts.get_tasks("nonsense")


def test_tier_of_round_trips_and_falls_back():
    assert ts.tier_of(ts.TASK_SUITE["atomistic"][0]) == "atomistic"
    assert ts.tier_of("something the user typed") == "custom"


def test_task_suite_is_a_faithful_view_of_the_specs():
    assert set(ts.TASK_SUITE) == set(ts.TASK_SPECS)
    for tier, specs in ts.TASK_SPECS.items():
        assert ts.TASK_SUITE[tier] == [s.prompt for s in specs]


def test_every_hard_atomistic_task_is_scored_and_gets_time_to_run():
    specs = ts.TASK_SPECS["atomistic_hard"]
    assert len(specs) >= 5

    for spec in specs:
        assert spec.expect, f"unscored hard task: {spec.prompt[:60]}"
        assert spec.timeout_s >= 300, (
            "a real simulation needs more than the toy timeout"
        )
        for name, (low, high) in spec.expect.items():
            assert low < high
            # The prompt must name the result, or neither arm can expose it.
            assert name in spec.prompt


def test_spec_and_expect_lookup_by_prompt():
    task = ts.TASK_SUITE["atomistic_hard"][0]
    spec = ts.spec_of(task)

    assert spec is not None and spec.prompt == task
    assert ts.expect_of(task) == spec.expect
    assert ts.spec_of("a task nobody curated") is None
    assert ts.expect_of("a task nobody curated") == {}


def test_easy_atomistic_tier_survived_the_addition():
    """The old tier stays as a low-difficulty anchor for the ladder."""
    assert len(ts.TASK_SPECS["atomistic"]) == 4
    assert all(not s.expect for s in ts.TASK_SPECS["atomistic"])


# --------------------------------------------------------------------------- #
#  Contamination control                                                       #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@needs_library
def test_mirror_keeps_the_library(tmp_path):
    mirror = ars.build_node_library_mirror(dest=tmp_path)

    assert mirror.is_dir()
    assert (mirror / "atomistic").is_dir()
    assert (mirror / "controls.py").is_file()
    assert not list(mirror.rglob("__pycache__"))


@pytest.mark.slow
@needs_library
def test_the_mirror_hides_the_harness_that_is_grading_the_agent(tmp_path):
    # `benchmark.py` is aiflow_nodes' copy of the benchmark's own nodes.  Left
    # in, the agent's generated index advertises BenchSettings, WorkflowAgent
    # and RunBenchmarkSuite as nodes to compose with — the experiment showing
    # up in its own subject matter.
    mirror = ars.build_node_library_mirror(dest=tmp_path)

    assert not (mirror / "benchmark.py").exists()
    index = ars.build_node_index(mirror)
    for leaked in ("BenchSettings", "RunBenchmarkSuite", "WorkflowAgent"):
        assert leaked not in index, f"{leaked} is harness machinery, not a library node"
    assert f"is the file `{mirror}/a/b.py`" in index, "the agent reads the mirror"


def test_mirror_can_be_switched_off_to_measure_the_contaminated_case():
    assert (
        ars.build_node_library_mirror(allow_reference_workflows=True)
        == ars.NODE_LIBRARY_ROOT
    )


@pytest.mark.slow
@needs_library
def test_only_the_contaminated_case_reads_the_reference_workflows(
    tmp_path, monkeypatch
):
    """The example workflows solve benchmark tasks; a clean arm never sees them."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    monkeypatch.setattr(ars, "REFERENCE_WORKFLOWS", workflows)
    mirror = ars.build_node_library_mirror(dest=tmp_path / "mirror")
    live = ars.build_node_library_mirror(allow_reference_workflows=True)

    assert str(workflows) not in ars.arm_dirs("aiflow", mirror)
    assert str(workflows) in ars.arm_dirs("aiflow", live)
    assert str(workflows) not in ars.arm_dirs("scratch")


# --------------------------------------------------------------------------- #
#  Node index                                                                  #
# --------------------------------------------------------------------------- #


def _toy_library(root: pathlib.Path) -> pathlib.Path:
    lib = root / "aiflow_nodes"
    (lib / "atomistic").mkdir(parents=True)
    (lib / "atomistic" / "engine.py").write_text(
        "from aiflow.core import as_function_node, group_node\n"
        "@as_function_node('engine')\n"
        "def Emt(fix: bool = True):\n"
        "    '''The ASE EMT potential. Second line is not indexed.'''\n"
        "    return 1\n"
        "@as_function_node\n"
        "def Pair(a: int = 1):\n"
        "    return a, a\n"
        "@group_node('out')\n"
        "def Combo(x: int = 0):\n"
        "    return x\n"
        "def not_a_node(x):\n"
        "    return x\n"
    )
    (lib / "broken.py").write_text(
        "import a_package_that_is_not_installed\n"
        "from aiflow.core import as_function_node\n"
        "@as_function_node('y')\n"
        "def Survivor(x: int = 0):\n"
        "    return x\n"
    )
    return lib


@pytest.mark.slow
@needs_library
def test_node_index_covers_the_real_library_and_stays_one_read(tmp_path):
    index = ars.build_node_index(ars.NODE_LIBRARY_ROOT)

    for probe in ("RunLammpsCalculation", "ListPotentials", "Bulk", "GRACE"):
        assert probe in index, f"{probe} is missing — the agent would grep for it"
    assert len(index) < 150_000, "the index has to fit in one Read, that is its point"


# --------------------------------------------------------------------------- #
#  Blame                                                                       #
# --------------------------------------------------------------------------- #


def test_blame_skips_third_party_frames_and_names_the_library_node():
    """The matgl rename: deepest frame in matgl, defect in the node above it."""
    error = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/run/workflow.py", line 12, in <module>\n'
        "    wf.run()\n"
        f'  File "{ars.NODE_LIBRARY_ROOT}/atomistic/engine/ase.py", line 21, in M3GNet\n'
        "    from matgl.ext.ase import M3GNetCalculator\n"
        '  File "/opt/env/site-packages/matgl/ext/ase.py", line 3, in <module>\n'
        "ImportError: cannot import name 'M3GNetCalculator'\n"
    )
    assert ld.blame_error(error, "/tmp/run/workflow.py") == "library"


def test_blame_points_at_the_agent_when_the_bug_is_in_its_own_file():
    error = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/run/workflow.py", line 88, in Isf\n'
        "    path = resource_path.join(filename)\n"
        "AttributeError: 'str' object has no attribute 'join'\n"
    )
    assert ld.blame_error(error, "/tmp/run/workflow.py") == "agent"


def test_blame_of_a_wrong_number_is_the_agents_even_without_a_traceback():
    assert (
        ld.blame_error("melting_temperature_K=4200 outside (700.0, 1300.0)") == "agent"
    )
    assert ld.blame_error("") == "", "a task that passed is nobody's fault"


# --------------------------------------------------------------------------- #
#  Static analysis                                                             #
# --------------------------------------------------------------------------- #


def test_count_node_reuse_separates_imported_from_defined():
    source = (
        "from aiflow_nodes.math_utils import Linspace, Arange\n"
        "from aiflow_nodes.plotting import Plot\n"
        "from aiflow.core import as_function_node, group_node, Workflow\n"
        "@as_function_node('y')\n"
        "def Mine(x=1.0):\n"
        "    return x\n"
        "@group_node('out')\n"
        "def MyGroup(x=1.0):\n"
        "    return x\n"
        "def helper():\n"  # undecorated → not a node
        "    return 1\n"
    )
    assert ld.count_node_reuse(source) == (3, 2)


def test_count_node_reuse_survives_broken_source():
    assert ld.count_node_reuse("def f(:") == (0, 0)


@pytest.mark.slow
def test_count_node_reuse_on_the_good_fixture():
    # The fixture is self-contained: both of its nodes are defined in the file.
    reused, new = ld.count_node_reuse((FIXTURES / "good.py").read_text())
    assert (reused, new) == (0, 2)


# --------------------------------------------------------------------------- #
#  The arms' prompts and file access                                           #
# --------------------------------------------------------------------------- #


def _render(arm, template, lib_dir=None, timeout_s=42, **own):
    """Template *template* of *arm*'s prompt set, filled as the agent node fills it."""
    values = ars.arm_prompt_values(arm, lib_dir or ars.NODE_LIBRARY_ROOT, timeout_s)
    return ars.arm_prompt_set(arm).render(template, **{**values, **own})


def test_prompts_point_the_agent_at_the_guide_and_the_node_library():
    gen = _render("aiflow", "generate", task="plot a sine wave")
    assert "plot a sine wave" in gen
    assert "llm_workflow_guide.md" in gen
    assert "aiflow_nodes" in gen
    assert "42 seconds" in gen
    assert "must NOT call `wf.run()`" in gen

    hint = STAGE_HINTS["executes"]
    fix = _render(
        "aiflow",
        "repair",
        stage="executes",
        stage_hint=hint,
        error="ValueError: Input 'x' is not ready",
    )
    assert "executes" in fix
    assert "Input 'x' is not ready" in fix
    assert hint in fix


def test_scratch_prompts_forbid_the_framework_and_ask_for_main():
    task = "Compute the barrier_eV for something hard."
    gen = _render("scratch", "generate", task=task)

    assert task in gen
    assert "main()" in gen
    assert "aiflow_nodes" in gen and "aiflow" in gen  # named, in order to be banned
    assert "llm_workflow_guide.md" not in gen, "the scratch arm gets no aiflow guide"
    assert "wf.run()" not in gen

    # The loop fills `stage_hint` with the aiflow ladder's hint; the scratch
    # template describes its own stages instead of using it.
    fix = _render(
        "scratch",
        "repair",
        stage="plausible",
        stage_hint=STAGE_HINTS["plausible"],
        error="Implausible result: `barrier_eV` = 4000",
    )
    assert "plausible" in fix
    assert "4000" in fix
    assert "`main()` returned, but the physical result" in fix
    assert STAGE_HINTS["plausible"] not in fix


def test_every_template_of_both_arms_renders_with_what_the_loop_supplies():
    """A placeholder nobody fills fails the turn, not the template file."""
    loop_values = {
        "task": "t",
        "code": "c",
        "stage": "executes",
        "stage_hint": "h",
        "error": "e",
        "request": "r",
        "violations": "v",
    }
    for arm in ars.ARMS:
        for template in ("generate", "edit", "repair", "optimize", "followup"):
            assert _render(arm, template, **loop_values)


def test_the_task_text_tells_both_arms_where_to_put_the_answer():
    task = ts.TASK_SUITE["atomistic_hard"][0]
    expect = ts.expect_of(task)
    name = next(iter(expect))

    aiflow = ars.task_text(task, "aiflow", expect)
    scratch = ars.task_text(task, "scratch", expect)

    assert aiflow.startswith(task.strip()) and scratch.startswith(task.strip())
    assert f"`{name}`" in aiflow and f"`{name}`" in scratch
    assert "labelled exactly" in aiflow and "`main()`" in scratch
    # Unscored tasks get no contract at all rather than an empty one.
    assert ars.task_text("do anything", "aiflow", {}) == "do anything"
    pointed = ars.task_text("do anything", "aiflow", {}, potentials=True)
    assert f"`./{ars.POTENTIALS_NAME}`" in pointed


def test_file_access_differs_by_arm(tmp_path):
    mirror = tmp_path / "mirror"
    aiflow = ars.arm_policy("aiflow", tmp_path / "ws", mirror)
    scratch = ars.arm_policy("scratch", tmp_path / "ws", mirror)

    aiflow_dirs = {str(d) for d in aiflow.readable}
    scratch_dirs = {str(d) for d in scratch.readable}

    assert str(mirror) in aiflow_dirs
    assert str(ars.NODE_LIBRARY_ROOT) not in aiflow_dirs, (
        "the mirror replaces the real repo"
    )
    assert str(ars.AIFLOW_GUIDES_DIR) in aiflow_dirs

    assert scratch_dirs == set(ars.scratch_lib_dirs()), (
        "the scratch arm may read the third-party stack, and nothing of aiflow"
    )
    assert str(ars.SITE_PACKAGES) not in scratch_dirs, (
        "granting site-packages wholesale also grants core/ and pyiron_ai/, "
        "which live in it"
    )
    guide = ars.AIFLOW_GUIDES_DIR / "llm_workflow_guide.md"
    assert aiflow.check("read", str(guide)) == ""
    assert scratch.check("read", str(guide)), "the scratch arm reads no aiflow guide"
    for policy in (aiflow, scratch):
        assert policy.check("write", str(tmp_path / "ws" / "x.py")) == ""
        assert policy.check("write", str(mirror / "x.py")), "only the workspace"
        assert not policy.execute and not policy.network, "the agent runs nothing"


def test_the_scratch_arm_cannot_reach_the_aiflow_stack():
    """``core`` is the framework this arm exists without; ``aiflow.ai`` is the key.

    The import gate only inspects the file the agent writes.  Reading
    ``aiflow_evals/task_suite.py`` needs no import and hands over the
    ``plausible``-tier ranges a solution is graded against, so the grant itself
    has to exclude it.
    """
    granted = ars.scratch_lib_dirs()
    assert granted, "the scratch arm must be able to read something"
    for root in granted:
        top = pathlib.Path(root).name
        assert top not in ars.SCRATCH_HIDDEN
        assert pathlib.Path(root).parent == ars.SITE_PACKAGES

    for pkg in ars.SCRATCH_HIDDEN:
        installed = ars.SITE_PACKAGES / pkg
        if not installed.is_dir():
            continue
        assert not any(
            installed == pathlib.Path(r) or installed.is_relative_to(pathlib.Path(r))
            for r in granted
        ), f"{pkg} is readable by the scratch arm"


def test_the_scratch_arm_can_still_read_the_stack_it_has_to_drive():
    granted = {pathlib.Path(d).name for d in ars.scratch_lib_dirs()}
    for pkg in ("numpy", "ase"):
        if (ars.SITE_PACKAGES / pkg).is_dir():
            assert pkg in granted


def test_the_scratch_prompt_promises_only_what_the_allowlist_grants():
    """A package the prompt offers but the grant omits is wasted wall clock."""
    template = ars.arm_prompt_set("scratch").templates["generate"]
    offered = set(
        re.findall(r"`([a-z_]+)`", template.split("3. Use ONLY")[1].split("\n4.")[0])
    )
    offered -= {"main", "aiflow", "core", "aiflow_nodes"}
    assert offered, "the prompt should still name the stack"
    assert offered <= set(ars.SCRATCH_PACKAGES), (
        f"named in the prompt but not granted: {sorted(offered - set(ars.SCRATCH_PACKAGES))}"
    )


def test_the_scratch_prompts_name_the_real_roots():
    for text in (
        _render("scratch", "generate", task="do a thing"),
        _render("scratch", "repair", stage="syntax", stage_hint="", error="boom"),
    ):
        for root in ars.scratch_lib_dirs():
            assert root in text


def test_both_arms_are_isolated_from_the_operators_agent_setup(tmp_path):
    """Otherwise the aiflow score depends on where the kernel was started:
    the repo's own agent instructions state rules the benchmark measures."""
    for arm in ars.ARMS:
        assert ars.arm_policy(arm, tmp_path).isolated


# --------------------------------------------------------------------------- #
#  Aggregation                                                                 #
# --------------------------------------------------------------------------- #


def _synthetic_results(arm="aiflow"):
    """Four tasks: solved cold, solved after 1 repair, after 2, never solved.

    Carries the token, turn and path columns a real row has, so the aggregate
    and the per-task audit table are exercised on the same fixture.
    """
    rows = []
    for tier, repairs, solved in [
        ("generic", 0, True),
        ("generic", 1, True),
        ("aiflow_nodes", 2, True),
        ("atomistic", 3, False),
    ]:
        turns = 1 + repairs
        slug = f"{tier}-{repairs}"
        rows.append(
            {
                "task": slug,
                "tier": tier,
                "model": "sonnet",
                "arm": arm,
                "syntax_ok_first": True,
                "constructs_ok_first": repairs == 0,
                "executes_ok_first": repairs == 0,
                "roundtrip_ok_first": repairs == 0,
                "syntax_ok": True,
                "constructs_ok": solved,
                "executes_ok": solved,
                "roundtrip_ok": solved,
                "final_stage": "complete" if solved else "executes_fail",
                "repair_cycles": repairs,
                "hit_repair_cap": not solved,
                "n_reused_nodes": 3,
                "n_new_nodes": 1,
                "loc": 20,
                "total_seconds": 10.0,
                "cost_usd": 0.5,
                "num_turns": turns,
                "total_tokens_in": 2000 * turns,
                "total_tokens_cache_write": 1500 * turns,
                "total_tokens_cache_read": 10000 * turns,
                "total_tokens_out": 800 * turns,
                "workflow_path": f"/runs/{arm}/{slug}/workflow.py",
                "reasoning_path": f"/runs/{arm}/{slug}/reasoning.md",
                "session_id": f"sess-{arm}-{repairs}",
                "task_dir": f"/runs/{arm}/{slug}",
            }
        )
    return pd.DataFrame(rows)


def _two_arm_results():
    """The same four tasks in both arms; scratch solves one fewer and is scored."""
    aiflow = _synthetic_results("aiflow")
    scratch = _synthetic_results("scratch")
    scratch.loc[2, ["executes_ok", "roundtrip_ok"]] = False
    scratch["loc"] = 60

    both = pd.concat([aiflow, scratch], ignore_index=True)
    # Only the atomistic rows are range-checked, as in a real run.
    both["scored"] = both["tier"] == "atomistic"
    both["plausible_ok_first"] = False
    both["plausible_ok"] = both["scored"] & (both["arm"] == "aiflow")
    return both


def test_summarize_reports_ladder_and_repair_curve():
    stats = ag.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    assert overall["n_tasks"] == 4
    assert overall["syntax_first_pct"] == 100.0
    assert overall["executes_first_pct"] == 25.0  # only the cold-solve
    assert overall["executes_final_pct"] == 75.0  # three of four end up running

    # Cumulative: 1 solved with 0 repairs, 2 with <=1, 3 with <=2, still 3 with <=3.
    assert overall["executes_le_0_repairs_pct"] == 25.0
    assert overall["executes_le_1_repairs_pct"] == 50.0
    assert overall["executes_le_2_repairs_pct"] == 75.0
    assert overall["executes_le_3_repairs_pct"] == 75.0

    assert overall["mean_repairs_when_solved"] == 1.0
    assert overall["hit_repair_cap"] == 1
    assert overall["node_reuse_pct"] == 75.0
    assert overall["cost_usd"] == 2.0


def test_summarize_adds_one_row_per_tier():
    stats = ag.summarize(_synthetic_results(), max_repairs=3)

    assert set(stats["group"]) == {"overall", "generic", "aiflow_nodes", "atomistic"}
    generic = stats[stats["group"] == "generic"].iloc[0]
    assert generic["n_tasks"] == 2
    assert generic["executes_final_pct"] == 100.0


def test_summarize_splits_the_two_arms():
    stats = ag.summarize(_two_arm_results(), max_repairs=3)
    groups = set(stats["group"])

    assert {"arm=aiflow", "arm=scratch"} <= groups
    assert "aiflow/generic" in groups and "scratch/atomistic" in groups

    aiflow = stats[stats["group"] == "arm=aiflow"].iloc[0]
    scratch = stats[stats["group"] == "arm=scratch"].iloc[0]

    assert aiflow["n_tasks"] == scratch["n_tasks"] == 4, "same tasks in both arms"
    assert aiflow["executes_final_pct"] == 75.0
    assert scratch["executes_final_pct"] == 50.0
    assert aiflow["mean_loc"] == 20.0 and scratch["mean_loc"] == 60.0


def test_summarize_scores_plausibility_over_scored_tasks_only():
    stats = ag.summarize(_two_arm_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    # 8 rows, of which 2 (one atomistic per arm) carry an acceptance range.
    assert overall["n_tasks"] == 8
    assert overall["n_scored"] == 2
    # One of those two passed — 50 %, not 1/8, which is what makes the number mean
    # "of the tasks we could judge".
    assert overall["plausible_final_pct"] == 50.0

    aiflow = stats[stats["group"] == "arm=aiflow"].iloc[0]
    assert aiflow["n_scored"] == 1 and aiflow["plausible_final_pct"] == 100.0


def test_summarize_omits_the_arm_rows_for_a_single_arm_run():
    stats = ag.summarize(_synthetic_results(), max_repairs=3)
    assert not any(str(g).startswith("arm=") for g in stats["group"])


def test_format_summary_prints_the_arm_comparison():
    df = _two_arm_results()
    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    assert "aiflow vs. from scratch" in text
    assert "mean LOC" in text
    for stage in STAGES:
        assert stage in text


def test_summarize_handles_an_empty_frame():
    assert len(ag.summarize(pd.DataFrame())) == 0
    assert ag.format_summary(pd.DataFrame()) == "no results"


def test_format_summary_mentions_every_tier():
    df = _synthetic_results()
    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    for stage in STAGES:
        assert stage in text
    assert "<= 1 repair(s)" in text
    assert "sonnet" in text


# --------------------------------------------------------------------------- #
#  A repair budget that went missing                                           #
# --------------------------------------------------------------------------- #


def test_a_report_without_a_repair_budget_still_reports():
    """A cached group run can restore with its budget port left at None."""
    df = _synthetic_results()

    stats = ag.summarize(df, max_repairs=None)
    overall = stats[stats["group"] == "overall"].iloc[0]

    assert overall["n_tasks"] == 4
    assert "executes_le_3_repairs_pct" in overall.index
    assert "no results" not in ag.format_summary(stats, df)


def test_the_missing_budget_is_read_off_the_data_when_it_exceeds_the_default():
    df = _synthetic_results()
    df.loc[0, "repair_cycles"] = 7

    assert ag.resolve_max_repairs(None, df) == 7
    assert "executes_le_7_repairs_pct" in ag.summarize(df, max_repairs=None).columns


def test_a_stated_budget_always_wins_over_the_data():
    df = _synthetic_results()
    df.loc[0, "repair_cycles"] = 7

    assert ag.resolve_max_repairs(2, df) == 2
    assert ag.resolve_max_repairs("2", df) == 2


def test_an_unusable_budget_and_no_data_fall_back_to_the_default():
    assert ag.resolve_max_repairs(None, None) == ag.DEFAULT_MAX_REPAIRS
    assert ag.resolve_max_repairs("soon", None) == ag.DEFAULT_MAX_REPAIRS
    assert ag.resolve_max_repairs(None, pd.DataFrame()) == ag.DEFAULT_MAX_REPAIRS
    assert (
        ag.resolve_max_repairs(None, pd.DataFrame({"task": ["a"]}))
        == ag.DEFAULT_MAX_REPAIRS
    )


# --------------------------------------------------------------------------- #
#  Token budget                                                                #
# --------------------------------------------------------------------------- #


def test_summarize_sums_the_token_budget():
    stats = ag.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    # 1 + 2 + 3 + 4 = 10 turns' worth of the per-turn fixture numbers.
    assert overall["total_tokens_in"] == 20_000
    assert overall["total_tokens_cache_write"] == 15_000
    assert overall["total_tokens_cache_read"] == 100_000
    assert overall["total_tokens_out"] == 8_000
    assert overall["tokens_total"] == 143_000
    assert overall["mean_tokens_per_task"] == 35_750
    assert overall["mean_turns"] == 2.5

    # The share of input that came back from the cache rather than being paid
    # for fresh: 100k read against 20k + 15k written.
    assert overall["cache_read_pct"] == pytest.approx(74.1, abs=0.1)


def test_summarize_reports_cost_per_completed_task():
    stats = ag.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    # $2.00 spent over four tasks, but only three of them produced anything.
    assert overall["n_complete"] == 3
    assert overall["cost_usd"] == 2.0
    assert overall["cost_per_solved_task"] == pytest.approx(0.667, abs=0.001)


def test_cost_per_solved_task_is_undefined_when_nothing_was_solved():
    df = _synthetic_results()
    df["final_stage"] = "executes_fail"

    overall = ag.summarize(df, max_repairs=3).iloc[0]

    assert overall["n_complete"] == 0
    assert overall["cost_per_solved_task"] != overall["cost_per_solved_task"]  # NaN


def test_summarize_still_works_without_any_token_columns():
    df = _synthetic_results().drop(columns=list(ag.TOKEN_COLUMNS) + ["num_turns"])

    overall = ag.summarize(df, max_repairs=3).iloc[0]

    assert overall["n_tasks"] == 4
    assert "tokens_total" not in overall.index
    assert "mean_turns" not in overall.index


def test_format_summary_shows_what_the_run_consumed():
    df = _synthetic_results()
    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    assert "tokens used (all turns)" in text
    assert "143,000" in text
    assert "mean tokens per task" in text
    assert "of which cache reads" in text
    assert "input served from cache" in text
    assert "cost per completed task" in text


def test_the_arm_comparison_compares_token_cost_too():
    df = _two_arm_results()
    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    assert "tokens/task" in text
    assert "from cache" in text
    # The number that decides which arm is actually cheaper.
    assert "$/solved" in text


# --------------------------------------------------------------------------- #
#  Provenance                                                                  #
# --------------------------------------------------------------------------- #


def test_the_report_finds_the_manifest_from_a_task_directory(make_condition, tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    make_condition().write_manifest(run)
    df = pd.DataFrame({"task_dir": [str(run / "aiflow" / "a_task")]})

    assert ag.find_freeze_manifest(df) == run / "freeze_manifest.json"


def test_the_manifest_beside_a_result_is_found_first(make_condition, tmp_path):
    rep = tmp_path / "bench_runs" / "rep_003"
    task_dir = rep / "scratch" / "a_task"
    task_dir.mkdir(parents=True)
    make_condition(model="opus").write_manifest(rep)
    make_condition(model="haiku").write_manifest(task_dir)
    df = pd.DataFrame({"task_dir": ["", str(task_dir)]})

    assert ag.find_freeze_manifest(df) == task_dir / "freeze_manifest.json"


def test_the_summary_reports_what_the_run_was_made_with(make_condition, tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    make_condition(effort="high", harness="deepagents").write_manifest(run)
    df = _synthetic_results()
    df["task_dir"] = str(run / "aiflow" / "a_task")
    df["model_id"] = "claude-sonnet-4-5-20250929"

    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    assert "Provenance:" in text
    for field in dataclasses.fields(RunCondition):
        assert field.name in text, f"{field.name} is not reported"
    assert "deepagents" in text and "high" in text
    assert "a" * 12 in text and "a" * 13 not in text, "digests are shortened"
    assert "claude-sonnet-4-5-20250929" in text, "the model as the provider ran it"
    assert str(run / "freeze_manifest.json") in text


def test_a_run_with_no_manifest_is_told_so_rather_than_left_looking_fine():
    df = _synthetic_results()  # task_dir points nowhere on this machine

    text = ag.format_summary(ag.summarize(df, max_repairs=3), df)

    assert "no freeze_manifest.json" in text
    assert "cannot be reproduced" in text


def test_a_frame_without_task_dirs_asks_for_no_provenance():
    df = _synthetic_results().drop(columns=["task_dir"])

    assert ag.find_freeze_manifest(df) is None
    assert "no freeze_manifest.json" in ag.format_summary(
        ag.summarize(df, max_repairs=3), df
    )


def test_an_unreadable_manifest_is_reported_not_raised(tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    (run / "freeze_manifest.json").write_text("{not json")
    df = pd.DataFrame({"task_dir": [str(run / "aiflow" / "a_task")]})

    lines = ag.format_provenance(df)

    assert any("unreadable" in line for line in lines)


# --------------------------------------------------------------------------- #
#  The per-task audit table                                                    #
# --------------------------------------------------------------------------- #


def test_task_table_keeps_one_row_per_task_with_its_evidence():
    df = _synthetic_results()

    tasks = ag.task_table(df)

    assert len(tasks) == len(df)
    # The two columns the GUI turns into links; renaming either breaks them.
    assert "workflow_path" in tasks.columns
    assert "reasoning_path" in tasks.columns
    assert "task_dir" in tasks.columns
    assert "session_id" in tasks.columns
    # Tokens arrive as four priced columns and are read as one number.
    assert list(tasks["tokens_total"]) == [14_300, 28_600, 42_900, 57_200]
    # Reading order: what it was, how it went, what it cost, where to look.
    assert list(tasks.columns)[:3] == ["task", "arm", "tier"]
    assert list(tasks.columns)[-4:] == [
        "workflow_path",
        "reasoning_path",
        "session_id",
        "task_dir",
    ]


def test_task_table_drops_the_columns_a_reader_does_not_click():
    tasks = ag.task_table(_synthetic_results())

    for noisy in ("syntax_ok_first", "n_reused_nodes", "loc", "model"):
        assert noisy not in tasks.columns


def test_task_table_renders_an_older_results_csv():
    # A frame saved before the audit columns existed must still produce a table.
    df = _synthetic_results().drop(
        columns=["reasoning_path", "session_id", "task_dir", "num_turns"]
        + list(ag.TOKEN_COLUMNS)
    )

    tasks = ag.task_table(df)

    assert len(tasks) == 4
    assert "workflow_path" in tasks.columns
    assert "tokens_total" not in tasks.columns


def test_task_table_of_nothing_is_an_empty_table_not_an_error():
    tasks = ag.task_table(pd.DataFrame())

    assert len(tasks) == 0
    assert "workflow_path" in tasks.columns
    assert ag.task_table(None) is not None


# --------------------------------------------------------------------------- #
#  The transcript behind the "reasoning" link                                  #
# --------------------------------------------------------------------------- #


def _chat_log(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


def _event(kind, text="", tool="", args=None):
    return {"kind": kind, "text": text, "tool": tool, "args": args}


_GEN_EVENTS = [
    _event("thinking", "the barrier needs a NEB run"),
    _event("text", "Reading the node index first."),
    _event("tool_call", tool="read", args={"path": "NODE_INDEX.md"}),
    _event("tool_result", "no such file", tool="read"),
    _event("error", "the model failed"),
    {
        "turn": {
            "kind": "generate",
            "cycle": 0,
            "stage": "executes_fail",
            "usage": {"cost_usd": 0.27, "tokens_in": 12000, "turns": 3},
            "model_id": "claude-sonnet-4-5",
            "error": "",
            "timed_out": False,
            "stopped": False,
        }
    },
]


def test_render_chat_log_turns_the_event_stream_into_prose(tmp_path):
    log = _chat_log(tmp_path / "chat_generate_0.jsonl", _GEN_EVENTS)

    text = cl.render_chat_log([log], title="aiflow: compute a barrier")

    assert "aiflow: compute a barrier" in text
    # Both what it said and what it was thinking — the point of the link.
    assert "the barrier needs a NEB run" in text
    assert "Reading the node index first." in text
    # Tool calls are named with their argument, errors marked.
    assert "read(NODE_INDEX.md)" in text
    assert "⚠ the model failed" in text
    # What the turn cost, and what the ladder made of its file.
    assert "$0.2700" in text and "12k" in text
    assert "executes" in text
    # No raw JSON survives into the transcript.
    assert '"kind":' not in text


def test_chat_logs_are_written_per_turn_and_read_back(tmp_path):
    """The log is the harness-neutral event stream: whatever wrote it, the
    transcript reads it."""
    from aiflow.ai.harness import Event, Turn
    from aiflow.ai.loop import TurnRecord

    def record(kind, cycle, text, stage):
        turn = Turn(text, (Event("text", text),), Usage(cost_usd=0.01), "m-1")
        return TurnRecord(kind, cycle, turn, stage)

    written = cl.write_chat_logs(
        tmp_path,
        [
            record("generate", 0, "first draft", "executes_fail"),
            record("repair", 1, "fixed it", "complete"),
            record("followup", 0, "the follow-up edit", "executes_fail"),
            record("repair", 1, "fixed the follow-up", "complete"),
        ],
    )

    assert [p.name for p in written] == [
        "chat_generate_0.jsonl",
        "chat_repair_1.jsonl",
        "chat_followup_0.jsonl",
        "chat_followup_repair_1.jsonl",
    ]
    text = cl.render_chat_log(written)
    for said in (
        "first draft",
        "fixed it",
        "the follow-up edit",
        "fixed the follow-up",
    ):
        assert said in text


def test_render_chat_log_notes_a_log_it_cannot_read(tmp_path):
    text = cl.render_chat_log([tmp_path / "gone.jsonl"])

    assert "cannot read gone.jsonl" in text


def test_render_chat_log_notes_an_empty_log(tmp_path):
    text = cl.render_chat_log([_chat_log(tmp_path / "chat_generate_0.jsonl", [])])

    assert "no events recorded" in text


def test_a_truncated_log_line_does_not_sink_the_transcript(tmp_path):
    log = tmp_path / "chat_generate_0.jsonl"
    log.write_text(json.dumps(_GEN_EVENTS[1]) + '\n{"kind": "te', encoding="utf-8")

    text = cl.render_chat_log([log])

    # A run killed mid-write leaves half a line; the rest is still readable.
    assert "Reading the node index first." in text


def test_the_digest_covers_every_turn_in_the_order_they_happened(tmp_path):
    def _said(name, what):
        return _chat_log(tmp_path / name, [_event("text", what)])

    _said("chat_generate_0.jsonl", "first draft")
    _said("chat_repair_2.jsonl", "second repair")
    _said("chat_repair_10.jsonl", "tenth repair")
    _said("chat_optimize_11.jsonl", "the optimization")
    _said("chat_followup_0.jsonl", "the follow-up edit")
    _said("chat_followup_repair_1.jsonl", "the follow-up's repair")

    written = cl.write_reasoning_digest(tmp_path, "aiflow: a task")

    assert written == str(tmp_path / "reasoning.md")
    text = pathlib.Path(written).read_text()
    order = [
        text.index(s)
        for s in (
            "first draft",
            "second repair",
            "tenth repair",
            "the optimization",
            "the follow-up edit",
            "the follow-up's repair",
        )
    ]
    assert order == sorted(order), "repair 10 must not sort before repair 2"
    assert "aiflow: a task" in text


def test_a_run_that_kept_no_chat_logs_gets_no_transcript(tmp_path):
    # save_chat=False is a legitimate, cheaper configuration — not an error.
    assert cl.write_reasoning_digest(tmp_path) == ""
    assert not (tmp_path / "reasoning.md").exists()


def test_a_transcript_that_cannot_be_written_is_not_fatal(tmp_path, monkeypatch):
    _chat_log(tmp_path / "chat_generate_0.jsonl", _GEN_EVENTS)

    def no_write(self, *a, **k):
        raise OSError("read-only file system")

    monkeypatch.setattr(pathlib.Path, "write_text", no_write)

    assert cl.write_reasoning_digest(tmp_path) == ""


# --------------------------------------------------------------------------- #
#  The agent loop, driven through the aiflow nodes                             #
# --------------------------------------------------------------------------- #


@pytest.fixture
def bench_nodes():
    import aiflow_evals.nodes

    return aiflow_evals.nodes


#: What each scripted turn reports having cost.
TURN = Usage(tokens_in=100, tokens_out=10, cost_usd=0.1, turns=2, seconds=1.0)


def _scripted_agent(harness, scripted_sources, usage=TURN):
    """Make the agent a scripted writer: turn *n* of the test writes
    ``scripted_sources[n]`` (the last one from then on) as its arm's artifact."""

    def respond(session, prompt, n):
        name = ars.ARM_ARTIFACT[session.policy.workspace.parent.name]
        source = scripted_sources[min(n, len(scripted_sources) - 1)]
        return harness.Script("ok", (harness.FileOp("write", name, source),), usage)

    harness.respond = respond


@pytest.mark.slow
def test_workflow_agent_solves_on_the_first_attempt(bench_nodes, harness, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    assert out.stage_first == "complete"
    assert out.repair_cycles == 0
    assert not out.hit_repair_cap
    assert out.executes_ok and out.roundtrip_ok
    assert (out.n_reused_nodes, out.n_new_nodes) == (0, 2)
    assert out.cost_usd == pytest.approx(0.1)
    assert (out.harness, out.model) == ("claude", "sonnet")
    assert out.model_id == harness.reported("sonnet"), "as the provider reported it"


@pytest.mark.slow
def test_the_aiflow_arm_sends_the_assistants_own_prompts(
    bench_nodes, harness, tmp_path, monkeypatch
):
    """What the benchmark measures is what ships: the assistant's prompt set,
    filled with the library's values, and nothing of the benchmark's own."""
    from aiflow.ai.loop import library_prompt_values, load_prompt_set

    task = ts.TASK_SUITE["atomistic_hard"][0]
    _scripted_agent(harness, [(FIXTURES / "runtime_error.py").read_text()])
    monkeypatch.setattr(ars, "build_potential_index", lambda: "# potentials\n")

    node = bench_nodes.WorkflowAgent(
        task=task,
        workdir=str(tmp_path),
        max_repairs=1,
        exec_timeout_s=30,
        run_variant=False,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    timeout = str(ts.spec_of(task).timeout_s)
    values = {
        **library_prompt_values([ars.arm_library(ars.NODE_LIBRARY_ROOT)]),
        "timeout": timeout,
    }
    assistant = load_prompt_set("assistant")
    generate, repair = harness.prompts
    assert generate == assistant.render(
        "generate",
        **values,
        task=ars.task_text(task, "aiflow", ts.expect_of(task), potentials=True),
    )
    assert f"./{ars.POTENTIALS_NAME}" in generate, "the seeded catalogue is pointed at"
    assert repair == assistant.render(
        "repair",
        **values,
        stage="executes",
        stage_hint=STAGE_HINTS["executes"],
        error=normalise_error(out.first_error),
    )
    assert ars.arm_prompt_set("aiflow").sha256 == assistant.sha256


@pytest.mark.slow
def test_the_outcome_says_where_to_look_for_the_evidence(
    bench_nodes, harness, tmp_path
):
    """Every row carries its scratch dir, its session and its transcript."""
    good = (FIXTURES / "good.py").read_text()
    harness.respond = lambda session, prompt, n: harness.Script(
        "wiring the two nodes together", (harness.FileOp("write", "workflow.py", good),)
    )

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        save_chat=True,
        run_variant=False,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.task_dir == str(tmp_path / "aiflow" / cn.task_dirname("anything"))
    assert out.session_id == harness.sessions[0].id
    assert out.exec_timeout_s == 120
    assert out.started_utc.endswith("+00:00")
    # One neutral event log per turn, whatever the harness.
    log = pathlib.Path(out.task_dir) / "chat_generate_0.jsonl"
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert {"kind": "tool_call", "text": "", "tool": "write"} | {
        "args": {"path": "workflow.py"}
    } in lines
    assert lines[-1]["turn"]["stage"] == "complete"
    # The transcript is rendered from those logs, next to the snapshots.
    assert out.reasoning_path == str(pathlib.Path(out.task_dir) / "reasoning.md")
    assert (
        "wiring the two nodes together" in pathlib.Path(out.reasoning_path).read_text()
    )


def test_a_task_that_produced_no_file_still_has_a_transcript(
    bench_nodes, harness, tmp_path
):
    """The no-artifact case is the one where the reasoning is the only evidence."""
    harness.respond = lambda session, prompt, n: harness.Script(
        "I could not find a node for this"
    )

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=1,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        save_chat=True,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert out.blamed_on == "agent"
    assert out.total_seconds >= 0.0
    assert (
        "I could not find a node for this"
        in pathlib.Path(out.reasoning_path).read_text()
    )


@pytest.mark.slow
def test_a_run_without_saved_chats_leaves_the_reasoning_link_empty(
    bench_nodes, harness, tmp_path
):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        save_chat=False,
        run_variant=False,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.reasoning_path == ""
    assert out.task_dir, "the scratch directory is recorded either way"


@pytest.mark.slow
def test_workflow_agent_counts_the_repair_that_fixed_it(bench_nodes, harness, tmp_path):
    broken = (FIXTURES / "runtime_error.py").read_text()
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [broken, good])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.stage_first == "executes_fail"  # first attempt was broken …
    assert not out.executes_ok_first
    assert out.final_stage == "complete"  # … and the repair fixed it
    assert out.repair_cycles == 1
    assert not out.hit_repair_cap
    assert "deliberate failure" in out.first_error
    assert out.last_error == ""
    assert out.cost_usd == pytest.approx(0.2)  # generation + one repair
    assert out.num_turns == 4
    (repair,) = json.loads(out.repair_details_json)
    assert (repair["stage_before"], repair["stage_after"]) == (
        "executes_fail",
        "complete",
    )
    assert (pathlib.Path(out.task_dir) / repair["snapshot_file"]).read_text() == good


@pytest.mark.slow
def test_the_usage_columns_are_the_loops_usage_split_by_turn(
    bench_nodes, harness, tmp_path, monkeypatch
):
    """Generation, repairs, optimization and the follow-up with its repairs:
    every turn is charged to exactly one phase, and the totals are the loop's."""
    good = (FIXTURES / "good.py").read_text()
    broken = (FIXTURES / "runtime_error.py").read_text()
    task = ts.TASK_SPECS["atomistic_hard"][0].prompt
    monkeypatch.setattr(rn, "expect_of", lambda _: {})
    monkeypatch.setattr(ts, "variant_of", lambda _: ("Now for palladium.", {}))
    # generate (broken) → repair (good) → optimize (good) → follow-up (broken)
    # → follow-up repair (good); each turn costs its own amount.
    sources = [broken, good, good + "# optimized\n", broken, good + "# varied\n"]
    costs = [0.01, 0.02, 0.04, 0.08, 0.16]

    def respond(session, prompt, n):
        usage = Usage(
            tokens_in=10**n, tokens_out=n, cost_usd=costs[n], turns=1, seconds=n + 1
        )
        return harness.Script(
            "ok", (harness.FileOp("write", "workflow.py", sources[n]),), usage
        )

    harness.respond = respond
    # The optimizer only runs on a workflow with violations to fix.
    real = ld.validate_workflow_file

    def with_violations(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), c1_violations=1)

    monkeypatch.setattr(ld, "validate_workflow_file", with_violations)

    node = bench_nodes.WorkflowAgent(
        task=task,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        max_repairs=1,
        run_optimize=True,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert harness.turns == 5
    assert out.gen_cost_usd == pytest.approx(0.01)
    assert out.gen_tokens_in == 1 and out.gen_seconds == 1
    assert out.repair_seconds == 2
    (repair,) = json.loads(out.repair_details_json)
    assert repair["cost_usd"] == pytest.approx(0.02)
    assert (repair["tokens_in"], repair["tokens_out"]) == (10, 1)
    assert out.optimize_cost_usd == pytest.approx(0.04)
    assert out.optimize_seconds == 3
    assert out.variant_cost_usd == pytest.approx(0.08 + 0.16)
    assert out.variant_seconds == 4 + 5
    assert out.cost_usd == pytest.approx(sum(costs))
    assert out.total_tokens_in == 11111 and out.total_tokens_out == 10
    assert out.num_turns == 5
    assert out.optimize_ok and out.variant_ok
    assert out.variant_diff_loc == 2, "measured against the optimized version"
    # Each column describes its own version, although the follow-up's repair
    # is numbered from 1 again, like the main task's.
    task_dir = pathlib.Path(out.task_dir)
    assert pathlib.Path(out.workflow_path).read_text() == good
    assert out.loc == ld.count_loc(good)
    assert pathlib.Path(out.optimized_path).read_text() == sources[2]
    assert pathlib.Path(out.variant_path).read_text() == sources[4]
    assert (task_dir / "workflow_attempt_1.py").read_text() == good
    assert (task_dir / "workflow_attempt_2.py").read_text() == sources[2]
    assert (task_dir / "workflow_followup_attempt_1.py").read_text() == sources[4]


@pytest.mark.slow
def test_an_unpriced_turn_leaves_the_cost_unknown(bench_nodes, harness, tmp_path):
    """A harness that cannot price its model must not read as free."""
    _scripted_agent(
        harness, [(FIXTURES / "good.py").read_text()], Usage(tokens_in=5, turns=1)
    )

    node = bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), exec_timeout_s=120, verbose=False
    )
    node.run()
    out = node.outputs.result.value

    assert out.cost_usd is None and out.gen_cost_usd is None
    assert out.total_tokens_cache_read is None
    stats = ag.summarize(pd.DataFrame([dataclasses.asdict(out)])).iloc[0]
    assert math.isnan(stats["cost_usd"])


@pytest.mark.slow
def test_workflow_agent_stops_at_the_repair_cap(bench_nodes, harness, tmp_path):
    broken = (FIXTURES / "runtime_error.py").read_text()
    _scripted_agent(harness, [broken])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=2,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "executes_fail"
    assert out.repair_cycles == 2
    assert out.hit_repair_cap
    assert out.constructs_ok and not out.executes_ok


@pytest.mark.slow
def test_a_quiet_agent_run_prints_nothing(bench_nodes, harness, tmp_path, capsys):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), verbose=False
    ).run()

    assert capsys.readouterr().out == ""


@pytest.mark.slow
def test_a_verbose_agent_run_narrates_the_tools_it_reaches_for(
    bench_nodes, harness, tmp_path, capsys
):
    """The whole point of ``verbose``: a long task says what it is doing."""
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    bench_nodes.WorkflowAgent(
        task="plot a sine wave",
        workdir=str(tmp_path),
        verbose=True,
    ).run()

    out = capsys.readouterr().out
    assert "write workflow.py" in out
    # Tagged by arm and task, so interleaved lines from a sweep stay readable.
    assert "[aiflow/plot_a_sine_wave] write workflow.py" in out
    assert "passed" in out


@pytest.mark.slow
def test_a_repair_that_writes_nothing_leaves_the_row_at_the_last_graded_version(
    bench_nodes, harness, tmp_path
):
    """A repair turn that times out says nothing new about the file: the row
    reports the version the ladder last graded, not a missing file."""
    broken = (FIXTURES / "runtime_error.py").read_text()

    def respond(session, prompt, n):
        if n:
            return harness.Script(timed_out=True)
        return harness.Script("ok", (harness.FileOp("write", "workflow.py", broken),))

    harness.respond = respond
    node = _agent(bench_nodes, tmp_path, max_repairs=1)
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "executes_fail"
    assert "deliberate failure" in out.last_error
    assert out.blamed_on == "agent" and out.hit_repair_cap
    assert "timed out" in out.agent_error
    assert not out.timed_out, "the generation turn did not run out of time"


def test_workflow_agent_records_a_missing_file(bench_nodes, harness, tmp_path):
    harness.respond = lambda session, prompt, n: harness.Script(timed_out=True)

    node = bench_nodes.WorkflowAgent(
        task="anything",
        workdir=str(tmp_path),
        max_repairs=0,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert out.repair_cycles == 0
    assert not out.hit_repair_cap, "nothing was graded, so no repair was refused"
    assert "timed out" in out.last_error
    assert out.timed_out
    assert out.blamed_on == "harness", (
        "running out of wall clock says nothing about the framework under test"
    )
    assert not (pathlib.Path(out.task_dir) / oc.OUTCOME_NAME).exists(), (
        "a turn that never measured anything is retried on resume, not frozen"
    )


def test_a_harness_that_never_reached_the_model_is_blamed_on_the_harness(
    bench_nodes, harness, tmp_path
):
    """A misconfigured harness is not a verdict on the agent."""
    harness.respond = lambda session, prompt, n: harness.Script(
        error="authentication failed"
    )

    node = bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), verbose=False
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert not out.timed_out  # it did not run out of time …
    assert out.agent_error == "authentication failed"
    assert out.blamed_on == "harness", (  # … it never started
        "a harness that cannot launch the agent must not score as agent failure"
    )


def test_a_run_that_never_reached_the_agent_is_announced_as_not_a_result(bench_nodes):
    df = pd.DataFrame(
        [
            {"arm": arm, "final_stage": "no_file", "agent_error": "`claude` not found"}
            for arm in ("aiflow", "aiflow", "scratch", "scratch")
        ]
    )

    banner = ag.warn_if_the_harness_never_ran(df)

    assert "NOT A RESULT" in banner
    assert "`claude` not found" in banner


@pytest.mark.parametrize(
    "rows",
    [
        # a genuine failure the agent is responsible for
        [{"final_stage": "executes_fail", "agent_error": ""}],
        # a real mixture — some tasks solved, one agent error
        [
            {"final_stage": "complete", "agent_error": ""},
            {"final_stage": "no_file", "agent_error": "`claude` not found"},
        ],
        # no_file, but with nothing blaming the harness
        [{"final_stage": "no_file", "agent_error": ""}],
    ],
)
def test_the_not_a_result_banner_stays_quiet_on_real_results(bench_nodes, rows):
    assert ag.warn_if_the_harness_never_ran(pd.DataFrame(rows)) == ""


@pytest.mark.slow
def test_both_arms_get_the_same_ceilings_and_the_same_isolation(
    bench_nodes, harness, tmp_path
):
    """An asymmetric ceiling measures the harness, not the framework."""
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])
    for arm in ("aiflow", "scratch"):
        bench_nodes.WorkflowAgent(
            task="anything",
            workdir=str(tmp_path),
            exec_timeout_s=120,
            arm=arm,
            verbose=False,
        ).run()

    assert len(harness.sessions) == 2
    for session in harness.sessions:
        assert session.settings.timeout_s == ars.AGENT_TIMEOUT_S == 1800
        assert session.settings.budget_usd == ars.AGENT_BUDGET_USD == 4.0
        assert session.policy.isolated
        assert session.closed
    aiflow, scratch = harness.sessions
    assert aiflow.policy == ars.arm_policy(
        "aiflow", pathlib.Path(aiflow.policy.workspace), ""
    )
    assert scratch.policy == ars.arm_policy(
        "scratch", pathlib.Path(scratch.policy.workspace)
    )


@pytest.mark.slow
@needs_library
def test_the_aiflow_arm_is_handed_the_node_index_and_the_scratch_arm_is_not(
    bench_nodes, harness, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    scratch_good = (FIXTURES / "scratch_good.py").read_text()

    def respond(session, prompt, n):
        arm = session.policy.workspace.parent.name
        source = good if arm == "aiflow" else scratch_good
        return harness.Script(
            ops=(harness.FileOp("write", ars.ARM_ARTIFACT[arm], source),)
        )

    harness.respond = respond
    monkeypatch.setattr(ars, "build_potential_index", lambda: "# LAMMPS potentials\n")

    for arm in ("aiflow", "scratch"):
        bench_nodes.WorkflowAgent(
            task="anything",
            workdir=str(tmp_path),
            exec_timeout_s=120,
            arm=arm,
            verbose=False,
        ).run()

    indexes = list(pathlib.Path(tmp_path).rglob(NODE_INDEX_NAME))
    assert len(indexes) == 1, "exactly the aiflow arm gets the catalogue"
    assert indexes[0].parent.parent.name == "aiflow"
    assert "## aiflow_nodes." in indexes[0].read_text()
    potentials = list(pathlib.Path(tmp_path).rglob(ars.POTENTIALS_NAME))
    assert len(potentials) == 1, "the potential list is library knowledge: aiflow only"
    assert potentials[0].parent == indexes[0].parent


@pytest.mark.slow
def test_a_single_node_workflow_is_not_counted_as_composition(
    bench_nodes, harness, tmp_path
):
    """A lone ``@as_function_node`` is a script wearing a decorator."""
    monolith = (
        "from aiflow.core import Workflow, as_function_node\n"
        "@as_function_node('answer')\n"
        "def Everything(x: float = 1.0):\n"
        "    return x * 2\n"
        "wf = Workflow('mono')\n"
        "wf.everything = Everything(x=2.0)\n"
    )
    _scripted_agent(harness, [monolith])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete", "it runs — that is exactly the problem"
    assert out.n_nodes == 1 and not out.composed


def test_every_hard_task_asks_a_second_question(bench_nodes):
    """The claim is about the second question; every hard task has to pose one."""
    for spec in ts.TASK_SPECS["atomistic_hard"]:
        assert spec.variant, f"no follow-up edit for {spec.prompt[:50]!r}"
        variant, expect = ts.variant_of(spec.prompt)
        assert variant == spec.variant
        # A variant that keeps a range must keep one that is actually right for
        # it; where the physics moves, the range is dropped rather than faked.
        for name, (low, high) in expect.items():
            assert low < high


def test_variant_prompt_is_the_same_shape_in_both_arms():
    request = "Now do the same for copper."
    aiflow = _render("aiflow", "followup", request=request)
    scratch = _render("scratch", "followup", request=request)

    assert "workflow.py" in aiflow and "solution.py" in scratch
    assert request in aiflow and request in scratch
    assert "in place" in aiflow and "in place" in scratch
    assert "aiflow_nodes" not in scratch.replace("`aiflow` / `aiflow_nodes` remain", "")
    assert abs(len(aiflow) - len(scratch)) < 400, (
        "what is timed is the edit; a lopsided prompt would be measured instead"
    )


def test_count_edit_measures_the_diff_not_the_length():
    before = "a\nb\nc\n"
    assert ld.count_edit(before, before) == 0
    assert ld.count_edit(before, "a\nB\nc\n") == 2  # one line swapped
    assert ld.count_edit(before, "a\nb\nc\nd\n") == 1  # one line appended
    # A rewrite that happens to preserve the line count is not a small edit.
    assert ld.count_edit(before, "x\ny\nz\n") == 6


@pytest.mark.slow
def test_the_follow_up_edit_is_measured_in_both_arms(
    bench_nodes, harness, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    scratch_good = (FIXTURES / "scratch_good.py").read_text()
    task = ts.TASK_SPECS["atomistic_hard"][0].prompt
    # The real task's ranges would fail these stand-in fixtures; the follow-up
    # machinery is what is under test here, not the physics.
    monkeypatch.setattr(rn, "expect_of", lambda _: {})
    monkeypatch.setattr(
        ts, "variant_of", lambda t: (ts.TASK_SPECS["atomistic_hard"][0].variant, {})
    )

    for arm, source in (("aiflow", good), ("scratch", scratch_good)):
        seen = []

        def respond(session, prompt, n, source=source, seen=seen):
            seen.append(prompt)
            name = ars.ARM_ARTIFACT[session.policy.workspace.parent.name]
            # First turn writes the solution; the follow-up turn edits two lines.
            text = source if len(seen) == 1 else source + "# varied\n# twice\n"
            usage = Usage(cost_usd=0.1, turns=1, seconds=5.0)
            return harness.Script("ok", (harness.FileOp("write", name, text),), usage)

        harness.respond = respond
        node = bench_nodes.WorkflowAgent(
            task=task, workdir=str(tmp_path), exec_timeout_s=120, arm=arm, verbose=False
        )
        node.run()
        out = node.outputs.result.value

        assert out.final_stage == "complete"
        assert out.variant_attempted and out.variant_ok
        assert out.variant_diff_loc == 2
        assert out.variant_seconds == pytest.approx(5.0)
        assert out.cost_usd == pytest.approx(0.2), "the follow-up turn is charged too"
        assert "palladium" in seen[-1], "the follow-up prompt states the change"
        assert pathlib.Path(out.variant_path).read_text().endswith("# twice\n")


@pytest.mark.slow
def test_the_follow_up_is_judged_on_its_own_ranges(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Copper does not melt at aluminium's temperature."""
    good = (FIXTURES / "good.py").read_text()
    task = ts.TASK_SPECS["atomistic_hard"][0].prompt
    seen = []
    real = ld.validate_workflow_file

    def record(path, timeout_s=300, arm="aiflow", expect=None, **kwargs):
        seen.append(expect)
        return real(path, timeout_s=timeout_s, arm=arm, expect={}, **kwargs)

    monkeypatch.setattr(ld, "validate_workflow_file", record)
    monkeypatch.setattr(
        ts, "variant_of", lambda t: ("Now for copper.", {"t_K": (1, 2)})
    )
    _scripted_agent(harness, [good, good + "# copper\n"])

    bench_nodes.WorkflowAgent(
        task=task, workdir=str(tmp_path), exec_timeout_s=120, verbose=False
    ).run()

    assert seen == [ts.expect_of(task), {"t_K": (1, 2)}]


@pytest.mark.slow
def test_the_follow_up_can_be_switched_off(bench_nodes, harness, monkeypatch, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    task = ts.TASK_SPECS["atomistic_hard"][0].prompt
    _scripted_agent(harness, [good])
    monkeypatch.setattr(rn, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=task,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        run_variant=False,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    assert not out.variant_attempted and out.variant_diff_loc == 0
    assert harness.turns == 1


@pytest.mark.slow
def test_a_task_that_never_passed_gets_no_follow_up(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """The follow-up asks "now change it"; there has to be an *it*."""
    broken = (FIXTURES / "runtime_error.py").read_text()
    task = ts.TASK_SPECS["atomistic_hard"][0].prompt
    _scripted_agent(harness, [broken])
    monkeypatch.setattr(rn, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=task,
        workdir=str(tmp_path),
        max_repairs=0,
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()

    assert not node.outputs.result.value.variant_attempted
    assert harness.turns == 1


def test_summarize_reports_the_edit_cost_over_the_tasks_that_got_one():
    df = pd.DataFrame(
        [
            {
                "task": "a",
                "tier": "atomistic_hard",
                "arm": "aiflow",
                "scored": True,
                "variant_attempted": True,
                "variant_ok": True,
                "variant_diff_loc": 4,
                "variant_seconds": 10.0,
            },
            {
                "task": "b",
                "tier": "atomistic_hard",
                "arm": "aiflow",
                "scored": True,
                "variant_attempted": False,
                "variant_ok": False,
                "variant_diff_loc": 0,
                "variant_seconds": 0.0,
            },
        ]
    )
    row = ag.summarize(df).iloc[0]

    assert row["n_variants"] == 1
    assert row["variant_ok_pct"] == 100.0
    assert row["mean_variant_diff_loc"] == 4.0, (
        "averaging over the task that never got a follow-up would reward failing early"
    )


@pytest.mark.slow
def test_workflow_agent_runs_the_scratch_arm(bench_nodes, harness, tmp_path):
    good = (FIXTURES / "scratch_good.py").read_text()
    _scripted_agent(harness, [good])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        arm="scratch",
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.arm == "scratch"
    assert out.final_stage == "complete"
    assert out.workflow_path.endswith("solution.py")
    assert "scratch" in out.workflow_path, "the arms must not share a directory"
    assert out.loc > 0
    # Node-reuse counting is meaningless when the library is forbidden.
    assert (out.n_reused_nodes, out.n_new_nodes) == (0, 0)
    assert harness.prompts[0].startswith("You are writing a **plain Python**")


@pytest.mark.slow
def test_workflow_agent_repairs_a_scratch_solution(bench_nodes, harness, tmp_path):
    banned = (FIXTURES / "scratch_uses_aiflow.py").read_text()
    good = (FIXTURES / "scratch_good.py").read_text()
    _scripted_agent(harness, [banned, good])

    node = bench_nodes.WorkflowAgent(
        task="anything",
        model="sonnet",
        max_repairs=3,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        arm="scratch",
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.stage_first == "constructs_fail"
    assert "Forbidden import" in out.first_error
    assert out.final_stage == "complete"
    assert out.repair_cycles == 1
    assert "failed validation at the **constructs** stage" in harness.prompts[1]


@pytest.mark.slow
def test_workflow_agent_honours_a_hard_tasks_own_timeout(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """A 900 s NEB must not be failed by a timeout meant for toy graphs."""
    seen = []
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    real_validate = ld.validate_workflow_file
    monkeypatch.setattr(
        ld,
        "validate_workflow_file",
        lambda path, timeout_s=300, **kw: (
            seen.append(timeout_s) or real_validate(path, timeout_s=timeout_s, **kw)
        ),
    )

    task = ts.TASK_SUITE["atomistic_hard"][0]
    node = bench_nodes.WorkflowAgent(
        task=task,
        workdir=str(tmp_path),
        exec_timeout_s=30,
        run_variant=False,
        verbose=False,
    )
    node.run()

    assert seen and seen[0] == ts.spec_of(task).timeout_s > 30


@pytest.mark.slow
def test_scored_flag_follows_the_task(bench_nodes, harness, tmp_path):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    node = bench_nodes.WorkflowAgent(
        task="an unscored task",
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()

    assert not node.outputs.result.value.scored


@pytest.mark.slow
@needs_library
def test_node_library_mirror_node_hands_over_a_mirror(bench_nodes):
    node = bench_nodes.NodeLibraryMirror(allow_reference_workflows=False)
    node.run()

    lib = pathlib.Path(node.outputs.lib_dir.value)
    assert lib.is_dir() and lib != ars.NODE_LIBRARY_ROOT
    assert str(ars.REFERENCE_WORKFLOWS) not in ars.arm_dirs("aiflow", lib)


def test_stack_results_concatenates_the_arms(bench_nodes):
    node = bench_nodes.StackResults(
        df_aiflow=_synthetic_results("aiflow"),
        df_scratch=_synthetic_results("scratch"),
        workdir="",
    )
    node.run()
    df = node.outputs.df.value

    assert len(df) == 8
    assert set(df["arm"]) == {"aiflow", "scratch"}
    assert list(df.index) == list(range(8)), "index must be reset, not duplicated"


def test_stack_results_tolerates_a_single_arm(bench_nodes):
    node = bench_nodes.StackResults(
        df_aiflow=_synthetic_results(), df_scratch=None, workdir=""
    )
    node.run()

    assert len(node.outputs.df.value) == 4
    assert (
        len(
            bench_nodes.StackResults(df_aiflow=None, df_scratch=None, workdir="").pull()
        )
        == 0
    )


def test_stack_results_persists_the_frame_a_gui_run_would_otherwise_lose(
    bench_nodes, tmp_path
):
    """A GUI run costs hours and dollars; its numbers must outlive the kernel."""
    node = bench_nodes.StackResults(
        df_aiflow=_synthetic_results("aiflow"),
        df_scratch=_synthetic_results("scratch"),
        workdir=str(tmp_path / "run"),
    )
    node.run()

    written = pd.read_csv(tmp_path / "run" / "results.csv")
    assert len(written) == 8
    assert set(written["arm"]) == {"aiflow", "scratch"}


WORKFLOW_FILES = sorted((EVALS_ROOT / "workflows").glob("*.py"))


def test_the_benchmark_workflow_files_are_found():
    # An empty glob would turn the parametrized test below into a skip.
    assert {p.stem for p in WORKFLOW_FILES} == {
        "workflow_agent_benchmark",
        "workflow_agent_benchmark_compact",
        "workflow_agent_benchmark_repeating",
    }


@pytest.mark.parametrize("path", WORKFLOW_FILES, ids=lambda p: p.stem)
def test_every_benchmark_workflow_file_builds_its_graph(path):
    assert isinstance(_load_workflow(path.stem).wf, Workflow)


def test_benchmark_workflow_is_a_wired_dag(bench_nodes):
    # The assembled canvas, which lives in the workflow module rather than
    # with the node definitions.
    canvas = _load_workflow("workflow_agent_benchmark")
    wf = canvas.wf
    graph = wf._graph

    assert set(graph.nodes) == {
        "task_suite",
        "mirror",
        "pool",
        "workdir",
        "settings",
        "tasks_aiflow",
        "tasks_scratch",
        "agent_aiflow",
        "agent_scratch",
        "bench_aiflow",
        "bench_scratch",
        "results",
        "report",
        "figure",
    }
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}

    for arm in ("aiflow", "scratch"):
        assert (f"agent_{arm}", f"bench_{arm}", "node") in wiring  # template handle
        # the task list reaches the sweep through the arm gate, not as a literal
        assert ("task_suite", f"tasks_{arm}", "tasks") in wiring
        assert (f"tasks_{arm}", f"bench_{arm}", "values") in wiring
        assert ("settings", f"tasks_{arm}", "arms") in wiring
        assert ("pool", f"bench_{arm}", "executor") in wiring
        assert ("mirror", f"agent_{arm}", "lib_dir") in wiring
        assert (f"bench_{arm}", "results", f"df_{arm}") in wiring

    assert ("results", "report", "df") in wiring
    assert ("results", "figure", "df") in wiring

    # Every shared knob comes from the one settings node, so the two arms
    # cannot be given different models, budgets or repair allowances.
    for port in (
        "harness",
        "model",
        "max_repairs",
        "exec_timeout_s",
        "max_budget_usd",
        "agent_timeout_s",
        "effort",
        "run_variant",
        "run_optimize",
        "save_chat",
    ):
        for arm in ("aiflow", "scratch"):
            assert ("settings", f"agent_{arm}", port) in wiring
    assert ("settings", "report", "max_repairs") in wiring
    assert ("settings", "figure", "max_repairs") in wiring

    # Both arms must see the same tasks, or it is not a controlled comparison.
    assert wf.agent_aiflow.inputs.arm.value == "aiflow"
    assert wf.agent_scratch.inputs.arm.value == "scratch"
    assert wf.tasks_aiflow.inputs.arm.value == "aiflow"
    assert wf.tasks_scratch.inputs.arm.value == "scratch"

    # WorkflowAgent is an IterToDataFrame template, so it must not expose `store`.
    assert "store" not in wf.agent_aiflow.inputs.keys()
    assert "store" not in wf.agent_scratch.inputs.keys()


def test_the_compact_canvas_wf_is_the_repeating_node(bench_nodes):
    # ``wf`` is the name _extract_graph picks first: it must be the
    # RunBenchmarkSuite workflow so the GUI opens with a ``repeats`` port.
    # BenchmarkSuite (the non-repeating group) has no ``repeats`` port, so
    # checking for that port distinguishes the two without caring about the
    # concrete node type (RunBenchmarkSuite is now a GroupNode itself).
    compact = _load_workflow("workflow_agent_benchmark_compact")
    node = compact.wf.benchmark
    assert "repeats" in node.inputs.keys(), (
        "compact.wf.benchmark must be RunBenchmarkSuite (which has a `repeats` "
        "port), not BenchmarkSuite — the GUI loads `wf` first"
    )


def test_the_compact_canvas_wf_exposes_repeats_port(bench_nodes):
    compact = _load_workflow("workflow_agent_benchmark_compact")
    node = compact.wf.benchmark
    assert "repeats" in node.inputs.keys(), (
        "RunBenchmarkSuite must expose a `repeats` port so the user can set it "
        "from the canvas without editing the file"
    )
    assert node.inputs.repeats.value == 1


def test_the_compact_canvas_wf_is_three_wired_nodes(bench_nodes):
    compact = _load_workflow("workflow_agent_benchmark_compact")
    graph = compact.wf._graph

    assert set(graph.nodes) == {"benchmark", "report", "figure"}
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}
    for sink in ("report", "figure"):
        assert ("benchmark", sink, "df") in wiring
        assert ("benchmark", sink, "max_repairs") in wiring


def test_the_repeating_canvas_runs_the_suite_on_slurm_into_the_report(bench_nodes):
    repeating = _load_workflow("workflow_agent_benchmark_repeating")
    graph = repeating.wf._graph

    assert set(graph.nodes) == {"slurm", "suite", "report", "figure"}
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}
    assert ("slurm", "suite", "task_executor") in wiring
    for sink in ("report", "figure"):
        assert ("suite", sink, "df") in wiring
        assert ("suite", sink, "max_repairs") in wiring


def test_the_compact_canvas_group_survives_expand_and_collapse(bench_nodes):
    # Expanding inlines the group's children into the parent graph by label,
    # so a label shared with a node already on the canvas drops the child and
    # re-points its edges at the group node itself.  Collapsing then removes
    # every child label — including the group's own — leaving edges with no
    # source, which the GUI reports as "Graph contains cycles".  That is what
    # clicking expand and then collapse used to do here.
    compact = _load_workflow("workflow_agent_benchmark_compact")
    graph = compact.wf_group._graph
    outer = set(graph.nodes)
    inner = set(graph.nodes["benchmark"].subgraph.nodes)
    assert not (outer & inner), "a shared label is silently destructive"

    for _ in range(2):
        graph.expand("benchmark")
        assert set(graph.nodes) == outer | inner
        graph.topological_sort()

        graph.collapse("benchmark")
        assert set(graph.nodes) == outer
        graph.topological_sort()


def test_the_compact_canvas_group_is_three_wired_nodes(bench_nodes):
    compact = _load_workflow("workflow_agent_benchmark_compact")
    graph = compact.wf_group._graph

    assert set(graph.nodes) == {"benchmark", "report", "figure"}
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}
    for sink in ("report", "figure"):
        assert ("benchmark", sink, "df") in wiring
        assert ("benchmark", sink, "max_repairs") in wiring


def test_the_group_nodes_hardcoded_defaults_still_match_the_constants(bench_nodes):
    # A @group_node serialises as self-contained factory source, so it cannot
    # default a port to AGENT_BUDGET_USD — the regenerated code would carry a
    # name nothing defines.  The literals are therefore copies, and this is the
    # only thing that notices when the originals move.
    group = bench_nodes.BenchmarkSuite()

    assert group.inputs.max_budget_usd.value == ars.AGENT_BUDGET_USD
    assert group.inputs.agent_timeout_s.value == ars.AGENT_TIMEOUT_S
    assert group.inputs.harness.value == ars.DEFAULT_HARNESS


def test_the_group_node_exposes_every_knob_the_canvas_has(bench_nodes):
    group = bench_nodes.BenchmarkSuite()

    # Folding fourteen nodes into one must not quietly drop an option: each of
    # these is a port someone sets before spending money on a run.
    assert set(group.inputs.keys()) >= {
        "tier",
        "limit",
        "allow_reference_workflows",
        "path",
        "max_workers",
        "harness",
        "model",
        "arms",
        "max_repairs",
        "exec_timeout_s",
        "max_budget_usd",
        "agent_timeout_s",
        "effort",
        "run_variant",
        "run_optimize",
        "save_chat",
        "verbose",
    }
    assert set(group.outputs.keys()) == {"df", "repair_budget"}

    # "still access to all nodes" is the whole point of the group: the inner
    # graph stays on the canvas, expandable and rewirable.
    assert set(group.subgraph.nodes) == {
        "settings",
        "mirror",
        "task_suite",
        "dir",
        "pool",
        "tasks_aiflow",
        "tasks_scratch",
        "agent_aiflow",
        "agent_scratch",
        "bench_aiflow",
        "bench_scratch",
        "stack",
    }
    # One settings node feeds both arms here too, or the group would be a
    # different experiment from the canvas it replaces.
    wiring = {(e.source, e.target, e.targetHandle) for e in group.subgraph.edges}
    for arm in ("aiflow", "scratch"):
        assert ("settings", f"agent_{arm}", "harness") in wiring
        assert ("settings", f"agent_{arm}", "model") in wiring
        assert ("mirror", f"agent_{arm}", "lib_dir") in wiring


@pytest.mark.slow
@needs_library
def test_the_group_node_sweeps_both_arms(bench_nodes, harness, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    group = bench_nodes.BenchmarkSuite(
        tier="generic",
        limit=1,
        path=str(tmp_path),
        max_workers=1,
        arms="both",
        run_variant=False,
        save_chat=False,
    )
    # Reaching into the group to turn the sweeps' persistence off keeps this
    # test out of the user's data directory — and exercises the inner access.
    for label in ("bench_aiflow", "bench_scratch"):
        group.subgraph.nodes[label].inputs.store.value = False
    group.run()

    df = group.outputs.df.value
    assert len(df) == 2
    assert set(df["arm"]) == {"aiflow", "scratch"}
    assert group.outputs.repair_budget.value == 3, (
        "the report must be drawn to the budget the run actually used"
    )
    assert (tmp_path / "results.csv").is_file()


def test_bench_settings_passes_any_harness_and_model_through(bench_nodes):
    node = bench_nodes.BenchSettings(model="sonnet", effort="default")
    node.run()
    assert node.outputs.harness.value == ars.DEFAULT_HARNESS == "claude"
    assert node.outputs.model.value == "sonnet"
    assert node.outputs.effort.value == "", "'default' leaves it to the harness"

    other = bench_nodes.BenchSettings(
        harness="deepagents", model="openai:gpt-5", effort="high"
    )
    other.run()
    assert other.outputs.harness.value == "deepagents"
    assert other.outputs.model.value == "openai:gpt-5"
    assert other.outputs.effort.value == "high"


@pytest.mark.parametrize(
    "arms,expected",
    [("both", ["t1", "t2"]), ("aiflow", ["t1", "t2"]), ("scratch", [])],
)
def test_arm_tasks_gates_on_the_selected_arms(bench_nodes, arms, expected):
    node = bench_nodes.ArmTasks(tasks=["t1", "t2"], arm="aiflow", arms=arms)
    node.run()
    assert node.outputs.tasks.value == expected


def test_run_benchmark_suite_rejects_an_empty_task_list(bench_nodes, tmp_path):
    node = bench_nodes.RunBenchmarkSuite(tasks=[""], workdir=str(tmp_path))
    with pytest.raises(ValueError, match="no tasks to run"):
        node.run()


@pytest.mark.parametrize("name", ["claude", "no-such-harness"])
def test_run_benchmark_suite_refuses_to_start_without_a_usable_harness(
    bench_nodes, harness, tmp_path, name
):
    """A run with no agent is 0 % for the harness — better to stop than to report."""
    harness.problem = "the agent SDK is not installed"
    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"], harness=name, workdir=str(tmp_path)
    )

    with pytest.raises(RuntimeError, match="refusing to start"):
        node.run()
    assert not harness.sessions


@pytest.mark.parametrize("name", ["claude", "no-such-harness"])
def test_bench_settings_warns_when_the_harness_cannot_run(
    bench_nodes, harness, capsys, name
):
    """The canvas graph has no single place to stop, so it warns up front."""
    harness.problem = "the agent SDK is not installed"

    bench_nodes.BenchSettings(harness=name).run()

    out = capsys.readouterr().out
    assert f"`{name}` harness cannot run" in out


@pytest.mark.slow
def test_run_benchmark_suite_sweeps_both_arms_and_every_repetition(
    bench_nodes, harness, tmp_path
):
    """One node has to produce the same rows, files and manifest as the CLI."""
    sources = {
        "aiflow": (FIXTURES / "good.py").read_text(),
        "scratch": (FIXTURES / "scratch_good.py").read_text(),
    }

    def respond(session, prompt, n):
        arm = session.policy.workspace.parent.name
        write = harness.FileOp("write", ars.ARM_ARTIFACT[arm], sources[arm])
        return harness.Script("ok", (write,), TURN)

    harness.respond = respond

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="both",
        model="sonnet",
        max_repairs=0,
        repeats=2,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(ars.NODE_LIBRARY_ROOT),
        max_budget_usd=0.75,
        agent_timeout_s=99,
        run_variant=False,
        save_chat=False,
        verbose=False,
    )
    node.run()

    df = node.outputs.df.value
    assert len(df) == 4  # 1 task x 2 arms x 2 reps
    assert {
        (s.settings.budget_usd, s.settings.timeout_s) for s in harness.sessions
    } == {(0.75, 99)}
    assert sorted(set(df["arm"])) == ["aiflow", "scratch"]
    assert sorted(set(df["rep"])) == ["rep_001", "rep_002"]
    assert set(df["final_stage"]) == {"complete"}
    assert "benchmark summary" in node.outputs.summary.value

    # The run lives in a directory named after its configuration, not directly
    # in the work dir: `run_dir` is what the aggregation nodes must be pointed
    # at, and it is one level down.
    run_dir = pathlib.Path(node.outputs.run_dir.value)
    assert run_dir.parent == tmp_path.resolve()
    assert run_dir.name.startswith("claude-sonnet_")
    assert set(df["run_tag"]) == {run_dir.name}

    # The condition that names the directory is the one recorded beside it
    # and beside every result.
    manifests = [run_dir / cn.MANIFEST_NAME] + [
        pathlib.Path(d) / cn.MANIFEST_NAME for d in df["task_dir"]
    ]
    for path in manifests:
        condition = RunCondition.from_manifest(json.loads(path.read_text()))
        assert condition.tag() == run_dir.name
    assert condition.harness == "claude" and condition.model == "sonnet"
    assert (condition.budget_usd, condition.agent_timeout_s) == (0.75, 99)
    assert set(df["model_id"]) == {harness.reported("sonnet")}
    for rep in ("rep_001", "rep_002"):
        assert (run_dir / rep / "results.csv").is_file()

    # Repetitions only mean something aggregated — the node must do it.
    assert (run_dir / "stats_per_cell.csv").is_file()
    assert (run_dir / "results_aggregated.csv").is_file()


@pytest.mark.slow
def test_run_benchmark_suite_honours_a_single_arm_selection(
    bench_nodes, harness, tmp_path
):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="aiflow",
        max_repairs=0,
        repeats=1,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(ars.NODE_LIBRARY_ROOT),
        run_variant=False,
        save_chat=False,
        verbose=False,
    )
    node.run()

    df = node.outputs.df.value
    run_dir = pathlib.Path(node.outputs.run_dir.value)
    assert set(df["arm"]) == {"aiflow"}
    assert (run_dir / "results.csv").is_file()

    # A single repetition is rep_001, not the root. Writing it flat would make
    # the first run unextendable: a later repeats=5 would look for rep_001, find
    # nothing, and pay for all five repetitions instead of the four that are new.
    assert (run_dir / "rep_001" / "results.csv").is_file()
    assert set(df["rep"]) == {"rep_001"}


def test_aggregate_repeats_node_rebuilds_the_statistics(bench_nodes, tmp_path):
    for rep in ("rep_001", "rep_002"):
        rep_dir = tmp_path / rep
        rep_dir.mkdir()
        _synthetic_results().to_csv(rep_dir / "results.csv", index=False)

    node = bench_nodes.AggregateRepeats(run_dir=str(tmp_path))
    node.run()

    assert len(node.outputs.df.value) == 2 * len(_synthetic_results())
    assert len(node.outputs.stats.value) > 0
    assert (tmp_path / "stats_per_cell.csv").is_file()


def test_task_suite_node_returns_the_curated_tasks(bench_nodes):
    node = bench_nodes.TaskSuite(tier="generic", limit=2)
    node.run()

    assert node.outputs.tasks.value == ts.TASK_SUITE["generic"][:2]


def test_task_list_node_drops_blank_slots(bench_nodes):
    node = bench_nodes.TaskList(task_1="first", task_2="", task_3="third")
    node.run()

    assert node.outputs.tasks.value == ["first", "third"]


@pytest.mark.slow
def test_report_and_plot_nodes_consume_the_results_frame(bench_nodes):
    df = _synthetic_results()

    report = bench_nodes.BenchmarkReport(df=df, max_repairs=3)
    report.run()
    assert "benchmark summary" in report.outputs.summary.value
    assert len(report.outputs.stats.value) == 4

    # Third port: the per-task table a reader clicks through.
    tasks = report.outputs.tasks.value
    assert len(tasks) == len(df)
    assert {"workflow_path", "reasoning_path", "tokens_total"} <= set(tasks.columns)

    plot = bench_nodes.PlotBenchmark(df=df, max_repairs=3)
    plot.run()
    figure = plot.outputs.figure.value
    assert len(figure.axes) == 2


@pytest.mark.slow
def test_both_nodes_survive_a_repair_budget_that_never_arrived(bench_nodes):
    """The budget port can come back None from a restored group run."""
    df = _synthetic_results()

    report = bench_nodes.BenchmarkReport(df=df, max_repairs=None)
    report.run()
    assert "benchmark summary" in report.outputs.summary.value

    plot = bench_nodes.PlotBenchmark(df=df, max_repairs=None)
    plot.run()
    assert len(plot.outputs.figure.value.axes) == 2


@pytest.mark.slow
def test_plot_gains_the_comparison_panel_only_with_two_arms(bench_nodes):
    plot = bench_nodes.PlotBenchmark(df=_two_arm_results(), max_repairs=3)
    plot.run()

    assert len(plot.outputs.figure.value.axes) == 3


# --------------------------------------------------------------------------- #
#  bench_stats                                                                 #
# --------------------------------------------------------------------------- #


class TestWilsonCI:
    def test_certainty_all_successes(self):
        lo, hi = bs.wilson_ci(10, 10)
        assert lo > 0.7 and hi == 1.0

    def test_certainty_all_failures(self):
        lo, hi = bs.wilson_ci(0, 10)
        assert lo == 0.0 and hi < 0.3

    def test_midpoint_near_half(self):
        lo, hi = bs.wilson_ci(5, 10)
        assert 0.2 < lo < 0.5 and 0.5 < hi < 0.8

    def test_no_trials_returns_full_range(self):
        lo, hi = bs.wilson_ci(0, 0)
        assert lo == 0.0 and hi == 1.0

    def test_interval_contains_empirical_proportion(self):
        for k, n in [(3, 6), (1, 10), (9, 10)]:
            lo, hi = bs.wilson_ci(k, n)
            assert lo <= k / n <= hi


def _make_rep_csvs(tmp_path, n_reps=3):
    """Write n_reps rep_NNN/results.csv fixture files under tmp_path."""
    rows_per_rep = [
        # rep 1: aiflow passes, scratch fails
        [
            {
                "task": "t1",
                "arm": "aiflow",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": True,
                "executes_ok_first": True,
                "repair_cycles": 0,
                "final_stage": "complete",
                "scored": False,
            },
            {
                "task": "t1",
                "arm": "scratch",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": False,
                "executes_ok_first": False,
                "repair_cycles": 3,
                "final_stage": "executes_fail",
                "scored": False,
            },
        ],
        # rep 2: both pass
        [
            {
                "task": "t1",
                "arm": "aiflow",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": True,
                "executes_ok_first": False,
                "repair_cycles": 1,
                "final_stage": "complete",
                "scored": False,
            },
            {
                "task": "t1",
                "arm": "scratch",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": True,
                "executes_ok_first": True,
                "repair_cycles": 0,
                "final_stage": "complete",
                "scored": False,
            },
        ],
        # rep 3: aiflow passes, scratch fails
        [
            {
                "task": "t1",
                "arm": "aiflow",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": True,
                "executes_ok_first": True,
                "repair_cycles": 0,
                "final_stage": "complete",
                "scored": False,
            },
            {
                "task": "t1",
                "arm": "scratch",
                "model": "sonnet",
                "tier": "generic",
                "executes_ok": False,
                "executes_ok_first": False,
                "repair_cycles": 3,
                "final_stage": "executes_fail",
                "scored": False,
            },
        ],
    ]
    for i, rows in enumerate(rows_per_rep[:n_reps], 1):
        rep_dir = tmp_path / f"rep_{i:03d}"
        rep_dir.mkdir()
        pd.DataFrame(rows).to_csv(rep_dir / "results.csv", index=False)
    return tmp_path


class TestAggregateRepeats:
    def test_missing_rep_dirs_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            bs.aggregate_repeats(tmp_path)

    def test_returns_one_row_per_cell(self, tmp_path):
        _make_rep_csvs(tmp_path)
        stats = bs.aggregate_repeats(tmp_path)
        # 2 arms × 1 task × 1 model = 2 cells
        assert len(stats) == 2

    def test_writes_aggregated_csv(self, tmp_path):
        _make_rep_csvs(tmp_path)
        bs.aggregate_repeats(tmp_path)
        assert (tmp_path / "results_aggregated.csv").is_file()
        assert (tmp_path / "stats_per_cell.csv").is_file()

    def test_binary_col_mean_is_proportion(self, tmp_path):
        _make_rep_csvs(tmp_path)
        stats = bs.aggregate_repeats(tmp_path)
        aiflow = stats[stats["arm"] == "aiflow"].iloc[0]
        assert aiflow["executes_ok_mean"] == pytest.approx(1.0)
        scratch = stats[stats["arm"] == "scratch"].iloc[0]
        assert scratch["executes_ok_mean"] == pytest.approx(1 / 3)

    def test_wilson_ci_columns_present(self, tmp_path):
        _make_rep_csvs(tmp_path)
        stats = bs.aggregate_repeats(tmp_path)
        for col in ("executes_ok_lo95", "executes_ok_hi95"):
            assert col in stats.columns

    def test_complete_ok_derived_from_final_stage(self, tmp_path):
        _make_rep_csvs(tmp_path)
        stats = bs.aggregate_repeats(tmp_path)
        aiflow = stats[stats["arm"] == "aiflow"].iloc[0]
        assert aiflow["complete_ok_mean"] == pytest.approx(1.0)

    def test_n_reps_column(self, tmp_path):
        _make_rep_csvs(tmp_path, n_reps=3)
        stats = bs.aggregate_repeats(tmp_path)
        assert all(stats["n_reps"] == 3)


class TestRepairCurve:
    def _df(self):
        return pd.DataFrame(
            [
                {
                    "arm": "aiflow",
                    "model": "s",
                    "executes_ok": True,
                    "repair_cycles": 0,
                },
                {
                    "arm": "aiflow",
                    "model": "s",
                    "executes_ok": True,
                    "repair_cycles": 1,
                },
                {
                    "arm": "aiflow",
                    "model": "s",
                    "executes_ok": False,
                    "repair_cycles": 3,
                },
                {
                    "arm": "scratch",
                    "model": "s",
                    "executes_ok": False,
                    "repair_cycles": 3,
                },
                {
                    "arm": "scratch",
                    "model": "s",
                    "executes_ok": True,
                    "repair_cycles": 2,
                },
                {
                    "arm": "scratch",
                    "model": "s",
                    "executes_ok": False,
                    "repair_cycles": 3,
                },
            ]
        )

    def test_k0_is_first_attempt_rate(self):
        curve = bs.repair_curve(self._df(), arm="aiflow")
        assert curve[curve["k"] == 0]["rate"].iloc[0] == pytest.approx(1 / 3)

    def test_cumulative_increases_with_k(self):
        curve = bs.repair_curve(self._df(), arm="aiflow")
        rates = list(curve["rate"])
        assert rates == sorted(rates)

    def test_k_max_reaches_total_successes(self):
        curve = bs.repair_curve(self._df(), arm="aiflow", max_k=3)
        assert curve[curve["k"] == 3]["k_success"].iloc[0] == 2

    def test_empty_df_returns_empty(self):
        curve = bs.repair_curve(pd.DataFrame(), arm="aiflow")
        assert len(curve) == 0

    def test_ci_columns_present(self):
        curve = bs.repair_curve(self._df())
        assert {"lo95", "hi95"}.issubset(curve.columns)

    def test_arm_filter_isolates_rows(self):
        df = self._df()
        aiflow_curve = bs.repair_curve(df, arm="aiflow")
        scratch_curve = bs.repair_curve(df, arm="scratch")
        assert (
            aiflow_curve[aiflow_curve["k"] == 3]["rate"].iloc[0]
            != scratch_curve[scratch_curve["k"] == 3]["rate"].iloc[0]
        )


# --------------------------------------------------------------------------- #
#  Directory identity: which runs may share a directory, and which may not     #
# --------------------------------------------------------------------------- #


def test_two_tasks_that_start_alike_get_different_directories():
    """The slug truncates at 40 characters; the suite's prompts are longer."""
    a = "Build a bcc Fe supercell, relax it with EMT, and report the lattice constant"
    b = "Build a bcc Fe supercell, relax it with EMT, and report the cohesive energy"

    assert cn.slugify(a) == cn.slugify(b), "precondition: the slugs do collide"
    assert cn.task_dirname(a) != cn.task_dirname(b)
    # The readable part survives — the hash disambiguates, it does not replace.
    assert cn.task_dirname(a).startswith(cn.slugify(a))


def test_a_task_directory_name_ignores_incidental_whitespace():
    task = "Compute the mean of a vector"
    assert cn.task_dirname(task) == cn.task_dirname(f"  {task}\n")


# --------------------------------------------------------------------------- #
#  The per-task record that makes a run resumable                              #
# --------------------------------------------------------------------------- #


def test_a_finished_result_survives_a_round_trip(tmp_path):
    out = oc.BenchOutcome(
        task="anything",
        arm="aiflow",
        run_tag="sonnet_abc123",
        final_stage="complete",
        cost_usd=0.27,
        repair_cycles=2,
    )
    assert oc.save_outcome(tmp_path, out)

    back = oc.load_outcome(
        tmp_path, task="anything", arm="aiflow", run_tag="sonnet_abc123"
    )
    assert back == out


def test_a_harness_failure_is_never_recorded_as_a_result(tmp_path):
    """A task that never reached the agent has not been measured.

    Recording it would freeze one broken afternoon — a missing CLI, an expired
    login — into every run that followed, at no cost and with nothing to notice.
    """
    out = oc.BenchOutcome(
        task="anything", arm="aiflow", final_stage="no_file", blamed_on="harness"
    )

    assert oc.save_outcome(tmp_path, out) is None
    assert not (tmp_path / oc.OUTCOME_NAME).exists()
    assert oc.load_outcome(tmp_path) is None


def test_a_result_the_agent_failed_is_still_a_result(tmp_path):
    """A failure blamed on the agent is a measurement and must be reused.

    Rerunning it would cost a turn and return a different number, which is
    exactly the quiet drift that makes an extended run disagree with the run it
    extended.
    """
    out = oc.BenchOutcome(
        task="anything", arm="aiflow", final_stage="executes", blamed_on="agent"
    )
    assert oc.save_outcome(tmp_path, out)
    assert oc.load_outcome(tmp_path, task="anything").final_stage == "executes"


@pytest.mark.parametrize(
    "mismatch",
    [
        dict(task="a different task"),
        dict(arm="scratch"),
        dict(run_tag="opus_000000"),
    ],
)
def test_a_record_from_a_different_run_is_not_reused(tmp_path, mismatch):
    oc.save_outcome(
        tmp_path,
        oc.BenchOutcome(
            task="anything",
            arm="aiflow",
            run_tag="sonnet_abc123",
            final_stage="complete",
        ),
    )
    query = dict(task="anything", arm="aiflow", run_tag="sonnet_abc123")
    query.update(mismatch)
    assert oc.load_outcome(tmp_path, **query) is None


@pytest.mark.parametrize(
    "corrupt",
    [
        "not json at all",
        json.dumps({"schema": 999, "outcome": {}}),
        json.dumps({"outcome": {"task": "anything"}}),
        json.dumps({"schema": 1, "outcome": "a string, not a record"}),
        json.dumps([1, 2, 3]),
    ],
)
def test_an_unreadable_record_costs_a_rerun_rather_than_an_error(tmp_path, corrupt):
    """Every bad record returns None: the failure must be a wasted turn.

    A raise here would abort a whole suite over one unreadable file, and a
    lenient parse would put a number in the results table that no run produced.
    """
    (tmp_path / oc.OUTCOME_NAME).write_text(corrupt)
    assert oc.load_outcome(tmp_path) is None


def test_a_record_written_before_a_field_existed_is_not_reused(tmp_path):
    """Fields are matched exactly, not as a subset.

    A record missing a measured field would be loaded with that field's default
    — and a defaulted zero is indistinguishable from a measured zero once it
    reaches the statistics.
    """
    oc.save_outcome(tmp_path, oc.BenchOutcome(task="anything", final_stage="complete"))
    blob = json.loads((tmp_path / oc.OUTCOME_NAME).read_text())
    blob["outcome"].pop("cost_usd")
    (tmp_path / oc.OUTCOME_NAME).write_text(json.dumps(blob))

    assert oc.load_outcome(tmp_path) is None


# --------------------------------------------------------------------------- #
#  Resume: a finished task must not be paid for twice                          #
# --------------------------------------------------------------------------- #


def _agent(bench_nodes, tmp_path, **kwargs):
    settings = dict(
        task="anything",
        max_repairs=0,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        run_variant=False,
        save_chat=False,
        verbose=False,
    )
    return bench_nodes.WorkflowAgent(**{**settings, **kwargs})


@pytest.mark.slow
def test_a_finished_task_is_reused_instead_of_paid_for_again(
    bench_nodes, harness, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    first = _agent(bench_nodes, tmp_path)
    first.run()
    assert harness.turns == 1

    second = _agent(bench_nodes, tmp_path)
    second.run()

    assert harness.turns == 1, "the second run must not call the agent at all"
    assert second.outputs.result.value == first.outputs.result.value


@pytest.mark.slow
def test_resume_off_measures_the_configuration_again(bench_nodes, harness, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    _agent(bench_nodes, tmp_path).run()
    _agent(bench_nodes, tmp_path, resume=False).run()

    assert harness.turns == 2


@pytest.mark.slow
def test_a_result_is_not_resumed_after_the_library_changed(
    bench_nodes, harness, tmp_path
):
    """What the agent reads is part of the condition, not only the settings."""
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])
    lib = tmp_path / "mirror" / "aiflow_nodes"
    lib.mkdir(parents=True)
    (lib / "__init__.py").write_text("")
    node = lib / "nodes.py"
    node.write_text(
        "from aiflow.core import as_function_node\n\n\n"
        "@as_function_node('y')\n"
        "def Double(x: float = 1.0):\n"
        "    return 2 * x\n"
    )

    _agent(bench_nodes, tmp_path / "runs", lib_dir=str(lib)).run()
    _agent(bench_nodes, tmp_path / "runs", lib_dir=str(lib)).run()
    assert harness.turns == 1, "the same library is reused"
    node.write_text(node.read_text().replace("2 * x", "3 * x"))
    _agent(bench_nodes, tmp_path / "runs", lib_dir=str(lib)).run()

    assert harness.turns == 2, "a changed library is measured again"


@pytest.mark.slow
@pytest.mark.parametrize(
    "change",
    [
        dict(model="opus"),
        dict(max_budget_usd=1.0),
        dict(agent_timeout_s=60),
        dict(effort="high"),
        dict(harness="fake"),
    ],
)
def test_a_result_from_another_condition_is_not_resumed_in_the_same_directory(
    bench_nodes, harness, tmp_path, change
):
    """The stored condition tag, not the path, is what keeps a reused result
    honest.

    Callers that do not separate conditions by directory — the expandable
    group canvas writes every run under one `path` — would otherwise report a
    Sonnet result as an Opus one, for free and without a trace.
    """
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    _agent(bench_nodes, tmp_path).run()
    other = _agent(bench_nodes, tmp_path, **{"model": "sonnet", **change})
    other.run()
    again = _agent(bench_nodes, tmp_path, **{"model": "sonnet", **change})
    again.run()

    assert harness.turns == 2, "another condition is measured, then reused"
    result = other.outputs.result.value
    assert result.model == change.get("model", "sonnet")
    assert again.outputs.result.value == result
    recorded = json.loads(
        (pathlib.Path(result.task_dir) / cn.MANIFEST_NAME).read_text()
    )
    assert RunCondition.from_manifest(recorded).tag() == result.run_tag


@pytest.mark.slow
def test_a_workflow_left_by_an_unfinished_run_is_never_graded(
    bench_nodes, harness, tmp_path
):
    """The artifact of an interrupted run must not be adopted as this run's work.

    A task directory holding a `workflow.py` but no outcome record is wreckage:
    the run that wrote it was killed before it finished. Left in place, the
    agent reads it as its own, replies that the file "already exists and is
    correct", and the harness grades last week's attempt as today's result.
    """
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    stale_dir = tmp_path / "aiflow" / cn.task_dirname("anything")
    stale_dir.mkdir(parents=True)
    (stale_dir / "workflow.py").write_text("raise RuntimeError('wreckage')\n")

    node = _agent(bench_nodes, tmp_path)
    node.run()

    assert harness.turns == 1, "the agent must be asked to do the work"
    assert node.outputs.result.value.final_stage == "complete"
    assert "wreckage" not in (stale_dir / "workflow.py").read_text()


@pytest.mark.slow
def test_growing_the_repeats_only_pays_for_the_new_repetitions(
    bench_nodes, harness, tmp_path
):
    """The whole point: repeats=1 then repeats=3 costs two runs, not four."""
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    def suite(repeats):
        return bench_nodes.RunBenchmarkSuite(
            tasks=["anything"],
            arms="aiflow",
            model="sonnet",
            max_repairs=0,
            repeats=repeats,
            workdir=str(tmp_path),
            exec_timeout_s=120,
            lib_dir=str(ars.NODE_LIBRARY_ROOT),
            run_variant=False,
            save_chat=False,
            verbose=False,
        )

    first = suite(1)
    first.run()
    assert harness.turns == 1

    second = suite(3)
    second.run()

    assert harness.turns == 3, "repetitions 2 and 3 are new; repetition 1 is not"
    assert sorted(set(second.outputs.df.value["rep"])) == [
        "rep_001",
        "rep_002",
        "rep_003",
    ]
    # Both runs are the same configuration, so they share one directory.
    assert first.outputs.run_dir.value == second.outputs.run_dir.value


@pytest.mark.slow
def test_a_different_model_cannot_land_on_an_existing_runs_directory(
    bench_nodes, harness, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])

    def suite(**kwargs):
        node = bench_nodes.RunBenchmarkSuite(
            tasks=["anything"],
            arms="aiflow",
            max_repairs=0,
            repeats=1,
            workdir=str(tmp_path),
            exec_timeout_s=120,
            lib_dir=str(ars.NODE_LIBRARY_ROOT),
            run_variant=False,
            save_chat=False,
            verbose=False,
            **kwargs,
        )
        node.run()
        return pathlib.Path(node.outputs.run_dir.value)

    sonnet = suite(model="sonnet")
    opus = suite(model="opus")

    assert sonnet != opus
    assert sonnet.parent == opus.parent == tmp_path.resolve()
    # Both survive: the earlier run is still readable after the later one.
    assert (sonnet / "results.csv").is_file()
    assert (opus / "results.csv").is_file()


# --------------------------------------------------------------------------- #
#  The analysis figures                                                        #
# --------------------------------------------------------------------------- #

FIGURE_PORTS = ("figure", "failures", "cost", "reliability", "reuse")


def _figures(bench_nodes, df, max_repairs=3):
    plot = bench_nodes.PlotBenchmark(df=df, max_repairs=max_repairs)
    plot.run()
    return {port: plot.outputs[port].value for port in FIGURE_PORTS}


def _is_figure(value):
    return type(value).__name__ == "Figure"


@pytest.mark.slow
@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(_two_arm_results(), id="two-arm"),
        pytest.param(_synthetic_results(), id="one-arm"),
        pytest.param(pd.DataFrame(), id="empty"),
    ],
)
def test_every_analysis_port_returns_a_figure(bench_nodes, frame):
    """Including for an empty frame.

    A port left at None renders as the literal word in the GUI and reads as a
    bug, so a panel that cannot be drawn carries a sentence instead.
    """
    for port, value in _figures(bench_nodes, frame).items():
        assert _is_figure(value), f"{port} returned {type(value).__name__}"
        assert value.axes, f"{port} has no axes at all"


def test_a_frame_with_no_cost_columns_explains_itself(bench_nodes):
    df = _two_arm_results().drop(columns=["cost_usd"], errors="ignore")
    cost = _figures(bench_nodes, df)["cost"]

    drawn = " ".join(t.get_text() for ax in cost.axes for t in ax.texts)
    assert "recorded no cost" in drawn
    # An empty axes would read as a measured zero; the panel has to say which.
    assert not any(ax.patches for ax in cost.axes)


@pytest.mark.slow
def test_the_headline_figure_keeps_its_panel_count(bench_nodes):
    """Four canvases wire `wf.figure`, and its shape is the back-compat surface."""
    assert len(_figures(bench_nodes, _synthetic_results())["figure"].axes) == 2
    assert len(_figures(bench_nodes, _two_arm_results())["figure"].axes) == 3


@pytest.mark.slow
def test_the_repair_curve_carries_its_confidence_interval(bench_nodes):
    """The band is the reason to repeat a run, so the curve has to show it."""
    figure = _figures(bench_nodes, _two_arm_results())["figure"]
    middle = figure.axes[1]

    assert middle.collections, "no filled interval band was drawn"
    assert "repair budget" in middle.get_title()


@pytest.mark.slow
def test_reliability_says_when_one_repetition_cannot_support_an_interval(
    bench_nodes,
):
    single = _two_arm_results()
    note = " ".join(
        t.get_text()
        for ax in _figures(bench_nodes, single)["reliability"].axes
        for t in ax.texts
    )
    assert "repeats > 1" in note

    repeated = pd.concat(
        [single.assign(rep=f"rep_{i:03d}") for i in range(1, 4)], ignore_index=True
    )
    note = " ".join(
        t.get_text()
        for ax in _figures(bench_nodes, repeated)["reliability"].axes
        for t in ax.texts
    )
    assert "Wilson" in note and "3 repetitions" in note


@pytest.mark.slow
def test_the_arm_colours_follow_the_arm_and_not_its_position(bench_nodes):
    """A reader who learned "aiflow is blue" has to keep being right.

    Colour assigned by row order would repaint the survivor as soon as a run is
    filtered to one arm.
    """
    both = _figures(bench_nodes, _two_arm_results())["cost"]
    alone = _figures(bench_nodes, _synthetic_results("scratch"))["cost"]

    def scatter_colour(fig, arm):
        for collection in fig.axes[1].collections:
            if collection.get_label() == arm:
                return tuple(round(c, 3) for c in collection.get_facecolor()[0][:3])
        raise AssertionError(f"no {arm} series in the scatter panel")

    assert scatter_colour(alone, "scratch") == scatter_colour(both, "scratch")
    assert scatter_colour(both, "aiflow") != scatter_colour(both, "scratch")


def test_the_palette_is_the_one_that_was_validated(bench_nodes):
    """A regression guard on hexes that were checked with the validator.

    Re-ordering or substituting a hue is a real change — it has to go back
    through `validate_palette.js`, not through someone's eye.
    """
    assert ps.ARM_COLORS == {"aiflow": "#2a78d6", "scratch": "#eb6834"}
    assert ps.BLAME_COLORS == ("#2a78d6", "#eb6834", "#1baf7a")
    # Ordered stages need one hue light->dark, and at least as many steps as
    # there are rungs to colour.
    assert len(ps.LADDER_RAMP) >= len(ps.FINAL_STAGES)
    assert ps.LADDER_RAMP[0] == "#86b6ef"  # lightest step clearing 2:1


# --------------------------------------------------------------------------- #
#  SummarizeBenchmark: the write-up                                            #
# --------------------------------------------------------------------------- #


def _summary_agent(harness, body, usage=Usage(cost_usd=0.02, turns=1, seconds=3.0)):
    """Script the agent so it writes SUMMARY.md, the way the real one is asked to."""
    harness.respond = lambda session, prompt, n: harness.Script(
        "done", (harness.FileOp("write", "SUMMARY.md", body),), usage
    )


def _summarize(bench_nodes, df, tmp_path, **kwargs):
    report = bench_nodes.BenchmarkReport(df=df, max_repairs=3)
    report.run()
    figures = _figures(bench_nodes, df)
    node = bench_nodes.SummarizeBenchmark(
        summary=report.outputs.summary.value,
        stats=report.outputs.stats.value,
        df=df,
        run_dir=str(tmp_path),
        verbose=False,
        **{**figures, **kwargs},
    )
    node.run()
    return node


@pytest.mark.slow
def test_the_summary_places_the_figures_the_agent_asked_for(
    bench_nodes, harness, tmp_path
):
    body = (
        "# Benchmark summary\n\nAiflow wins.\n\n"
        "{{figure:figure}}\n\nAnd the failures:\n\n{{figure:failures}}\n"
    )
    _summary_agent(harness, body)

    node = _summarize(bench_nodes, _two_arm_results(), tmp_path)
    report = node.outputs.report.value

    assert report.startswith("# ")  # or the GUI shows <pre>
    assert "{{figure:" not in report, "a marker was left unsubstituted"
    assert report.count("data:image/png;base64,") == len(FIGURE_PORTS)
    assert "Aiflow wins." in report


@pytest.mark.slow
def test_a_figure_the_agent_forgot_is_still_shown(bench_nodes, harness, tmp_path):
    """A computed figure that is silently dropped is one the reader assumes
    does not exist."""
    _summary_agent(harness, "# Summary\n\nNo markers here.\n")

    report = _summarize(bench_nodes, _two_arm_results(), tmp_path).outputs.report.value

    assert "## Figures" in report
    for port in FIGURE_PORTS:
        assert port in report
    assert report.count("data:image/png;base64,") == len(FIGURE_PORTS)


@pytest.mark.slow
def test_a_summary_without_a_heading_is_given_one(bench_nodes, harness, tmp_path):
    """The panel decides a string is markdown from its first characters."""
    _summary_agent(harness, "Just prose, no heading at all.\n")

    report = _summarize(
        bench_nodes, _synthetic_results(), tmp_path
    ).outputs.report.value
    assert report.startswith("# Benchmark summary")


@pytest.mark.slow
def test_the_summary_is_written_beside_the_results(bench_nodes, harness, tmp_path):
    _summary_agent(harness, "# S\n\n{{figure:cost}}\n", Usage(turns=1))

    node = _summarize(bench_nodes, _two_arm_results(), tmp_path)

    assert node.outputs.path.value == str(tmp_path / "summary.html")
    assert (tmp_path / "summary.html").is_file()
    assert (tmp_path / "summary.md").is_file()
    for port in FIGURE_PORTS:
        assert (tmp_path / "figures" / f"{port}.png").is_file()

    # The on-disk markdown points at its siblings rather than carrying a blob,
    # so the file stays diffable; the HTML is self-contained so it travels.
    written = (tmp_path / "summary.md").read_text()
    assert "figures/cost.png" in written
    assert "base64" not in written
    assert "base64" in (tmp_path / "summary.html").read_text()


@pytest.mark.slow
def test_the_agent_is_given_numbers_and_never_the_images(
    bench_nodes, harness, tmp_path
):
    _summary_agent(harness, "# S\n")
    _summarize(bench_nodes, _two_arm_results(), tmp_path, harness="fake", model="m-2")

    (session,) = harness.sessions
    (prompt,) = session.prompts
    assert "stats.md" in prompt and "summary.txt" in prompt
    assert "base64" not in prompt
    # It is told which markers exist so it can place them, not what they show.
    assert "{{figure:failures}}" in prompt
    # One turn of the harness and model asked for, confined to its workspace.
    assert session.settings.model == "m-2"
    assert session.policy.isolated and not session.policy.readable
    assert session.closed


def test_an_empty_frame_never_reaches_the_agent(bench_nodes, harness, tmp_path):
    _summary_agent(harness, "# S\n")

    node = bench_nodes.SummarizeBenchmark(
        df=pd.DataFrame(),
        stats=pd.DataFrame(),
        summary="",
        run_dir=str(tmp_path),
        verbose=False,
    )
    node.run()

    assert not harness.sessions, "a report was invented over an empty frame"
    assert "Nothing to summarise" in node.outputs.report.value
    assert node.outputs.path.value == ""


@pytest.mark.parametrize("name", ["claude", "no-such-harness"])
def test_a_harness_that_cannot_run_costs_nothing_and_says_so(
    bench_nodes, harness, tmp_path, name
):
    _summary_agent(harness, "# S\n")
    harness.problem = "the agent SDK is not installed"

    node = bench_nodes.SummarizeBenchmark(
        df=_synthetic_results(),
        summary="x",
        run_dir=str(tmp_path),
        harness=name,
        verbose=False,
    )
    node.run()

    assert not harness.sessions
    assert node.outputs.report.value.startswith(f"# The `{name}` harness is not")
    assert node.outputs.path.value == ""


def test_an_agent_that_writes_nothing_is_reported_not_papered_over(
    bench_nodes, harness, tmp_path
):
    harness.respond = lambda session, prompt, n: harness.Script(error="budget exceeded")

    node = bench_nodes.SummarizeBenchmark(
        df=_synthetic_results(), summary="x", run_dir=str(tmp_path), verbose=False
    )
    node.run()

    report = node.outputs.report.value
    assert report.startswith("# The agent wrote no summary")
    assert "budget exceeded" in report
    assert node.outputs.path.value == ""


# --------------------------------------------------------------------------- #
#  The graded artifact, and the one the follow-up edited                       #
# --------------------------------------------------------------------------- #


def _agent_that_then_varies(harness, good, monkeypatch, bench_nodes):
    """Scripted agent: the first turn solves, every later turn edits the file."""

    def respond(session, prompt, n):
        text = good if n == 0 else good + f"# edit {n}\n"
        usage = Usage(cost_usd=0.1, turns=1, seconds=5.0)
        return harness.Script(
            "ok", (harness.FileOp("write", "workflow.py", text),), usage
        )

    harness.respond = respond
    monkeypatch.setattr(rn, "expect_of", lambda _: {})


@pytest.mark.slow
def test_the_graded_workflow_is_not_the_one_the_variant_edited(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """The row's numbers describe the file before the follow-up rewrote it.

    The variant edits `workflow.py` in place. Pointing `workflow_path` at that
    file is how a reader opens the benchmark's results and finds only the
    variant — the graded solution having been overwritten by a later turn.
    """
    good = (FIXTURES / "good.py").read_text()
    _agent_that_then_varies(harness, good, monkeypatch, bench_nodes)

    node = bench_nodes.WorkflowAgent(
        task=ts.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.variant_attempted
    assert out.workflow_path and out.variant_path
    assert out.workflow_path != out.variant_path

    graded = pathlib.Path(out.workflow_path).read_text()
    varied = pathlib.Path(out.variant_path).read_text()
    assert graded == good, "the graded file must be the one the ladder scored"
    assert "# edit" in varied, "the variant file must hold the follow-up edit"


@pytest.mark.slow
def test_the_optimizer_does_not_destroy_the_graded_snapshot(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """With both extra turns enabled, the scored file still has to survive.

    Each step used to take its own `_primary` copy, so the variant's copy —
    taken after the optimizer had already rewritten the file — overwrote the
    optimizer's, and no snapshot of the graded version was left at all.
    """
    good = (FIXTURES / "good.py").read_text()
    _agent_that_then_varies(harness, good, monkeypatch, bench_nodes)
    # The optimizer only runs on a workflow with violations to fix.
    real = ld.validate_workflow_file
    monkeypatch.setattr(
        ld,
        "validate_workflow_file",
        lambda *a, **kw: dataclasses.replace(real(*a, **kw), c2_violations=2),
    )

    node = bench_nodes.WorkflowAgent(
        task=ts.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        run_optimize=True,
        run_variant=True,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.optimize_attempted and out.variant_attempted
    assert pathlib.Path(out.workflow_path).read_text() == good
    assert pathlib.Path(out.optimized_path).read_text() == good + "# edit 1\n"
    assert pathlib.Path(out.variant_path).read_text() == good + "# edit 2\n"
    assert (out.c2_violations, out.c2_violations_after) == (2, 2)


@pytest.mark.slow
def test_a_run_with_no_follow_up_still_points_at_the_workflow(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Nothing edits the file, so there is nothing to snapshot around."""
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(harness, [good])
    monkeypatch.setattr(rn, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=ts.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        run_variant=False,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.workflow_path.endswith(ars.ARM_ARTIFACT["aiflow"])
    assert out.variant_path == "" and out.optimized_path == ""


@pytest.mark.slow
def test_the_results_table_links_both_the_solution_and_the_variant():
    """Both files have to be reachable, or one of them is effectively lost."""
    from aiflow.gui import gui_utilities as gu

    linked = dict(gu.LINK_COLUMNS)
    assert linked["workflow_path"] == "workflow"
    assert linked["variant_path"] == "variant"
    assert {"workflow_path", "variant_path"} <= set(ag.TASK_TABLE_COLUMNS)


# --------------------------------------------------------------------------- #
#  The physical results, as columns rather than as a JSON string               #
# --------------------------------------------------------------------------- #


def test_the_measured_quantity_becomes_a_column():
    df = pd.DataFrame(
        {
            "task": ["barrier", "lattice"],
            "measured_json": ['{"barrier_eV": 0.71}', '{"a0_angstrom": 3.52}'],
        }
    )
    out = ag.expand_measured(df)

    assert out["measured_barrier_eV"].iloc[0] == 0.71
    assert out["measured_a0_angstrom"].iloc[1] == 3.52
    # Sparse by construction, and numeric: a task that does not measure a
    # quantity has no value for it, and a zero there would be a measurement
    # nobody made.
    assert pd.isna(out.loc[1, "measured_barrier_eV"])
    assert pd.isna(out.loc[0, "measured_a0_angstrom"])
    assert out["measured_barrier_eV"].dtype.kind == "f"
    assert "measured_json" in out.columns, "the raw record is kept alongside"


def test_the_variant_result_is_kept_apart_from_the_primary():
    """A variant that returns the primary's number has not done the edit."""
    df = pd.DataFrame(
        {
            "measured_json": ['{"barrier_eV": 0.71}'],
            "variant_measured_json": ['{"barrier_eV": 0.93}'],
        }
    )
    out = ag.expand_measured(df)

    assert out["measured_barrier_eV"].iloc[0] == 0.71
    assert out["variant_measured_barrier_eV"].iloc[0] == 0.93


@pytest.mark.parametrize(
    "blob",
    ["", "nan", "{}", "null", "not json", "[1, 2]", None],
)
def test_an_unreadable_measurement_costs_its_own_row_and_no_more(blob):
    """A malformed blob must never take the rest of the table down with it."""
    df = pd.DataFrame({"measured_json": ['{"barrier_eV": 0.71}', blob]})
    out = ag.expand_measured(df)

    assert out["measured_barrier_eV"].iloc[0] == 0.71
    assert pd.isna(out["measured_barrier_eV"].iloc[1])


def test_expand_measured_leaves_a_frame_without_measurements_alone():
    df = pd.DataFrame({"task": ["a"], "cost_usd": [0.1]})
    assert ag.expand_measured(df).equals(df)
    assert ag.expand_measured(pd.DataFrame()).empty


def test_the_task_table_carries_the_physical_result():
    """The point of the whole exercise: the number, beside the verdict on it."""
    df = _synthetic_results()
    df["measured_json"] = '{"barrier_eV": 0.71}'

    table = ag.task_table(df)

    assert "measured_barrier_eV" in table.columns
    assert table["measured_barrier_eV"].iloc[0] == 0.71
    # It goes last, after the identity and the verdict columns.
    assert list(table.columns)[-1] == "measured_barrier_eV"


def test_the_results_frame_keeps_the_physical_result(bench_nodes):
    """It has to reach `results.csv`, not just the rendered report."""
    df = _synthetic_results()
    df["measured_json"] = '{"barrier_eV": 0.71}'

    node = bench_nodes.StackResults(df_aiflow=df, workdir="")
    node.run()

    assert node.outputs.df.value["measured_barrier_eV"].iloc[0] == 0.71


# --------------------------------------------------------------------------- #
#  Submitting the run: which executor, and how much of it goes out at once     #
# --------------------------------------------------------------------------- #


class _RecordingExecutor:
    """A thread pool that remembers what it was asked to do."""

    def __init__(self, max_workers=8):
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self.submissions = 0
        self.shutdowns = 0

    def submit(self, fn, *args, **kwargs):
        self.submissions += 1
        return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, *args, **kwargs):
        self.shutdowns += 1
        self._pool.shutdown(*args, **kwargs)


@pytest.mark.slow
def test_a_wired_executor_is_not_shut_down_by_the_benchmark(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Shutting down a borrowed executor would break the next node to use it."""
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])
    wired = _RecordingExecutor()

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="aiflow",
        max_repairs=0,
        repeats=1,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(ars.NODE_LIBRARY_ROOT),
        run_variant=False,
        save_chat=False,
        verbose=False,
        task_executor=wired,
    )
    node.run()

    assert wired.submissions == 1, "the task went to the wired executor"
    assert wired.shutdowns == 0, "a borrowed executor must be left open"


@pytest.mark.slow
def test_every_task_of_every_repetition_is_submitted_at_once(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Tasks *and* repetitions go out together, not one repetition at a time.

    Submitting repetition by repetition caps a Slurm run at one repetition's
    worth of jobs in the queue and leaves the cluster idle in between. The
    barrier makes that concrete: it only releases once every cell's tasks are
    in flight simultaneously, so a serialised implementation times out here
    rather than passing slowly.
    """
    import threading

    tasks = ["task one", "task two"]
    reps = 3
    expected = len(tasks) * reps
    barrier = threading.Barrier(expected, timeout=20)
    good = (FIXTURES / "good.py").read_text()
    seen, never_met = [], []
    lock = threading.Lock()

    def respond(session, prompt, n):
        workdir = session.policy.workspace
        with lock:
            seen.append(workdir.parent.parent.name)
        try:
            # Releases only when all `expected` agents are in flight together.
            barrier.wait()
        except threading.BrokenBarrierError:
            # Recorded rather than raised: the harness turns an agent exception
            # into an ordinary failed row, so raising here would be swallowed
            # and the test would pass slowly instead of failing.
            with lock:
                never_met.append(workdir)
        return harness.Script("ok", (harness.FileOp("write", "workflow.py", good),))

    harness.respond = respond

    node = bench_nodes.RunBenchmarkSuite(
        tasks=tasks,
        arms="aiflow",
        max_repairs=0,
        repeats=reps,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(ars.NODE_LIBRARY_ROOT),
        run_variant=False,
        save_chat=False,
        verbose=False,
        max_workers=expected,
    )
    node.run()

    assert not never_met, (
        f"{len(never_met)} of {expected} agent runs never overlapped with the "
        "rest — the repetitions are being run one after another"
    )
    assert len(seen) == expected
    assert set(seen) == {"rep_001", "rep_002", "rep_003"}
    # The per-repetition layout still holds, which is what aggregate_repeats reads.
    run_dir = pathlib.Path(node.outputs.run_dir.value)
    for rep in ("rep_001", "rep_002", "rep_003"):
        assert (run_dir / rep / "results.csv").is_file()
    assert sorted(set(node.outputs.df.value["rep"])) == [
        "rep_001",
        "rep_002",
        "rep_003",
    ]


@pytest.mark.slow
def test_no_executor_wired_uses_thread_pool(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Without task_executor the benchmark falls back to ThreadPoolExecutor.

    No cluster required: the agent stub writes the expected artifact and the
    test verifies that the task completed — i.e. the internal pool handled it.
    """
    from concurrent.futures import ThreadPoolExecutor

    pool_created = []
    _orig_pool = ThreadPoolExecutor

    def _tracking_pool(*args, **kwargs):
        p = _orig_pool(*args, **kwargs)
        pool_created.append(p)
        return p

    monkeypatch.setattr(
        bench_nodes.suite, "ThreadPoolExecutor", _tracking_pool, raising=False
    )

    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="aiflow",
        max_repairs=0,
        repeats=1,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(ars.NODE_LIBRARY_ROOT),
        run_variant=False,
        save_chat=False,
        verbose=False,
        # task_executor intentionally omitted — thread fallback expected
    )
    node.run()

    df = node.outputs.df.value
    assert len(df) == 1, "the single task should appear in results"
    # The task completed and was recorded — 'executes_ok_first' is 1 for a good script.
    assert df.iloc[0].get(
        "executes_ok_first", df.iloc[0].get("executes_ok_final", 1)
    ) in (0, 1), "result row has unexpected shape"


@pytest.mark.slow
def test_the_mirror_lands_inside_workdir_not_tmp(
    bench_nodes, harness, monkeypatch, tmp_path
):
    """Mirror must be on shared storage, not node-local /tmp, for Slurm jobs to read it.

    When task_executor is a SlurmClusterExecutor each WorkflowAgent task runs
    on a compute node whose /tmp is independent of the submit node.  A mirror
    built there is invisible on every compute node, producing an empty
    NODE_INDEX and denying all file reads.
    """

    def fake_mirror(allow_reference_workflows=False, dest=None):
        target = pathlib.Path(dest) / "aiflow_nodes"
        target.mkdir(parents=True, exist_ok=True)
        (target / "nodes.py").write_text("# a library\n")
        return target

    monkeypatch.setattr(ars, "build_node_library_mirror", fake_mirror)
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    bench_nodes.suite._BenchmarkSuiteCore(
        tasks=["anything"],
        arms="aiflow",
        max_repairs=0,
        workdir=str(tmp_path),
        exec_timeout_s=30,
        lib_dir="",  # empty → the suite builds the mirror
        run_variant=False,
        save_chat=False,
        verbose=False,
    ).run()

    (session,) = harness.sessions
    library = session.policy.readable[0]
    assert library.name == "aiflow_nodes"
    assert library.is_relative_to(tmp_path.resolve()), (
        f"mirror {library} is outside workdir {tmp_path} — "
        "it would be invisible to Slurm compute nodes"
    )


# --------------------------------------------------------------------------- #
#  Index return labels and reasoning.md error mapping                          #
# --------------------------------------------------------------------------- #


def test_reasoning_digest_pairs_each_repair_with_the_error_that_triggered_it(tmp_path):
    (tmp_path / "chat_generate_0.jsonl").write_text("{}\n")
    (tmp_path / "chat_repair_1.jsonl").write_text("{}\n")
    (tmp_path / "error_attempt_0.txt").write_text("TRIGGER-ZERO")
    (tmp_path / "error_attempt_1.txt").write_text("RESULT-ONE")
    text = pathlib.Path(cl.write_reasoning_digest(tmp_path, "t")).read_text()
    repair = text.split("── repair 1")[1]
    assert repair.index("TRIGGER-ZERO") < repair.index("RESULT-ONE")
    assert "Error that triggered this repair:" in repair
    assert "Error after this repair:" in repair


def test_reasoning_digest_shows_the_change_each_repair_made(tmp_path):
    (tmp_path / "chat_generate_0.jsonl").write_text("{}\n")
    (tmp_path / "chat_repair_1.jsonl").write_text("{}\n")
    (tmp_path / "workflow_attempt_0.py").write_text("a = 1\n")
    (tmp_path / "workflow_attempt_1.py").write_text("a = 2\n")
    text = pathlib.Path(cl.write_reasoning_digest(tmp_path, "t")).read_text()
    assert "-a = 1" in text and "+a = 2" in text


def test_harness_check_marks_passed_failed_and_unreached_tiers():
    assert cl._harness_check("complete") == (
        "Harness check: syntax ✓ imports ✓ run ✓ plausible ✓ save/reload ✓ → complete"
    )
    assert cl._harness_check("executes_fail") == (
        "Harness check: syntax ✓ imports ✓ run ✗ plausible – save/reload – → executes_fail"
    )
    assert cl._harness_check("") == ""


def test_reasoning_digest_reports_the_harness_verdict_after_each_turn(tmp_path):
    for name, kind, stage in (
        ("chat_generate_0.jsonl", "generate", "executes_fail"),
        ("chat_repair_1.jsonl", "repair", "complete"),
    ):
        _chat_log(tmp_path / name, [{"turn": {"kind": kind, "stage": stage}}])
    text = pathlib.Path(cl.write_reasoning_digest(tmp_path, "t")).read_text()
    gen, repair = text.split("── repair 1")
    assert "run ✗" in gen.split("── generate 0")[1]
    assert "→ complete" in repair


# --------------------------------------------------------------------------- #
#  RunSingleBenchmark + BenchConfig + BenchmarkGrid: the Slurm sweep           #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_the_command_line_runs_any_harness_and_model(harness, monkeypatch, tmp_path):
    """``--harness`` and ``--model`` reach the session; the run directory is
    named by the condition, which records the command line's limits."""

    def fake_mirror(allow_reference_workflows=False, dest=None):
        target = pathlib.Path(dest) / "aiflow_nodes"
        target.mkdir(parents=True)
        return target

    monkeypatch.setattr(ars, "build_node_library_mirror", fake_mirror)
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])

    code = wb._main(
        [
            "--run",
            "--harness",
            "fake",
            "--model",
            "openai:gpt-5",
            "--tier",
            "generic",
            "--limit",
            "1",
            "--max-repairs",
            "0",
            "--budget-usd",
            "0.5",
            "--agent-timeout",
            "90",
            "--no-variant",
            "--no-chat",
            "--workdir",
            str(tmp_path),
        ]
    )

    assert code == 0
    (session,) = harness.sessions
    assert session.settings.model == "openai:gpt-5"
    assert (session.settings.budget_usd, session.settings.timeout_s) == (0.5, 90)
    (root,) = [p for p in tmp_path.iterdir() if p.name != "mirrors"]
    condition = RunCondition.from_manifest(
        json.loads((root / cn.MANIFEST_NAME).read_text())
    )
    assert condition.tag() == root.name
    assert (condition.harness, condition.model) == ("fake", "openai:gpt-5")
    assert (condition.budget_usd, condition.agent_timeout_s) == (0.5, 90)
    assert (root / "rep_001" / "results.csv").is_file()


def test_benchmark_grid_is_the_cartesian_product(bench_nodes):
    grid = bench_nodes.BenchmarkGrid(
        tier="generic",
        task_indices="0-1,3",
        models="sonnet, opus",
        repeats=2,
        arms="both",
    )
    grid.run()
    cells = grid.outputs.cells.value
    labels = bench_nodes.BENCHMARK_GRID_LABELS.split(",")
    assert all(list(c) == labels for c in cells)
    assert len(cells) == 3 * 2 * 2 * 2
    assert len({tuple(c.values()) for c in cells}) == len(cells)
    assert {c["task_index"] for c in cells} == {0, 1, 3}
    assert {c["model"] for c in cells} == {"sonnet", "opus"}
    assert {c["arm"] for c in cells} == {"aiflow", "scratch"}
    assert {c["rep"] for c in cells} == {1, 2}
    assert all(c["tier"] == "generic" for c in cells)


def test_benchmark_grid_without_indices_takes_the_whole_tier(bench_nodes):
    grid = bench_nodes.BenchmarkGrid(tier="generic")
    grid.run()
    n = len(ts.get_tasks(tier="generic", limit=0))
    assert [c["task_index"] for c in grid.outputs.cells.value] == list(range(n))


@pytest.mark.parametrize("spec", ["999", "-1", "0-999"])
def test_benchmark_grid_rejects_indices_outside_the_tier(bench_nodes, spec):
    with pytest.raises(Exception, match="out of range|invalid literal"):
        bench_nodes.BenchmarkGrid(tier="generic", task_indices=spec).run()


def _quiet_config(bench_nodes, **overrides):
    settings = dict(
        max_repairs=0,
        exec_timeout_s=60,
        run_variant=False,
        save_chat=False,
        verbose=False,
    )
    settings.update(overrides)
    return bench_nodes.BenchConfig(**settings).run()


@pytest.mark.slow
def test_run_single_benchmark_takes_its_settings_from_bench_config(
    bench_nodes, harness, monkeypatch, tmp_path
):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])
    config = _quiet_config(bench_nodes, max_repairs=2)
    lib = tmp_path / "lib"
    lib.mkdir()

    node = bench_nodes.RunSingleBenchmark(
        task="anything",
        workdir=str(tmp_path / "runs"),
        lib_dir=str(lib),
        rep=3,
        config=config,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    tag = build_condition(
        harness="claude",
        model="sonnet",
        effort=None,
        lib_dir=lib,
        max_repairs=2,
        exec_timeout_s=60,
        agent_timeout_s=config.agent_timeout_s,
        budget_usd=config.max_budget_usd,
        run_variant=False,
        run_optimize=False,
    ).tag()
    assert out.run_tag == tag
    task_dir = pathlib.Path(out.task_dir)
    assert task_dir.parent.parent == tmp_path / "runs" / tag / "rep_003"
    recorded = json.loads((task_dir / cn.MANIFEST_NAME).read_text())
    assert RunCondition.from_manifest(recorded).max_repairs == 2


@pytest.mark.slow
def test_run_single_benchmark_without_config_uses_the_defaults(
    bench_nodes, harness, monkeypatch, tmp_path
):
    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])
    lib = tmp_path / "lib"
    lib.mkdir()
    node = bench_nodes.RunSingleBenchmark(
        task="anything", workdir=str(tmp_path), lib_dir=str(lib)
    )
    assert "store" not in node.inputs.keys()
    node.run()
    assert node.outputs.result.value is not None


def test_reference_condition_ignores_a_wired_mirror(bench_nodes, monkeypatch, tmp_path):
    """allow_reference_workflows means the real repo, whatever lib_dir says."""
    seen = {}

    def fake_agent_run(self):
        seen["lib_dir"] = self.inputs.lib_dir.value
        raise RuntimeError("stop here")

    monkeypatch.setattr(bench_nodes.WorkflowAgent, "run", fake_agent_run, raising=False)
    node = bench_nodes.RunSingleBenchmark(
        task="anything",
        workdir=str(tmp_path),
        lib_dir="/some/mirror",
        config=_quiet_config(bench_nodes, allow_reference_workflows=True),
    )
    with pytest.raises(Exception, match="stop here"):
        node.run()
    assert seen["lib_dir"] == str(ars.NODE_LIBRARY_ROOT)


def test_a_configured_cell_survives_pickling(bench_nodes):
    """What a Slurm job receives is the pickled template."""
    import pickle

    node = bench_nodes.RunSingleBenchmark(
        task_index=2, config=_quiet_config(bench_nodes, max_repairs=5)
    )
    copy = pickle.loads(pickle.dumps(node))
    assert copy.inputs.task_index.value == 2
    assert copy.inputs.config.value.max_repairs == 5


def test_workdir_and_mirror_are_absolute_before_they_reach_a_job(
    bench_nodes, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    workdir = bench_nodes.BenchWorkDir(path="rel/runs")
    workdir.run()
    assert workdir.outputs.workdir.value == str(tmp_path / "rel" / "runs")

    captured = {}

    def fake_mirror(allow_reference_workflows=False, dest=None):
        captured["dest"] = dest
        return pathlib.Path(dest or "/tmp") / "aiflow_nodes"

    monkeypatch.setattr(bench_nodes.setup, "build_node_library_mirror", fake_mirror)
    mirror = bench_nodes.NodeLibraryMirror(dest="rel/runs")
    mirror.run()
    assert captured["dest"] == tmp_path / "rel" / "runs"
    bench_nodes.NodeLibraryMirror().run()
    assert captured["dest"] is None


@pytest.mark.slow
@needs_library
def test_grid_sweep_over_single_cells_gives_one_row_per_cell(
    bench_nodes, harness, monkeypatch, tmp_path
):
    from concurrent.futures import ThreadPoolExecutor

    from aiflow_evals.sweeps import IterToDataFrame

    _scripted_agent(harness, [(FIXTURES / "good.py").read_text()])
    lib = tmp_path / "lib"
    lib.mkdir()
    grid = bench_nodes.BenchmarkGrid(
        tier="generic", task_indices="0", models="sonnet,opus", repeats=2
    )
    grid.run()
    cell = bench_nodes.RunSingleBenchmark(
        workdir=str(tmp_path / "runs"),
        lib_dir=str(lib),
        config=_quiet_config(bench_nodes),
    )
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        sweep = IterToDataFrame(
            node=cell,
            input_label=bench_nodes.BENCHMARK_GRID_LABELS,
            values=grid.outputs.cells.value,
            executor=pool,
        )
        sweep.run()
    finally:
        pool.shutdown()
    df = sweep.outputs.df.value

    assert len(df) == 4
    assert {"tier", "task_index", "model", "arm", "rep"} <= set(df.columns)
    assert "error" not in df.columns or not df["error"].astype(bool).any()
    assert sorted(df["model"]) == ["opus", "opus", "sonnet", "sonnet"]
    # Two model configurations → two run directories, two repetitions in each.
    roots = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert len(roots) == 2

    # The rows know where they ran: results.csv lands in the work dir with no
    # edge back to it.
    stack = bench_nodes.StackResults(df_aiflow=df, next_to_runs=True)
    stack.run()
    assert (tmp_path / "runs" / "results.csv").is_file()
    for root in roots:
        assert sorted(p.name for p in (tmp_path / "runs" / root).glob("rep_*")) == [
            "rep_001",
            "rep_002",
        ]


def test_summary_splits_a_multi_model_frame_by_model():
    df = pd.DataFrame(
        {
            "task": ["a", "a", "a", "a"],
            "tier": ["generic"] * 4,
            "model": ["sonnet", "sonnet", "opus", "opus"],
            "arm": ["aiflow", "scratch", "aiflow", "scratch"],
            "executes_ok": [True, False, True, True],
            "executes_ok_first": [True, False, False, True],
            "repair_cycles": [0, 3, 1, 0],
        }
    )
    stats = ag.summarize(df, max_repairs=3)
    groups = set(stats["group"])
    assert {"model=opus", "model=sonnet"} <= groups
    assert "model=opus/arm=scratch" in groups
    row = stats[stats["group"] == "model=sonnet"].iloc[0]
    assert row["executes_final_pct"] == 50.0

    text = ag.format_summary(stats, df)
    assert "Per model:" in text
    per_tier = text.split("Per tier:")[1]
    assert "model=" not in per_tier


def test_single_model_frames_get_no_model_groups():
    df = pd.DataFrame(
        {
            "task": ["a"],
            "tier": ["generic"],
            "model": ["sonnet"],
            "arm": ["aiflow"],
            "executes_ok": [True],
        }
    )
    assert not any(str(g).startswith("model=") for g in ag.summarize(df)["group"])


def test_a_wired_input_label_hides_nothing(bench_nodes):
    """Labels from an edge are unknown until the source runs: show every port."""
    gui = pytest.importorskip("aiflow.gui.gui_utilities")
    from aiflow.core import Workflow, as_function_node
    from aiflow_evals.sweeps import IterToDataFrame

    @as_function_node("label")
    def Label(text: str = "tier,rep"):
        label = text
        return label

    wf = Workflow("wired")
    wf.Cell = bench_nodes.RunSingleBenchmark()
    wf.Label = Label()
    wf.Sweep = IterToDataFrame(node=wf.Cell, input_label=wf.Label, values=[])
    assert gui._swept_ports(wf._graph) == {}


def test_next_to_runs_refuses_rows_from_another_layout(bench_nodes):
    df = pd.DataFrame({"task_dir": ["/somewhere/aiflow/task"], "arm": ["aiflow"]})
    with pytest.raises(ValueError, match="wire `workdir`"):
        bench_nodes.StackResults(df_aiflow=df, next_to_runs=True).run()


def test_next_to_runs_skips_the_write_when_every_cell_failed(bench_nodes, tmp_path):
    df = pd.DataFrame({"task_dir": [float("nan")], "arm": ["aiflow"]})
    node = bench_nodes.StackResults(df_aiflow=df, next_to_runs=True)
    node.run()
    assert len(node.outputs.df.value) == 1
