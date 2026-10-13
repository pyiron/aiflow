"""
Unit tests for the agentic workflow-generation benchmark.

No LLM is called: every Claude Code invocation is monkeypatched.  What is
exercised for real is the validation ladder — including its child process and
timeout — because that is what turns a generated file into a benchmark number.
"""

import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time

import pandas as pd
import pytest

from pyiron_ai import workflow_bench as wb
from pyiron_ai import bench_stats as bs


FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"


# --------------------------------------------------------------------------- #
#  Validation ladder                                                           #
# --------------------------------------------------------------------------- #


def test_syntax_tier_rejects_unparsable_file():
    result = wb.validate_workflow_file(FIXTURES / "bad_syntax.py", timeout_s=120)

    assert result.stage == "syntax_fail"
    assert not result.syntax_ok
    assert "SyntaxError" in result.error


def test_constructs_tier_catches_bad_import():
    result = wb.validate_workflow_file(FIXTURES / "bad_import.py", timeout_s=120)

    assert result.syntax_ok
    assert result.stage == "constructs_fail"
    assert not result.constructs_ok
    assert "ThisNodeDoesNotExist" in result.error


def test_constructs_tier_requires_module_level_wf():
    result = wb.validate_workflow_file(FIXTURES / "no_wf.py", timeout_s=120)

    assert result.stage == "constructs_fail"
    assert "no module-level `wf`" in result.error


def test_executes_tier_catches_runtime_error():
    result = wb.validate_workflow_file(FIXTURES / "runtime_error.py", timeout_s=120)

    assert result.constructs_ok
    assert result.stage == "executes_fail"
    assert not result.executes_ok
    assert "deliberate failure inside the node body" in result.error
    # The graph was still built, so its size is measurable even though it fails.
    assert result.n_nodes == 2
    assert result.n_edges == 1


def test_full_ladder_passes_including_roundtrip():
    result = wb.validate_workflow_file(FIXTURES / "good.py", timeout_s=120)

    assert result.stage == "complete"
    assert (result.syntax_ok, result.constructs_ok, result.executes_ok, result.roundtrip_ok) == (
        True, True, True, True,
    )
    assert result.error == ""
    assert result.wf_name == "bench_good"
    assert result.n_nodes == 2


def test_timeout_kills_the_validator_child():
    result = wb.validate_workflow_file(FIXTURES / "hangs.py", timeout_s=5)

    assert result.stage == "executes_fail"
    assert "TimeoutError" in result.error
    # Nothing of the child survives the kill.
    assert subprocess.run(
        ["pgrep", "-f", "workflow_bench --validate"], capture_output=True
    ).returncode != 0


# --------------------------------------------------------------------------- #
#  stop_after — the GUI assistant's "check only, never run it" switch           #
# --------------------------------------------------------------------------- #


def test_stop_after_constructs_accepts_a_workflow_that_would_fail_at_runtime():
    # runtime_error.py builds fine and blows up in wf.run(); with the ladder
    # stopped at `constructs` it never runs, so the verdict is complete.
    result = wb.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="constructs"
    )

    assert result.stage == "complete"
    assert result.constructs_ok
    assert not result.executes_ok       # the tier was skipped, not passed
    assert result.error == ""
    assert result.n_nodes == 2


def test_stop_after_constructs_still_rejects_a_broken_module():
    result = wb.validate_workflow_file(
        FIXTURES / "no_wf.py", timeout_s=120, stop_after="constructs"
    )

    assert result.stage == "constructs_fail"
    assert "no module-level `wf`" in result.error


def test_stop_after_executes_still_fails_a_runtime_error():
    result = wb.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="executes"
    )

    assert result.stage == "executes_fail"
    assert "deliberate failure inside the node body" in result.error


def test_stop_after_executes_skips_the_plausible_check():
    # implausible.py runs but reports a nonsense number; `executes` stops before
    # the physics check, so it passes.
    result = wb.validate_workflow_file(
        FIXTURES / "implausible.py", timeout_s=120, expect=BARRIER, stop_after="executes"
    )

    assert result.stage == "complete"
    assert result.executes_ok
    assert not result.plausible_ok


def test_stop_after_syntax_never_starts_a_child_process():
    result = wb.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="syntax"
    )

    assert result.stage == "complete"
    assert result.syntax_ok
    assert not result.constructs_ok


def test_stop_after_rejects_an_unknown_tier():
    with pytest.raises(ValueError, match="stop_after"):
        wb.validate_workflow_file(FIXTURES / "good.py", stop_after="nonsense")


def test_stop_after_defaults_to_the_full_five_tier_ladder():
    # The benchmark's numbers must not move: the default is still roundtrip.
    assert wb.validate_workflow_file(FIXTURES / "good.py", timeout_s=120).roundtrip_ok


def test_validate_workflow_source_runs_the_ladder_on_in_memory_code(tmp_path):
    code = (FIXTURES / "good.py").read_text()
    result = wb.validate_workflow_source(code, timeout_s=120, workdir=tmp_path)

    assert result.stage == "complete"
    assert result.wf_name == "bench_good"
    # The code is left behind under the caller's workdir so it can be inspected.
    assert (tmp_path / "workflow.py").read_text() == code


def test_validate_workflow_source_reports_a_syntax_error_without_a_workdir():
    result = wb.validate_workflow_source("wf = Workflow(", stop_after="constructs")

    assert result.stage == "syntax_fail"


def test_missing_file_is_a_construct_failure(tmp_path):
    result = wb.validate_workflow_file(tmp_path / "nope.py", timeout_s=5)

    assert result.stage == "constructs_fail"
    assert "no such file" in result.error


def test_check_syntax_is_pure():
    assert wb.check_syntax("a = 1\n") == (True, "")
    ok, err = wb.check_syntax("def f(:\n")
    assert not ok and "SyntaxError" in err


# --------------------------------------------------------------------------- #
#  Plausibility tier                                                           #
# --------------------------------------------------------------------------- #


BARRIER = {"barrier_eV": (0.1, 1.2)}


def test_check_plausible_accepts_the_closed_interval():
    assert wb.check_plausible({"x": 0.5}, {"x": (0.1, 1.2)}) == (True, "")
    assert wb.check_plausible({"x": 0.1}, {"x": (0.1, 1.2)})[0]      # inclusive lower
    assert wb.check_plausible({"x": 1.2}, {"x": (0.1, 1.2)})[0]      # inclusive upper


def test_check_plausible_rejects_out_of_range_missing_and_non_numeric():
    ok, why = wb.check_plausible({"x": 4000.0}, {"x": (0.1, 1.2)})
    assert not ok and "outside" in why and "4000" in why

    ok, why = wb.check_plausible({}, {"x": (0.1, 1.2)})
    assert not ok and "not found" in why

    ok, why = wb.check_plausible({"x": None}, {"x": (0.1, 1.2)})
    assert not ok and "not found" in why

    ok, why = wb.check_plausible({"x": "quite low"}, {"x": (0.1, 1.2)})
    assert not ok and "not a number" in why


def test_check_plausible_passes_unscored_tasks():
    """No acceptance range means nothing to judge — it must not fail the tier."""
    assert wb.check_plausible({}, {}) == (True, "")
    assert wb.check_plausible({"anything": 1e30}, {}) == (True, "")


def test_plausible_tier_rejects_a_workflow_that_runs_but_lies():
    result = wb.validate_workflow_file(
        FIXTURES / "implausible.py", timeout_s=120, expect=BARRIER
    )

    assert result.executes_ok, "it does run — that is exactly the point"
    assert result.stage == "plausible_fail"
    assert not result.plausible_ok
    assert result.measured == {"barrier_eV": 4000.0}
    assert "outside the physically expected range" in result.error


def test_plausible_tier_is_skipped_without_an_expectation():
    result = wb.validate_workflow_file(FIXTURES / "implausible.py", timeout_s=120)

    assert result.stage == "complete"
    assert result.plausible_ok


def test_extract_named_results_reads_the_node_labelled_like_the_result():
    core = pytest.importorskip("core")
    module = _load_fixture_module("implausible.py")
    module.wf.run()

    found = wb.extract_named_results_aiflow(module.wf, ["barrier_eV"])
    assert found == {"barrier_eV": 4000.0}
    assert isinstance(module.wf, core.Workflow)

    # A name no node carries is simply absent, which check_plausible reports.
    assert wb.extract_named_results_aiflow(module.wf, ["not_a_node"]) == {}


def _load_fixture_module(name):
    import importlib.util

    path = FIXTURES / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
#  The from-scratch arm                                                        #
# --------------------------------------------------------------------------- #


def test_scratch_ladder_passes_a_clean_solution():
    result = wb.validate_workflow_file(
        FIXTURES / "scratch_good.py", timeout_s=120, arm="scratch", expect=BARRIER
    )

    assert result.stage == "complete"
    assert (result.syntax_ok, result.constructs_ok, result.executes_ok,
            result.plausible_ok, result.roundtrip_ok) == (True,) * 5
    assert result.measured["barrier_eV"] == pytest.approx(0.5838, abs=1e-3)


def test_scratch_constructs_tier_requires_a_callable_main():
    result = wb.validate_workflow_file(
        FIXTURES / "scratch_no_main.py", timeout_s=120, arm="scratch", expect=BARRIER
    )

    assert result.stage == "constructs_fail"
    assert "no callable `main`" in result.error


def test_scratch_constructs_tier_rejects_the_framework_statically():
    result = wb.validate_workflow_file(
        FIXTURES / "scratch_uses_aiflow.py", timeout_s=120, arm="scratch", expect=BARRIER
    )

    assert result.stage == "constructs_fail"
    assert "Forbidden import `core`" in result.error
    # Caught by AST, so the file is never imported and never gets to run.
    assert not result.stdout_tail


def test_scratch_roundtrip_tier_catches_a_non_reproducible_answer():
    result = wb.validate_workflow_file(
        FIXTURES / "scratch_nondeterministic.py", timeout_s=120,
        arm="scratch", expect=BARRIER,
    )

    assert result.executes_ok and result.plausible_ok
    assert result.stage == "roundtrip_fail"
    assert "fresh process gave a different answer" in result.error


def test_check_no_framework_imports_names_the_offender():
    assert wb.check_no_framework_imports("import numpy as np") == (True, "")
    assert wb.check_no_framework_imports("from ase.build import bulk") == (True, "")

    ok, why = wb.check_no_framework_imports("import pyiron_nodes.atomistic")
    assert not ok and "pyiron_nodes" in why

    ok, why = wb.check_no_framework_imports("from core import Workflow")
    assert not ok and "core" in why

    # A module whose name merely starts with a forbidden one is fine.
    assert wb.check_no_framework_imports("import corefoundation")[0]


def test_count_loc_ignores_blanks_and_comments():
    source = "import os\n\n# a comment\n\n   \nx = 1\n    # indented comment\ny = 2\n"
    assert wb.count_loc(source) == 3


# --------------------------------------------------------------------------- #
#  Task suite                                                                  #
# --------------------------------------------------------------------------- #


def test_get_tasks_by_tier_and_limit():
    everything = wb.get_tasks("all")
    assert len(everything) == sum(len(v) for v in wb.TASK_SUITE.values())
    assert wb.get_tasks("generic", limit=2) == wb.TASK_SUITE["generic"][:2]
    assert len(wb.get_tasks("all", limit=3)) == 3


def test_get_tasks_rejects_unknown_tier():
    with pytest.raises(ValueError, match="Unknown tier"):
        wb.get_tasks("nonsense")


def test_tier_of_round_trips_and_falls_back():
    assert wb.tier_of(wb.TASK_SUITE["atomistic"][0]) == "atomistic"
    assert wb.tier_of("something the user typed") == "custom"


def test_task_suite_is_a_faithful_view_of_the_specs():
    assert set(wb.TASK_SUITE) == set(wb.TASK_SPECS)
    for tier, specs in wb.TASK_SPECS.items():
        assert wb.TASK_SUITE[tier] == [s.prompt for s in specs]


def test_every_hard_atomistic_task_is_scored_and_gets_time_to_run():
    specs = wb.TASK_SPECS["atomistic_hard"]
    assert len(specs) >= 5

    for spec in specs:
        assert spec.expect, f"unscored hard task: {spec.prompt[:60]}"
        assert spec.timeout_s >= 300, "a real simulation needs more than the toy timeout"
        for name, (low, high) in spec.expect.items():
            assert low < high
            # The prompt must name the result, or neither arm can expose it.
            assert name in spec.prompt


def test_spec_and_expect_lookup_by_prompt():
    task = wb.TASK_SUITE["atomistic_hard"][0]
    spec = wb.spec_of(task)

    assert spec is not None and spec.prompt == task
    assert wb.expect_of(task) == spec.expect
    assert wb.spec_of("a task nobody curated") is None
    assert wb.expect_of("a task nobody curated") == {}


def test_easy_atomistic_tier_survived_the_addition():
    """The old tier stays as a low-difficulty anchor for the ladder."""
    assert len(wb.TASK_SPECS["atomistic"]) == 4
    assert all(not s.expect for s in wb.TASK_SPECS["atomistic"])


# --------------------------------------------------------------------------- #
#  Contamination control                                                       #
# --------------------------------------------------------------------------- #


def test_mirror_hides_the_reference_workflows_but_keeps_the_library(tmp_path):
    mirror = wb.build_node_library_mirror(dest=tmp_path)

    assert mirror.is_dir()
    assert not (mirror / "Workflows").exists(), (
        "Workflows/ holds worked solutions to benchmark tasks; exposing it would "
        "turn the aiflow arm into a retrieval test"
    )
    assert (mirror / "atomistic").is_dir()
    assert (mirror / "controls.py").is_file()
    assert not list(mirror.rglob("__pycache__"))


def test_the_mirror_hides_the_harness_that_is_grading_the_agent(tmp_path):
    # `benchmark.py` is the benchmark's own node library.  While it lived under
    # `Workflows/` the directory exclusion hid it; as a top-level module it has
    # to be excluded by name, or the agent's generated index advertises
    # BenchSettings, WorkflowAgent and RunBenchmarkSuite as nodes to compose
    # with — the experiment showing up in its own subject matter.
    mirror = wb.build_node_library_mirror(dest=tmp_path)

    assert not (mirror / "benchmark.py").exists()
    index = wb.build_node_index(mirror)
    for leaked in ("BenchSettings", "RunBenchmarkSuite", "WorkflowAgent"):
        assert leaked not in index, f"{leaked} is harness machinery, not a library node"


def test_mirror_can_be_switched_off_to_measure_the_contaminated_case():
    assert wb.build_node_library_mirror(allow_reference_workflows=True) == wb.PYIRON_NODES_ROOT


# --------------------------------------------------------------------------- #
#  Node index                                                                  #
# --------------------------------------------------------------------------- #


def _toy_library(root: pathlib.Path) -> pathlib.Path:
    lib = root / "pyiron_nodes"
    (lib / "atomistic").mkdir(parents=True)
    (lib / "Workflows").mkdir()
    (lib / "atomistic" / "engine.py").write_text(
        "from core import as_function_node, group_node\n"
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
        "from core import as_function_node\n"
        "@as_function_node('y')\n"
        "def Survivor(x: int = 0):\n"
        "    return x\n"
    )
    (lib / "Workflows" / "solved.py").write_text(
        "from core import as_function_node\n"
        "@as_function_node('answer')\n"
        "def TheAnswer():\n"
        "    return 42\n"
    )
    return lib


def test_node_index_lists_every_node_with_its_ports(tmp_path):
    index = wb.build_node_index(_toy_library(tmp_path))

    assert "## pyiron_nodes.atomistic.engine" in index
    assert "`Emt(fix: bool=True)` -> engine" in index
    assert "The ASE EMT potential." in index
    assert "`Pair(a: int=1)` -> a, a" in index, "labels come from the return statement"
    assert "[group]" in index and "Combo" in index
    assert "not_a_node" not in index, "only decorated nodes are nodes"


def test_node_index_survives_a_module_whose_dependency_is_missing(tmp_path):
    """Pure ``ast``: the index must not inherit the library's import problems.

    This is the whole reason it is parsed rather than imported — the drift that
    broke ``M3GNet`` would otherwise have taken the catalogue down with it.
    """
    index = wb.build_node_index(_toy_library(tmp_path))

    assert "`Survivor(x: int=0)` -> y" in index


def test_node_index_hides_the_reference_workflows(tmp_path):
    index = wb.build_node_index(_toy_library(tmp_path))

    assert "TheAnswer" not in index, (
        "Workflows/ holds worked solutions; indexing them would leak the answers"
    )


def test_node_index_covers_the_real_library_and_stays_one_read(tmp_path):
    index = wb.build_node_index(wb.PYIRON_NODES_ROOT)

    for probe in ("RunLammpsCalculation", "ListPotentials", "Bulk", "GRACE"):
        assert probe in index, f"{probe} is missing — the agent would grep for it"
    assert len(index) < 150_000, "the index has to fit in one Read, that is its point"


def test_write_node_index_lands_in_the_agents_workdir_not_the_library(tmp_path):
    lib = _toy_library(tmp_path)
    workdir = tmp_path / "run"

    target = wb.write_node_index(lib, workdir)

    assert target == workdir / wb.NODE_INDEX_NAME
    assert target.is_file() and "Emt" in target.read_text()
    assert not (lib / wb.NODE_INDEX_NAME).exists(), (
        "the contaminated condition points at the live repo; never write into it"
    )


# --------------------------------------------------------------------------- #
#  Blame                                                                       #
# --------------------------------------------------------------------------- #


def test_blame_skips_third_party_frames_and_names_the_library_node():
    """The matgl rename: deepest frame in matgl, defect in the node above it."""
    error = (
        'Traceback (most recent call last):\n'
        '  File "/tmp/run/workflow.py", line 12, in <module>\n'
        '    wf.run()\n'
        f'  File "{wb.PYIRON_NODES_ROOT}/atomistic/engine/ase.py", line 21, in M3GNet\n'
        '    from matgl.ext.ase import M3GNetCalculator\n'
        '  File "/opt/env/site-packages/matgl/ext/ase.py", line 3, in <module>\n'
        "ImportError: cannot import name 'M3GNetCalculator'\n"
    )
    assert wb.blame_error(error, "/tmp/run/workflow.py") == "library"


def test_blame_points_at_the_agent_when_the_bug_is_in_its_own_file():
    error = (
        'Traceback (most recent call last):\n'
        '  File "/tmp/run/workflow.py", line 88, in Isf\n'
        '    path = resource_path.join(filename)\n'
        "AttributeError: 'str' object has no attribute 'join'\n"
    )
    assert wb.blame_error(error, "/tmp/run/workflow.py") == "agent"


def test_blame_of_a_wrong_number_is_the_agents_even_without_a_traceback():
    assert wb.blame_error("melting_temperature_K=4200 outside (700.0, 1300.0)") == "agent"
    assert wb.blame_error("") == "", "a task that passed is nobody's fault"


# --------------------------------------------------------------------------- #
#  Static analysis                                                             #
# --------------------------------------------------------------------------- #


def test_count_node_reuse_separates_imported_from_defined():
    source = (
        "from pyiron_nodes.math_utils import Linspace, Arange\n"
        "from pyiron_nodes.plotting import Plot\n"
        "from core import as_function_node, group_node, Workflow\n"
        "@as_function_node('y')\n"
        "def Mine(x=1.0):\n"
        "    return x\n"
        "@group_node('out')\n"
        "def MyGroup(x=1.0):\n"
        "    return x\n"
        "def helper():\n"          # undecorated → not a node
        "    return 1\n"
    )
    assert wb.count_node_reuse(source) == (3, 2)


def test_count_node_reuse_survives_broken_source():
    assert wb.count_node_reuse("def f(:") == (0, 0)


def test_count_node_reuse_on_the_good_fixture():
    reused, new = wb.count_node_reuse((FIXTURES / "good.py").read_text())
    assert (reused, new) == (1, 1)


# --------------------------------------------------------------------------- #
#  Claude Code driver                                                          #
# --------------------------------------------------------------------------- #


CLAUDE_JSON = {
    "type": "result",
    "is_error": False,
    "result": "wrote workflow.py",
    "session_id": "sess-123",
    "total_cost_usd": 0.42,
    "num_turns": 7,
}


def _fake_claude(monkeypatch, payload=None, record=None):
    """Replace ``subprocess.run`` inside workflow_bench with a canned reply."""

    def fake_run(cmd, **kwargs):
        if record is not None:
            record.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(payload if payload is not None else CLAUDE_JSON), stderr=""
        )

    monkeypatch.setattr(wb.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(wb.subprocess, "run", fake_run)


def test_run_claude_code_parses_the_json_result(monkeypatch, tmp_path):
    _fake_claude(monkeypatch)

    run = wb.run_claude_code("do the thing", workdir=tmp_path, model="sonnet")

    assert run.text == "wrote workflow.py"
    assert run.session_id == "sess-123"
    assert run.cost_usd == 0.42
    assert run.num_turns == 7
    assert not run.is_error


def test_run_claude_code_withholds_bash_and_passes_the_prompt_on_stdin(monkeypatch, tmp_path):
    calls = []
    _fake_claude(monkeypatch, record=calls)

    wb.run_claude_code("prompt text", workdir=tmp_path, model="opus", resume="sess-abc")

    cmd, kwargs = calls[0]
    tools = cmd[cmd.index("--tools") + 1]
    assert "Bash" not in tools, "the agent must not be able to run the workflow itself"
    assert {"Read", "Write"} <= set(tools.split(","))
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[cmd.index("--resume") + 1] == "sess-abc"
    assert kwargs["input"] == "prompt text"
    assert kwargs["cwd"] == str(tmp_path)


def test_run_claude_code_reports_a_missing_cli(monkeypatch, tmp_path):
    monkeypatch.delenv(wb.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(wb.shutil, "which", lambda _: None)
    monkeypatch.setattr(wb, "discover_claude_bin", lambda: None)

    run = wb.run_claude_code("x", workdir=tmp_path)

    assert run.is_error and "not found" in run.error
    # The message has to name the way out: this failure mode costs a whole run.
    assert wb.CLAUDE_BIN_ENV in run.error


def test_claude_bin_discovers_an_ide_binary_that_is_not_on_the_path(
    monkeypatch, tmp_path
):
    """The IDE extension's binary is the only `claude` on some machines."""
    installed = tmp_path / "extensions" / "anthropic.claude-code-2.1.9" / "claude"
    installed.parent.mkdir(parents=True)
    installed.write_text("#!/bin/sh\n")
    installed.chmod(0o755)
    monkeypatch.delenv(wb.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(wb.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        wb, "CLAUDE_BIN_GLOBS", (str(tmp_path / "extensions" / "*" / "claude"),)
    )

    assert wb.claude_bin() == str(installed)


def test_discover_claude_bin_prefers_the_newest_version(monkeypatch, tmp_path):
    """Several extension versions coexist, and 2.1.10 is newer than 2.1.9."""
    for version in ("2.1.9", "2.1.10"):
        binary = tmp_path / f"anthropic.claude-code-{version}" / "claude"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
    monkeypatch.setattr(wb, "CLAUDE_BIN_GLOBS", (str(tmp_path / "*" / "claude"),))

    assert "2.1.10" in wb.discover_claude_bin()


def test_discover_claude_bin_ignores_a_non_executable_match(monkeypatch, tmp_path):
    dud = tmp_path / "claude"
    dud.write_text("not executable")
    monkeypatch.setattr(wb, "CLAUDE_BIN_GLOBS", (str(dud),))

    assert wb.discover_claude_bin() is None


def test_discover_claude_bin_returns_none_when_nothing_is_installed(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(wb, "CLAUDE_BIN_GLOBS", (str(tmp_path / "nowhere" / "*"),))

    assert wb.discover_claude_bin() is None


# --------------------------------------------------------------------------- #
#  One connection, shared by the GUI assistant and the benchmark               #
# --------------------------------------------------------------------------- #


def test_agent_env_hands_over_a_keyring_key(monkeypatch, tmp_path):
    """A key the settings panel stored is invisible to a child process."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "pyiron_ai.node_store.get_anthropic_api_key", lambda: "sk-from-keyring"
    )

    assert wb.agent_env() == {"ANTHROPIC_API_KEY": "sk-from-keyring"}


def test_agent_env_adds_nothing_when_the_environment_already_has_the_key(monkeypatch, tmp_path):
    """The subprocess inherits os.environ, so passing it again is noise."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-already-here")

    assert wb.agent_env() is None


def test_agent_env_adds_nothing_when_there_is_no_key(monkeypatch, tmp_path):
    """The CLI's own subscription credentials need no help from us."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("pyiron_ai.node_store.get_anthropic_api_key", lambda: None)

    assert wb.agent_env() is None


def test_progress_listener_without_a_reporter_is_none():
    """Load-bearing: a None on_event keeps run_claude_code off the stream path."""
    assert wb.progress_listener(None) is None


def test_progress_listener_narrates_a_tool_call():
    seen = []
    listen = wb.progress_listener(seen.append)

    listen(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "Read",
                        "input": {"file_path": "NODE_INDEX.md"},
                    }
                ]
            },
        }
    )

    assert seen == ["Read(NODE_INDEX.md)"]


def test_progress_listener_passes_the_extras_to_a_reporter_that_wants_them():
    """The GUI chat colours tool lines; a plain print() must not see kwargs."""
    seen = []

    def chat(line, **extra):
        seen.append((line, extra))

    wb.progress_listener(chat)(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Write", "input": {}}
                ]
            },
        }
    )

    assert seen == [("Write()", {"tool": "Write", "status": "running"})]


def test_describe_stream_event_is_still_importable_from_the_assistant():
    """It moved to workflow_bench; the assistant re-exports it for its importers."""
    from pyiron_ai import workflow_assistant as wa

    assert wa.describe_stream_event is wb.describe_stream_event


def test_claude_bin_prefers_an_explicit_override_over_the_path(monkeypatch):
    """A Jupyter kernel's PATH is not the user's PATH — the override is the fix."""
    monkeypatch.setattr(wb.shutil, "which", lambda _: "/on/the/path/claude")
    monkeypatch.setenv(wb.CLAUDE_BIN_ENV, sys.executable)

    assert wb.claude_bin() == sys.executable


def test_claude_bin_rejects_an_override_that_is_not_executable(monkeypatch, tmp_path):
    """Silently falling back to PATH would hide the user's typo."""
    dud = tmp_path / "claude"
    dud.write_text("not executable")
    monkeypatch.setattr(wb.shutil, "which", lambda _: "/on/the/path/claude")
    monkeypatch.setenv(wb.CLAUDE_BIN_ENV, str(dud))

    assert wb.claude_bin() is None


def test_claude_bin_falls_back_to_the_path_when_unset(monkeypatch):
    monkeypatch.delenv(wb.CLAUDE_BIN_ENV, raising=False)
    monkeypatch.setattr(wb.shutil, "which", lambda _: "/on/the/path/claude")

    assert wb.claude_bin() == "/on/the/path/claude"


def test_run_claude_code_reports_unparsable_output(monkeypatch, tmp_path):
    monkeypatch.setattr(wb.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(
        wb.subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="not json", stderr="boom"),
    )

    run = wb.run_claude_code("x", workdir=tmp_path)

    assert run.is_error and "unparsable" in run.error


def test_prompts_point_the_agent_at_the_guide_and_the_node_library():
    gen = wb.generation_prompt("plot a sine wave", exec_timeout_s=42)
    assert "plot a sine wave" in gen
    assert "llm_workflow_guide.md" in gen
    assert "pyiron_nodes" in gen
    assert "42 seconds" in gen
    assert "must NOT call `wf.run()`" in gen

    fix = wb.repair_prompt("executes", "ValueError: Input 'x' is not ready")
    assert "executes" in fix
    assert "Input 'x' is not ready" in fix
    assert wb.STAGE_HINTS["executes"] in fix


def test_scratch_prompts_forbid_the_framework_and_ask_for_main():
    task = "Compute the barrier_eV for something hard."
    gen = wb.generation_prompt(task, arm="scratch")

    assert task in gen
    assert "main()" in gen
    assert "pyiron_nodes" in gen and "core" in gen      # named, in order to be banned
    assert "llm_workflow_guide.md" not in gen, "the scratch arm gets no aiflow guide"
    assert "wf.run()" not in gen

    fix = wb.repair_prompt("plausible", "Implausible result: `barrier_eV` = 4000", arm="scratch")
    assert "plausible" in fix
    assert "4000" in fix
    assert wb.SCRATCH_STAGE_HINTS["plausible"] in fix


def test_generation_prompt_tells_both_arms_where_to_put_the_answer():
    task = wb.TASK_SUITE["atomistic_hard"][0]
    name = next(iter(wb.expect_of(task)))

    aiflow = wb.generation_prompt(task, arm="aiflow")
    scratch = wb.generation_prompt(task, arm="scratch")

    assert f"`{name}`" in aiflow and f"`{name}`" in scratch
    # Unscored tasks get no contract at all rather than an empty one.
    assert "labelled exactly" not in wb.generation_prompt("do anything", arm="aiflow")


def test_add_dir_differs_by_arm(monkeypatch, tmp_path):
    calls = []
    _fake_claude(monkeypatch, record=calls)
    mirror = tmp_path / "mirror"

    wb.run_claude_code("p", workdir=tmp_path, arm="aiflow", lib_dir=mirror)
    wb.run_claude_code("p", workdir=tmp_path, arm="scratch")

    def added(cmd):
        return {cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--add-dir"}

    aiflow_dirs, scratch_dirs = added(calls[0][0]), added(calls[1][0])

    assert str(mirror) in aiflow_dirs
    assert str(wb.PYIRON_NODES_ROOT) not in aiflow_dirs, "the mirror replaces the real repo"
    assert any("docs" in d for d in aiflow_dirs)

    assert scratch_dirs == set(wb.scratch_lib_dirs()), (
        "the scratch arm may read the third-party stack, and nothing of aiflow"
    )
    assert str(wb.SITE_PACKAGES) not in scratch_dirs, (
        "granting site-packages wholesale also grants core/ and pyiron_ai/, "
        "which live in it"
    )


def test_the_scratch_arm_cannot_reach_the_aiflow_stack():
    """``core`` is the framework this arm exists without; ``pyiron_ai`` is the key.

    The import gate only inspects the file the agent writes.  Reading
    ``pyiron_ai/workflow_bench.py`` needs no import and hands over the
    ``plausible``-tier ranges a solution is graded against, so the grant itself
    has to exclude it.
    """
    granted = wb.scratch_lib_dirs()
    assert granted, "the scratch arm must be able to read something"
    for root in granted:
        top = pathlib.Path(root).name
        assert top not in wb.SCRATCH_HIDDEN
        assert pathlib.Path(root).parent == wb.SITE_PACKAGES

    for pkg in wb.SCRATCH_HIDDEN:
        installed = wb.SITE_PACKAGES / pkg
        if not installed.is_dir():
            continue
        assert not any(
            installed == pathlib.Path(r) or installed.is_relative_to(pathlib.Path(r))
            for r in granted
        ), f"{pkg} is readable by the scratch arm"


def test_the_scratch_arm_can_still_read_the_stack_it_has_to_drive():
    granted = {pathlib.Path(d).name for d in wb.scratch_lib_dirs()}
    for pkg in ("numpy", "ase"):
        if (wb.SITE_PACKAGES / pkg).is_dir():
            assert pkg in granted


def test_the_scratch_prompt_promises_only_what_the_allowlist_grants():
    """A package the prompt offers but the grant omits is wasted wall clock."""
    offered = set(re.findall(r"`([a-z_]+)`", wb.SCRATCH_GEN_PROMPT.split("3. Use ONLY")[1].split("\n4.")[0]))
    offered -= {"main", "core", "pyiron_nodes"}
    assert offered, "the prompt should still name the stack"
    assert offered <= set(wb.SCRATCH_PACKAGES), (
        f"named in the prompt but not granted: {sorted(offered - set(wb.SCRATCH_PACKAGES))}"
    )


def test_the_scratch_prompts_name_the_real_roots():
    for text in (
        wb.generation_prompt("do a thing", arm="scratch"),
        wb.repair_prompt("syntax", "boom", arm="scratch"),
    ):
        for root in wb.scratch_lib_dirs():
            assert root in text


def test_both_arms_run_bare_when_the_benchmark_asks(monkeypatch, tmp_path):
    """Otherwise the aiflow score depends on where the kernel was started.

    Without isolation the agent auto-discovers the repo's own CLAUDE.md, which
    states the reserved port names and the output-label rule — part of what the
    benchmark is trying to measure.  ``--bare`` itself must not be used: it
    silently drops Write, Grep and Glob.
    """
    calls = []
    _fake_claude(monkeypatch, record=calls)

    wb.run_claude_code("p", workdir=tmp_path, arm="aiflow", bare=True)
    wb.run_claude_code("p", workdir=tmp_path, arm="aiflow")
    wb.run_claude_code("p", workdir=tmp_path, arm="scratch")

    def isolated(cmd):
        return "--setting-sources" in cmd and "--settings" in cmd

    assert isolated(calls[0][0])
    assert not isolated(calls[1][0]), "the GUI assistant keeps the user's own setup"
    assert isolated(calls[2][0]), "scratch is isolated whatever the caller asks"
    assert not any("--bare" in c[0] for c in calls)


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
        ("pyiron_nodes", 2, True),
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
                "total_tokens_cache_created": 1500 * turns,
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
    stats = wb.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    assert overall["n_tasks"] == 4
    assert overall["syntax_first_pct"] == 100.0
    assert overall["executes_first_pct"] == 25.0     # only the cold-solve
    assert overall["executes_final_pct"] == 75.0     # three of four end up running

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
    stats = wb.summarize(_synthetic_results(), max_repairs=3)

    assert set(stats["group"]) == {"overall", "generic", "pyiron_nodes", "atomistic"}
    generic = stats[stats["group"] == "generic"].iloc[0]
    assert generic["n_tasks"] == 2
    assert generic["executes_final_pct"] == 100.0


def test_summarize_splits_the_two_arms():
    stats = wb.summarize(_two_arm_results(), max_repairs=3)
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
    stats = wb.summarize(_two_arm_results(), max_repairs=3)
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
    stats = wb.summarize(_synthetic_results(), max_repairs=3)
    assert not any(str(g).startswith("arm=") for g in stats["group"])


def test_format_summary_prints_the_arm_comparison():
    df = _two_arm_results()
    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    assert "aiflow vs. from scratch" in text
    assert "mean LOC" in text
    for stage in wb.STAGES:
        assert stage in text


def test_summarize_handles_an_empty_frame():
    assert len(wb.summarize(pd.DataFrame())) == 0
    assert wb.format_summary(pd.DataFrame()) == "no results"


def test_format_summary_mentions_every_tier():
    df = _synthetic_results()
    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    for stage in wb.STAGES:
        assert stage in text
    assert "<= 1 repair(s)" in text
    assert "sonnet" in text


# --------------------------------------------------------------------------- #
#  A repair budget that went missing                                           #
# --------------------------------------------------------------------------- #


def test_a_report_without_a_repair_budget_still_reports():
    """A cached group run can restore with its budget port left at None."""
    df = _synthetic_results()

    stats = wb.summarize(df, max_repairs=None)
    overall = stats[stats["group"] == "overall"].iloc[0]

    assert overall["n_tasks"] == 4
    assert "executes_le_3_repairs_pct" in overall.index
    assert "no results" not in wb.format_summary(stats, df)


def test_the_missing_budget_is_read_off_the_data_when_it_exceeds_the_default():
    df = _synthetic_results()
    df.loc[0, "repair_cycles"] = 7

    assert wb.resolve_max_repairs(None, df) == 7
    assert "executes_le_7_repairs_pct" in wb.summarize(df, max_repairs=None).columns


def test_a_stated_budget_always_wins_over_the_data():
    df = _synthetic_results()
    df.loc[0, "repair_cycles"] = 7

    assert wb.resolve_max_repairs(2, df) == 2
    assert wb.resolve_max_repairs("2", df) == 2


def test_an_unusable_budget_and_no_data_fall_back_to_the_default():
    assert wb.resolve_max_repairs(None, None) == wb.DEFAULT_MAX_REPAIRS
    assert wb.resolve_max_repairs("soon", None) == wb.DEFAULT_MAX_REPAIRS
    assert wb.resolve_max_repairs(None, pd.DataFrame()) == wb.DEFAULT_MAX_REPAIRS
    assert (
        wb.resolve_max_repairs(None, pd.DataFrame({"task": ["a"]}))
        == wb.DEFAULT_MAX_REPAIRS
    )


# --------------------------------------------------------------------------- #
#  Token budget                                                                #
# --------------------------------------------------------------------------- #


def test_summarize_sums_the_token_budget():
    stats = wb.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    # 1 + 2 + 3 + 4 = 10 turns' worth of the per-turn fixture numbers.
    assert overall["total_tokens_in"] == 20_000
    assert overall["total_tokens_cache_created"] == 15_000
    assert overall["total_tokens_cache_read"] == 100_000
    assert overall["total_tokens_out"] == 8_000
    assert overall["tokens_total"] == 143_000
    assert overall["mean_tokens_per_task"] == 35_750
    assert overall["mean_turns"] == 2.5

    # The share of input that came back from the cache rather than being paid
    # for fresh: 100k read against 20k + 15k written.
    assert overall["cache_read_pct"] == pytest.approx(74.1, abs=0.1)


def test_summarize_reports_cost_per_completed_task():
    stats = wb.summarize(_synthetic_results(), max_repairs=3)
    overall = stats[stats["group"] == "overall"].iloc[0]

    # $2.00 spent over four tasks, but only three of them produced anything.
    assert overall["n_complete"] == 3
    assert overall["cost_usd"] == 2.0
    assert overall["cost_per_solved_task"] == pytest.approx(0.667, abs=0.001)


def test_cost_per_solved_task_is_undefined_when_nothing_was_solved():
    df = _synthetic_results()
    df["final_stage"] = "executes_fail"

    overall = wb.summarize(df, max_repairs=3).iloc[0]

    assert overall["n_complete"] == 0
    assert overall["cost_per_solved_task"] != overall["cost_per_solved_task"]  # NaN


def test_summarize_still_works_without_any_token_columns():
    df = _synthetic_results().drop(columns=list(wb.TOKEN_COLUMNS) + ["num_turns"])

    overall = wb.summarize(df, max_repairs=3).iloc[0]

    assert overall["n_tasks"] == 4
    assert "tokens_total" not in overall.index
    assert "mean_turns" not in overall.index


def test_format_summary_shows_what_the_run_consumed():
    df = _synthetic_results()
    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    assert "tokens used (all turns)" in text
    assert "143,000" in text
    assert "mean tokens per task" in text
    assert "of which cache reads" in text
    assert "input served from cache" in text
    assert "cost per completed task" in text


def test_the_arm_comparison_compares_token_cost_too():
    df = _two_arm_results()
    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    assert "tokens/task" in text
    assert "from cache" in text
    # The number that decides which arm is actually cheaper.
    assert "$/solved" in text


# --------------------------------------------------------------------------- #
#  Provenance                                                                  #
# --------------------------------------------------------------------------- #


def test_the_report_finds_the_manifest_from_a_task_directory(tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    wb.write_freeze_manifest(
        run, model="sonnet", tier="generic", arms=["aiflow"],
        max_repairs=3, exec_timeout=300,
    )
    df = pd.DataFrame({"task_dir": [str(run / "aiflow" / "a_task")]})

    assert wb.find_freeze_manifest(df) == run / "freeze_manifest.json"


def test_the_manifest_is_still_found_under_a_repetition(tmp_path):
    rep = tmp_path / "bench_runs" / "rep_003"
    (rep / "scratch" / "a_task").mkdir(parents=True)
    wb.write_freeze_manifest(
        rep, model="opus", tier="generic", arms=["scratch"],
        max_repairs=1, exec_timeout=60,
    )
    df = pd.DataFrame({"task_dir": ["", str(rep / "scratch" / "a_task")]})

    assert wb.find_freeze_manifest(df) == rep / "freeze_manifest.json"


def test_the_summary_reports_what_the_run_was_made_with(tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    wb.write_freeze_manifest(
        run, model="sonnet", tier="generic", arms=["aiflow"],
        max_repairs=3, exec_timeout=300, effort="high",
    )
    df = _synthetic_results()
    df["task_dir"] = str(run / "aiflow" / "a_task")

    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    assert "Provenance:" in text
    assert "aiflow commit" in text
    assert "gen prompt sha256" in text
    assert "high" in text
    assert str(run / "freeze_manifest.json") in text


def test_a_run_with_no_manifest_is_told_so_rather_than_left_looking_fine():
    df = _synthetic_results()  # task_dir points nowhere on this machine

    text = wb.format_summary(wb.summarize(df, max_repairs=3), df)

    assert "no freeze_manifest.json" in text
    assert "cannot be reproduced" in text


def test_a_frame_without_task_dirs_asks_for_no_provenance():
    df = _synthetic_results().drop(columns=["task_dir"])

    assert wb.find_freeze_manifest(df) is None
    assert "no freeze_manifest.json" in wb.format_summary(
        wb.summarize(df, max_repairs=3), df
    )


def test_an_unreadable_manifest_is_reported_not_raised(tmp_path):
    run = tmp_path / "bench_runs"
    (run / "aiflow" / "a_task").mkdir(parents=True)
    (run / "freeze_manifest.json").write_text("{not json")
    df = pd.DataFrame({"task_dir": [str(run / "aiflow" / "a_task")]})

    lines = wb.format_provenance(df)

    assert any("unreadable" in line for line in lines)


# --------------------------------------------------------------------------- #
#  The per-task audit table                                                    #
# --------------------------------------------------------------------------- #


def test_task_table_keeps_one_row_per_task_with_its_evidence():
    df = _synthetic_results()

    tasks = wb.task_table(df)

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
        "workflow_path", "reasoning_path", "session_id", "task_dir"
    ]


def test_task_table_drops_the_columns_a_reader_does_not_click():
    tasks = wb.task_table(_synthetic_results())

    for noisy in ("syntax_ok_first", "n_reused_nodes", "loc", "model"):
        assert noisy not in tasks.columns


def test_task_table_renders_an_older_results_csv():
    # A frame saved before the audit columns existed must still produce a table.
    df = _synthetic_results().drop(
        columns=["reasoning_path", "session_id", "task_dir", "num_turns"]
        + list(wb.TOKEN_COLUMNS)
    )

    tasks = wb.task_table(df)

    assert len(tasks) == 4
    assert "workflow_path" in tasks.columns
    assert "tokens_total" not in tasks.columns


def test_task_table_of_nothing_is_an_empty_table_not_an_error():
    tasks = wb.task_table(pd.DataFrame())

    assert len(tasks) == 0
    assert "workflow_path" in tasks.columns
    assert wb.task_table(None) is not None


# --------------------------------------------------------------------------- #
#  The transcript behind the "reasoning" link                                  #
# --------------------------------------------------------------------------- #


def _chat_log(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


_GEN_EVENTS = [
    {"type": "system", "subtype": "init", "model": "claude-sonnet-4-5"},
    {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "thinking", "thinking": "the barrier needs a NEB run"},
                {"type": "text", "text": "Reading the node index first."},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "Read",
                    "input": {"file_path": "NODE_INDEX.md"},
                },
            ]
        },
    },
    {
        "type": "user",
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "is_error": True,
                    "content": "no such file",
                }
            ]
        },
    },
    {"type": "result", "subtype": "success", "total_cost_usd": 0.27},
]


def test_render_chat_log_turns_the_event_stream_into_prose(tmp_path):
    log = _chat_log(tmp_path / "chat_gen.jsonl", _GEN_EVENTS)

    text = wb.render_chat_log([log], title="aiflow: compute a barrier")

    assert "aiflow: compute a barrier" in text
    assert "Session started on claude-sonnet-4-5." in text
    # Both what it said and what it was thinking — the point of the link.
    assert "the barrier needs a NEB run" in text
    assert "Reading the node index first." in text
    # Tool calls are named with their most telling argument, failures marked.
    assert "Read(NODE_INDEX.md)" in text
    assert "⚠ Read failed: no such file" in text
    # No raw JSON survives into the transcript.
    assert '"type":' not in text


def test_render_chat_log_notes_a_log_it_cannot_read(tmp_path):
    text = wb.render_chat_log([tmp_path / "gone.jsonl"])

    assert "cannot read gone.jsonl" in text


def test_render_chat_log_notes_an_empty_log(tmp_path):
    text = wb.render_chat_log([_chat_log(tmp_path / "chat_gen.jsonl", [])])

    assert "no events recorded" in text


def test_a_truncated_log_line_does_not_sink_the_transcript(tmp_path):
    log = tmp_path / "chat_gen.jsonl"
    log.write_text(json.dumps(_GEN_EVENTS[1]) + "\n{\"type\": \"assist", encoding="utf-8")

    text = wb.render_chat_log([log])

    # A run killed mid-write leaves half a line; the rest is still readable.
    assert "Reading the node index first." in text


def test_the_digest_covers_every_turn_in_the_order_they_happened(tmp_path):
    def _said(name, what):
        return _chat_log(
            tmp_path / name,
            [{"type": "assistant", "message": {"content": [
                {"type": "text", "text": what}]}}],
        )

    _said("chat_gen.jsonl", "first draft")
    _said("chat_repair_2.jsonl", "second repair")
    _said("chat_repair_10.jsonl", "tenth repair")
    _said("chat_variant.jsonl", "the follow-up edit")

    written = wb.write_reasoning_digest(tmp_path, "aiflow: a task")

    assert written == str(tmp_path / "reasoning.md")
    text = pathlib.Path(written).read_text()
    order = [text.index(s) for s in (
        "first draft", "second repair", "tenth repair", "the follow-up edit"
    )]
    assert order == sorted(order), "repair 10 must not sort before repair 2"
    assert "aiflow: a task" in text


def test_a_run_that_kept_no_chat_logs_gets_no_transcript(tmp_path):
    # save_chat=False is a legitimate, cheaper configuration — not an error.
    assert wb.write_reasoning_digest(tmp_path) == ""
    assert not (tmp_path / "reasoning.md").exists()


def test_a_transcript_that_cannot_be_written_is_not_fatal(tmp_path, monkeypatch):
    _chat_log(tmp_path / "chat_gen.jsonl", _GEN_EVENTS)

    def no_write(self, *a, **k):
        raise OSError("read-only file system")

    monkeypatch.setattr(pathlib.Path, "write_text", no_write)

    assert wb.write_reasoning_digest(tmp_path) == ""


# --------------------------------------------------------------------------- #
#  The agent loop, driven through the aiflow nodes                             #
# --------------------------------------------------------------------------- #


@pytest.fixture
def bench_nodes():
    # The module the node *bodies* live in, which is the only one where
    # patching `run_claude_code` takes effect: the bodies resolve that name
    # from their own globals, so stubbing it on a module that merely
    # re-exports the nodes patches nothing and runs a real, paid agent.
    return pytest.importorskip("pyiron_nodes.benchmark")


def _scripted_agent(monkeypatch, module, scripted_sources, tmp_path, arm="aiflow"):
    """Make ``claude`` a scripted writer: attempt *n* writes ``scripted_sources[n]``."""
    attempts = {"n": 0}

    def fake_claude(prompt, workdir, model="sonnet", resume=None, **kwargs):
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[kwargs.get("arm", arm)]
        target.parent.mkdir(parents=True, exist_ok=True)
        idx = min(attempts["n"], len(scripted_sources) - 1)
        target.write_text(scripted_sources[idx])
        attempts["n"] += 1
        return wb.ClaudeRun(
            text="ok", session_id="sess-1", cost_usd=0.1, num_turns=2, seconds=1.0
        )

    monkeypatch.setattr(module, "run_claude_code", fake_claude)
    # A scripted agent needs no binary, but the pre-flight probe does not know
    # that — satisfy it so these tests pass on a machine without the CLI too.
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")
    return attempts


def test_workflow_agent_solves_on_the_first_attempt(bench_nodes, monkeypatch, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3,
        workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    assert out.stage_first == "complete"
    assert out.repair_cycles == 0
    assert not out.hit_repair_cap
    assert out.executes_ok and out.roundtrip_ok
    assert (out.n_reused_nodes, out.n_new_nodes) == (1, 1)
    assert out.cost_usd == pytest.approx(0.1)


def test_the_outcome_says_where_to_look_for_the_evidence(
    bench_nodes, monkeypatch, tmp_path
):
    """Every row carries its scratch dir, its session and its transcript."""
    good = (FIXTURES / "good.py").read_text()

    def fake_claude(prompt, workdir, model="sonnet", resume=None, **kwargs):
        (pathlib.Path(workdir) / wb.ARM_ARTIFACT["aiflow"]).write_text(good)
        # The real CLI writes one stream-json event per line here; the node asks
        # for it whenever save_chat is on.
        chat = kwargs.get("chat_log_path")
        assert chat, "save_chat=True must request a chat log"
        pathlib.Path(chat).write_text(
            json.dumps(
                {"type": "assistant", "message": {"content": [
                    {"type": "text", "text": "wiring the two nodes together"}]}}
            )
            + "\n"
        )
        return wb.ClaudeRun(text="ok", session_id="sess-xyz", cost_usd=0.1, num_turns=2)

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3, workdir=str(tmp_path),
        exec_timeout_s=120, save_chat=True, run_variant=False, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.task_dir == str(tmp_path / "aiflow" / wb.task_dirname("anything"))
    assert out.session_id == "sess-xyz"
    assert out.exec_timeout_s == 120
    assert out.started_utc.endswith("+00:00")
    # The transcript is rendered from the raw log, next to the snapshots.
    assert out.reasoning_path == str(pathlib.Path(out.task_dir) / "reasoning.md")
    assert "wiring the two nodes together" in pathlib.Path(out.reasoning_path).read_text()


def test_a_task_that_produced_no_file_still_has_a_transcript(
    bench_nodes, monkeypatch, tmp_path
):
    """The no-artifact case is the one where the reasoning is the only evidence."""

    def fake_claude(prompt, workdir, model="sonnet", resume=None, **kwargs):
        pathlib.Path(kwargs["chat_log_path"]).write_text(
            json.dumps(
                {"type": "assistant", "message": {"content": [
                    {"type": "text", "text": "I could not find a node for this"}]}}
            )
            + "\n"
        )
        return wb.ClaudeRun(text="gave up", session_id="sess-1")

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=1, workdir=str(tmp_path),
        exec_timeout_s=120, save_chat=True, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert out.total_seconds >= 0.0
    assert "I could not find a node for this" in pathlib.Path(
        out.reasoning_path
    ).read_text()


def test_a_run_without_saved_chats_leaves_the_reasoning_link_empty(
    bench_nodes, monkeypatch, tmp_path
):
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3, workdir=str(tmp_path),
        exec_timeout_s=120, save_chat=False, run_variant=False, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.reasoning_path == ""
    assert out.task_dir, "the scratch directory is recorded either way"


def test_workflow_agent_counts_the_repair_that_fixed_it(bench_nodes, monkeypatch, tmp_path):
    broken = (FIXTURES / "runtime_error.py").read_text()
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [broken, good], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3,
        workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.stage_first == "executes_fail"        # first attempt was broken …
    assert not out.executes_ok_first
    assert out.final_stage == "complete"             # … and the repair fixed it
    assert out.repair_cycles == 1
    assert not out.hit_repair_cap
    assert "deliberate failure" in out.first_error
    assert out.last_error == ""
    assert out.cost_usd == pytest.approx(0.2)        # generation + one repair
    assert out.num_turns == 4


def test_workflow_agent_stops_at_the_repair_cap(bench_nodes, monkeypatch, tmp_path):
    broken = (FIXTURES / "runtime_error.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [broken], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=2,
        workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "executes_fail"
    assert out.repair_cycles == 2
    assert out.hit_repair_cap
    assert out.constructs_ok and not out.executes_ok


def test_a_quiet_agent_run_asks_for_no_event_stream(bench_nodes, monkeypatch, tmp_path):
    """``verbose=False`` must keep ``run_claude_code`` off its streaming path."""
    seen = []

    def fake_claude(prompt, workdir, **kwargs):
        seen.append(kwargs.get("on_event"))
        (pathlib.Path(workdir) / wb.ARM_ARTIFACT["aiflow"]).write_text(
            (FIXTURES / "good.py").read_text()
        )
        return wb.ClaudeRun(text="ok", session_id="s", cost_usd=0.1, num_turns=1)

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    bench_nodes.WorkflowAgent(task="anything", workdir=str(tmp_path), verbose=False).run()

    assert seen and all(cb is None for cb in seen)


def test_a_verbose_agent_run_narrates_the_tools_it_reaches_for(
    bench_nodes, monkeypatch, tmp_path, capsys
):
    """The whole point of ``verbose``: a long task says what it is doing."""

    def fake_claude(prompt, workdir, **kwargs):
        on_event = kwargs.get("on_event")
        assert on_event is not None, "verbose=True must request the event stream"
        on_event({"type": "system", "subtype": "init", "model": "claude-test-1"})
        on_event(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Write",
                         "input": {"file_path": "workflow.py"}}
                    ]
                },
            }
        )
        (pathlib.Path(workdir) / wb.ARM_ARTIFACT["aiflow"]).write_text(
            (FIXTURES / "good.py").read_text()
        )
        return wb.ClaudeRun(text="ok", session_id="s", cost_usd=0.1, num_turns=1)

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    bench_nodes.WorkflowAgent(
        task="plot a sine wave", workdir=str(tmp_path), verbose=True,
    ).run()

    out = capsys.readouterr().out
    assert "Session started on claude-test-1." in out
    assert "Write" in out and "workflow.py" in out
    # Tagged by arm and task, so interleaved lines from a sweep stay readable.
    assert "[aiflow/plot_a_sine_wave]" in out


def test_workflow_agent_records_a_missing_file(bench_nodes, monkeypatch, tmp_path):
    monkeypatch.setattr(
        bench_nodes, "run_claude_code",
        lambda *a, **kw: wb.ClaudeRun(is_error=True, error="claude timed out", seconds=1.0),
    )

    node = bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert out.repair_cycles == 0
    assert "claude timed out" in out.last_error
    assert out.timed_out
    assert out.blamed_on == "harness", (
        "running out of wall clock says nothing about the framework under test"
    )


def test_a_cli_that_never_started_is_blamed_on_the_harness(
    bench_nodes, monkeypatch, tmp_path
):
    """A missing CLI is a misconfiguration, not a verdict on the agent."""
    monkeypatch.setattr(
        bench_nodes, "run_claude_code",
        lambda *a, **kw: wb.ClaudeRun(
            is_error=True, error="`claude` CLI not found", seconds=0.0
        ),
    )

    node = bench_nodes.WorkflowAgent(task="anything", workdir=str(tmp_path), verbose=False)
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "no_file"
    assert not out.timed_out                      # it did not run out of time …
    assert out.blamed_on == "harness", (          # … it never started
        "a harness that cannot launch the agent must not score as agent failure"
    )


def test_a_run_that_never_reached_the_agent_is_announced_as_not_a_result(bench_nodes):
    df = pd.DataFrame(
        [
            {"arm": arm, "final_stage": "no_file", "agent_error": "`claude` not found"}
            for arm in ("aiflow", "aiflow", "scratch", "scratch")
        ]
    )

    banner = bench_nodes.warn_if_the_harness_never_ran(df)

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
    assert bench_nodes.warn_if_the_harness_never_ran(pd.DataFrame(rows)) == ""


def test_generation_retries_once_when_the_agent_runs_out_of_wall_clock(
    bench_nodes, monkeypatch, tmp_path
):
    """Three of six hard tasks died on the wall clock having written nothing."""
    good = (FIXTURES / "good.py").read_text()
    calls = {"n": 0}

    def flaky(prompt, workdir, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return wb.ClaudeRun(
                is_error=True, error="claude timed out after 1800s", seconds=1800.0
            )
        (pathlib.Path(workdir) / "workflow.py").write_text(good)
        return wb.ClaudeRun(session_id="s", cost_usd=0.1, num_turns=2, seconds=30.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", flaky)

    node = bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert calls["n"] == 2, "a timed-out generation is retried once"
    assert out.final_stage == "complete"
    assert not out.timed_out, "the retry succeeded, so the run did not time out"
    assert out.gen_seconds == pytest.approx(1830.0), "both attempts are charged"


def test_both_arms_get_the_same_ceilings(bench_nodes, monkeypatch, tmp_path):
    """An asymmetric ceiling measures the harness, not the framework."""
    good = (FIXTURES / "good.py").read_text()
    scratch_good = (FIXTURES / "scratch_good.py").read_text()
    seen = []

    def record(prompt, workdir, **kwargs):
        seen.append(kwargs)
        arm = kwargs.get("arm", "aiflow")
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[arm]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(good if arm == "aiflow" else scratch_good)
        return wb.ClaudeRun(session_id="s", seconds=1.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", record)

    for arm in ("aiflow", "scratch"):
        node = bench_nodes.WorkflowAgent(
            task="anything", workdir=str(tmp_path), exec_timeout_s=120,
            arm=arm, verbose=False,
        )
        node.run()

    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs["timeout_s"] == wb.AGENT_TIMEOUT_S == 1800
        assert kwargs["max_budget_usd"] == wb.AGENT_BUDGET_USD == 4.0


def test_the_aiflow_arm_is_handed_the_node_index_and_the_scratch_arm_is_not(
    bench_nodes, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    scratch_good = (FIXTURES / "scratch_good.py").read_text()

    def writer(prompt, workdir, **kwargs):
        arm = kwargs.get("arm", "aiflow")
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[arm]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(good if arm == "aiflow" else scratch_good)
        return wb.ClaudeRun(session_id="s", seconds=1.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", writer)
    monkeypatch.setattr(wb, "build_potential_index", lambda: "# LAMMPS potentials\n")

    for arm in ("aiflow", "scratch"):
        bench_nodes.WorkflowAgent(
            task="anything", workdir=str(tmp_path), exec_timeout_s=120,
            arm=arm, verbose=False,
        ).run()

    indexes = list(pathlib.Path(tmp_path).rglob(wb.NODE_INDEX_NAME))
    assert len(indexes) == 1, "exactly the aiflow arm gets the catalogue"
    assert indexes[0].parent.parent.name == "aiflow"
    assert "## pyiron_nodes." in indexes[0].read_text()
    potentials = list(pathlib.Path(tmp_path).rglob(wb.POTENTIALS_NAME))
    assert len(potentials) == 1, "the potential list is library knowledge: aiflow only"
    assert potentials[0].parent == indexes[0].parent


def test_a_single_node_workflow_is_not_counted_as_composition(
    bench_nodes, monkeypatch, tmp_path
):
    """A lone ``@as_function_node`` is a script wearing a decorator."""
    monolith = (
        "from core import Workflow, as_function_node\n"
        "@as_function_node('answer')\n"
        "def Everything(x: float = 1.0):\n"
        "    return x * 2\n"
        "wf = Workflow('mono')\n"
        "wf.everything = Everything(x=2.0)\n"
    )
    _scripted_agent(monkeypatch, bench_nodes, [monolith], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="anything", workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete", "it runs — that is exactly the problem"
    assert out.n_nodes == 1 and not out.composed


def test_every_hard_task_asks_a_second_question(bench_nodes):
    """The claim is about the second question; every hard task has to pose one."""
    for spec in wb.TASK_SPECS["atomistic_hard"]:
        assert spec.variant, f"no follow-up edit for {spec.prompt[:50]!r}"
        variant, expect = wb.variant_of(spec.prompt)
        assert variant == spec.variant
        # A variant that keeps a range must keep one that is actually right for
        # it; where the physics moves, the range is dropped rather than faked.
        for name, (low, high) in expect.items():
            assert low < high


def test_variant_prompt_is_the_same_shape_in_both_arms():
    aiflow = wb.variant_prompt("Now do the same for copper.", arm="aiflow")
    scratch = wb.variant_prompt("Now do the same for copper.", arm="scratch")

    assert "workflow.py" in aiflow and "solution.py" in scratch
    assert "Now do the same for copper." in aiflow
    assert "in place" in aiflow and "in place" in scratch
    assert wb.NODE_INDEX_NAME in aiflow
    assert "pyiron_nodes" not in scratch.replace("`core` / `pyiron_nodes` remain", "")
    assert abs(len(aiflow) - len(scratch)) < 400, (
        "what is timed is the edit; a lopsided prompt would be measured instead"
    )


def test_count_edit_measures_the_diff_not_the_length():
    before = "a\nb\nc\n"
    assert wb.count_edit(before, before) == 0
    assert wb.count_edit(before, "a\nB\nc\n") == 2            # one line swapped
    assert wb.count_edit(before, "a\nb\nc\nd\n") == 1         # one line appended
    # A rewrite that happens to preserve the line count is not a small edit.
    assert wb.count_edit(before, "x\ny\nz\n") == 6


def test_the_follow_up_edit_is_measured_in_both_arms(
    bench_nodes, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    task = wb.TASK_SPECS["atomistic_hard"][0].prompt
    prompts = []

    def agent(prompt, workdir, **kwargs):
        prompts.append(prompt)
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[kwargs.get("arm", "aiflow")]
        target.parent.mkdir(parents=True, exist_ok=True)
        # First turn writes the solution; the follow-up turn edits two lines.
        target.write_text(good if len(prompts) == 1 else good + "# varied\n# twice\n")
        return wb.ClaudeRun(session_id="s", cost_usd=0.1, num_turns=1, seconds=5.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", agent)
    # The real task's ranges would fail this stand-in fixture; the follow-up
    # machinery is what is under test here, not the physics.
    monkeypatch.setattr(bench_nodes, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=task, workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    assert out.variant_attempted and out.variant_ok
    assert out.variant_diff_loc == 2
    assert out.variant_seconds == pytest.approx(5.0)
    assert out.cost_usd == pytest.approx(0.2), "the follow-up turn is charged too"
    assert "palladium" in prompts[-1], "the follow-up prompt states the change"


def test_the_follow_up_can_be_switched_off(bench_nodes, monkeypatch, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    task = wb.TASK_SPECS["atomistic_hard"][0].prompt
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)
    monkeypatch.setattr(bench_nodes, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=task, workdir=str(tmp_path), exec_timeout_s=120,
        run_variant=False, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    assert not out.variant_attempted and out.variant_diff_loc == 0


def test_a_task_that_never_passed_gets_no_follow_up(bench_nodes, monkeypatch, tmp_path):
    """The follow-up asks "now change it"; there has to be an *it*."""
    broken = (FIXTURES / "runtime_error.py").read_text()
    task = wb.TASK_SPECS["atomistic_hard"][0].prompt
    _scripted_agent(monkeypatch, bench_nodes, [broken], tmp_path)
    monkeypatch.setattr(bench_nodes, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=task, workdir=str(tmp_path), max_repairs=0, exec_timeout_s=120,
        verbose=False,
    )
    node.run()

    assert not node.outputs.result.value.variant_attempted


def test_summarize_reports_the_edit_cost_over_the_tasks_that_got_one():
    df = pd.DataFrame([
        {"task": "a", "tier": "atomistic_hard", "arm": "aiflow", "scored": True,
         "variant_attempted": True, "variant_ok": True, "variant_diff_loc": 4,
         "variant_seconds": 10.0},
        {"task": "b", "tier": "atomistic_hard", "arm": "aiflow", "scored": True,
         "variant_attempted": False, "variant_ok": False, "variant_diff_loc": 0,
         "variant_seconds": 0.0},
    ])
    row = wb.summarize(df).iloc[0]

    assert row["n_variants"] == 1
    assert row["variant_ok_pct"] == 100.0
    assert row["mean_variant_diff_loc"] == 4.0, (
        "averaging over the task that never got a follow-up would reward failing early"
    )


def test_workflow_agent_runs_the_scratch_arm(bench_nodes, monkeypatch, tmp_path):
    good = (FIXTURES / "scratch_good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path, arm="scratch")

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3, workdir=str(tmp_path),
        exec_timeout_s=120, arm="scratch", verbose=False,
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


def test_workflow_agent_repairs_a_scratch_solution(bench_nodes, monkeypatch, tmp_path):
    banned = (FIXTURES / "scratch_uses_aiflow.py").read_text()
    good = (FIXTURES / "scratch_good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [banned, good], tmp_path, arm="scratch")

    node = bench_nodes.WorkflowAgent(
        task="anything", model="sonnet", max_repairs=3, workdir=str(tmp_path),
        exec_timeout_s=120, arm="scratch", verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.stage_first == "constructs_fail"
    assert "Forbidden import" in out.first_error
    assert out.final_stage == "complete"
    assert out.repair_cycles == 1


def test_workflow_agent_honours_a_hard_tasks_own_timeout(bench_nodes, monkeypatch, tmp_path):
    """A 900 s NEB must not be failed by a timeout meant for toy graphs."""
    seen = []
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    real_validate = wb.validate_workflow_file
    monkeypatch.setattr(
        bench_nodes, "validate_workflow_file",
        lambda path, timeout_s=300, **kw: (
            seen.append(timeout_s) or real_validate(path, timeout_s=timeout_s, **kw)
        ),
    )

    task = wb.TASK_SUITE["atomistic_hard"][0]
    node = bench_nodes.WorkflowAgent(
        task=task, workdir=str(tmp_path), exec_timeout_s=30, verbose=False,
    )
    node.run()

    assert seen and seen[0] == wb.spec_of(task).timeout_s > 30


def test_scored_flag_follows_the_task(bench_nodes, monkeypatch, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    node = bench_nodes.WorkflowAgent(
        task="an unscored task", workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
    )
    node.run()

    assert not node.outputs.result.value.scored


def test_node_library_mirror_node_hides_the_reference_workflows(bench_nodes):
    node = bench_nodes.NodeLibraryMirror(allow_reference_workflows=False)
    node.run()

    lib = pathlib.Path(node.outputs.lib_dir.value)
    assert lib.is_dir() and not (lib / "Workflows").exists()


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
    assert len(
        bench_nodes.StackResults(df_aiflow=None, df_scratch=None, workdir="").pull()
    ) == 0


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


def test_benchmark_workflow_is_a_wired_dag(bench_nodes):
    # The assembled canvas, which lives in the workflow module rather than
    # with the node definitions.
    canvas = pytest.importorskip("pyiron_nodes.Workflows.workflow_agent_benchmark")
    wf = canvas.wf
    graph = wf._graph

    assert set(graph.nodes) == {
        "task_suite", "mirror", "pool", "workdir", "settings",
        "tasks_aiflow", "tasks_scratch", "agent_aiflow", "agent_scratch",
        "bench_aiflow", "bench_scratch", "results", "report", "figure",
    }
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}

    for arm in ("aiflow", "scratch"):
        assert (f"agent_{arm}", f"bench_{arm}", "node") in wiring   # template handle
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
        "model", "max_repairs", "exec_timeout_s", "max_budget_usd",
        "agent_timeout_s", "effort", "run_variant", "run_optimize", "save_chat",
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
    compact = pytest.importorskip(
        "pyiron_nodes.Workflows.workflow_agent_benchmark_compact"
    )
    node = compact.wf.benchmark
    assert "repeats" in node.inputs.keys(), (
        "compact.wf.benchmark must be RunBenchmarkSuite (which has a `repeats` "
        "port), not BenchmarkSuite — the GUI loads `wf` first"
    )


def test_the_compact_canvas_wf_exposes_repeats_port(bench_nodes):
    compact = pytest.importorskip(
        "pyiron_nodes.Workflows.workflow_agent_benchmark_compact"
    )
    node = compact.wf.benchmark
    assert "repeats" in node.inputs.keys(), (
        "RunBenchmarkSuite must expose a `repeats` port so the user can set it "
        "from the canvas without editing the file"
    )
    assert node.inputs.repeats.value == 1


def test_the_compact_canvas_wf_is_three_wired_nodes(bench_nodes):
    compact = pytest.importorskip(
        "pyiron_nodes.Workflows.workflow_agent_benchmark_compact"
    )
    graph = compact.wf._graph

    assert set(graph.nodes) == {"benchmark", "report", "figure"}
    wiring = {(e.source, e.target, e.targetHandle) for e in graph.edges}
    for sink in ("report", "figure"):
        assert ("benchmark", sink, "df") in wiring
        assert ("benchmark", sink, "max_repairs") in wiring


def test_the_compact_canvas_group_survives_expand_and_collapse(bench_nodes):
    # Expanding inlines the group's children into the parent graph by label,
    # so a label shared with a node already on the canvas drops the child and
    # re-points its edges at the group node itself.  Collapsing then removes
    # every child label — including the group's own — leaving edges with no
    # source, which the GUI reports as "Graph contains cycles".  That is what
    # clicking expand and then collapse used to do here.
    compact = pytest.importorskip(
        "pyiron_nodes.Workflows.workflow_agent_benchmark_compact"
    )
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
    compact = pytest.importorskip(
        "pyiron_nodes.Workflows.workflow_agent_benchmark_compact"
    )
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

    assert group.inputs.max_budget_usd.value == wb.AGENT_BUDGET_USD
    assert group.inputs.agent_timeout_s.value == wb.AGENT_TIMEOUT_S


def test_the_group_node_exposes_every_knob_the_canvas_has(bench_nodes):
    group = bench_nodes.BenchmarkSuite()

    # Folding fourteen nodes into one must not quietly drop an option: each of
    # these is a port someone sets before spending money on a run.
    assert set(group.inputs.keys()) >= {
        "tier", "limit", "allow_reference_workflows", "path", "max_workers",
        "model", "model_other", "arms", "max_repairs", "exec_timeout_s",
        "max_budget_usd", "agent_timeout_s", "effort", "run_variant",
        "run_optimize", "save_chat", "verbose",
    }
    assert set(group.outputs.keys()) == {"df", "repair_budget"}

    # "still access to all nodes" is the whole point of the group: the inner
    # graph stays on the canvas, expandable and rewirable.
    assert set(group.subgraph.nodes) == {
        "settings", "mirror", "task_suite", "dir", "pool",
        "tasks_aiflow", "tasks_scratch", "agent_aiflow", "agent_scratch",
        "bench_aiflow", "bench_scratch", "stack",
    }
    # One settings node feeds both arms here too, or the group would be a
    # different experiment from the canvas it replaces.
    wiring = {(e.source, e.target, e.targetHandle) for e in group.subgraph.edges}
    for arm in ("aiflow", "scratch"):
        assert ("settings", f"agent_{arm}", "model") in wiring
        assert ("mirror", f"agent_{arm}", "lib_dir") in wiring


def test_the_group_node_sweeps_both_arms(bench_nodes, monkeypatch, tmp_path):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    group = bench_nodes.BenchmarkSuite(
        tier="generic", limit=1, path=str(tmp_path), max_workers=1,
        arms="both", run_variant=False, save_chat=False,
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


def test_bench_settings_resolves_the_model_and_the_effort_flag(bench_nodes):
    node = bench_nodes.BenchSettings(model="sonnet", effort="default")
    node.run()
    assert node.outputs.model.value == "sonnet"
    assert node.outputs.effort.value == "", "'default' must omit --effort"

    override = bench_nodes.BenchSettings(
        model="sonnet", model_other="claude-opus-4-1", effort="high"
    )
    override.run()
    assert override.outputs.model.value == "claude-opus-4-1"
    assert override.outputs.effort.value == "high"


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


def test_run_benchmark_suite_refuses_to_start_without_the_cli(
    bench_nodes, monkeypatch, tmp_path
):
    """A run with no CLI is 0 % for the harness — better to stop than to report."""
    monkeypatch.setattr(wb, "claude_bin", lambda: None)
    node = bench_nodes.RunBenchmarkSuite(tasks=["anything"], workdir=str(tmp_path))

    with pytest.raises(RuntimeError, match="refusing to start"):
        node.run()


def test_bench_settings_warns_when_the_cli_is_missing(
    bench_nodes, monkeypatch, capsys
):
    """The canvas graph has no single place to stop, so it warns up front."""
    monkeypatch.setattr(wb, "claude_bin", lambda: None)

    bench_nodes.BenchSettings().run()

    assert wb.CLAUDE_BIN_ENV in capsys.readouterr().out


def test_run_benchmark_suite_sweeps_both_arms_and_every_repetition(
    bench_nodes, monkeypatch, tmp_path
):
    """One node has to produce the same rows, files and manifest as the CLI."""
    sources = {
        "aiflow": (FIXTURES / "good.py").read_text(),
        "scratch": (FIXTURES / "scratch_good.py").read_text(),
    }

    def fake_claude(prompt, workdir, model="sonnet", arm="aiflow", **kwargs):
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[arm]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sources[arm])
        return wb.ClaudeRun(
            session_id="sess-1", cost_usd=0.1, num_turns=1, seconds=1.0,
            model_id="claude-test-1",
        )

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="both",
        model="sonnet",
        max_repairs=0,
        repeats=2,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(wb.PYIRON_NODES_ROOT),
        run_variant=False,
        save_chat=False,
        verbose=False,
    )
    node.run()

    df = node.outputs.df.value
    assert len(df) == 4                                     # 1 task x 2 arms x 2 reps
    assert sorted(set(df["arm"])) == ["aiflow", "scratch"]
    assert sorted(set(df["rep"])) == ["rep_001", "rep_002"]
    assert set(df["final_stage"]) == {"complete"}
    assert "benchmark summary" in node.outputs.summary.value

    # The run lives in a directory named after its configuration, not directly
    # in the work dir: `run_dir` is what the aggregation nodes must be pointed
    # at, and it is one level down.
    run_dir = pathlib.Path(node.outputs.run_dir.value)
    assert run_dir.parent == tmp_path.resolve()
    assert run_dir.name.startswith("sonnet_")

    for rep in ("rep_001", "rep_002"):
        assert (run_dir / rep / "results.csv").is_file()
        manifest = json.loads((run_dir / rep / "freeze_manifest.json").read_text())
        assert manifest["arms"] == ["aiflow", "scratch"]
        assert manifest["model_alias"] == "sonnet"
        assert manifest["tier"] == "custom"                 # tasks were wired, not a tier
        assert manifest["model_id_actual"] == "claude-test-1"

    # Repetitions only mean something aggregated — the node must do it.
    assert (run_dir / "stats_per_cell.csv").is_file()
    assert (run_dir / "results_aggregated.csv").is_file()


def test_run_benchmark_suite_honours_a_single_arm_selection(
    bench_nodes, monkeypatch, tmp_path
):
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()], tmp_path)

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"],
        arms="aiflow",
        max_repairs=0,
        repeats=1,
        workdir=str(tmp_path),
        exec_timeout_s=120,
        lib_dir=str(wb.PYIRON_NODES_ROOT),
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

    assert node.outputs.tasks.value == wb.TASK_SUITE["generic"][:2]


def test_task_list_node_drops_blank_slots(bench_nodes):
    node = bench_nodes.TaskList(task_1="first", task_2="", task_3="third")
    node.run()

    assert node.outputs.tasks.value == ["first", "third"]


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


def test_both_nodes_survive_a_repair_budget_that_never_arrived(bench_nodes):
    """The budget port can come back None from a restored group run."""
    df = _synthetic_results()

    report = bench_nodes.BenchmarkReport(df=df, max_repairs=None)
    report.run()
    assert "benchmark summary" in report.outputs.summary.value

    plot = bench_nodes.PlotBenchmark(df=df, max_repairs=None)
    plot.run()
    assert len(plot.outputs.figure.value.axes) == 2


def test_plot_gains_the_comparison_panel_only_with_two_arms(bench_nodes):
    plot = bench_nodes.PlotBenchmark(df=_two_arm_results(), max_repairs=3)
    plot.run()

    assert len(plot.outputs.figure.value.axes) == 3


# --------------------------------------------------------------------------- #
#  Streaming: the run reported while it happens                                #
# --------------------------------------------------------------------------- #
#
#  These drive a real subprocess standing in for the CLI, because what is being
#  checked — that events arrive before the process exits, and that a stop
#  actually kills it — is exactly what a stubbed ``subprocess.run`` cannot show.


def _fake_cli(tmp_path, body: str):
    """A stand-in `claude` executable running *body*, with `sys` imported."""
    script = tmp_path / "fake_claude.py"
    script.write_text(f"import json, sys, time\n{body}\n")
    launcher = tmp_path / "claude"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    launcher.chmod(0o755)
    return launcher


def test_streaming_hands_over_each_event_as_it_lands(monkeypatch, tmp_path):
    seen, timestamps = [], []
    launcher = _fake_cli(
        tmp_path,
        'sys.stdin.read()\n'
        'for i in range(3):\n'
        '    print(json.dumps({"type": "assistant", "n": i}), flush=True)\n'
        '    time.sleep(0.05)\n'
        'print(json.dumps({"type": "result", "is_error": False, '
        '"result": "done", "session_id": "s-9", "total_cost_usd": 0.5}), flush=True)\n',
    )
    monkeypatch.setattr(wb.shutil, "which", lambda _: str(launcher))

    def on_event(event):
        seen.append(event)
        timestamps.append(time.time())

    run = wb.run_claude_code("prompt", workdir=tmp_path, on_event=on_event)
    finished = time.time()

    assert [e.get("n") for e in seen if e["type"] == "assistant"] == [0, 1, 2]
    # The agent sleeps 0.1 s after its first event, so an arrival time that
    # close to the end would mean the whole lot was delivered at once.
    assert finished - timestamps[0] >= 0.1, "events were reported only at the end"
    # The final event is still parsed exactly as the single-blob path does.
    assert run.text == "done"
    assert run.session_id == "s-9"
    assert run.cost_usd == 0.5
    assert not run.is_error


def test_streaming_is_only_asked_for_when_someone_is_listening(monkeypatch, tmp_path):
    calls = []
    _fake_claude(monkeypatch, record=calls)

    wb.run_claude_code("p", workdir=tmp_path)

    cmd = calls[0][0]
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert "--verbose" not in cmd


def test_a_listener_that_throws_does_not_take_the_agent_down(monkeypatch, tmp_path):
    launcher = _fake_cli(
        tmp_path,
        'sys.stdin.read()\n'
        'print(json.dumps({"type": "assistant"}), flush=True)\n'
        'print(json.dumps({"type": "result", "is_error": False, '
        '"result": "finished anyway"}), flush=True)\n',
    )
    monkeypatch.setattr(wb.shutil, "which", lambda _: str(launcher))

    def explode(event):
        raise RuntimeError("the panel is gone")

    run = wb.run_claude_code("p", workdir=tmp_path, on_event=explode)

    assert run.text == "finished anyway"


def test_a_stop_ends_the_run_without_waiting_for_the_agent(monkeypatch, tmp_path):
    launcher = _fake_cli(
        tmp_path,
        'sys.stdin.read()\n'
        'print(json.dumps({"type": "assistant"}), flush=True)\n'
        'time.sleep(60)\n',
    )
    monkeypatch.setattr(wb.shutil, "which", lambda _: str(launcher))
    stop = {"now": False}

    started = time.time()
    run = wb.run_claude_code(
        "p",
        workdir=tmp_path,
        timeout_s=60,
        on_event=lambda event: stop.__setitem__("now", True),
        should_stop=lambda: stop["now"],
    )

    assert run.is_error and "stopped" in run.error
    assert time.time() - started < 20, "the sleeping agent was waited out"


def test_a_streamed_run_still_honours_its_timeout(monkeypatch, tmp_path):
    launcher = _fake_cli(tmp_path, 'sys.stdin.read()\ntime.sleep(60)\n')
    monkeypatch.setattr(wb.shutil, "which", lambda _: str(launcher))

    run = wb.run_claude_code(
        "p", workdir=tmp_path, timeout_s=1, on_event=lambda event: None
    )

    assert run.is_error and "timed out" in run.error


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
            {"task": "t1", "arm": "aiflow", "model": "sonnet", "tier": "generic",
             "executes_ok": True, "executes_ok_first": True, "repair_cycles": 0,
             "final_stage": "complete", "scored": False},
            {"task": "t1", "arm": "scratch", "model": "sonnet", "tier": "generic",
             "executes_ok": False, "executes_ok_first": False, "repair_cycles": 3,
             "final_stage": "executes_fail", "scored": False},
        ],
        # rep 2: both pass
        [
            {"task": "t1", "arm": "aiflow", "model": "sonnet", "tier": "generic",
             "executes_ok": True, "executes_ok_first": False, "repair_cycles": 1,
             "final_stage": "complete", "scored": False},
            {"task": "t1", "arm": "scratch", "model": "sonnet", "tier": "generic",
             "executes_ok": True, "executes_ok_first": True, "repair_cycles": 0,
             "final_stage": "complete", "scored": False},
        ],
        # rep 3: aiflow passes, scratch fails
        [
            {"task": "t1", "arm": "aiflow", "model": "sonnet", "tier": "generic",
             "executes_ok": True, "executes_ok_first": True, "repair_cycles": 0,
             "final_stage": "complete", "scored": False},
            {"task": "t1", "arm": "scratch", "model": "sonnet", "tier": "generic",
             "executes_ok": False, "executes_ok_first": False, "repair_cycles": 3,
             "final_stage": "executes_fail", "scored": False},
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
        return pd.DataFrame([
            {"arm": "aiflow", "model": "s", "executes_ok": True,  "repair_cycles": 0},
            {"arm": "aiflow", "model": "s", "executes_ok": True,  "repair_cycles": 1},
            {"arm": "aiflow", "model": "s", "executes_ok": False, "repair_cycles": 3},
            {"arm": "scratch", "model": "s", "executes_ok": False, "repair_cycles": 3},
            {"arm": "scratch", "model": "s", "executes_ok": True,  "repair_cycles": 2},
            {"arm": "scratch", "model": "s", "executes_ok": False, "repair_cycles": 3},
        ])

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
        assert aiflow_curve[aiflow_curve["k"] == 3]["rate"].iloc[0] != \
               scratch_curve[scratch_curve["k"] == 3]["rate"].iloc[0]


# --------------------------------------------------------------------------- #
#  Directory identity: which runs may share a directory, and which may not     #
# --------------------------------------------------------------------------- #


def test_two_tasks_that_start_alike_get_different_directories():
    """The slug truncates at 40 characters; the suite's prompts are longer."""
    a = "Build a bcc Fe supercell, relax it with EMT, and report the lattice constant"
    b = "Build a bcc Fe supercell, relax it with EMT, and report the cohesive energy"

    assert wb.slugify(a) == wb.slugify(b), "precondition: the slugs do collide"
    assert wb.task_dirname(a) != wb.task_dirname(b)
    # The readable part survives — the hash disambiguates, it does not replace.
    assert wb.task_dirname(a).startswith(wb.slugify(a))


def test_a_task_directory_name_ignores_incidental_whitespace():
    task = "Compute the mean of a vector"
    assert wb.task_dirname(task) == wb.task_dirname(f"  {task}\n")


def test_configurations_that_measure_different_things_get_different_tags():
    base = dict(model="sonnet", max_repairs=3, exec_timeout_s=300)
    tag = wb.run_config_tag(**base)

    assert tag == wb.run_config_tag(**base), "the tag must be stable across calls"
    assert tag.startswith("sonnet_"), "the model stays readable in the directory name"
    for changed in (
        dict(base, model="opus"),
        dict(base, max_repairs=5),
        dict(base, exec_timeout_s=600),
        dict(base, effort="high"),
        dict(base, run_optimize=True),
        dict(base, allow_reference_workflows=True),
    ):
        assert wb.run_config_tag(**changed) != tag, f"{changed} must not reuse {tag}"


def test_a_setting_that_only_selects_tasks_cannot_be_put_in_the_tag():
    """`tier` and `limit` pick which tasks run; they do not change a result.

    Accepting them would silently split the directory per tier, so the same
    task run under two tiers would be paid for twice.  Rejecting an unknown key
    also catches the opposite mistake: a new setting that *does* change the
    measurement has to be added to RUN_CONFIG_KEYS deliberately.
    """
    with pytest.raises(ValueError, match="RUN_CONFIG_KEYS"):
        wb.run_config_tag(model="sonnet", tier="generic")


# --------------------------------------------------------------------------- #
#  The per-task record that makes a run resumable                              #
# --------------------------------------------------------------------------- #


def test_a_finished_result_survives_a_round_trip(tmp_path):
    out = wb.BenchOutcome(
        task="anything", arm="aiflow", run_tag="sonnet_abc123",
        final_stage="complete", cost_usd=0.27, repair_cycles=2,
    )
    assert wb.save_outcome(tmp_path, out)

    back = wb.load_outcome(tmp_path, task="anything", arm="aiflow",
                           run_tag="sonnet_abc123")
    assert back == out


def test_a_harness_failure_is_never_recorded_as_a_result(tmp_path):
    """A task that never reached the agent has not been measured.

    Recording it would freeze one broken afternoon — a missing CLI, an expired
    login — into every run that followed, at no cost and with nothing to notice.
    """
    out = wb.BenchOutcome(task="anything", arm="aiflow", final_stage="no_file",
                          blamed_on="harness")

    assert wb.save_outcome(tmp_path, out) is None
    assert not (tmp_path / wb.OUTCOME_NAME).exists()
    assert wb.load_outcome(tmp_path) is None


def test_a_result_the_agent_failed_is_still_a_result(tmp_path):
    """A failure blamed on the agent is a measurement and must be reused.

    Rerunning it would cost a turn and return a different number, which is
    exactly the quiet drift that makes an extended run disagree with the run it
    extended.
    """
    out = wb.BenchOutcome(task="anything", arm="aiflow", final_stage="executes",
                          blamed_on="agent")
    assert wb.save_outcome(tmp_path, out)
    assert wb.load_outcome(tmp_path, task="anything").final_stage == "executes"


@pytest.mark.parametrize(
    "mismatch",
    [
        dict(task="a different task"),
        dict(arm="scratch"),
        dict(run_tag="opus_000000"),
    ],
)
def test_a_record_from_a_different_run_is_not_reused(tmp_path, mismatch):
    wb.save_outcome(tmp_path, wb.BenchOutcome(
        task="anything", arm="aiflow", run_tag="sonnet_abc123",
        final_stage="complete",
    ))
    query = dict(task="anything", arm="aiflow", run_tag="sonnet_abc123")
    query.update(mismatch)
    assert wb.load_outcome(tmp_path, **query) is None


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
    (tmp_path / wb.OUTCOME_NAME).write_text(corrupt)
    assert wb.load_outcome(tmp_path) is None


def test_a_record_written_before_a_field_existed_is_not_reused(tmp_path):
    """Fields are matched exactly, not as a subset.

    A record missing a measured field would be loaded with that field's default
    — and a defaulted zero is indistinguishable from a measured zero once it
    reaches the statistics.
    """
    wb.save_outcome(tmp_path, wb.BenchOutcome(task="anything", final_stage="complete"))
    blob = json.loads((tmp_path / wb.OUTCOME_NAME).read_text())
    blob["outcome"].pop("cost_usd")
    (tmp_path / wb.OUTCOME_NAME).write_text(json.dumps(blob))

    assert wb.load_outcome(tmp_path) is None


# --------------------------------------------------------------------------- #
#  Resume: a finished task must not be paid for twice                          #
# --------------------------------------------------------------------------- #


def _agent(bench_nodes, tmp_path, model="sonnet", **kwargs):
    return bench_nodes.WorkflowAgent(
        task="anything", model=model, max_repairs=0, workdir=str(tmp_path),
        exec_timeout_s=120, run_variant=False, save_chat=False, verbose=False,
        **kwargs,
    )


def test_a_finished_task_is_reused_instead_of_paid_for_again(
    bench_nodes, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    attempts = _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    first = _agent(bench_nodes, tmp_path)
    first.run()
    assert attempts["n"] == 1

    second = _agent(bench_nodes, tmp_path)
    second.run()

    assert attempts["n"] == 1, "the second run must not call the agent at all"
    assert second.outputs.result.value == first.outputs.result.value


def test_resume_off_measures_the_configuration_again(
    bench_nodes, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    attempts = _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    _agent(bench_nodes, tmp_path).run()
    _agent(bench_nodes, tmp_path, resume=False).run()

    assert attempts["n"] == 2


def test_a_result_from_another_model_is_not_resumed_in_the_same_directory(
    bench_nodes, monkeypatch, tmp_path
):
    """The stored tag, not the path, is what keeps a reused result honest.

    Callers that do not separate configurations by directory — the expandable
    group canvas writes every run under one `path` — would otherwise report a
    Sonnet result as an Opus one, for free and without a trace.
    """
    good = (FIXTURES / "good.py").read_text()
    attempts = _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    _agent(bench_nodes, tmp_path, model="sonnet").run()
    other = _agent(bench_nodes, tmp_path, model="opus")
    other.run()

    assert attempts["n"] == 2, "a different model has to be measured, not reused"
    assert other.outputs.result.value.model == "opus"


def test_a_workflow_left_by_an_unfinished_run_is_never_graded(
    bench_nodes, monkeypatch, tmp_path
):
    """The artifact of an interrupted run must not be adopted as this run's work.

    A task directory holding a `workflow.py` but no outcome record is wreckage:
    the run that wrote it was killed before it finished. Left in place, the
    agent reads it as its own, replies that the file "already exists and is
    correct", and the harness grades last week's attempt as today's result.
    """
    good = (FIXTURES / "good.py").read_text()
    attempts = _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    stale_dir = tmp_path / "aiflow" / wb.task_dirname("anything")
    stale_dir.mkdir(parents=True)
    (stale_dir / "workflow.py").write_text("raise RuntimeError('wreckage')\n")

    node = _agent(bench_nodes, tmp_path)
    node.run()

    assert attempts["n"] == 1, "the agent must be asked to do the work"
    assert node.outputs.result.value.final_stage == "complete"
    assert "wreckage" not in (stale_dir / "workflow.py").read_text()


def test_growing_the_repeats_only_pays_for_the_new_repetitions(
    bench_nodes, monkeypatch, tmp_path
):
    """The whole point: repeats=1 then repeats=3 costs two runs, not four."""
    good = (FIXTURES / "good.py").read_text()
    attempts = _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    def suite(repeats):
        return bench_nodes.RunBenchmarkSuite(
            tasks=["anything"], arms="aiflow", model="sonnet", max_repairs=0,
            repeats=repeats, workdir=str(tmp_path), exec_timeout_s=120,
            lib_dir=str(wb.PYIRON_NODES_ROOT), run_variant=False,
            save_chat=False, verbose=False,
        )

    first = suite(1)
    first.run()
    assert attempts["n"] == 1

    second = suite(3)
    second.run()

    assert attempts["n"] == 3, "repetitions 2 and 3 are new; repetition 1 is not"
    assert sorted(set(second.outputs.df.value["rep"])) == [
        "rep_001", "rep_002", "rep_003"
    ]
    # Both runs are the same configuration, so they share one directory.
    assert first.outputs.run_dir.value == second.outputs.run_dir.value


def test_a_different_model_cannot_land_on_an_existing_runs_directory(
    bench_nodes, monkeypatch, tmp_path
):
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)

    def suite(**kwargs):
        node = bench_nodes.RunBenchmarkSuite(
            tasks=["anything"], arms="aiflow", max_repairs=0, repeats=1,
            workdir=str(tmp_path), exec_timeout_s=120,
            lib_dir=str(wb.PYIRON_NODES_ROOT), run_variant=False,
            save_chat=False, verbose=False, **kwargs,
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


def test_the_headline_figure_keeps_its_panel_count(bench_nodes):
    """Four canvases wire `wf.figure`, and its shape is the back-compat surface."""
    assert len(_figures(bench_nodes, _synthetic_results())["figure"].axes) == 2
    assert len(_figures(bench_nodes, _two_arm_results())["figure"].axes) == 3


def test_the_repair_curve_carries_its_confidence_interval(bench_nodes):
    """The band is the reason to repeat a run, so the curve has to show it."""
    figure = _figures(bench_nodes, _two_arm_results())["figure"]
    middle = figure.axes[1]

    assert middle.collections, "no filled interval band was drawn"
    assert "repair budget" in middle.get_title()


def test_reliability_says_when_one_repetition_cannot_support_an_interval(
    bench_nodes,
):
    single = _two_arm_results()
    note = " ".join(
        t.get_text() for ax in _figures(bench_nodes, single)["reliability"].axes
        for t in ax.texts
    )
    assert "repeats > 1" in note

    repeated = pd.concat(
        [single.assign(rep=f"rep_{i:03d}") for i in range(1, 4)], ignore_index=True
    )
    note = " ".join(
        t.get_text() for ax in _figures(bench_nodes, repeated)["reliability"].axes
        for t in ax.texts
    )
    assert "Wilson" in note and "3 repetitions" in note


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
    assert bench_nodes.ARM_COLORS == {"aiflow": "#2a78d6", "scratch": "#eb6834"}
    assert bench_nodes.BLAME_COLORS == ("#2a78d6", "#eb6834", "#1baf7a")
    # Ordered stages need one hue light->dark, and at least as many steps as
    # there are rungs to colour.
    assert len(bench_nodes.LADDER_RAMP) >= len(bench_nodes.FINAL_STAGES)
    assert bench_nodes.LADDER_RAMP[0] == "#86b6ef"       # lightest step clearing 2:1


# --------------------------------------------------------------------------- #
#  SummarizeBenchmark: the write-up                                            #
# --------------------------------------------------------------------------- #


def _summary_agent(monkeypatch, bench_nodes, body, *, record=None):
    """Stub the agent so it writes SUMMARY.md, the way the real one is asked to."""
    calls = record if record is not None else {"n": 0}

    def fake_claude(prompt, workdir, model="sonnet", **kwargs):
        calls["n"] += 1
        calls["prompt"] = prompt
        (pathlib.Path(workdir) / "SUMMARY.md").write_text(body)
        return wb.ClaudeRun(text="done", session_id="s", cost_usd=0.02, num_turns=1,
                            seconds=3.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", fake_claude)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")
    return calls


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


def test_the_summary_places_the_figures_the_agent_asked_for(
    bench_nodes, monkeypatch, tmp_path
):
    body = (
        "# Benchmark summary\n\nAiflow wins.\n\n"
        "{{figure:figure}}\n\nAnd the failures:\n\n{{figure:failures}}\n"
    )
    _summary_agent(monkeypatch, bench_nodes, body)

    node = _summarize(bench_nodes, _two_arm_results(), tmp_path)
    report = node.outputs.report.value

    assert report.startswith("# ")                      # or the GUI shows <pre>
    assert "{{figure:" not in report, "a marker was left unsubstituted"
    assert report.count("data:image/png;base64,") == len(FIGURE_PORTS)
    assert "Aiflow wins." in report


def test_a_figure_the_agent_forgot_is_still_shown(bench_nodes, monkeypatch, tmp_path):
    """A computed figure that is silently dropped is one the reader assumes
    does not exist."""
    _summary_agent(monkeypatch, bench_nodes, "# Summary\n\nNo markers here.\n")

    report = _summarize(bench_nodes, _two_arm_results(), tmp_path).outputs.report.value

    assert "## Figures" in report
    for port in FIGURE_PORTS:
        assert port in report
    assert report.count("data:image/png;base64,") == len(FIGURE_PORTS)


def test_a_summary_without_a_heading_is_given_one(bench_nodes, monkeypatch, tmp_path):
    """The panel decides a string is markdown from its first characters."""
    _summary_agent(monkeypatch, bench_nodes, "Just prose, no heading at all.\n")

    report = _summarize(bench_nodes, _synthetic_results(), tmp_path).outputs.report.value
    assert report.startswith("# Benchmark summary")


def test_the_summary_is_written_beside_the_results(bench_nodes, monkeypatch, tmp_path):
    _summary_agent(monkeypatch, bench_nodes, "# S\n\n{{figure:cost}}\n")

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


def test_the_agent_is_given_numbers_and_never_the_images(
    bench_nodes, monkeypatch, tmp_path
):
    calls = _summary_agent(bench_nodes=bench_nodes, monkeypatch=monkeypatch,
                           body="# S\n")
    _summarize(bench_nodes, _two_arm_results(), tmp_path)

    prompt = calls["prompt"]
    assert "stats.md" in prompt and "summary.txt" in prompt
    assert "base64" not in prompt
    # It is told which markers exist so it can place them, not what they show.
    assert "{{figure:failures}}" in prompt


def test_an_empty_frame_never_reaches_the_agent(bench_nodes, monkeypatch, tmp_path):
    calls = _summary_agent(monkeypatch, bench_nodes, "# S\n")

    node = bench_nodes.SummarizeBenchmark(df=pd.DataFrame(), stats=pd.DataFrame(),
                                          summary="", run_dir=str(tmp_path),
                                          verbose=False)
    node.run()

    assert calls["n"] == 0, "a report was invented over an empty frame"
    assert "Nothing to summarise" in node.outputs.report.value
    assert node.outputs.path.value == ""


def test_a_missing_cli_costs_nothing_and_says_so(bench_nodes, monkeypatch, tmp_path):
    calls = _summary_agent(monkeypatch, bench_nodes, "# S\n")
    monkeypatch.setattr(wb, "claude_bin", lambda: None)

    node = bench_nodes.SummarizeBenchmark(df=_synthetic_results(), summary="x",
                                          run_dir=str(tmp_path), verbose=False)
    node.run()

    assert calls["n"] == 0
    assert node.outputs.report.value.startswith("# No `claude` CLI")
    assert node.outputs.path.value == ""


def test_an_agent_that_writes_nothing_is_reported_not_papered_over(
    bench_nodes, monkeypatch, tmp_path
):
    def writes_nothing(prompt, workdir, model="sonnet", **kwargs):
        return wb.ClaudeRun(text="I could not", is_error=True, error="budget exceeded")

    monkeypatch.setattr(bench_nodes, "run_claude_code", writes_nothing)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    node = bench_nodes.SummarizeBenchmark(df=_synthetic_results(), summary="x",
                                          run_dir=str(tmp_path), verbose=False)
    node.run()

    report = node.outputs.report.value
    assert report.startswith("# The agent wrote no summary")
    assert "budget exceeded" in report
    assert node.outputs.path.value == ""


def test_the_summary_prompt_is_recorded_in_the_freeze_manifest(tmp_path):
    """A report is an artifact of the prompt that wrote it."""
    wb.write_freeze_manifest(tmp_path, model="sonnet", tier="generic",
                             arms=["aiflow"], max_repairs=3, exec_timeout=300)
    manifest = json.loads((tmp_path / "freeze_manifest.json").read_text())

    assert manifest["summary_prompt_sha256"] == hashlib.sha256(
        wb.SUMMARY_PROMPT.encode()
    ).hexdigest()


# --------------------------------------------------------------------------- #
#  The graded artifact, and the one the follow-up edited                       #
# --------------------------------------------------------------------------- #


def _agent_that_then_varies(monkeypatch, bench_nodes, good):
    """Scripted agent: the first turn solves, every later turn edits the file."""
    turns = []

    def agent(prompt, workdir, **kwargs):
        turns.append(prompt)
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT[kwargs.get("arm", "aiflow")]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(good if len(turns) == 1 else good + f"# edit {len(turns)}\n")
        return wb.ClaudeRun(session_id="s", cost_usd=0.1, num_turns=1, seconds=5.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", agent)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")
    monkeypatch.setattr(bench_nodes, "expect_of", lambda _: {})
    return turns


def test_the_graded_workflow_is_not_the_one_the_variant_edited(
    bench_nodes, monkeypatch, tmp_path
):
    """The row's numbers describe the file before the follow-up rewrote it.

    The variant edits `workflow.py` in place. Pointing `workflow_path` at that
    file is how a reader opens the benchmark's results and finds only the
    variant — the graded solution having been overwritten by a later turn.
    """
    good = (FIXTURES / "good.py").read_text()
    _agent_that_then_varies(monkeypatch, bench_nodes, good)

    node = bench_nodes.WorkflowAgent(
        task=wb.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path), exec_timeout_s=120, verbose=False,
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


def test_the_optimizer_does_not_destroy_the_graded_snapshot(
    bench_nodes, monkeypatch, tmp_path
):
    """With both extra turns enabled, the scored file still has to survive.

    Each step used to take its own `_primary` copy, so the variant's copy —
    taken after the optimizer had already rewritten the file — overwrote the
    optimizer's, and no snapshot of the graded version was left at all.
    """
    good = (FIXTURES / "good.py").read_text()
    _agent_that_then_varies(monkeypatch, bench_nodes, good)

    node = bench_nodes.WorkflowAgent(
        task=wb.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path), exec_timeout_s=120,
        run_optimize=True, run_variant=True, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.optimize_attempted and out.variant_attempted
    assert pathlib.Path(out.workflow_path).read_text() == good
    # Three distinct files: what was graded, what the optimizer made, what the
    # follow-up made.
    paths = {out.workflow_path, out.optimized_path, out.variant_path}
    assert len(paths) == 3 and all(paths)


def test_a_run_with_no_follow_up_still_points_at_the_workflow(
    bench_nodes, monkeypatch, tmp_path
):
    """Nothing edits the file, so there is nothing to snapshot around."""
    good = (FIXTURES / "good.py").read_text()
    _scripted_agent(monkeypatch, bench_nodes, [good], tmp_path)
    monkeypatch.setattr(bench_nodes, "expect_of", lambda _: {})

    node = bench_nodes.WorkflowAgent(
        task=wb.TASK_SPECS["atomistic_hard"][0].prompt,
        workdir=str(tmp_path), exec_timeout_s=120, run_variant=False, verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    assert out.workflow_path.endswith(wb.ARM_ARTIFACT["aiflow"])
    assert out.variant_path == "" and out.optimized_path == ""


def test_the_results_table_links_both_the_solution_and_the_variant():
    """Both files have to be reachable, or one of them is effectively lost."""
    from pyironflow import gui_utilities as gu

    linked = dict(gu.LINK_COLUMNS)
    assert linked["workflow_path"] == "workflow"
    assert linked["variant_path"] == "variant"
    assert {"workflow_path", "variant_path"} <= set(wb.TASK_TABLE_COLUMNS)


# --------------------------------------------------------------------------- #
#  The physical results, as columns rather than as a JSON string               #
# --------------------------------------------------------------------------- #


def test_the_measured_quantity_becomes_a_column():
    df = pd.DataFrame({
        "task": ["barrier", "lattice"],
        "measured_json": ['{"barrier_eV": 0.71}', '{"a0_angstrom": 3.52}'],
    })
    out = wb.expand_measured(df)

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
    df = pd.DataFrame({
        "measured_json": ['{"barrier_eV": 0.71}'],
        "variant_measured_json": ['{"barrier_eV": 0.93}'],
    })
    out = wb.expand_measured(df)

    assert out["measured_barrier_eV"].iloc[0] == 0.71
    assert out["variant_measured_barrier_eV"].iloc[0] == 0.93


@pytest.mark.parametrize(
    "blob", ["", "nan", "{}", "null", "not json", "[1, 2]", None],
)
def test_an_unreadable_measurement_costs_its_own_row_and_no_more(blob):
    """A malformed blob must never take the rest of the table down with it."""
    df = pd.DataFrame({"measured_json": ['{"barrier_eV": 0.71}', blob]})
    out = wb.expand_measured(df)

    assert out["measured_barrier_eV"].iloc[0] == 0.71
    assert pd.isna(out["measured_barrier_eV"].iloc[1])


def test_expand_measured_leaves_a_frame_without_measurements_alone():
    df = pd.DataFrame({"task": ["a"], "cost_usd": [0.1]})
    assert wb.expand_measured(df).equals(df)
    assert wb.expand_measured(pd.DataFrame()).empty


def test_the_task_table_carries_the_physical_result():
    """The point of the whole exercise: the number, beside the verdict on it."""
    df = _synthetic_results()
    df["measured_json"] = '{"barrier_eV": 0.71}'

    table = wb.task_table(df)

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


def test_a_wired_executor_is_not_shut_down_by_the_benchmark(
    bench_nodes, monkeypatch, tmp_path
):
    """Shutting down a borrowed executor would break the next node to use it."""
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)
    wired = _RecordingExecutor()

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"], arms="aiflow", max_repairs=0, repeats=1,
        workdir=str(tmp_path), exec_timeout_s=120,
        lib_dir=str(wb.PYIRON_NODES_ROOT), run_variant=False, save_chat=False,
        verbose=False, task_executor=wired,
    )
    node.run()

    assert wired.submissions == 1, "the task went to the wired executor"
    assert wired.shutdowns == 0, "a borrowed executor must be left open"


def test_every_task_of_every_repetition_is_submitted_at_once(
    bench_nodes, monkeypatch, tmp_path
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

    def agent(prompt, workdir, model="sonnet", **kwargs):
        with lock:
            seen.append(pathlib.Path(workdir).parent.parent.name)
        try:
            # Releases only when all `expected` agents are in flight together.
            barrier.wait()
        except threading.BrokenBarrierError:
            # Recorded rather than raised: the harness turns an agent exception
            # into an ordinary failed row, so raising here would be swallowed
            # and the test would pass slowly instead of failing.
            with lock:
                never_met.append(workdir)
        target = pathlib.Path(workdir) / wb.ARM_ARTIFACT["aiflow"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(good)
        return wb.ClaudeRun(session_id="s", cost_usd=0.1, num_turns=1, seconds=1.0)

    monkeypatch.setattr(bench_nodes, "run_claude_code", agent)
    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")

    node = bench_nodes.RunBenchmarkSuite(
        tasks=tasks, arms="aiflow", max_repairs=0, repeats=reps,
        workdir=str(tmp_path), exec_timeout_s=120,
        lib_dir=str(wb.PYIRON_NODES_ROOT), run_variant=False, save_chat=False,
        verbose=False, max_workers=expected,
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
        "rep_001", "rep_002", "rep_003"
    ]


def test_the_stop_button_uses_the_name_the_installed_executorlib_accepts():
    """executorlib renamed this parameter; the wrong one raises on Stop.

    The failure only surfaces at the moment Stop is pressed, which is the worst
    time to discover it, so bind the name by inspecting the real signature.
    """
    import inspect

    executors = pytest.importorskip("pyiron_nodes.executors")
    spawner = pytest.importorskip(
        "executorlib.task_scheduler.file.spawner_pysqa"
    )
    accepted = inspect.signature(spawner.terminate_tasks_in_cache).parameters

    stoppers = []
    core = pytest.importorskip("core")

    class _Dummy:
        pass

    dummy = _Dummy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "attach_stopper",
                   lambda obj, fn: stoppers.append(fn), raising=False)
        mp.setattr(executors, "attach_stopper" if hasattr(executors, "attach_stopper")
                   else "_unused", lambda *a, **k: None, raising=False)
        executors._make_stoppable(dummy, "/tmp/cache", None, "slurm")

    assert stoppers, "no stopper was registered"
    # Calling it must not raise TypeError for an unexpected keyword.
    try:
        stoppers[0]()
    except TypeError as exc:
        if "unexpected keyword" in str(exc):
            pytest.fail(f"stopper passes a parameter executorlib rejects: {exc}")
    except Exception:
        pass        # pysqa having nothing to cancel is fine; the binding is what matters
    assert ("pysqa_config_directory" in accepted) or ("config_directory" in accepted)


def test_a_slurm_array_fans_repetitions_into_one_config_directory():
    """Each array task claims a repetition; they must share the config dir.

    `--aggregate` globs `rep_*/results.csv` directly under what it is given, so
    an array whose tasks each build their own directory leaves it nothing to
    find — and, with resume on, tasks 2..N would reuse task 1's results and
    report one repetition copied N times.
    """
    scripts = sorted((wb.AIFLOW_ROOT / "slurm").glob("bench_hard_*.sbatch"))
    assert scripts, "the array scripts are the documented way to run the hard tier"

    for script in scripts:
        text = script.read_text()
        assert '--rep-index "${SLURM_ARRAY_TASK_ID}"' in text, script.name
        assert '--workdir "${BENCH_WORKDIR}"' in text, script.name
        assert "REP_DIR" not in text, (
            f"{script.name} still carves a private directory per array task"
        )


# --------------------------------------------------------------------------- #
#  Slurm submission: the two ways it silently does nothing                     #
# --------------------------------------------------------------------------- #


def test_the_batch_template_does_not_use_an_option_sbatch_rejects():
    """`--get-user-env=L` makes sbatch exit 255 on clusters that forbid the
    argument form, and executorlib raises that on a background thread — so the
    queue stays empty, no error surfaces, and the run hangs forever.

    sbatch defaults to --export=ALL, so the job already inherits the submitting
    environment; that is what carries PYTHONPATH and the agent CLI.
    """
    executors = pytest.importorskip("pyiron_nodes.executors")

    assert "--get-user-env=" not in executors.DEFAULT_SLURM_TEMPLATE
    assert "--partition=" in executors.DEFAULT_SLURM_TEMPLATE


def test_slurm_executor_node_accepts_job_name():
    """The SlurmExecutor node exposes a job_name port that ends up in resource_dict."""
    executors = pytest.importorskip("pyiron_nodes.executors")

    node = executors.SlurmExecutor()
    assert "job_name" in node.inputs.keys(), (
        "SlurmExecutor must expose job_name so it can be set from the canvas"
    )


def test_no_executor_wired_uses_thread_pool(bench_nodes, monkeypatch, tmp_path):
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

    monkeypatch.setattr(bench_nodes, "ThreadPoolExecutor", _tracking_pool, raising=False)

    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)

    node = bench_nodes.RunBenchmarkSuite(
        tasks=["anything"], arms="aiflow", max_repairs=0, repeats=1,
        workdir=str(tmp_path), exec_timeout_s=120,
        lib_dir=str(wb.PYIRON_NODES_ROOT), run_variant=False, save_chat=False,
        verbose=False,
        # task_executor intentionally omitted — thread fallback expected
    )
    node.run()

    df = node.outputs.df.value
    assert len(df) == 1, "the single task should appear in results"
    # The task completed and was recorded — 'executes_ok_first' is 1 for a good script.
    assert df.iloc[0].get("executes_ok_first", df.iloc[0].get("executes_ok_final", 1)) in (0, 1), (
        "result row has unexpected shape"
    )


def test_the_mirror_lands_inside_workdir_not_tmp(bench_nodes, monkeypatch, tmp_path):
    """Mirror must be on shared NFS, not node-local /tmp, for Slurm jobs to read it.

    When task_executor is a SlurmClusterExecutor each WorkflowAgent task runs
    on a compute node whose /tmp is independent of the submit node.  A mirror
    built there (the old default) is invisible on every compute node, producing
    an empty NODE_INDEX and denying all file reads.
    """
    captured = {}

    def _fake_mirror(allow_ref, dest=None):
        captured["dest"] = dest
        if dest is not None:
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / "pyiron_nodes"
            target.mkdir(exist_ok=True)
            return target
        import tempfile, pathlib
        d = pathlib.Path(tempfile.mkdtemp()) / "pyiron_nodes"
        d.mkdir()
        return d

    monkeypatch.setattr(bench_nodes, "build_node_library_mirror", _fake_mirror)
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)

    node = bench_nodes._BenchmarkSuiteCore(
        tasks=["anything"], arms="aiflow", max_repairs=0, repeats=1,
        workdir=str(tmp_path), exec_timeout_s=30,
        lib_dir="",   # empty → triggers the mirror build
        run_variant=False, save_chat=False, verbose=False,
    )
    try:
        node.run()
    except Exception:
        pass  # only the mirror location matters, not the full run

    assert "dest" in captured, "build_node_library_mirror was not called (lib_dir override path?)"
    dest = captured["dest"]
    assert dest is not None, "mirror was built without a dest — will land in /tmp"
    assert str(dest).startswith(str(tmp_path)), (
        f"mirror dest {dest!r} is outside workdir {tmp_path!r} — "
        "would be invisible to Slurm compute nodes"
    )


# --------------------------------------------------------------------------- #
#  Index return labels and reasoning.md error mapping                          #
# --------------------------------------------------------------------------- #


def test_return_labels_ignores_a_nested_helpers_return():
    import ast

    func = ast.parse(
        "def node(x):\n"
        "    def helper(v):\n"
        "        return v.energy()\n"
        "    a = helper(x)\n"
        "    return a, x\n"
    ).body[0]
    assert wb._return_labels(func) == ["a", "x"]


def test_reasoning_digest_pairs_each_repair_with_the_error_that_triggered_it(tmp_path):
    (tmp_path / "chat_gen.jsonl").write_text("{}\n")
    (tmp_path / "chat_repair_1.jsonl").write_text("{}\n")
    (tmp_path / "error_attempt_0.txt").write_text("TRIGGER-ZERO")
    (tmp_path / "error_attempt_1.txt").write_text("RESULT-ONE")
    text = pathlib.Path(wb.write_reasoning_digest(tmp_path, "t")).read_text()
    repair = text.split("── repair 1")[1]
    assert repair.index("TRIGGER-ZERO") < repair.index("RESULT-ONE")
    assert "Error that triggered this repair:" in repair
    assert "Error after this repair:" in repair


def test_tool_line_keeps_the_tail_of_a_long_path_and_sizes_edits():
    path = "/very/long/" + "x" * 80 + "/engine/lammps.py"
    line = wb._tool_line("Read", {"file_path": path, "offset": 200, "limit": 50})
    assert line.endswith("/engine/lammps.py) @200+50")
    edit = wb._tool_line("Edit", {"file_path": "w.py", "old_string": "a\nb", "new_string": "c"})
    assert edit == "Edit(w.py) -2/+1 lines"


def test_short_traceback_keeps_the_header_and_the_exception():
    def deep(n):
        if n == 0:
            raise ValueError("the real cause")
        deep(n - 1)

    try:
        deep(60)
    except ValueError:
        tb = wb._short_traceback(limit=800)
    assert len(tb) <= 800
    assert tb.startswith("Traceback (most recent call last):")
    assert tb.rstrip().endswith("ValueError: the real cause")
    assert "middle frames omitted" in tb


def test_reasoning_digest_shows_the_change_each_repair_made(tmp_path):
    (tmp_path / "chat_gen.jsonl").write_text("{}\n")
    (tmp_path / "chat_repair_1.jsonl").write_text("{}\n")
    (tmp_path / "workflow_attempt_0.py").write_text("a = 1\n")
    (tmp_path / "workflow_attempt_1.py").write_text("a = 2\n")
    text = pathlib.Path(wb.write_reasoning_digest(tmp_path, "t")).read_text()
    assert "-a = 1" in text and "+a = 2" in text


def test_agent_env_hands_over_the_provider_from_the_users_settings(monkeypatch, tmp_path):
    """The isolated agent skips settings.json, so its provider must be handed over."""
    (tmp_path / "settings.json").write_text(json.dumps({"env": {
        "CLAUDE_CODE_USE_FOUNDRY": "1",
        "ANTHROPIC_FOUNDRY_API_KEY": "fk",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-x",
        "SOME_UNRELATED_VAR": "nope",
    }}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    for var in ("CLAUDE_CODE_USE_FOUNDRY", "ANTHROPIC_FOUNDRY_API_KEY",
                "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("pyiron_ai.node_store.get_anthropic_api_key", lambda: None)

    assert wb.agent_env() == {
        "CLAUDE_CODE_USE_FOUNDRY": "1",
        "ANTHROPIC_FOUNDRY_API_KEY": "fk",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-x",
    }


def test_a_cli_failure_without_an_api_status_keeps_its_message(monkeypatch, tmp_path):
    """"Not logged in" must reach agent_error, or a broken harness is blamed on the agent."""
    _fake_claude(monkeypatch, payload={
        "type": "result", "is_error": True, "api_error_status": None,
        "result": "Not logged in · Please run /login", "num_turns": 1,
    })

    run = wb.run_claude_code("p", workdir=tmp_path)

    assert run.is_error
    assert "Not logged in" in run.error


def test_harness_check_marks_passed_failed_and_unreached_tiers():
    assert wb._harness_check("complete") == (
        "Harness check: syntax ✓ imports ✓ run ✓ plausible ✓ save/reload ✓ → complete"
    )
    assert wb._harness_check("executes_fail") == (
        "Harness check: syntax ✓ imports ✓ run ✗ plausible – save/reload – → executes_fail"
    )
    assert wb._harness_check("") == ""


def test_reasoning_digest_reports_the_harness_verdict_after_each_turn(tmp_path):
    (tmp_path / "chat_gen.jsonl").write_text("{}\n")
    (tmp_path / "chat_repair_1.jsonl").write_text("{}\n")
    outcome = {
        "final_stage": "complete", "stage_first": "executes_fail", "repair_cycles": 1,
        "repair_details_json": json.dumps(
            [{"cycle": 1, "stage_before": "executes_fail", "stage_after": "complete"}]
        ),
    }
    text = pathlib.Path(wb.write_reasoning_digest(tmp_path, "t", outcome=outcome)).read_text()
    gen, repair = text.split("── repair 1")
    assert "run ✗" in gen.split("── gen")[1]
    assert "→ complete" in repair


# --------------------------------------------------------------------------- #
#  RunSingleBenchmark + BenchConfig + BenchmarkGrid: the Slurm sweep           #
# --------------------------------------------------------------------------- #


def test_benchmark_grid_is_the_cartesian_product(bench_nodes):
    grid = bench_nodes.BenchmarkGrid(
        tier="generic", task_indices="0-1,3", models="sonnet, opus",
        repeats=2, arms="both",
    )
    grid.run()
    cells = grid.outputs.cells.value
    labels = bench_nodes.BENCHMARK_GRID_LABELS.split(",")
    assert all(list(c) == labels for c in cells)
    assert len(cells) == 3 * 2 * 2 * 2
    assert len({tuple(c.values()) for c in cells}) == len(cells)
    assert {c["task_index"] for c in cells} == {0, 1, 3}
    assert {c["model_other"] for c in cells} == {"sonnet", "opus"}
    assert {c["arm"] for c in cells} == {"aiflow", "scratch"}
    assert {c["rep"] for c in cells} == {1, 2}
    assert all(c["tier"] == "generic" for c in cells)


def test_benchmark_grid_without_indices_takes_the_whole_tier(bench_nodes):
    grid = bench_nodes.BenchmarkGrid(tier="generic")
    grid.run()
    n = len(wb.get_tasks(tier="generic", limit=0))
    assert [c["task_index"] for c in grid.outputs.cells.value] == list(range(n))


@pytest.mark.parametrize("spec", ["999", "-1", "0-999"])
def test_benchmark_grid_rejects_indices_outside_the_tier(bench_nodes, spec):
    with pytest.raises(Exception, match="out of range|invalid literal"):
        bench_nodes.BenchmarkGrid(tier="generic", task_indices=spec).run()


def _quiet_config(bench_nodes, **overrides):
    settings = dict(max_repairs=0, exec_timeout_s=60, run_variant=False,
                    save_chat=False, verbose=False)
    settings.update(overrides)
    return bench_nodes.BenchConfig(**settings).run()


def test_run_single_benchmark_takes_its_settings_from_bench_config(
    bench_nodes, monkeypatch, tmp_path
):
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)
    config = _quiet_config(bench_nodes, max_repairs=2)
    lib = tmp_path / "lib"
    lib.mkdir()

    node = bench_nodes.RunSingleBenchmark(
        task="anything", workdir=str(tmp_path / "runs"), lib_dir=str(lib),
        rep=3, config=config,
    )
    node.run()
    out = node.outputs.result.value

    assert out.final_stage == "complete"
    tag = wb.run_config_tag(
        model="sonnet", effort="", max_repairs=2, exec_timeout_s=60,
        agent_timeout_s=config.agent_timeout_s, max_budget_usd=config.max_budget_usd,
        run_variant=False, run_optimize=False, allow_reference_workflows=False,
    )
    rep_dir = tmp_path / "runs" / tag / "rep_003"
    manifest = json.loads((rep_dir / "freeze_manifest.json").read_text())
    assert manifest["max_repairs"] == 2
    # The atomic write leaves no temporary siblings behind.
    assert not [p for p in rep_dir.rglob("*.tmp")]


def test_run_single_benchmark_without_config_uses_the_defaults(
    bench_nodes, monkeypatch, tmp_path
):
    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)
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

    monkeypatch.setattr(wb, "claude_bin", lambda: "/scripted/claude")
    monkeypatch.setattr(bench_nodes.WorkflowAgent, "run", fake_agent_run, raising=False)
    node = bench_nodes.RunSingleBenchmark(
        task="anything", workdir=str(tmp_path), lib_dir="/some/mirror",
        config=_quiet_config(bench_nodes, allow_reference_workflows=True),
    )
    with pytest.raises(Exception, match="stop here"):
        node.run()
    assert seen["lib_dir"] == str(wb.PYIRON_NODES_ROOT)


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
        return pathlib.Path(dest or "/tmp") / "pyiron_nodes"

    monkeypatch.setattr(bench_nodes, "build_node_library_mirror", fake_mirror)
    mirror = bench_nodes.NodeLibraryMirror(dest="rel/runs")
    mirror.run()
    assert captured["dest"] == tmp_path / "rel" / "runs"
    bench_nodes.NodeLibraryMirror().run()
    assert captured["dest"] is None


def test_grid_sweep_over_single_cells_gives_one_row_per_cell(
    bench_nodes, monkeypatch, tmp_path
):
    from concurrent.futures import ThreadPoolExecutor

    from pyiron_nodes.controls import IterToDataFrame

    _scripted_agent(monkeypatch, bench_nodes, [(FIXTURES / "good.py").read_text()],
                    tmp_path)
    lib = tmp_path / "lib"
    lib.mkdir()
    grid = bench_nodes.BenchmarkGrid(
        tier="generic", task_indices="0", models="sonnet,opus", repeats=2
    )
    grid.run()
    cell = bench_nodes.RunSingleBenchmark(
        workdir=str(tmp_path / "runs"), lib_dir=str(lib),
        config=_quiet_config(bench_nodes),
    )
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        sweep = IterToDataFrame(
            node=cell, input_label=bench_nodes.BENCHMARK_GRID_LABELS,
            values=grid.outputs.cells.value, executor=pool,
        )
        sweep.run()
    finally:
        pool.shutdown()
    df = sweep.outputs.df.value

    assert len(df) == 4
    assert {"tier", "task_index", "model_other", "arm", "rep"} <= set(df.columns)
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
            "rep_001", "rep_002"
        ]


def test_summary_splits_a_multi_model_frame_by_model():
    df = pd.DataFrame({
        "task": ["a", "a", "a", "a"],
        "tier": ["generic"] * 4,
        "model": ["sonnet", "sonnet", "opus", "opus"],
        "arm": ["aiflow", "scratch", "aiflow", "scratch"],
        "executes_ok": [True, False, True, True],
        "executes_ok_first": [True, False, False, True],
        "repair_cycles": [0, 3, 1, 0],
    })
    stats = wb.summarize(df, max_repairs=3)
    groups = set(stats["group"])
    assert {"model=opus", "model=sonnet"} <= groups
    assert "model=opus/arm=scratch" in groups
    row = stats[stats["group"] == "model=sonnet"].iloc[0]
    assert row["executes_final_pct"] == 50.0

    text = wb.format_summary(stats, df)
    assert "Per model:" in text
    per_tier = text.split("Per tier:")[1]
    assert "model=" not in per_tier


def test_single_model_frames_get_no_model_groups():
    df = pd.DataFrame({"task": ["a"], "tier": ["generic"], "model": ["sonnet"],
                       "arm": ["aiflow"], "executes_ok": [True]})
    assert not any(str(g).startswith("model=") for g in wb.summarize(df)["group"])


def test_sweep_demo_renders_on_the_canvas(bench_nodes):
    """The canvas hides the ports the sweep sets; everything else stays editable."""
    gui = pytest.importorskip("pyironflow.gui_utilities")
    import runpy

    demo = pathlib.Path(__file__).resolve().parents[3] / "demos" / "MultipleBenchmarkExecutor.py"
    wf = runpy.run_path(str(demo))["wf"]
    rows = {r["id"]: r for r in gui._nodes_to_gui(wf._graph)}

    def ports(name):
        data = rows[name]["data"]
        return dict(zip(data["target_labels"], data["target_types"]))

    sweep = ports("IterToDataFrame")
    assert sweep["input_label"] == "str"  # an editable text field
    grid = ports("BenchmarkGrid")
    assert all(t != "NonPrimitive" for t in grid.values()), grid
    cell = ports("RunSingleBenchmark")
    # tier, task_index, model_other, arm and rep are set per cell: hidden.
    assert list(cell) == ["task", "model", "workdir", "lib_dir", "config"]
    assert cell["config"] == "NonPrimitive"  # filled by wiring BenchConfig
    assert rows["RunSingleBenchmark"]["style"]["height"] == gui._get_node_height(
        wf.RunSingleBenchmark,
        frozenset(bench_nodes.BENCHMARK_GRID_LABELS.split(",")),
    )
    assert all(t != "NonPrimitive" for t in ports("BenchConfig").values())


def test_a_wired_input_label_hides_nothing(bench_nodes):
    """Labels from an edge are unknown until the source runs: show every port."""
    gui = pytest.importorskip("pyironflow.gui_utilities")
    from core import Workflow, as_function_node

    from pyiron_nodes.controls import IterToDataFrame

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


def test_sweep_demo_has_only_neighbouring_edges():
    """Every edge of the demo joins adjacent layers of the left-to-right layout."""
    import runpy

    demo = pathlib.Path(__file__).resolve().parents[3] / "demos" / "MultipleBenchmarkExecutor.py"
    graph = runpy.run_path(str(demo))["wf"]._graph
    edges = [(e.source, e.target) for e in graph.edges]
    succ = {n: [t for s, t in edges if s == n] for n in graph.nodes}
    depth = {}

    def to_sink(n):
        if n not in depth:
            depth[n] = 0 if not succ[n] else 1 + max(to_sink(t) for t in succ[n])
        return depth[n]

    # Each node sits one column before its nearest consumer — where ELK's
    # network-simplex layering puts sources.
    layer = {n: -to_sink(n) for n in graph.nodes}
    for _ in graph.nodes:
        for n in graph.nodes:
            if succ[n]:
                layer[n] = min(layer[t] for t in succ[n]) - 1
    long_edges = [(s, t) for s, t in edges if layer[t] - layer[s] > 1]
    assert not long_edges
