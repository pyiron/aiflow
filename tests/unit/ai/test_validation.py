"""The validation ladder every generated workflow is scored by.

Exercised for real — child process, timeout and all — because that is what
turns a generated file into a verdict, for the GUI assistant and for any
benchmark harness alike.
"""

import pathlib
import shutil
import subprocess
import sys

import pytest

from aiflow.ai import validation as v

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"


@pytest.fixture(scope="module")
def good_result():
    """The full ladder on ``good.py``, run once: each run is a child process."""
    return v.validate_workflow_file(FIXTURES / "good.py", timeout_s=120)


# --------------------------------------------------------------------------- #
#  Validation ladder                                                           #
# --------------------------------------------------------------------------- #


def test_syntax_tier_rejects_unparsable_file():
    result = v.validate_workflow_file(FIXTURES / "bad_syntax.py", timeout_s=120)

    assert result.stage == "syntax_fail"
    assert not result.syntax_ok
    assert "SyntaxError" in result.error


def test_constructs_tier_catches_bad_import():
    result = v.validate_workflow_file(FIXTURES / "bad_import.py", timeout_s=120)

    assert result.syntax_ok
    assert result.stage == "constructs_fail"
    assert not result.constructs_ok
    assert "ThisNodeDoesNotExist" in result.error


def test_constructs_tier_requires_module_level_wf():
    result = v.validate_workflow_file(FIXTURES / "no_wf.py", timeout_s=120)

    assert result.stage == "constructs_fail"
    assert "no module-level `wf`" in result.error


@pytest.mark.slow
def test_executes_tier_catches_runtime_error():
    result = v.validate_workflow_file(FIXTURES / "runtime_error.py", timeout_s=120)

    assert result.constructs_ok
    assert result.stage == "executes_fail"
    assert not result.executes_ok
    assert "deliberate failure inside the node body" in result.error
    # The graph was still built, so its size is measurable even though it fails.
    assert result.n_nodes == 2
    assert result.n_edges == 1


@pytest.mark.slow
def test_full_ladder_passes_including_roundtrip(good_result):
    result = good_result

    assert result.stage == "complete"
    assert (
        result.syntax_ok,
        result.constructs_ok,
        result.executes_ok,
        result.roundtrip_ok,
    ) == (
        True,
        True,
        True,
        True,
    )
    assert result.error == ""
    assert result.wf_name == "bench_good"
    assert result.n_nodes == 2


@pytest.mark.slow
def test_roundtrip_tier_passes_when_the_reloaded_workflow_restores_its_sink():
    # The second run restores the sink and skips the node feeding it, which
    # then has no value from that run: not a different result.
    result = v.validate_workflow_file(FIXTURES / "good_stored.py", timeout_s=120)

    assert result.stage == "complete", result.error
    assert result.roundtrip_ok


#: Defines its own node, which reports how often the workflow's folder (the
#: child's working directory) is on ``sys.path`` while the workflow runs.
OWN_NODE_SYS_PATH = """\
from aiflow.core import Workflow, as_function_node


@as_function_node("entries")
def FolderOnPath(x: int = 0):
    import os
    import sys

    return sys.path.count(os.getcwd()) + x


wf = Workflow("own_node")
wf.entries = FolderOnPath()
"""


@pytest.mark.slow
def test_the_ladder_never_puts_the_workflows_folder_on_sys_path(tmp_path):
    """The file's own node survives the round trip, and its folder (the
    child's working directory) is not importable from."""
    workflow = tmp_path / "workflow.py"
    workflow.write_text(OWN_NODE_SYS_PATH)

    result = v.validate_workflow_file(
        workflow, timeout_s=120, expect={"entries": (0, 0)}
    )

    assert result.stage == "complete", result.error
    assert result.roundtrip_ok and result.measured == {"entries": 0.0}


@pytest.mark.slow
def test_a_workflow_importing_a_module_beside_it_fails_to_construct(tmp_path):
    """Such a workflow would not reload anywhere else."""
    (tmp_path / "helpers.py").write_text("SCALE = 2\n")
    workflow = tmp_path / "workflow.py"
    workflow.write_text("import helpers\n" + OWN_NODE_SYS_PATH)

    result = v.validate_workflow_file(workflow, timeout_s=120)

    assert result.stage == "constructs_fail"
    assert "helpers" in result.error


@pytest.mark.slow
def test_a_workflow_saved_by_the_ladder_reloads_in_a_fresh_process_elsewhere(
    tmp_path,
):
    """What the round-trip tier saves loads anywhere: the nodes a workflow file
    defines are saved by their source, not imported from the file.  The child
    keeps its saved file to itself, so this saves through the helper the child
    imports the file with."""
    workflow = tmp_path / "work" / "workflow.py"
    workflow.parent.mkdir()
    shutil.copy(FIXTURES / "good_stored.py", workflow)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "saved").mkdir()
    save = (
        "import pathlib, sys\n"
        "from aiflow.ai.validation import _import_workflow_module\n"
        "module = _import_workflow_module(pathlib.Path(sys.argv[1]))\n"
        "print(module.wf.save(sys.argv[2]))\n"
    )
    load = (
        "import sys\n"
        "from aiflow.core import Workflow\n"
        "print(Workflow.load(sys.argv[1]).run()['double']['doubled'])\n"
    )

    saved = subprocess.run(
        [sys.executable, "-c", save, str(workflow), str(tmp_path / "saved")],
        cwd=workflow.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()[-1]
    reloaded = subprocess.run(
        [sys.executable, "-c", load, saved],
        cwd=elsewhere,
        capture_output=True,
        text=True,
    )

    assert reloaded.returncode == 0, reloaded.stderr[-2000:]
    assert reloaded.stdout.splitlines()[-1] == "6.0"


@pytest.mark.slow
def test_roundtrip_tier_fails_when_the_reloaded_workflow_gives_another_result():
    result = v.validate_workflow_file(FIXTURES / "roundtrip_mismatch.py", timeout_s=120)

    assert result.executes_ok
    assert result.stage == "roundtrip_fail"
    assert "Round-trip mismatch" in result.error


@pytest.mark.slow
def test_timeout_kills_the_validator_child():
    result = v.validate_workflow_file(FIXTURES / "hangs.py", timeout_s=2)

    assert result.stage == "executes_fail"
    assert "TimeoutError" in result.error
    # Nothing of the child survives the kill.
    assert (
        subprocess.run(
            ["pgrep", "-f", str(FIXTURES / "hangs.py")], capture_output=True
        ).returncode
        != 0
    )


# --------------------------------------------------------------------------- #
#  stop_after — the GUI assistant's "check only, never run it" switch           #
# --------------------------------------------------------------------------- #


def test_stop_after_constructs_accepts_a_workflow_that_would_fail_at_runtime():
    # runtime_error.py builds fine and blows up in wf.run(); with the ladder
    # stopped at `constructs` it never runs, so the verdict is complete.
    result = v.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="constructs"
    )

    assert result.stage == "complete"
    assert result.constructs_ok
    assert not result.executes_ok  # the tier was skipped, not passed
    assert result.error == ""
    assert result.n_nodes == 2


def test_stop_after_constructs_still_rejects_a_broken_module():
    result = v.validate_workflow_file(
        FIXTURES / "no_wf.py", timeout_s=120, stop_after="constructs"
    )

    assert result.stage == "constructs_fail"
    assert "no module-level `wf`" in result.error


@pytest.mark.slow
def test_stop_after_executes_still_fails_a_runtime_error():
    result = v.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="executes"
    )

    assert result.stage == "executes_fail"
    assert "deliberate failure inside the node body" in result.error


@pytest.mark.slow
def test_stop_after_executes_skips_the_plausible_check():
    # implausible.py runs but reports a nonsense number; `executes` stops before
    # the physics check, so it passes.
    result = v.validate_workflow_file(
        FIXTURES / "implausible.py",
        timeout_s=120,
        expect=BARRIER,
        stop_after="executes",
    )

    assert result.stage == "complete"
    assert result.executes_ok
    assert not result.plausible_ok


def test_stop_after_syntax_never_starts_a_child_process():
    result = v.validate_workflow_file(
        FIXTURES / "runtime_error.py", timeout_s=120, stop_after="syntax"
    )

    assert result.stage == "complete"
    assert result.syntax_ok
    assert not result.constructs_ok


def test_stop_after_rejects_an_unknown_tier():
    with pytest.raises(ValueError, match="stop_after"):
        v.validate_workflow_file(FIXTURES / "good.py", stop_after="nonsense")


@pytest.mark.slow
def test_stop_after_defaults_to_the_full_five_tier_ladder(good_result):
    # The benchmark's numbers must not move: the default is still roundtrip.
    assert good_result.roundtrip_ok


@pytest.mark.slow
def test_validate_workflow_source_runs_the_ladder_on_in_memory_code(tmp_path):
    code = (FIXTURES / "good.py").read_text()
    result = v.validate_workflow_source(code, timeout_s=120, workdir=tmp_path)

    assert result.stage == "complete"
    assert result.wf_name == "bench_good"
    # The code is left behind under the caller's workdir so it can be inspected.
    assert (tmp_path / "workflow.py").read_text() == code


def test_validate_workflow_source_reports_a_syntax_error_without_a_workdir():
    result = v.validate_workflow_source("wf = Workflow(", stop_after="constructs")

    assert result.stage == "syntax_fail"


def test_missing_file_is_a_construct_failure(tmp_path):
    result = v.validate_workflow_file(tmp_path / "nope.py", timeout_s=5)

    assert result.stage == "constructs_fail"
    assert "no such file" in result.error


def test_check_syntax_is_pure():
    assert v.check_syntax("a = 1\n") == (True, "")
    ok, err = v.check_syntax("def f(:\n")
    assert not ok and "SyntaxError" in err


# --------------------------------------------------------------------------- #
#  Plausibility tier                                                           #
# --------------------------------------------------------------------------- #


BARRIER = {"barrier_eV": (0.1, 1.2)}


def test_check_plausible_accepts_the_closed_interval():
    assert v.check_plausible({"x": 0.5}, {"x": (0.1, 1.2)}) == (True, "")
    assert v.check_plausible({"x": 0.1}, {"x": (0.1, 1.2)})[0]  # inclusive lower
    assert v.check_plausible({"x": 1.2}, {"x": (0.1, 1.2)})[0]  # inclusive upper


def test_check_plausible_rejects_out_of_range_missing_and_non_numeric():
    ok, why = v.check_plausible({"x": 4000.0}, {"x": (0.1, 1.2)})
    assert not ok and "outside" in why and "4000" in why

    ok, why = v.check_plausible({}, {"x": (0.1, 1.2)})
    assert not ok and "not found" in why

    ok, why = v.check_plausible({"x": None}, {"x": (0.1, 1.2)})
    assert not ok and "not found" in why

    ok, why = v.check_plausible({"x": "quite low"}, {"x": (0.1, 1.2)})
    assert not ok and "not a number" in why


def test_check_plausible_passes_unscored_tasks():
    """No acceptance range means nothing to judge — it must not fail the tier."""
    assert v.check_plausible({}, {}) == (True, "")
    assert v.check_plausible({"anything": 1e30}, {}) == (True, "")


@pytest.mark.slow
def test_plausible_tier_rejects_a_workflow_that_runs_but_lies():
    result = v.validate_workflow_file(
        FIXTURES / "implausible.py", timeout_s=120, expect=BARRIER
    )

    assert result.executes_ok, "it does run — that is exactly the point"
    assert result.stage == "plausible_fail"
    assert not result.plausible_ok
    assert result.measured == {"barrier_eV": 4000.0}
    assert "outside the physically expected range" in result.error


@pytest.mark.slow
def test_plausible_tier_is_skipped_without_an_expectation():
    result = v.validate_workflow_file(FIXTURES / "implausible.py", timeout_s=120)

    assert result.stage == "complete"
    assert result.plausible_ok


def test_extract_named_results_reads_the_node_labelled_like_the_result():
    core = pytest.importorskip("aiflow.core")
    module = _load_fixture_module("implausible.py")
    module.wf.run()

    found = v.extract_named_results_aiflow(module.wf, ["barrier_eV"])
    assert found == {"barrier_eV": 4000.0}
    assert isinstance(module.wf, core.Workflow)

    # A name no node carries is simply absent, which check_plausible reports.
    assert v.extract_named_results_aiflow(module.wf, ["not_a_node"]) == {}


def _load_fixture_module(name):
    import importlib.util

    path = FIXTURES / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_short_traceback_keeps_the_header_and_the_exception():
    # Two functions calling each other: Python 3.12 folds a run of identical
    # frames into one "[Previous line repeated …]" line, which would leave
    # nothing to cut.
    def deep(n):
        if n == 0:
            raise ValueError("the real cause")
        deeper(n - 1)

    def deeper(n):
        deep(n)

    try:
        deep(60)
    except ValueError:
        tb = v._short_traceback(limit=800)
        assert len(tb) <= 800
        assert tb.startswith("Traceback (most recent call last):")
        assert tb.rstrip().endswith("ValueError: the real cause")
        assert "middle frames omitted" in tb
    else:
        pytest.fail("deep() did not raise")
