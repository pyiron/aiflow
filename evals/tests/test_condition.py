"""The run condition: the one record of what a benchmark run measures under.

Its tag names the run directory and decides which results a resumed run may
reuse; its manifest is written beside every result.  Both are derived from
the fields of :class:`RunCondition`, so the rules here are about the fields:
every one of them changes the tag, and what :func:`build_condition` reads off
disk is what the run hands the agent.
"""

import dataclasses
import importlib.metadata
import json
import os
import pathlib
import re
import sys

import pytest

from aiflow.ai.loop import GUIDES_DIR, PromptSet, load_prompt_set
from aiflow_evals import arm_setup as ars
from aiflow_evals import condition as condition_module
from aiflow_evals import nodes
from aiflow_evals.condition import (
    RunCondition,
    build_condition,
    guides_digest,
    library_digest,
    library_for,
)

FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "tests" / "unit" / "fixtures"


#: The tag of ``make_condition()``; it changes only when a field or the
#: digest's serialization does, and then every earlier result is re-measured.
GOLDEN_TAG = "claude-sonnet_1b8c0db681"


def _changed(value):
    """A different value of the same kind as *value*."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str):
        return value + "x"
    if value is None:
        return "high"
    if isinstance(value, dict):
        arm, (name, digest) = next(iter(value.items()))
        return {**value, arm: (name, "e" * len(digest))}
    raise AssertionError(f"no variation for {value!r}")


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(RunCondition)])
def test_every_field_of_the_condition_changes_its_tag_and_manifest(
    make_condition, field
):
    base = make_condition()
    other = dataclasses.replace(base, **{field: _changed(getattr(base, field))})

    assert other.tag() != base.tag(), f"{field} does not reach the tag"
    assert other.manifest() != base.manifest(), f"{field} is not recorded"


def test_equal_conditions_have_equal_tags(make_condition):
    assert make_condition().tag() == make_condition().tag()
    # The same in every process (no per-process hashing) and whatever order
    # the arms were listed in: a resumed run in a new session finds its results.
    assert make_condition().tag() == GOLDEN_TAG
    reordered = dict(reversed(list(make_condition().prompt_sets.items())))
    assert make_condition(prompt_sets=reordered).tag() == GOLDEN_TAG
    tag = make_condition(harness="deepagents", model="openai:gpt-5").tag()
    assert tag.startswith("deepagents-openai_gpt_5_"), "harness and model stay readable"


@pytest.mark.parametrize(
    "overrides", [{}, {"effort": "high", "budget_usd": None, "run_optimize": True}]
)
def test_the_manifest_reads_back_as_the_condition(make_condition, tmp_path, overrides):
    condition = make_condition(**overrides)

    path = condition.write_manifest(tmp_path)
    back = RunCondition.from_manifest(json.loads(path.read_text()))

    assert path.name == condition_module.MANIFEST_NAME
    assert back == condition and back.tag() == condition.tag()


def _build(**overrides):
    settings = dict(
        harness="claude",
        model="sonnet",
        effort=None,
        lib_dir=ars.NODE_LIBRARY_ROOT,
        max_repairs=3,
        exec_timeout_s=300,
        agent_timeout_s=1800,
        budget_usd=4.0,
        run_variant=True,
        run_optimize=False,
    )
    return build_condition(**{**settings, **overrides})


def test_the_condition_names_the_prompts_each_arm_runs():
    """The aiflow arm runs what ships, so its condition names the assistant's
    prompt set; a change to those prompts is a new condition."""
    condition = _build()
    assistant = load_prompt_set("assistant")

    assert condition.prompt_sets == {
        "aiflow": ("assistant", assistant.sha256),
        "scratch": ("scratch", ars.arm_prompt_set("scratch").sha256),
    }
    assert condition.harness_version == "0", "read from the harness"


def test_one_changed_character_of_a_prompt_is_a_new_condition():
    assistant = load_prompt_set("assistant")
    templates = dict(assistant.templates)
    templates["repair"] = templates["repair"] + " "
    changed = PromptSet(assistant.id, templates)
    sets = {"aiflow": changed, "scratch": ars.arm_prompt_set("scratch")}

    assert _build() == _build(), "the build itself is stable"
    assert _build(prompt_sets=sets).tag() != _build().tag()


@pytest.mark.parametrize("guide", ["WORKFLOW_GUIDE", "WORKFLOW_OPT_GUIDE"])
def test_one_changed_character_of_a_guide_is_a_new_condition(
    monkeypatch, tmp_path, guide
):
    """Each guide the run points the agent at, as the builder finds it."""
    copies = {}
    for name in ("WORKFLOW_GUIDE", "WORKFLOW_OPT_GUIDE"):
        copy = tmp_path / f"{name}.md"
        copy.write_text(f"the {name}\n")
        copies[name] = copy
        monkeypatch.setattr(condition_module, name, copy)
    same = _build()
    assert _build() == same
    copies[guide].write_text(copies[guide].read_text() + ".")

    assert _build().tag() != same.tag()


def test_the_guides_are_exactly_those_the_aiflow_arms_prompts_name(tmp_path):
    """No library guide: the benchmark hands the agent what the shipped
    assistant gets, the aiflow guides and nothing else."""
    values = ars.arm_prompt_values("aiflow", _library(tmp_path), 1)
    text = "\n".join(values.values())
    named = dict.fromkeys(re.findall(r"(?:^|[\s`])(/[^\s`]+\.md)", text, re.M))

    assert guides_digest() == guides_digest(list(named)), named
    assert all(pathlib.Path(p).parent == GUIDES_DIR for p in named), named


def test_a_new_way_of_judging_artifacts_is_a_new_condition(monkeypatch):
    """Results judged by an older ladder are not reused (``LADDER_VERSION``)."""
    same = _build()
    monkeypatch.setattr(condition_module, "LADDER_VERSION", same.ladder_version + 1)

    assert _build().tag() != same.tag()


@pytest.mark.parametrize("text", [*ars.ARMS, "potentials"])
def test_one_changed_character_of_the_task_text_is_a_new_condition(monkeypatch, text):
    """What the benchmark appends to a task reaches the agent as much as a
    prompt does (:func:`~aiflow_evals.arm_setup.task_text`): each arm's
    result contract, and the pointer to the potentials catalogue."""
    same = _build()
    if text == "potentials":
        monkeypatch.setattr(ars, "POTENTIALS_NOTE", ars.POTENTIALS_NOTE + ".")
    else:
        monkeypatch.setitem(ars.RESULT_CONTRACT, text, ars.RESULT_CONTRACT[text] + ".")

    assert _build().tag() != same.tag()


def _library(root: pathlib.Path) -> pathlib.Path:
    lib = root / "aiflow_nodes"
    (lib / "atomistic").mkdir(parents=True)
    (lib / "__init__.py").write_text("")
    (lib / "atomistic" / "nodes.py").write_text(
        "from aiflow.core import as_function_node\n\n\n"
        "@as_function_node('y')\n"
        "def Double(x: float = 1.0):\n"
        "    return 2 * x\n"
    )
    return lib


@pytest.fixture
def stand_in_library(tmp_path, monkeypatch):
    """A node library ``bench_stand_in`` installed as a plugin and taken for
    the benchmark's library; returns its folder."""
    root = tmp_path / "site" / "bench_stand_in"
    (root / "atomistic").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "benchmark.py").write_text(
        (_library(tmp_path / "x") / "atomistic" / "nodes.py").read_text()
    )
    (root / "atomistic" / "nodes.py").write_text(
        (_library(tmp_path / "y") / "atomistic" / "nodes.py").read_text()
    )
    monkeypatch.syspath_prepend(str(root.parent))
    monkeypatch.setattr(ars, "LIBRARY_NAME", "bench_stand_in")
    installed = importlib.metadata.entry_points
    group = "aiflow.node_libraries"
    plugin = importlib.metadata.EntryPoint("bench_stand_in", "bench_stand_in", group)

    def entry_points(**params):
        if params.get("group") == group:
            return importlib.metadata.EntryPoints([plugin])
        return installed(**params)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
    yield root
    for name in [m for m in sys.modules if m.split(".")[0] == "bench_stand_in"]:
        del sys.modules[name]


def test_the_node_index_lists_the_librarys_nodes_where_the_agent_reads_them(
    stand_in_library, tmp_path
):
    """From discovery, without the harness module, at the mirror's folder."""
    mirror = tmp_path / "mirror" / "bench_stand_in"

    index = ars.build_node_index(mirror)

    assert "## bench_stand_in.atomistic.nodes\n- `Double(x: float)` -> y" in index
    assert "bench_stand_in.benchmark" not in index
    assert f"is the file `{mirror}/a/b.py`" in index
    assert str(stand_in_library) not in index


def test_one_changed_character_of_the_library_is_a_new_condition(tmp_path):
    lib = _library(tmp_path / "mirror")
    same = _build(lib_dir=lib)
    assert _build(lib_dir=lib) == same
    node = lib / "atomistic" / "nodes.py"
    stat = node.stat()
    # Same size, same mtime: only the content tells the two apart.
    node.write_text(node.read_text().replace("2 * x", "3 * x"))
    os.utime(node, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert _build(lib_dir=lib).tag() != same.tag()


def test_the_seeded_potentials_catalogue_is_part_of_the_library(monkeypatch, tmp_path):
    """It changes with the LAMMPS setup, not with the mirror."""
    lib = _library(tmp_path / "mirror")
    monkeypatch.setattr(ars, "build_potential_index", lambda: "# Al: one potential\n")
    before = library_digest(lib)
    monkeypatch.setattr(ars, "build_potential_index", lambda: "# Al: two potentials\n")

    assert library_digest(lib) != before


def test_what_the_agent_is_not_shown_is_not_part_of_the_library(tmp_path):
    """Importing the live library writes ``__pycache__`` into it mid-run; that
    must not change the reference condition under a running suite."""
    lib = _library(tmp_path / "live")
    before = library_digest(lib)
    for junk in ("__pycache__/nodes.cpython-312.pyc", "tests/test_nodes.py"):
        (lib / junk).parent.mkdir(exist_ok=True)
        (lib / junk).write_text("x")

    assert library_digest(lib) == before


def test_a_copy_of_the_library_is_the_same_library(stand_in_library, tmp_path):
    """The digest is of what the agent reads, not of where it lies, so a
    rebuilt mirror resumes the runs of the last one."""
    first = _library(tmp_path / "a")
    second = _library(tmp_path / "b")
    assert ars.build_node_index(first) != ars.build_node_index(second), "names its root"

    assert library_digest(first) == library_digest(second)
    assert _build(lib_dir=first) == _build(lib_dir=second)


def test_the_reference_condition_covers_the_reference_workflows(monkeypatch, tmp_path):
    """The live library also grants the repository's workflows to read."""
    lib = _library(tmp_path / "repo" / "src")
    workflows = tmp_path / "repo" / "workflows"
    workflows.mkdir()
    (workflows / "example.py").write_text("wf = 1\n")
    monkeypatch.setattr(ars, "NODE_LIBRARY_ROOT", lib)
    monkeypatch.setattr(ars, "REFERENCE_WORKFLOWS", workflows)
    before = library_digest(lib)
    (workflows / "example.py").write_text("wf = 2\n")

    assert library_digest(lib) != before


@pytest.mark.slow
def test_a_run_records_the_condition_it_ran_under(harness, tmp_path):
    """The manifest beside a result is built from the run's own settings, not
    from the module's defaults."""
    good = (FIXTURES / "bench_workflows" / "good.py").read_text()
    harness.respond = lambda session, prompt, n: harness.Script(
        ops=(harness.FileOp("write", "workflow.py", good),)
    )

    node = nodes.WorkflowAgent(
        task="anything",
        harness="fake",
        model="m-1",
        effort="low",
        max_repairs=1,
        workdir=str(tmp_path),
        exec_timeout_s=60,
        max_budget_usd=1.5,
        agent_timeout_s=77,
        run_variant=False,
        run_optimize=True,
        verbose=False,
    )
    node.run()
    out = node.outputs.result.value

    recorded = json.loads(
        (pathlib.Path(out.task_dir) / condition_module.MANIFEST_NAME).read_text()
    )
    condition = RunCondition.from_manifest(recorded)
    assert (condition.harness, condition.model, condition.effort) == (
        "fake",
        "m-1",
        "low",
    )
    assert (condition.budget_usd, condition.agent_timeout_s) == (1.5, 77)
    assert (condition.max_repairs, condition.exec_timeout_s) == (1, 60)
    assert (condition.run_variant, condition.run_optimize) == (False, True)
    assert condition.tag() == out.run_tag
    (session,) = harness.sessions
    assert (session.settings.budget_usd, session.settings.timeout_s) == (1.5, 77)


def test_the_mirror_is_built_once_under_the_work_dir(monkeypatch, tmp_path):
    built = []

    def fake_mirror(allow_reference_workflows=False, dest=None):
        built.append(dest)
        return _library(pathlib.Path(dest))

    monkeypatch.setattr(ars, "build_node_library_mirror", fake_mirror)

    first = library_for(False, tmp_path / "runs")
    second = library_for(False, tmp_path / "runs")

    assert first == second, "one library, one mirror"
    assert first.is_relative_to((tmp_path / "runs" / "mirrors").resolve())
    assert first.parent.name == library_digest(first)[:16]
    assert not any(d.exists() for d in built), "no build is left beside the mirror"
    assert sorted(p.name for p in (tmp_path / "runs" / "mirrors").iterdir()) == [
        first.parent.name
    ]


def test_the_reference_condition_reads_the_live_library(tmp_path):
    assert library_for(True, tmp_path) == ars.NODE_LIBRARY_ROOT
    assert not (tmp_path / "mirrors").exists()


def test_runs_go_outside_the_repository_by_default(monkeypatch, tmp_path):
    """An agent's workspace never lies inside a checkout it could read."""
    monkeypatch.chdir(ars.AIFLOW_ROOT)
    default = condition_module.default_workdir()

    assert default.is_absolute()
    assert not default.resolve().is_relative_to(ars.AIFLOW_ROOT.resolve())
