"""
workflow_bench
──────────────
Benchmark harness for *agentic generation of aiflow workflows*, with a
from-scratch control arm.

Given a plain-English task, an agent writes one solution file.  The agent is
any harness registered with :mod:`aiflow.ai.harness` (``claude`` by default),
and the benchmark drives it through :func:`aiflow.ai.loop.run_loop`, the same
generate → validate → repair loop the GUI assistant runs: the loop, not the
agent, validates the file through a five-tier ladder and, on failure, hands
the error back to the same session for repair.  Because no harness offers the
agent a tool that runs code, it cannot silently self-verify, so every repair is
observable and countable.

Two **arms** solve the identical tasks under identical conditions:

``aiflow``
    The agent composes an aiflow ``Workflow`` from the ``aiflow_nodes`` library.
``scratch``
    The agent writes plain Python — no ``aiflow``, no ``aiflow_nodes`` — with only
    the third-party stack (ASE, LAMMPS, numpy, …).  This is the control that
    says whether the framework changed the outcome.

The ladder, per arm:

    ==== ============ ======================================= ==============================
    tier name         aiflow                                  scratch
    ==== ============ ======================================= ==============================
    1    syntax       ``ast.parse(source)``                   identical
    2    constructs   module-level ``wf`` is a ``Workflow``   ``main`` callable, no framework
    3    executes     ``wf.run()`` completes                  ``main()`` returns a ``dict``
    4    plausible    named node output within range          named dict key within range
    5    roundtrip    ``Workflow.load(wf.save())`` agrees     fresh-process re-run agrees
    ==== ============ ======================================= ==============================

``plausible`` deliberately precedes ``roundtrip``: it is nearly free, and a
melting-point workflow that returns 40 000 K should be repaired before paying
for a second execution.  Tasks carrying no expected range auto-pass it.

Tiers 2–5 run in an isolated child process with a hard timeout: LLM-generated
code may hang, call ``sys.exit`` or spawn an MD engine.

Beyond the ladder, a task may declare a **variant** — one follow-up change
("now do the same for copper") applied to a solution that already passed, after
which the ladder runs again.  The pass rate answers "can it write this once";
the variant answers "what does it cost to change it", which is the question a
graph is supposed to answer better than a script.

Both arms get the same harness, model, wall clock (:data:`AGENT_TIMEOUT_S`) and
spend cap (:data:`AGENT_BUDGET_USD`).  The aiflow arm runs the assistant's own
``assistant`` prompt set, so a benchmark number describes what ships; the
scratch arm has its own prompt set (``aiflow_evals/prompts/scratch``).  What
the aiflow arm gets on top is ``NODE_INDEX.md``, a generated catalogue of the
node library (:func:`build_node_index`), and ``POTENTIALS.md``, seeded into its
working directory: the arm is meant to be tested on composing a library, not on
grepping 73 MB of it.

Everything that changes a measurement is a field of
:class:`aiflow_evals.condition.RunCondition`; the run tag that names a run's
directory, and the ``freeze_manifest.json`` beside every result, come from it.

This module holds everything benchmark-specific that can be tested without an
LLM.  What it shares with the GUI assistant — the loop, the prompts of the
aiflow arm, the validation ladder, the node index — lives in :mod:`aiflow.ai`.
The GUI-loadable workflow that wires it into aiflow nodes lives in
``evals/workflows/workflow_agent_benchmark.py``.

Command line
------------
    python -m aiflow_evals.workflow_bench --validate FILE --out VERDICT.json
    python -m aiflow_evals.workflow_bench --run --tier generic --limit 2
    python -m aiflow_evals.workflow_bench --run --tier atomistic_hard --arms both
    python -m aiflow_evals.workflow_bench --run --harness deepagents --model openai:gpt-5
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from aiflow.ai.harness import Event, Policy, Turn
from aiflow.ai.loop import GUIDES_DIR as AIFLOW_GUIDES_DIR
from aiflow.ai.loop import (
    Artifact,
    PromptSet,
    library_prompt_values,
    load_prompt_set,
)
from aiflow.ai.node_library import (  # noqa: F401  (re-exported for the harness)
    DEFAULT_EXCLUDE,
    NODE_DECORATORS,
    NODE_INDEX_NAME,
    NodeLibrary,
    _decorator_name,
    _module_nodes,
    registered_libraries,
)
from aiflow.ai.node_library import build_node_index as _build_node_index
from aiflow.ai.node_library import write_node_index as _write_node_index
from aiflow.ai.validation import (  # noqa: F401  (re-exported for the harness)
    STAGE_HINTS,
    STAGES,
    ValidationResult,
    _import_workflow_module,
    _jsonable,
    _results_equal,
    _short_traceback,
    _validate_child,
    add_child_arguments,
    check_plausible,
    check_syntax,
    count_c1_violations,
    count_c2_violations,
    extract_named_results_aiflow,
    failed_verdict,
    normalise_error,
    write_verdict,
)
from aiflow.ai.validation import validate_workflow_file as _validate_workflow_file
from aiflow.core.settings import storage_paths

# --------------------------------------------------------------------------- #
#  Repository locations                                                        #
# --------------------------------------------------------------------------- #

AIFLOW_ROOT = Path(__file__).resolve().parents[3]  # …/aiflow

#: Import name of the node library the task suite is written for.
LIBRARY_NAME = "aiflow_nodes"

#: Its description, from the plugin ``aiflow_nodes`` registers with
#: ``aiflow.ai``; ``None`` when it is not installed.
LIBRARY = next(
    (lib for lib in registered_libraries() if lib.name == LIBRARY_NAME), None
)

#: The library's source tree.  Without the plugin, a sibling checkout is
#: assumed, which need not exist.
NODE_LIBRARY_ROOT = (
    LIBRARY.root
    if LIBRARY
    else AIFLOW_ROOT.parent / "aiflow_nodes" / "src" / LIBRARY_NAME
)
NODE_GUIDE = (
    LIBRARY.guide if LIBRARY else NODE_LIBRARY_ROOT / "guides" / "node_guide.md"
)
GUIDES_DIR = NODE_GUIDE.parent
EXAMPLE_IMPORT = f"from {LIBRARY_NAME}.atomistic.structure.build import Bulk"

#: Third-party stack (ASE, LAMMPS, phonopy, …).  The scratch arm is allowed to
#: read it, mirroring the aiflow arm's access to the node library.
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])

#: The two arms of the benchmark.  ``aiflow`` composes a graph from
#: ``aiflow_nodes``; ``scratch`` writes plain Python and is the control.
ARMS = ("aiflow", "scratch")

#: Filename the agent must produce, per arm.
ARM_ARTIFACT = {"aiflow": "workflow.py", "scratch": "solution.py"}

#: The scratch arm's prompt set; the aiflow arm runs the assistant's own.
SCRATCH_PROMPTS = Path(__file__).resolve().parent / "prompts" / "scratch"

#: The harness the benchmark runs unless told otherwise.
DEFAULT_HARNESS = "claude"

#: Wall-clock ceiling per agent turn, and spend cap per turn: the defaults both
#: arms share.
AGENT_TIMEOUT_S = 1800
AGENT_BUDGET_USD = 4.0


def default_workdir() -> Path:
    """Where runs go unless told otherwise: ``bench_runs`` in the AI storage.

    Outside the repository on purpose: an agent working inside it could read
    the task suite, its ranges and earlier results.
    """
    return storage_paths().ai / "bench_runs"


# --------------------------------------------------------------------------- #
#  Task suite                                                                  #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TaskSpec:
    """One benchmark task and how to judge its answer.

    Attributes
    ----------
    prompt :
        The plain-English task, phrased so that both arms can attempt it.  For
        scored tasks the prompt also *names* the result, so the harness knows
        where to look: an aiflow node label, resp. a key of the dict returned by
        the scratch arm's ``main()``.
    expect :
        ``name -> (low, high)`` physical acceptance ranges.  Empty means the task
        is unscored and auto-passes the ``plausible`` tier.  Ranges are wide on
        purpose: they must accept any sane interatomic potential and reject only
        unit errors, unconverged runs and nonsense.  This tier tests "not
        garbage", never accuracy.
    timeout_s :
        Per-task execution limit; ``0`` falls back to the caller's default.
    variant :
        A follow-up change to the finished solution — "now do the same for
        copper", "now for three supercell sizes".  Once a task reaches
        ``complete`` the agent is asked for this one edit and the ladder is run
        again, which measures what a one-shot pass rate cannot: what it costs to
        change your mind.  A graph you rewire should beat a script you rewrite,
        and if it does not, that is worth knowing too.  Empty means no follow-up.
    variant_expect :
        Acceptance ranges for the varied result.  Usually different from
        *expect* — copper does not melt at aluminium's temperature — so an empty
        dict judges the variant on the ``executes``/``roundtrip`` tiers only
        rather than on a range that is knowingly wrong.
    """

    prompt: str
    expect: dict[str, tuple[float, float]] = field(default_factory=dict)
    timeout_s: int = 0
    variant: str = ""
    variant_expect: dict[str, tuple[float, float]] = field(default_factory=dict)


def _t(prompt: str, **kwargs) -> TaskSpec:
    """Terser ``TaskSpec`` constructor, for the table below."""
    return TaskSpec(prompt=prompt, **kwargs)


#: ``tier -> [TaskSpec, …]``.  Tiers are ordered by how much of aiflow they force
#: the agent to understand: plain node composition, then higher-order sweeps and
#: groups, then the atomistic node stack, then real simulation protocols.
TASK_SPECS: dict[str, list[TaskSpec]] = {
    "generic": [
        _t(
            "Sample sin(x) at 50 points between 0 and 2*pi, compute the mean of the "
            "samples, and plot the samples against x."
        ),
        _t(
            "Build a linear ramp of 100 values from -5 to 5, square every value, and "
            "plot the result as a scatter plot."
        ),
        _t(
            "Create an array of the integers from 1 to 20, compute their sum and their "
            "mean, and print both."
        ),
        _t(
            "Generate 200 points between 0 and 4*pi, compute sin(x) and cos(x), and "
            "show both curves in a single plot."
        ),
        _t(
            "Take a linspace of 30 values between 1 and 10, apply a natural logarithm, "
            "and report the mean of the transformed values."
        ),
    ],
    "aiflow_nodes": [
        _t(
            "Sweep a scalar parameter x over the integers 1 to 10, computing x**3 for "
            "each, and collect the results into a pandas DataFrame."
        ),
        _t(
            "Define a group node that shifts a number by an offset and then squares it, "
            "and sweep the input over 10 values, collecting the results in a DataFrame."
        ),
        _t(
            "Sweep the standard deviation of a Gaussian over 8 values, computing the "
            "full width at half maximum for each, collect into a DataFrame and plot "
            "FWHM against the standard deviation."
        ),
        _t(
            "Fit a straight line to a noisy synthetic dataset and report the fitted "
            "slope and intercept."
        ),
        _t(
            "Sweep a damping coefficient over 6 values, computing the decay time of a "
            "damped harmonic oscillator for each, and run the sweep in parallel with a "
            "thread pool executor, collecting results into a DataFrame."
        ),
    ],
    "atomistic": [
        _t(
            "Build a bulk fcc aluminium structure and report its number of atoms and "
            "cell volume."
        ),
        _t(
            "Compute an energy-volume curve for bulk fcc aluminium using the ASE EMT "
            "calculator by scaling the lattice constant over 9 values, and plot energy "
            "against volume."
        ),
        _t(
            "Build a 2x2x2 fcc copper supercell, remove one atom to create a vacancy, "
            "and report the number of atoms before and after."
        ),
        _t(
            "Construct an fcc aluminium (111) surface slab with 4 layers and 10 "
            "angstrom of vacuum, and report the cell dimensions."
        ),
    ],
    # Real simulation protocols.  Every one of these is a multi-step study that a
    # researcher would recognise as a day of work, and every one is scored.
    "atomistic_hard": [
        _t(
            "Compute the migration barrier for an interstitial hydrogen atom in fcc "
            "aluminum. Use an EAM potential. Report the barrier in "
            "electronvolts as `barrier_eV`.",
            expect={"barrier_eV": (0.05, 0.5)},
            timeout_s=900,
            variant="Now compute the same barrier in fcc palladium instead of aluminium, "
            "but this time use the GRACE universal machine-learning potential "
            "instead of EAM. Report it again as `barrier_eV`.",
        ),
        _t(
            "Estimate the melting temperature of aluminium using "
            "an EAM potential. Report "
            "the melting temperature in kelvin as `melting_temperature_K` and the potential used.",
            expect={"melting_temperature_K": (300.0, 1400.0)},
            timeout_s=1800,
            variant="Now do the same for copper instead of aluminium. Report the value "
            "again as `melting_temperature_K`.",
        ),
        _t(
            "Compute and visualize a surface phase diagram for the GaN (0001) surface as a function of "
            "the gallium chemical potential. Use a GRACE universal "
            "machine-learning interatomic potential. Report the number of distinct stable configurations as "
            "`n_stable_phases`.",
            expect={"n_stable_phases": (2, 6)},
            timeout_s=1800,
            variant="Now do the same for AlN",
        ),
        _t(
            "Compute the vacancy formation energy of fcc aluminium with a LAMMPS EAM "
            "potential. Report the value in electronvolts as "
            "`vacancy_formation_energy_eV`.",
            expect={"vacancy_formation_energy_eV": (0.4, 1.1)},
            timeout_s=600,
            variant="Now converge the result with respect to supercell size starting from a "
            "2×2×2 supercell until the vacancy formation energy changes by less than "
            "0.1 meV between consecutive sizes. Report the converged value as "
            "`vacancy_formation_energy_eV` and plot the energy vs supercell size convergence.",
            variant_expect={"vacancy_formation_energy_eV": (0.4, 1.1)},
        ),
        _t(
            "Compute the intrinsic stacking fault energy of fcc aluminium with an "
            "EAM potential. Report the result in "
            "millijoule per square metre as `isf_energy_mJ_per_m2`.",
            expect={"isf_energy_mJ_per_m2": (50.0, 300.0)},
            timeout_s=600,
            variant="Now compute the generalised stacking fault energy curve: evaluate "
            "the GSFE at 21 evenly spaced shift fractions from 0 to 1 along the "
            "[11-2] direction. Report the intrinsic and unstable stacking fault "
            "energy in `mJ_per_m2`.",
            variant_expect={
                "isf_energy_mJ_per_m2": (50.0, 300.0),
                "usf_energy_mJ_per_m2": (40.0, 1800.0),
            },
        ),
        _t(
            "Compute the cubic elastic constants C11, C12 and C44 of fcc aluminium with an "
            "EAM potential. Report them in gigapascal as "
            "`C11_GPa`, `C12_GPa` and `C44_GPa`.",
            expect={
                "C11_GPa": (90.0, 140.0),
                "C12_GPa": (45.0, 85.0),
                "C44_GPa": (20.0, 45.0),
            },
            timeout_s=600,
            variant="Now compute the same three elastic constants for fcc copper as "
            "well. "
            "Report the copper values as `C11_GPa`, `C12_GPa` and `C44_GPa`.",
            variant_expect={
                "C11_GPa": (140.0, 200.0),
                "C12_GPa": (90.0, 160.0),
                "C44_GPa": (55.0, 100.0),
            },
        ),
    ],
}

#: ``tier -> [prompt, …]``.  Derived view, kept because most callers only ever
#: want the prompts.
TASK_SUITE: dict[str, list[str]] = {
    tier: [spec.prompt for spec in specs] for tier, specs in TASK_SPECS.items()
}


def get_tasks(tier: str = "all", limit: int = 0) -> list[str]:
    """Return the prompts for *tier* (``"all"`` concatenates every tier).

    ``limit > 0`` truncates the list — handy for cheap smoke runs.
    """
    if tier == "all":
        tasks = [t for name in TASK_SUITE for t in TASK_SUITE[name]]
    elif tier in TASK_SUITE:
        tasks = list(TASK_SUITE[tier])
    else:
        raise ValueError(
            f"Unknown tier {tier!r}. Use one of {list(TASK_SUITE)} or 'all'."
        )
    return tasks[:limit] if limit and limit > 0 else tasks


def tier_of(task: str) -> str:
    """Reverse-lookup the tier a curated *task* belongs to (``"custom"`` if none)."""
    for name, tasks in TASK_SUITE.items():
        if task in tasks:
            return name
    return "custom"


def spec_of(task: str) -> TaskSpec | None:
    """Return the :class:`TaskSpec` for a curated *task*, or ``None`` if custom."""
    for specs in TASK_SPECS.values():
        for spec in specs:
            if spec.prompt == task:
                return spec
    return None


def expect_of(task: str) -> dict[str, tuple[float, float]]:
    """Acceptance ranges for *task*; empty for unscored or custom tasks."""
    spec = spec_of(task)
    return dict(spec.expect) if spec else {}


def variant_of(task: str) -> tuple[str, dict[str, tuple[float, float]]]:
    """The follow-up edit for *task* and how to judge it; ``("", {})`` if none."""
    spec = spec_of(task)
    if spec is None or not spec.variant:
        return "", {}
    return spec.variant, dict(spec.variant_expect)


# --------------------------------------------------------------------------- #
#  Node-library mirror — keeping reference solutions out of the agent's reach   #
# --------------------------------------------------------------------------- #

#: Modules the from-scratch arm is not allowed to touch.  The point of that arm
#: is to measure what the agent achieves *without* the framework.
FRAMEWORK_MODULES = (
    "aiflow",
    "aiflow_nodes",
    "aiflow_evals",
)

#: Installed in the same ``site-packages`` the scratch arm reads from, and the
#: reason that arm gets an allowlist instead — see :func:`scratch_lib_dirs`.
SCRATCH_HIDDEN = FRAMEWORK_MODULES + ("pyiron_workflow",)

#: Third-party packages whose sources the scratch arm may read.  Keep in step
#: with the stack the scratch prompt set's ``generate.md`` names — a package the prompt
#: offers but the allowlist omits is a promise the harness does not keep.
SCRATCH_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "ase",
    "lammps",
    "phonopy",
    "pymatgen",
    "sklearn",
    "spglib",
    "tensorpotential",
)

#: The aiflow_nodes repository's example workflows.  Several are complete,
#: hand-written solutions to benchmark tasks (GaN surface phase diagram, melting
#: temperature, H diffusion NEB, grain-boundary energy); handing them over would
#: turn the aiflow arm into a retrieval benchmark and make the comparison against
#: the from-scratch arm meaningless.  They live outside the package, so only the
#: reference condition grants them — see :func:`arm_dirs`.  Exists only for a
#: source checkout of aiflow_nodes.
REFERENCE_WORKFLOWS = NODE_LIBRARY_ROOT.parents[1] / "workflows"

#: Files omitted from the mirror.  ``benchmark.py`` is aiflow_nodes' copy of
#: :mod:`aiflow_evals.nodes`, the harness's own node library; leaving it in would
#: let the agent's index advertise the benchmark that is grading it.
MIRROR_EXCLUDE = ("benchmark.py", *DEFAULT_EXCLUDE)
MIRROR_EXCLUDE_SET = frozenset(MIRROR_EXCLUDE)


def build_node_library_mirror(
    allow_reference_workflows: bool = False,
    dest: str | Path | None = None,
) -> Path:
    """Copy ``aiflow_nodes`` to a scratch location with reference solutions removed.

    The agent is pointed at this mirror instead of the live repository, so it has
    to compose a workflow out of the node library rather than adapt a finished
    one.  Roughly 40 MB and about a second; build it once and share it across
    every task of a benchmark run.

    Parameters
    ----------
    allow_reference_workflows :
        ``True`` skips the copy entirely and returns the live package — the
        deliberately contaminated condition, in which :func:`arm_dirs` also
        grants :data:`REFERENCE_WORKFLOWS`.  Kept so the retrieval-assisted case
        stays measurable rather than merely forbidden.
    dest :
        Where to put the mirror.  Defaults to a fresh temporary directory.

    Returns
    -------
    Path
        Directory to hand to ``--add-dir``.
    """
    if allow_reference_workflows:
        return NODE_LIBRARY_ROOT

    dest = Path(dest) if dest else Path(tempfile.mkdtemp(prefix="aiflow_nodes_mirror_"))
    target = dest / NODE_LIBRARY_ROOT.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        NODE_LIBRARY_ROOT,
        target,
        ignore=shutil.ignore_patterns(*MIRROR_EXCLUDE),
        symlinks=True,
        ignore_dangling_symlinks=True,
    )
    return target


@functools.lru_cache(maxsize=1)
def scratch_lib_dirs() -> tuple[str, ...]:
    """Package sources the scratch arm may read, one ``--add-dir`` each.

    The scratch arm needs to read the third-party stack it has to drive by
    hand — the counterpart of the aiflow arm's access to the node library.
    Granting the whole of :data:`SITE_PACKAGES` is the obvious way to do that
    and it is wrong, because the aiflow stack is installed into that same
    directory: one ``--add-dir`` also hands over :data:`SCRATCH_HIDDEN`, which
    includes ``aiflow`` (the framework this arm exists to do without) and
    ``aiflow.ai`` (the harness — the task suite and the ``plausible``-tier
    ranges a solution is graded against).  Neither needs an import to read, so
    :func:`check_no_framework_imports` cannot catch it.

    Hence an allowlist rather than a blocklist.  A filtered *view* of
    site-packages would be neater, but the agent resolves a path to its
    realpath before checking it against the allowed roots, so a directory of
    symlinks grants nothing.

    :data:`SCRATCH_PACKAGES` is the same list the scratch prompts name
    to the agent, and packages absent from the environment are skipped — a
    missing optional dependency must not add an unreadable root.
    """
    return tuple(
        str(SITE_PACKAGES / pkg)
        for pkg in SCRATCH_PACKAGES
        if (SITE_PACKAGES / pkg).is_dir()
    )


def scratch_lib_roots_text() -> str:
    """:func:`scratch_lib_dirs` as a bullet list for the scratch prompts.

    The prompt has to name the real paths: with an allowlist there is no single
    site-packages root to point at, and an agent told to grep a directory it
    cannot read spends its wall clock finding that out.
    """
    dirs = scratch_lib_dirs()
    if not dirs:
        return "   (none — no third-party sources are readable)"
    return "\n".join(f"   - {d}" for d in dirs)


# --------------------------------------------------------------------------- #
#  Node index — the library as one readable page                               #
# --------------------------------------------------------------------------- #


def build_node_index(lib_dir: str | Path) -> str:
    """:func:`aiflow.ai.node_library.build_node_index` for the benchmark's library.

    Leaves out :data:`MIRROR_EXCLUDE`, so the index never advertises the
    reference workflows or the harness, even when *lib_dir* is the live
    repository (the ``allow_reference_workflows`` condition).
    """
    return _build_node_index(
        lib_dir, exclude=MIRROR_EXCLUDE, example_import=EXAMPLE_IMPORT
    )


def write_node_index(lib_dir: str | Path, workdir: str | Path) -> Path:
    """Drop :func:`build_node_index` into *workdir* as ``NODE_INDEX.md``.

    The agent's own working directory is used rather than the library mirror so
    that the contaminated (``allow_reference_workflows``) condition, which points
    at the live repository, does not get a generated file written into it.
    """
    return _write_node_index(
        lib_dir, workdir, exclude=MIRROR_EXCLUDE, example_import=EXAMPLE_IMPORT
    )


POTENTIALS_NAME = "POTENTIALS.md"
_POTENTIALS_CACHE: list[str] = []


def build_potential_index() -> str:
    """Every runnable LAMMPS potential as ``name | species | pair_style``, or ``""``.

    The agent cannot read the conda catalogue, and without it guessed names of
    potentials that are not installed.  Uses the same catalogue and the same
    runnability filter as ``GetPotential``, so a listed name is one that node
    can return.
    """
    if _POTENTIALS_CACHE:
        return _POTENTIALS_CACHE[0]
    try:
        from aiflow_nodes.atomistic.engine.lammps import (
            _pair_style_of,
            _potential_rejection_reason,
        )
        from pyiron_lammps.potential import (
            LammpsPotentialFile,
            get_resource_path_from_conda,
        )

        df = LammpsPotentialFile(resource_path=get_resource_path_from_conda()).list()
    except Exception:
        return ""
    rows = [
        f"- `{name}` | {' '.join(species)} | {_pair_style_of(config) or '?'}"
        for name, species, filenames, config in zip(
            df["Name"], df["Species"], df["Filename"], df["Config"]
        )
        if _potential_rejection_reason(filenames) is None
    ]
    text = f"""\
# LAMMPS potentials installed here

{len(rows)} potentials, one per line: `name` | species | pair_style.
This list is complete: a potential that is not here is not installed, whatever
the literature says. Grep it for your elements instead of reading it whole.

Select one with `GetPotential(structure=..., type_filter=..., name_filter=...)`,
taking the `name_filter` words from a name below. `GetPotential` only offers
potentials that cover every species in `structure`, so pass the structure that
already contains all elements of the simulation (e.g. the cell with the
interstitial or solute added).

{chr(10).join(rows)}
"""
    _POTENTIALS_CACHE.append(text)
    return text


def write_potential_index(workdir: str | Path) -> Path | None:
    """Drop :func:`build_potential_index` into *workdir*; ``None`` if unavailable."""
    text = build_potential_index()
    if not text:
        return None
    target = Path(workdir) / POTENTIALS_NAME
    target.write_text(text, encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
#  Prompts                                                                     #
# --------------------------------------------------------------------------- #


def arm_prompt_set(arm: str) -> PromptSet:
    """The prompts *arm* runs: the assistant's own for ``aiflow``, so the
    benchmark measures what ships, and :data:`SCRATCH_PROMPTS` for ``scratch``."""
    if arm == "scratch":
        return PromptSet.from_directory(SCRATCH_PROMPTS, id="scratch")
    return load_prompt_set("assistant")


def arm_library(lib_dir: str | Path) -> NodeLibrary:
    """The node library as the aiflow arm sees it: rooted at *lib_dir* (the
    mirror), with the library's own guide."""
    root = Path(lib_dir)
    if LIBRARY is not None:
        return dataclasses.replace(LIBRARY, root=root)
    return NodeLibrary(
        LIBRARY_NAME,
        root,
        guide=NODE_GUIDE if NODE_GUIDE.is_file() else None,
        example_import=EXAMPLE_IMPORT,
    )


def arm_prompt_values(arm: str, lib_dir: str | Path, timeout_s: int) -> dict[str, str]:
    """The template values of *arm* beyond what the loop fills in itself.

    Library-specific text reaches the aiflow arm only through
    :func:`aiflow.ai.loop.library_prompt_values`, as it does in the assistant.
    """
    if arm == "scratch":
        return {"timeout": str(timeout_s), "lib_roots": scratch_lib_roots_text()}
    return {**library_prompt_values(arm_library(lib_dir)), "timeout": str(timeout_s)}


def arm_artifact(arm: str, timeout_s: int, expect: dict | None) -> Artifact:
    """The file *arm* must write, and the arm's ladder
    (:func:`validate_workflow_file`) that judges it against *expect*."""

    def validate(path: Path, stop_after: str) -> ValidationResult:
        return validate_workflow_file(
            path, timeout_s=timeout_s, arm=arm, expect=expect, stop_after=stop_after
        )

    return Artifact(ARM_ARTIFACT[arm], validate)


def _quoted_names(names) -> str:
    """``['a', 'b']`` → ``` `a` and `b` ```, for prose inside a prompt."""
    names = [f"`{n}`" for n in names]
    if len(names) <= 1:
        return names[0] if names else ""
    return ", ".join(names[:-1]) + " and " + names[-1]


#: Where each arm has to put a named result for the ``plausible`` tier to find
#: it.  The prompt templates know nothing about a task's results, so the task
#: text carries this; see :func:`task_text`.
RESULT_CONTRACT = {
    "aiflow": (
        "The task names {names}. Expose {each} on its own single-output node, "
        "labelled exactly that name (e.g. `wf.{first} = ...`), so the value can "
        "be read after the run."
    ),
    "scratch": (
        "The dict returned by `main()` must contain the key(s) {names}, each "
        "mapped to a plain float or int."
    ),
}


#: Points the aiflow arm at the potentials catalogue seeded into its workspace
#: (:func:`write_potential_index`); the prompt templates know nothing of it.
POTENTIALS_NOTE = (
    "LAMMPS potentials: `./{potentials}` lists every potential installed here "
    "(name | species | pair_style); a potential not listed there is not installed."
)


def task_text(
    request: str, arm: str, expect: dict | None, potentials: bool = False
) -> str:
    """*request* as the agent of *arm* receives it: with the result contract
    for every name in *expect*, and, when *potentials*, the pointer to the
    seeded potentials catalogue.  Everything added here is part of the run's
    condition (:func:`~aiflow_evals.condition.build_condition`)."""
    parts = [request.strip()]
    names = list(expect or {})
    if names:
        parts.append(
            RESULT_CONTRACT[arm].format(
                names=_quoted_names(names),
                each="each of them" if len(names) > 1 else "it",
                first=names[0],
            )
        )
    if potentials:
        parts.append(POTENTIALS_NOTE.format(potentials=POTENTIALS_NAME))
    return "\n\n".join(parts)


#: Asks for a readable write-up of a finished run.  Unlike the generation and
#: repair prompts this one is not part of the measurement — it describes a
#: result rather than producing one — so it is not part of the run's
#: :class:`~aiflow_evals.condition.RunCondition`.
SUMMARY_PROMPT = """\
You are writing the summary of a finished benchmark of agentic workflow
generation. The benchmark compares two arms: `aiflow`, where the agent wires
nodes from the `aiflow_nodes` library into a workflow, and `scratch`, where it
writes plain Python with that framework forbidden. A task is scored by how far
it climbs a validation ladder: {stages} — reaching `complete` means it
survived the whole ladder.

Read these files in the working directory:

- `summary.txt` — the formatted headline statistics
- `stats.md` — one row per group (overall, per tier, per arm, per arm x tier)
- `provenance.txt` — what the run was made with, or a note that it is unrecorded

Write `SUMMARY.md`: a short report for someone who did not run the benchmark.

Requirements:

1. Start with a single `# ` heading, then lead with the result — the one or two
   sentences a reader would keep. Do not open with method or caveats.
2. Use `##` sections. Keep it under {max_words} words. Prose and short tables;
   no bullet-point soup.
3. Quote the numbers you are given. Never invent, round misleadingly, or infer a
   figure that is not in the files — if something is not measured, say so.
4. {figure_rule}
5. Say plainly how much to trust it. A run of one repetition cannot separate a
   real difference between the arms from noise; a run whose failures are blamed
   on the harness measured the harness. Call that out when the numbers show it,
   in the body rather than in a disclaimer at the end.
6. End with a short "What to look at next" section naming the concrete follow-up
   the numbers point to.

Reply with a one-line confirmation only; `SUMMARY.md` is the deliverable.
"""

#: Inserted into :data:`SUMMARY_PROMPT` when figures were supplied.  Kept
#: separate so a run with no figures does not instruct the model to place
#: markers it has nowhere to put.
SUMMARY_FIGURE_RULE = """Place each of these figures where it belongs in the \
narrative by putting its marker on a line of its own. The markers are replaced \
with the rendered image, so do not write any other image syntax, and do not \
describe a figure you have not placed:
{figures}"""

SUMMARY_NO_FIGURE_RULE = (
    "No figures accompany this report, so do not refer the reader to one."
)

#: One label per kind of turn, in the order turns happen; a chat log is named
#: ``chat_<label>_<cycle>.jsonl``.  Repairs of a follow-up get their own label,
#: since their cycles count from 1 again.
_CHAT_LOG_STAGES = ("generate", "repair", "optimize", "followup")


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def write_chat_logs(task_dir, records) -> list[Path]:
    """Write each of the loop's turn *records* to ``chat_<label>_<cycle>.jsonl``.

    One :class:`~aiflow.ai.harness.Event` per line, as ``{"kind", "text",
    "tool", "args"}``, the same for every harness, then one ``{"turn": ...}``
    line with what the turn cost and the ladder's verdict on the file it left.
    """
    task_dir = Path(task_dir)
    written = []
    in_followup = False
    for record in records:
        in_followup = in_followup or record.kind == "followup"
        label = (
            "followup_repair"
            if in_followup and record.kind == "repair"
            else record.kind
        )
        turn: Turn = record.turn
        lines = [json.dumps(asdict(event), default=str) for event in turn.events]
        lines.append(
            json.dumps(
                {
                    "turn": {
                        "kind": record.kind,
                        "cycle": record.cycle,
                        "stage": record.stage,
                        "usage": asdict(turn.usage),
                        "model_id": turn.model_id,
                        "error": turn.error,
                        "timed_out": turn.timed_out,
                        "stopped": turn.stopped,
                    }
                }
            )
        )
        path = task_dir / f"chat_{label}_{record.cycle}.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)
    return written


def _event_line(event: Event, clip: int = 4000) -> str:
    """One line of transcript for *event*, or ``""`` for one not worth a line."""
    if event.kind == "text":
        return _clip(event.text, clip)
    if event.kind == "thinking":
        return f"(thinking) {_clip(event.text, clip)}"
    if event.kind == "tool_call":
        detail = ", ".join(str(v) for v in (event.args or {}).values())
        return f"{event.tool}({_clip(detail, 120)})"
    if event.kind == "error":
        return _clip(event.text, clip)
    return ""


def render_chat_log(paths, title: str = "", outcome=None, task_dir=None) -> str:
    """Turn saved chat logs (:func:`write_chat_logs`) into a readable transcript.

    *paths* are rendered in order under one heading each, so a task's generation
    turn and its repair turns read as a single transcript.  Missing or
    unreadable files become a note rather than an exception: a transcript is
    documentation, and failing to write one must never fail the benchmark.

    With *outcome* (a BenchOutcome dict) a verdict block is prepended; with
    *task_dir* each repair shows the error that triggered it, the change it
    made, and — for the last repair — the error it left behind.
    """
    lines: list[str] = []
    if title:
        lines += [title, "=" * len(title), ""]
    if outcome:
        lines += _render_verdict_block(outcome, task_dir)
    repairs = {
        int(m.group(1))
        for m in (re.fullmatch(r"chat_repair_(\d+)", Path(p).stem) for p in paths)
        if m
    }
    for path in paths:
        path = Path(path)
        stem = path.stem
        heading = stem.replace("chat_", "").replace("_", " ")
        lines += [f"── {heading} ".ljust(78, "─"), ""]
        match = re.fullmatch(r"chat_repair_(\d+)", stem)
        n_repair = int(match.group(1)) if match else None
        if n_repair is not None and task_dir is not None:
            # error_attempt_K is the validation error after attempt K (0 = the
            # generation turn), so repair N was triggered by K = N-1.
            err = _read_text(Path(task_dir) / f"error_attempt_{n_repair - 1}.txt")
            if err:
                lines += ["Error that triggered this repair:", "```", err, "```", ""]
        try:
            raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            lines += [f"(cannot read {path.name}: {exc})", ""]
            continue
        said = 0
        tools: dict[str, int] = {}
        failed = 0
        stage = ""
        for line in raw:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("turn"), dict):
                stage = entry["turn"].get("stage") or ""
                lines += [f"  ─ {_turn_summary(entry['turn'])}", ""]
                said += 1
                continue
            try:
                event = Event(**entry)
            except TypeError:
                continue
            content = _event_line(event)
            if not content:
                continue
            if event.kind == "tool_call":
                tools[event.tool] = tools.get(event.tool, 0) + 1
                lines.append(f"  · {content}")
            elif event.kind == "error":
                failed += 1
                lines += [f"  ⚠ {content}", ""]
            else:
                lines += [content, ""]
            said += 1
        if not said:
            lines += ["(no events recorded)", ""]
        if tools:
            stat = "Tools: " + ", ".join(
                f"{k}×{v}" for k, v in sorted(tools.items(), key=lambda kv: -kv[1])
            )
            if failed:
                stat += f" | {failed} error(s)"
            lines += [f"  ─ {stat}", ""]
        if n_repair is not None and task_dir is not None:
            diff = _attempt_diff(Path(task_dir), n_repair)
            if diff:
                lines += ["Change made by this repair:", "```diff", *diff, "```", ""]
        # The agent cannot run code; this is where its file was actually tested.
        check = _harness_check(stage)
        if check:
            lines += [f"  ─ {check}", ""]
        if n_repair is not None and task_dir is not None:
            # Repair N's result is repair N+1's trigger; print it only once.
            if n_repair + 1 not in repairs:
                err = _read_text(Path(task_dir) / f"error_attempt_{n_repair}.txt")
                if err:
                    lines += ["Error after this repair:", "```", err, "```", ""]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _turn_summary(turn: dict) -> str:
    """One line of cost, tokens, turns and time from a chat log's turn record."""
    usage = turn.get("usage") or {}
    cost = usage.get("cost_usd")

    def k(key: str) -> str:
        value = usage.get(key)
        return "?" if value is None else f"{value // 1000}k"

    parts = [
        f"${cost:.4f}" if cost is not None else "cost unknown",
        f"in {k('tokens_in')} / cache write {k('tokens_cache_write')} / "
        f"read {k('tokens_cache_read')} / out {k('tokens_out')} tokens",
        f"{usage.get('turns', '?')} turns",
        f"{usage.get('seconds') or 0:.0f}s",
    ]
    if turn.get("model_id"):
        parts.append(turn["model_id"])
    if turn.get("timed_out"):
        parts.append("timed out")
    elif turn.get("error"):
        parts.append(f"error: {_clip(turn['error'], 200)}")
    return "Turn: " + " | ".join(parts)


_STAGE_LABELS = {
    "syntax": "syntax",
    "constructs": "imports",
    "executes": "run",
    "plausible": "plausible",
    "roundtrip": "save/reload",
}


def _harness_check(stage: str) -> str:
    """``Harness check: syntax ✓ imports ✓ run ✗ plausible – save/reload – → executes_fail``."""
    if not stage:
        return ""
    failed = stage[: -len("_fail")] if stage.endswith("_fail") else None
    if stage != "complete" and failed not in STAGES:
        return f"Harness check: {stage}"
    marks, reached = [], True
    for tier in STAGES:
        if not reached:
            mark = "–"
        elif tier == failed:
            mark, reached = "✗", False
        else:
            mark = "✓"
        marks.append(f"{_STAGE_LABELS[tier]} {mark}")
    return "Harness check: " + " ".join(marks) + f" → {stage}"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _attempt_diff(task_dir: Path, n: int, max_lines: int = 60) -> list[str]:
    """Unified diff of the artifact snapshot before and after repair *n*."""
    import difflib

    for artifact in ARM_ARTIFACT.values():
        stem = Path(artifact).stem
        before = task_dir / f"{stem}_attempt_{n - 1}.py"
        after = task_dir / f"{stem}_attempt_{n}.py"
        if before.is_file() and after.is_file():
            diff = list(
                difflib.unified_diff(
                    _read_text(before).splitlines(),
                    _read_text(after).splitlines(),
                    before.name,
                    after.name,
                    lineterm="",
                    n=1,
                )
            )
            if len(diff) > max_lines:
                diff = diff[:max_lines] + [f"… {len(diff) - max_lines} more diff lines"]
            return diff
    return []


def _measured_in_error(text: str) -> str:
    """What a failed attempt produced: the values a plausibility failure quotes
    (``barrier_eV=0.42``), else the exception line, clipped."""
    found = re.findall(r"`(\w+)` = ([-+0-9.eE]+)", text or "")
    if found:
        return ", ".join(f"{k}={v}" for k, v in found)
    last = next(
        (ln.strip() for ln in reversed((text or "").splitlines()) if ln.strip()), ""
    )
    return _clip(last.replace("|", "/"), 70)


def _loads(value) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else None
        except ValueError:
            return None
    return value


def _measured_text(measured, expect: dict | None = None) -> str:
    expect = expect or {}
    parts = []
    for k, v in (measured or {}).items():
        rng = expect.get(k)
        parts.append(f"{k}={v}" + (f" (accepted {rng[0]}–{rng[1]})" if rng else ""))
    return "  ".join(parts)


def _money(value) -> str:
    """``$0.1234``, or ``$?`` for a cost the harness could not price."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "$?"
    return "$?" if value != value else f"${value:.4f}"


def _render_verdict_block(outcome: dict, task_dir=None) -> list[str]:
    """Lines summarising a BenchOutcome dict: verdict, graph, results, repair table."""
    g = outcome.get
    lines: list[str] = []
    final_stage = g("final_stage") or "?"
    parts = [f"stage={final_stage}"]
    repair_cycles = g("repair_cycles") or 0
    if repair_cycles:
        parts.append(f"first attempt={g('stage_first') or '?'}")
        parts.append(
            f"repairs={repair_cycles}" + (" (cap hit)" if g("hit_repair_cap") else "")
        )
    parts.append(f"cost={_money(g('cost_usd'))}")
    if g("total_seconds") is not None:
        parts.append(f"time={g('total_seconds'):.0f}s")
    if g("num_turns"):
        parts.append(f"turns={g('num_turns')}")
    if g("blamed_on"):
        parts.append(f"blamed_on={g('blamed_on')}")
    verdict = "PASS" if final_stage == "complete" else "FAIL"
    lines.append(f"{verdict}  " + "  ".join(parts))

    if g("n_nodes"):
        if g("arm") == "scratch":
            lines.append(
                f"Code: {g('n_nodes')} top-level definitions, {g('loc') or 0} lines"
            )
        else:
            lines.append(
                f"Graph: {g('n_nodes')} nodes, {g('n_edges') or 0} edges — "
                f"{g('n_reused_nodes') or 0} library nodes reused, "
                f"{g('n_new_nodes') or 0} written new; {g('loc') or 0} lines"
            )
    try:
        expect = expect_of(g("task") or "")
    except Exception:
        expect = {}
    measured = _measured_text(_loads(g("measured_json")), expect)
    if measured:
        lines.append(f"Measured: {measured}")
    if g("variant_attempted"):
        v = f"Variant: {'PASS' if g('variant_ok') else 'FAIL'}  stage={g('variant_stage') or '?'}"
        v += f"  cost={_money(g('variant_cost_usd'))}  edit={g('variant_diff_loc') or 0} lines"
        vm = _measured_text(_loads(g("variant_measured_json")))
        lines.append(v + (f"  measured: {vm}" if vm else ""))
    if g("optimize_attempted"):
        o = f"Optimize: {'PASS' if g('optimize_ok') else 'FAIL'}  stage={g('optimize_stage') or '?'}"
        o += f"  cost={_money(g('optimize_cost_usd'))}  edit={g('optimize_diff_loc') or 0} lines"
        o += (
            f"  C1 {g('c1_violations')}→{g('c1_violations_after')}"
            f"  C2 {g('c2_violations')}→{g('c2_violations_after')}"
        )
        lines.append(o)
    lines.append("")

    cycles = _loads(g("repair_details_json")) if repair_cycles else None
    if cycles:
        lines += [
            "| Cycle | Stage before | Stage after | Result | s | Cost | Cache write k | Cache read k | Out k |",
            "|------:|:-------------|:------------|:-------|--:|-------:|--------------:|-------------:|------:|",
        ]
        for c in cycles:
            after = c.get("stage_after") or "?"
            if after == "complete":
                result = _measured_text(_loads(g("measured_json")))
            elif task_dir is not None and c.get("error_file"):
                result = _measured_in_error(
                    _read_text(Path(task_dir) / c["error_file"])
                )
            else:
                result = ""
            lines.append(
                f"| {c.get('cycle', '?')} | {c.get('stage_before') or '?'} | {after} "
                f"| {result or '–'} | {c.get('seconds') or 0:.0f} | {_money(c.get('cost_usd'))} "
                f"| {(c.get('tokens_cache_write') or 0) // 1000} "
                f"| {(c.get('tokens_cache_read') or 0) // 1000} "
                f"| {(c.get('tokens_out') or 0) // 1000} |"
            )
        lines.append("")
    return lines


def write_reasoning_digest(task_dir, title: str = "", outcome=None) -> str:
    """Render every ``chat_*.jsonl`` in *task_dir* into ``reasoning.md``.

    Returns the path written, or ``""`` when the task kept no chat logs (the
    ``save_chat=False`` case) or the write failed.  The empty string is what the
    results table stores, and what the GUI reads as "no link for this row".

    Rendering once, at the end of a task, rather than on demand keeps the
    artifact next to the snapshots and error files it talks about, so a run
    directory stays a self-contained record of what the agent did.

    *outcome* may be passed as a BenchOutcome dict by the caller (so that a
    verdict block can be rendered before ``outcome.json`` is written).  When
    omitted, ``outcome.json`` in *task_dir* is read as a fallback, which lets
    callers regenerate ``reasoning.md`` from an existing run directory.
    """
    task_dir = Path(task_dir)
    try:
        logs = sorted(task_dir.glob("chat_*.jsonl"), key=_chat_log_order)
        if not logs:
            return ""
        if outcome is None:
            outcome_path = task_dir / "outcome.json"
            if outcome_path.exists():
                try:
                    blob = json.loads(outcome_path.read_text(encoding="utf-8"))
                    outcome = blob.get("outcome") if isinstance(blob, dict) else None
                except Exception:
                    pass
        target = task_dir / "reasoning.md"
        target.write_text(
            render_chat_log(logs, title, outcome=outcome, task_dir=task_dir),
            encoding="utf-8",
        )
        return str(target)
    except OSError:
        return ""


def _chat_log_order(path) -> tuple:
    """Sort key putting ``chat_generate`` first and ``chat_repair_10`` after ``_2``."""
    stem = Path(path).stem
    stage = stem.split("_")[1] if "_" in stem else stem
    try:
        rank = _CHAT_LOG_STAGES.index(stage)
    except ValueError:
        rank = len(_CHAT_LOG_STAGES)
    digits = re.findall(r"\d+", stem)
    return (rank, int(digits[0]) if digits else 0, stem)


def uses_reference_workflows(lib_dir: str | Path | None) -> bool:
    """Whether the aiflow arm reading *lib_dir* is the reference condition: the
    live library rather than a mirror, which also grants
    :data:`REFERENCE_WORKFLOWS`.  An empty *lib_dir* means the live library."""
    return Path(lib_dir or NODE_LIBRARY_ROOT) == NODE_LIBRARY_ROOT


def arm_roots(
    arm: str, lib_dir: str | Path | None = None
) -> dict[str, tuple[str, ...]]:
    """The directories *arm* may read beyond its own workspace, by kind.

    The two arms get deliberately symmetric access: the aiflow arm may read the
    node library and the workflow guides, the scratch arm may read the
    third-party library sources it has to drive instead.  Neither may read the
    other's reference material.

    The scratch arm gets :func:`scratch_lib_dirs` rather than
    :data:`SITE_PACKAGES` itself, because the aiflow stack is installed into
    that same directory — see :data:`SCRATCH_HIDDEN`.
    """
    if arm == "scratch":
        return {"third-party package sources": scratch_lib_dirs()}
    library = Path(lib_dir or NODE_LIBRARY_ROOT)
    roots = {
        "node library": (str(library),),
        "aiflow guides": (str(AIFLOW_GUIDES_DIR),),
        "library guides": (str(GUIDES_DIR),),
    }
    if uses_reference_workflows(library) and REFERENCE_WORKFLOWS.is_dir():
        roots["reference workflows"] = (str(REFERENCE_WORKFLOWS),)
    return roots


def arm_dirs(arm: str = "aiflow", lib_dir: str | Path | None = None) -> tuple[str, ...]:
    """Every directory of :func:`arm_roots`, flat."""
    return tuple(d for dirs in arm_roots(arm, lib_dir).values() for d in dirs)


def arm_policy(
    arm: str, workspace: str | Path, lib_dir: str | Path | None = None
) -> Policy:
    """What the agent of *arm* may touch: it writes only *workspace*, reads
    :func:`arm_roots` besides, runs nothing, and loads none of the operator's
    own agent configuration, so a score cannot depend on whose machine ran it."""
    return Policy(
        Path(workspace),
        readable=tuple(Path(d) for d in arm_dirs(arm, lib_dir)),
        isolated=True,
    )


def describe_policy(lib_dir: str | Path | None = None) -> str:
    """Both arms' :func:`arm_policy` in words, without host paths: which kinds
    of root each may read, and the policy's switches."""
    parts = []
    for arm in ARMS:
        policy = arm_policy(arm, Path("workspace"), lib_dir)
        kinds = ", ".join(sorted(arm_roots(arm, lib_dir)))
        parts.append(
            f"{arm}: writes its workspace; reads it and {kinds or 'nothing else'}; "
            f"execute={policy.execute}, network={policy.network}, "
            f"isolated={policy.isolated}"
        )
    return " | ".join(parts)


# --------------------------------------------------------------------------- #
#  Validation ladder                                                           #
# --------------------------------------------------------------------------- #


def check_no_framework_imports(source: str) -> tuple[bool, str]:
    """Scratch-arm tier-2 gate: reject any import of the aiflow stack.

    Returns ``(True, "")`` when clean, else ``(False, message)`` naming the
    offending module so the repair turn knows exactly what to remove.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    def offending(name: str) -> bool:
        root = (name or "").split(".")[0]
        return root in FRAMEWORK_MODULES

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if offending(alias.name):
                    return False, (
                        f"Forbidden import `{alias.name}` on line {node.lineno}: the "
                        "from-scratch arm must not use the aiflow framework."
                    )
        elif isinstance(node, ast.ImportFrom):
            # `from . import x` has module=None; relative imports are fine.
            if node.level == 0 and offending(node.module or ""):
                return False, (
                    f"Forbidden import `{node.module}` on line {node.lineno}: the "
                    "from-scratch arm must not use the aiflow framework."
                )
    return True, ""


def validate_workflow_file(
    path: str | Path,
    timeout_s: int = 300,
    arm: str = "aiflow",
    expect: dict | None = None,
    stop_after: str = "roundtrip",
) -> ValidationResult:
    """Run the ladder for *arm* on *path*, up to and including *stop_after*.

    ``"aiflow"`` validates a workflow module, ``"scratch"`` a plain-Python
    ``main()`` program; see :func:`aiflow.ai.validation.validate_workflow_file`.
    Tiers 2–5 run in a child started from this module, whose ``--validate``
    entry point knows both arms.
    """
    return _validate_workflow_file(
        path,
        timeout_s=timeout_s,
        expect=expect,
        stop_after=stop_after,
        child_module=__name__
        if __name__ != "__main__"
        else "aiflow_evals.workflow_bench",
        child_args=("--arm", arm),
        static_check=check_no_framework_imports if arm == "scratch" else None,
    )


def validate_workflow_source(
    code: str,
    timeout_s: int = 300,
    arm: str = "aiflow",
    expect: dict | None = None,
    stop_after: str = "roundtrip",
    workdir: str | Path | None = None,
) -> ValidationResult:
    """Run the ladder for *arm* on *code* held in memory, written to ``workflow.py``."""
    if workdir is None:
        target = Path(tempfile.mkdtemp(prefix="aiflow_validate_")) / "workflow.py"
    else:
        target = Path(workdir) / "workflow.py"
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return validate_workflow_file(
        target, timeout_s=timeout_s, arm=arm, expect=expect, stop_after=stop_after
    )


# ---- child-process side ---------------------------------------------------- #


def _validate_child_scratch(
    path: Path,
    expect: dict | None = None,
    stop_after: str = "roundtrip",
) -> dict[str, Any]:
    """Tiers 2–5 for the **scratch** arm, inside the throwaway child process.

    Tier 5 is the plain-Python analogue of aiflow's save/load round-trip: the
    program is re-executed from its file in a *fresh* interpreter and must give
    the same answer.  Both arms are therefore scored on the same question — does
    the persisted artifact reproduce the result — which is what makes the two
    ladders comparable.
    """
    import contextlib
    import io

    expect = expect or {}
    result: dict[str, Any] = {
        "syntax_ok": True,
        "constructs_ok": False,
        "executes_ok": False,
        "plausible_ok": False,
        "roundtrip_ok": False,
        "stage": "constructs_fail",
        "error": "",
        "n_nodes": 0,
        "n_edges": 0,
        "wf_name": "",
        "measured": {},
        "c1_violations": -1,
        "c2_violations": -1,
    }

    buf = io.StringIO()

    # ── tier 2 — import, and find a callable main() ──────────────────────────
    try:
        with contextlib.redirect_stdout(buf):
            module = _import_workflow_module(path)
        main = getattr(module, "main", None)
        if not callable(main):
            result["error"] = (
                "The module imported but defines no callable `main` "
                f"(found {type(main).__name__}). `main()` must run the whole "
                "computation and return a dict of results."
            )
            return result
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["constructs_ok"] = True
    result["stage"] = "executes_fail"

    if stop_after == "constructs":
        result["stage"] = "complete"
        return result

    # ── tier 3 — run main() and get a dict back ──────────────────────────────
    try:
        with contextlib.redirect_stdout(buf):
            first = main()
    except BaseException:
        result["error"] = _short_traceback()
        return result

    if not isinstance(first, dict):
        result["error"] = (
            f"`main()` returned {type(first).__name__}, not a dict. It must return "
            "a mapping of result names to numbers."
        )
        return result

    result["executes_ok"] = True
    result["stage"] = "plausible_fail"
    result["n_nodes"] = _count_defs(path.read_text(encoding="utf-8", errors="replace"))

    # ── tier 4 — is the answer physically sensible? ──────────────────────────
    result["measured"] = _jsonable({k: first.get(k) for k in expect}) if expect else {}

    if stop_after == "executes":
        result["stage"] = "complete"
        return result

    ok, why = check_plausible(first, expect)
    if not ok:
        result["error"] = why
        return result

    result["plausible_ok"] = True
    result["stage"] = "roundtrip_fail"

    if stop_after == "plausible":
        result["stage"] = "complete"
        return result

    # ── tier 5 — re-run from the file in a fresh interpreter ─────────────────
    try:
        second, err = _rerun_scratch_in_subprocess(path)
        if err:
            result["error"] = f"Re-run in a fresh process failed:\n{err}"
            return result
        same = _results_equal(_comparable(first), _comparable(second))
        if same is False:
            result["error"] = (
                "Re-run mismatch: running the same file again in a fresh process "
                f"gave a different answer.\n  first: {first!r:.400}\n"
                f"  again: {second!r:.400}"
            )
            return result
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["roundtrip_ok"] = True
    result["stage"] = "complete"
    return result


def _comparable(values: Any):
    """Sorted numeric vector of a result dict, for the re-run comparison."""
    if isinstance(values, dict):
        out = []
        for key in sorted(values):
            try:
                out.append(float(values[key]))
            except (TypeError, ValueError):
                return None  # non-numeric → _results_equal returns None → pass
        return out
    return values


#: Runs ``main()`` from a file and prints the result dict as JSON.  Kept as a
#: one-liner so the re-run is a genuinely fresh interpreter with no shared state.
_RERUN_SNIPPET = (
    "import importlib.util,json,sys,pathlib;"
    "p=pathlib.Path(sys.argv[1]);"
    "sys.path.insert(0,str(p.parent));"
    "s=importlib.util.spec_from_file_location(p.stem,str(p));"
    "m=importlib.util.module_from_spec(s);"
    "sys.modules[p.stem]=m;s.loader.exec_module(m);"
    "r=m.main();"
    "sys.stderr.write('__RESULT__'+json.dumps({k:float(v) for k,v in r.items() "
    "if isinstance(v,(int,float))}))"
)


def _rerun_scratch_in_subprocess(path: Path) -> tuple[Any, str]:
    """Execute ``main()`` again in a fresh interpreter; return ``(result, error)``.

    The result travels on stderr behind a sentinel because generated programs
    print freely to stdout, and LAMMPS writes there too.
    """
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", _RERUN_SNIPPET, str(path)],
        capture_output=True,
        text=True,
        cwd=str(path.parent),
        env=env,
    )
    marker = "__RESULT__"
    if marker not in proc.stderr:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        return None, tail or f"exit code {proc.returncode}, no output"
    try:
        return json.loads(proc.stderr.split(marker, 1)[1]), ""
    except json.JSONDecodeError:
        return None, proc.stderr[-2000:]


def _count_defs(source: str) -> int:
    """Number of top-level functions and classes — the scratch arm's 'graph size'."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return sum(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for n in tree.body
    )


# --------------------------------------------------------------------------- #
#  Static analysis — node reuse                                                #
# --------------------------------------------------------------------------- #


def count_node_reuse(source: str) -> tuple[int, int]:
    """Return ``(n_reused, n_new)`` for a generated workflow.

    *Reused* = distinct names imported from ``aiflow_nodes.*``.
    *New*    = local ``@as_function_node`` / ``@group_node`` / dataclass-node
    definitions.  Section 0 of the guide asks agents to prefer the former, so
    the ratio is a direct measure of guide compliance.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0, 0

    reused: set[str] = set()
    new = 0
    node_decorators = {
        "as_function_node",
        "group_node",
        "as_inp_dataclass_node",
        "as_out_dataclass_node",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "aiflow_nodes"
        ):
            reused.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = getattr(target, "id", None) or getattr(target, "attr", None)
                if name in node_decorators:
                    new += 1
                    break

    return len(reused), new


def count_loc(source: str) -> int:
    """Lines of code — non-blank, non-comment.

    The only size measure that is meaningful in *both* arms: the aiflow arm's
    node/edge counts have no scratch analogue, but "how much code did the agent
    have to write" does.
    """
    n = 0
    for raw in source.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            n += 1
    return n


def count_edit(before: str, after: str) -> int:
    """Lines added plus lines removed between two versions of a file.

    The size of the diff, not the change in file length: rewiring three ports and
    rewriting three hundred lines both leave ``loc`` where it was, and only one of
    them is cheap.
    """
    import difflib

    diff = difflib.unified_diff(
        before.splitlines(), after.splitlines(), n=0, lineterm=""
    )
    return sum(
        1 for line in diff if line[:1] in "+-" and not line.startswith(("+++", "---"))
    )


_TB_FRAME = re.compile(r'^\s*File "([^"]+)", line \d+', re.MULTILINE)


def blame_error(error: str, artifact_path: str | Path = "") -> str:
    """Attribute a failure to ``"library"``, ``"agent"``, ``"harness"`` — or ``""``.

    Frames are walked from the deepest upwards and the first one that lands in a
    place the benchmark is responsible for wins.  Third-party frames are skipped
    on purpose: when ``M3GNet`` called a class matgl had renamed, the deepest
    frame was in matgl but the defect was the library node one level up, and
    that is the frame worth reporting.

    An error with no traceback at all — a value outside its plausible range, a
    missing ``wf`` — is the agent's, since nothing else got far enough to fail.
    """
    if not (error or "").strip():
        return ""

    artifact = str(artifact_path or "")
    lib_root = str(NODE_LIBRARY_ROOT)
    # The ladder runs partly here and partly in aiflow.ai's validation module.
    import aiflow.ai.validation as _ladder

    harness = {str(Path(__file__).resolve()), str(Path(_ladder.__file__).resolve())}
    harness_names = {Path(h).name for h in harness}
    frames = _TB_FRAME.findall(error)

    for frame in reversed(frames):
        path = str(Path(frame).resolve()) if frame.startswith("/") else frame
        if artifact and path == artifact:
            return "agent"
        if Path(path).name in ARM_ARTIFACT.values():
            return "agent"
        if path in harness or Path(path).name in harness_names:
            return "harness"
        if path.startswith(lib_root) or f"/{NODE_LIBRARY_ROOT.name}/" in path:
            return "library"
    return "agent"


# --------------------------------------------------------------------------- #
#  One task, end to end                                                        #
# --------------------------------------------------------------------------- #


@dataclass
class BenchOutcome:
    """Everything measured for a single task.  One row of the results table."""

    task: str = ""
    tier: str = ""
    #: the harness that ran the agent, and the model it was asked for; the
    #: model the provider actually ran is ``model_id``
    harness: str = ""
    model: str = ""
    arm: str = "aiflow"

    # state straight after generation, before any repair
    syntax_ok_first: bool = False
    constructs_ok_first: bool = False
    executes_ok_first: bool = False
    plausible_ok_first: bool = False
    roundtrip_ok_first: bool = False
    stage_first: str = ""

    # state after the repair loop finished
    syntax_ok: bool = False
    constructs_ok: bool = False
    executes_ok: bool = False
    plausible_ok: bool = False
    roundtrip_ok: bool = False
    final_stage: str = ""

    #: is this task range-checked at all?  Unscored tasks auto-pass ``plausible``
    #: and are excluded from that tier's rate by :func:`summarize`.
    scored: bool = False
    #: ``{name: value}`` the workflow actually produced — the diffusion barrier,
    #: the lattice constant, whatever the task asked for.  JSON because the keys
    #: differ per task; :func:`expand_measured` turns it into real columns, which
    #: is what makes the physical results analysable after the run.
    measured_json: str = ""

    repair_cycles: int = 0
    hit_repair_cap: bool = False
    first_error: str = ""
    last_error: str = ""

    n_nodes: int = 0
    n_edges: int = 0
    n_reused_nodes: int = 0
    n_new_nodes: int = 0
    loc: int = 0

    #: did the agent actually build a graph?  A single ``@as_function_node`` with
    #: nothing wired to it is a script wearing a decorator, and scoring it as an
    #: aiflow workflow flatters the arm it is meant to test.  Always ``False`` in
    #: the scratch arm, which has no graph by construction.
    composed: bool = False

    #: where the final failure lives: ``"library"`` (deepest frame inside
    #: ``aiflow_nodes``), ``"agent"`` (inside the generated artifact),
    #: ``"harness"`` (inside the benchmark itself) or ``""`` when it passed.
    #: Two of three aiflow failures in the first full run were ``library`` — a
    #: number the pass rate alone hides.
    blamed_on: str = ""

    # Usage.  Every column is a sum over the loop's turns
    # (:attr:`aiflow.ai.loop.LoopResult.usage` and its records).  ``None``
    # means the harness could not say: it cannot price the model, or does not
    # report cache tokens.
    #: agent seconds of the generation turn, and of the repair turns that
    #: followed it; ``total_seconds`` is the wall clock of the whole task
    gen_seconds: float = 0.0
    repair_seconds: float = 0.0
    total_seconds: float = 0.0
    #: every turn: generation, repairs, optimization, follow-up and its repairs
    cost_usd: float | None = None
    num_turns: int = 0

    #: cost of the generation turn alone
    gen_cost_usd: float | None = None
    #: token breakdown for the generation turn
    gen_tokens_in: int = 0  # fresh (non-cached) input tokens
    gen_tokens_cache_write: int | None = None  # tokens written to prompt cache
    gen_tokens_cache_read: int | None = None  # tokens read from prompt cache
    gen_tokens_out: int = 0  # output tokens
    #: token breakdown over every turn
    total_tokens_in: int = 0
    total_tokens_cache_write: int | None = None
    total_tokens_cache_read: int | None = None
    total_tokens_out: int = 0
    #: per-repair-cycle detail: JSON list of {cycle, stage_before, stage_after,
    #: seconds, cost_usd, tokens_in, tokens_cache_write, tokens_cache_read,
    #: tokens_out, snapshot_file, error_file}
    repair_details_json: str = "[]"

    #: the follow-up edit ("now do the same for copper"), applied to a solution
    #: that already passed.  ``variant_stage`` climbs the same ladder; the edit
    #: cost is ``variant_diff_loc``, lines added plus lines removed.  This is the
    #: axis a one-shot pass rate cannot see and the one aiflow is built for.
    variant: str = ""
    variant_attempted: bool = False
    variant_ok: bool = False
    variant_stage: str = ""
    variant_error: str = ""
    #: the follow-up turn and its repairs
    variant_seconds: float = 0.0
    variant_cost_usd: float | None = None
    variant_diff_loc: int = 0
    #: what the *variant* produced, judged against its own ranges.  Separate
    #: from ``measured_json`` because they are answers to different questions —
    #: a variant that quietly returns the primary's number has not been edited.
    variant_measured_json: str = ""

    #: The workflow this row's numbers describe.  Both the optimization turn and
    #: the follow-up variant rewrite the agent's file **in place**, so this
    #: points at the snapshot taken before they did; without it the results
    #: table would link every scored task to a file that was edited afterwards.
    workflow_path: str = ""
    #: The same workflow after the follow-up edit, and after the optimization
    #: turn.  Empty when that step did not run.
    variant_path: str = ""
    optimized_path: str = ""
    agent_error: str = ""

    # ── the audit trail: where to look when a number needs explaining ───────
    #: the task's scratch directory, holding every per-attempt snapshot, the
    #: error text that provoked each repair, and the raw chat logs
    task_dir: str = ""
    #: :meth:`~aiflow_evals.condition.RunCondition.tag` of the condition that
    #: produced this row.  Stored so a resumed run can tell its own result from
    #: one left under a different condition in the same directory, and refuse to
    #: reuse the latter.
    run_tag: str = ""
    #: readable transcript of every agent turn, written by
    #: :func:`write_reasoning_digest`; empty when the run kept no chat logs
    reasoning_path: str = ""
    #: the harness's id of the session the task ran in; for the ``claude``
    #: harness, resuming it (``claude --resume``) replays what the agent saw
    session_id: str = ""
    #: when the task started, UTC ISO-8601 — orders the rows of a parallel run
    #: and lines a failure up against anything else happening at that hour
    started_utc: str = ""
    #: validation timeout actually applied.  Tasks whose physics legitimately
    #: takes longer raise it, so a reader cannot infer it from the run's
    #: settings alone — and "timed out" means nothing without it.
    exec_timeout_s: int = 0

    #: the generation turn ran out of wall clock rather than producing something
    #: wrong.  Separate column because the two are different failures: one is a
    #: statement about the framework, the other about the ceiling.
    timed_out: bool = False

    #: the model as the provider resolved it (``Turn.model_id``, e.g.
    #: ``claude-sonnet-4-5-20251022``), where ``model`` is what was asked for
    model_id: str = ""

    #: C1/C2 violation counts for the final validated workflow (-1 = not checked).
    c1_violations: int = -1
    c2_violations: int = -1

    #: Post-optimization fields — populated only when ``--optimize`` / ``run_optimize``
    #: is enabled and the task reached ``complete`` in the repair loop.
    optimize_attempted: bool = False
    optimize_ok: bool = False
    optimize_stage: str = ""
    optimize_error: str = ""
    optimize_diff_loc: int = 0
    optimize_cost_usd: float | None = None
    optimize_seconds: float = 0.0
    c1_violations_after: int = -1
    c2_violations_after: int = -1


def harness_problem(name: str) -> str:
    """Why harness *name* cannot run an agent here, or ``""`` when it can."""
    from aiflow.ai.harness import get_harness

    try:
        return get_harness(name).available()
    except KeyError as exc:
        return str(exc.args[0])


def judged(artifact: Artifact, log: list[tuple[str, ValidationResult]]) -> Artifact:
    """*artifact*, appending ``(code, verdict)`` for every file its ladder
    judges to *log*.

    The loop reports a turn's stage; the outcome also wants the per-tier
    verdicts, the graph's size and the measured values behind it, and the code
    each verdict is about, as it was when it was judged.
    """

    def validate(path: Path, stop_after: str) -> ValidationResult:
        code = Path(path).read_text(encoding="utf-8", errors="replace")
        verdict = artifact.validate(path, stop_after)
        log.append((code, verdict))
        return verdict

    return Artifact(artifact.filename, validate)


def record_loop(
    out: BenchOutcome,
    result,
    verdicts: list[tuple[str, ValidationResult]],
    task_dir: str | Path,
    max_repairs: int,
) -> BenchOutcome:
    """Fill *out* from the loop's *result*: stages, verdicts, snapshots, usage.

    *verdicts* are the ladder's ``(code, verdict)`` pairs, in the order the
    loop asked for them (:func:`judged`).  Every judged version is kept in
    *task_dir*: ``workflow_attempt_<n>.py`` and ``error_attempt_<n>.txt`` for
    the main task's turns (the optimization turn is attempt ``repairs + 1``),
    ``workflow_followup_attempt_<n>.*`` for the follow-up's.  Every usage column is a sum over turn records, so the
    row's usage is :attr:`~aiflow.ai.loop.LoopResult.usage` split by phase:
    generation, repairs, optimization, and the follow-up with its repairs.
    """
    from aiflow.ai.harness import Usage
    from aiflow.ai.loop import NO_FILE

    task_dir = Path(task_dir)
    artifact = task_dir / ARM_ARTIFACT[out.arm]
    pending = list(verdicts)
    main, follow, optimize = [], [], None
    code_of: dict[int, str] = {}
    for record in result.records:
        wrote = record.stage != NO_FILE and not record.turn.stopped
        code, verdict = pending.pop(0) if wrote else ("", None)
        pair = (record, verdict)
        if record.kind == "optimize":
            optimize = pair
        elif record.kind == "followup" or follow:
            follow.append(pair)
        else:
            main.append(pair)
        if verdict is not None:
            code_of[id(record)] = code
            stem = "followup_attempt" if follow else "attempt"
            snap = task_dir / f"workflow_{stem}_{record.cycle}.py"
            snap.write_text(code, encoding="utf-8")
            snap.with_name(f"error_{stem}_{record.cycle}.txt").write_text(
                verdict.error, encoding="utf-8"
            )

    def snapshot(record) -> Path:
        return task_dir / f"workflow_attempt_{record.cycle}.py"

    def keep(name: str, code: str) -> str:
        path = artifact.with_name(f"{artifact.stem}_{name}.py")
        path.write_text(code, encoding="utf-8")
        return str(path)

    # ── usage ──────────────────────────────────────────────────────────────
    usage = result.usage
    out.cost_usd = usage.cost_usd
    out.num_turns = usage.turns
    out.total_tokens_in = usage.tokens_in
    out.total_tokens_cache_write = usage.tokens_cache_write
    out.total_tokens_cache_read = usage.tokens_cache_read
    out.total_tokens_out = usage.tokens_out
    first, first_verdict = main[0]
    gen = first.turn.usage
    out.gen_seconds = round(gen.seconds, 1)
    out.gen_cost_usd = gen.cost_usd
    out.gen_tokens_in = gen.tokens_in
    out.gen_tokens_cache_write = gen.tokens_cache_write
    out.gen_tokens_cache_read = gen.tokens_cache_read
    out.gen_tokens_out = gen.tokens_out
    out.repair_seconds = round(sum(r.turn.usage.seconds for r, _ in main[1:]), 1)
    turns = [r.turn for r in result.records]
    out.agent_error = next((t.error for t in turns if t.error), "")
    out.timed_out = any(r.turn.timed_out for r, _ in main)
    out.model_id = next((t.model_id for t in turns if t.model_id), "")

    # ── the first attempt, and where the repairs left it ───────────────────
    out.stage_first = first.stage
    if first_verdict is not None:
        out.first_error = first_verdict.error
        out.syntax_ok_first = first_verdict.syntax_ok
        out.constructs_ok_first = first_verdict.constructs_ok
        out.executes_ok_first = first_verdict.executes_ok
        out.plausible_ok_first = first_verdict.plausible_ok
        out.roundtrip_ok_first = first_verdict.roundtrip_ok
    else:
        out.first_error = first.turn.error or f"the agent produced no {artifact.name}"
    out.repair_cycles = result.repair_cycles
    graded = next(((r, v) for r, v in reversed(main) if v is not None), None)
    out.final_stage, out.last_error = result.stage, result.error
    if result.stage == NO_FILE and graded is not None:
        # A repair turn that left the file as it was (it timed out, or gave
        # up): the row describes the last version the ladder graded.
        out.final_stage, out.last_error = graded[0].stage, graded[1].error
    out.repair_details_json = json.dumps(
        [
            {
                "cycle": record.cycle,
                "stage_before": before.stage,
                "stage_after": record.stage,
                "seconds": round(record.turn.usage.seconds, 1),
                "cost_usd": record.turn.usage.cost_usd,
                "tokens_in": record.turn.usage.tokens_in,
                "tokens_cache_write": record.turn.usage.tokens_cache_write,
                "tokens_cache_read": record.turn.usage.tokens_cache_read,
                "tokens_out": record.turn.usage.tokens_out,
                "snapshot_file": snapshot(record).name if verdict else "",
                "error_file": f"error_attempt_{record.cycle}.txt" if verdict else "",
            }
            for (before, _), (record, verdict) in zip(main, main[1:])
        ]
    )
    out.workflow_path = str(artifact)
    if out.final_stage == NO_FILE:
        last = main[-1][0].turn
        # A wall-clock timeout, or a harness that never reached the model, says
        # nothing about the framework under test.
        out.blamed_on = "harness" if (last.timed_out or last.error) else "agent"
    else:
        out.blamed_on = blame_error(out.last_error, artifact)
    out.hit_repair_cap = (
        out.final_stage not in ("complete", NO_FILE)
        and result.repair_cycles >= max_repairs
    )
    if graded is None:
        return out
    record, verdict = graded
    out.syntax_ok = verdict.syntax_ok
    out.constructs_ok = verdict.constructs_ok
    out.executes_ok = verdict.executes_ok
    out.plausible_ok = verdict.plausible_ok
    out.roundtrip_ok = verdict.roundtrip_ok
    out.n_nodes = verdict.n_nodes
    out.n_edges = verdict.n_edges
    out.measured_json = json.dumps(verdict.measured)
    out.c1_violations = verdict.c1_violations
    out.c2_violations = verdict.c2_violations
    primary = code_of[id(record)].strip() + "\n"
    out.loc = count_loc(primary)
    # Composition and node reuse are aiflow-arm questions: the scratch arm
    # has no graph, and is forbidden from importing the library at all.
    if out.arm == "aiflow":
        out.composed = out.n_nodes >= 3 and out.n_edges >= 2
        out.n_reused_nodes, out.n_new_nodes = count_node_reuse(primary)

    # ── the turns that edit the graded file in place ───────────────────────
    # The columns above describe the graded version; when a later turn edits
    # the file, the row points at a copy of that version instead.
    if optimize is None and not follow:
        return out
    out.workflow_path = keep("primary", primary)
    current = primary
    if optimize is not None:
        record, verdict = optimize
        usage = record.turn.usage
        out.optimize_attempted = True
        out.optimize_stage = record.stage
        out.optimize_ok = record.stage == "complete"
        out.optimize_error = (
            verdict.error
            if verdict
            else record.turn.error or f"the optimize turn wrote no {artifact.name}"
        )
        out.optimize_cost_usd = usage.cost_usd
        out.optimize_seconds = round(usage.seconds, 1)
        if verdict is not None:
            out.c1_violations_after = verdict.c1_violations
            out.c2_violations_after = verdict.c2_violations
            optimized = code_of[id(record)].strip() + "\n"
            out.optimize_diff_loc = count_edit(primary, optimized)
            if out.optimize_ok:
                out.optimized_path = keep("optimized", optimized)
                current = optimized
    if follow:
        out.variant_attempted = True
        usage = sum((r.turn.usage for r, _ in follow), Usage())
        out.variant_seconds = round(usage.seconds, 1)
        out.variant_cost_usd = usage.cost_usd
        verdicts_seen = [v for _, v in follow if v is not None]
        if verdicts_seen:
            out.variant_measured_json = json.dumps(verdicts_seen[-1].measured)
        if result.followup_results:
            done = result.followup_results[0]
            out.variant_stage = done.stage
            out.variant_error = done.error
            out.variant_ok = done.stage == "complete"
            out.variant_diff_loc = count_edit(current, done.code)
            out.variant_path = keep("variant", done.code)
    return out


#: Filename of the per-task completion record that makes a run resumable.
OUTCOME_NAME = "outcome.json"
#: Bumped whenever the record's meaning changes.  Records written under an
#: older schema are recomputed rather than guessed at.
OUTCOME_SCHEMA = 2


def save_outcome(task_dir, outcome: BenchOutcome) -> str | None:
    """Record a finished task so a later run can reuse it instead of paying again.

    Harness failures are deliberately **not** recorded.  A task that never
    reached the agent — no CLI, a wall-clock timeout — has not been measured,
    and writing it down would freeze one broken afternoon into every run that
    followed, at no cost and with no way to notice.  Returns the path written,
    or ``None`` when the outcome was not worth keeping.
    """
    if outcome.blamed_on == "harness":
        return None
    path = Path(task_dir) / OUTCOME_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"schema": OUTCOME_SCHEMA, "outcome": asdict(outcome)},
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return str(path)


def load_outcome(
    task_dir,
    *,
    task: str | None = None,
    arm: str | None = None,
    run_tag: str | None = None,
) -> BenchOutcome | None:
    """Read back a recorded result, or ``None`` if there is nothing safe to reuse.

    Every mismatch — missing file, unreadable JSON, older schema, a different
    task or arm or configuration — returns ``None`` rather than raising.  The
    cost of being wrong here is asymmetric: a needless rerun costs one agent
    turn, while reusing a foreign record puts a number in the results table
    that no run ever produced.
    """
    path = Path(task_dir) / OUTCOME_NAME
    try:
        blob = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(blob, dict) or blob.get("schema") != OUTCOME_SCHEMA:
        return None
    stored = blob.get("outcome")
    if not isinstance(stored, dict):
        return None
    # An exact field match, not a subset: a record written before a measured
    # field existed would otherwise contribute a silently defaulted column to
    # the statistics, which is indistinguishable from having measured a zero.
    if set(stored) != {f.name for f in fields(BenchOutcome)}:
        return None
    for key, want in (("task", task), ("arm", arm), ("run_tag", run_tag)):
        if want is not None and stored.get(key) != want:
            return None
    try:
        return BenchOutcome(**stored)
    except TypeError:
        return None


def slugify(text: str, max_len: int = 40) -> str:
    """Filesystem-safe stub of a task prompt, for naming scratch directories."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "task"


def task_hash(task: str, n: int = 6) -> str:
    """Short digest of a task prompt, insensitive to surrounding whitespace."""
    return hashlib.sha256(" ".join(task.split()).encode()).hexdigest()[:n]


def task_dirname(task: str, max_len: int = 40) -> str:
    """Directory name for one task: a readable slug plus a disambiguating hash.

    :func:`slugify` truncates at *max_len*, and the suite's prompts are long
    enough that most of them reach that ceiling.  Two tasks opening with the
    same forty characters would share a directory, and the second would be
    graded on the ``workflow.py`` the first one left behind — a silent wrong
    number rather than an error.  The hash is taken from the whole prompt.
    """
    return f"{slugify(task, max_len)}_{task_hash(task)}"


# --------------------------------------------------------------------------- #
#  Aggregation                                                                 #
# --------------------------------------------------------------------------- #

#: Per-task token columns summed by :func:`summarize`, in billing order.  They
#: are kept apart rather than pre-summed because the three input kinds are
#: priced differently and a cache read is roughly a tenth of a fresh token.
TOKEN_COLUMNS = (
    "total_tokens_in",
    "total_tokens_cache_write",
    "total_tokens_cache_read",
    "total_tokens_out",
)


#: The repair budget assumed when nobody says what it was.
DEFAULT_MAX_REPAIRS = 3


def resolve_max_repairs(max_repairs, df=None) -> int:
    """Return a usable repair budget, filling in a missing one from the data.

    The budget normally arrives from the settings node that drove the run, but
    it can go missing — a cleared field on the canvas, or a cached group run
    restored from a store written before the budget was persisted.  Losing the
    label is no reason to refuse to report numbers that are all present, so
    fall back to the deepest repair cycle the frame actually contains and only
    then to :data:`DEFAULT_MAX_REPAIRS`.
    """
    if max_repairs is not None:
        try:
            return int(max_repairs)
        except (TypeError, ValueError):
            pass
    try:
        observed = int(df["repair_cycles"].dropna().max())
    except (TypeError, ValueError, KeyError, AttributeError):
        return DEFAULT_MAX_REPAIRS
    return max(observed, DEFAULT_MAX_REPAIRS)


def _known_sum(column):
    """The sum of *column*'s known values, or NaN when none is known."""
    import pandas as pd

    return pd.to_numeric(column, errors="coerce").sum(min_count=1)


def _or_zero(value) -> float:
    return 0 if value is None or value != value else value


def summarize(df, max_repairs: int = 3):
    """Aggregate a per-task results frame into benchmark statistics.

    Returns a tidy DataFrame with one row per group and the metrics the paper
    reports: pass rate at each tier of the ladder, first-attempt vs. final, and
    the success-vs-repair-cycles curve.  Groups are ``overall``, one per tier,
    and — when the frame holds both arms — one per arm (``arm=aiflow``,
    ``arm=scratch``) plus one per ``arm×tier``, which is what the aiflow-vs-
    scratch comparison is read off.
    """
    import pandas as pd

    if len(df) == 0:
        return pd.DataFrame()

    max_repairs = resolve_max_repairs(max_repairs, df)

    tiers = sorted(df["tier"].dropna().unique()) if "tier" in df.columns else []
    arms = sorted(df["arm"].dropna().unique()) if "arm" in df.columns else []

    groups: list[tuple[str, Any]] = [("overall", df)]
    groups += [(str(t), df[df["tier"] == t]) for t in tiers]
    if len(arms) > 1:
        groups += [(f"arm={a}", df[df["arm"] == a]) for a in arms]
        groups += [
            (f"{a}/{t}", df[(df["arm"] == a) & (df["tier"] == t)])
            for t in tiers
            for a in arms
        ]
    # A sweep over several models must not pool them into one pass rate; each
    # gets its own row, split by arm when both ran.
    models = sorted(df["model"].dropna().unique()) if "model" in df.columns else []
    if len(models) > 1:
        groups += [(f"model={m}", df[df["model"] == m]) for m in models]
        if len(arms) > 1:
            groups += [
                (f"model={m}/arm={a}", df[(df["model"] == m) & (df["arm"] == a)])
                for m in models
                for a in arms
            ]

    rows = []
    for name, sub in groups:
        n = len(sub)
        if n == 0:
            continue
        row: dict[str, Any] = {"group": name, "n_tasks": n}
        if "arm" in sub.columns:
            row["arm"] = sub["arm"].iloc[0] if sub["arm"].nunique() == 1 else "both"

        # The plausibility tier only means something for range-checked tasks;
        # everything else auto-passes it and would inflate the rate.
        scored = (
            sub[sub["scored"] == True]  # noqa: E712 (pandas mask)
            if "scored" in sub.columns
            else sub.iloc[0:0]
        )
        row["n_scored"] = len(scored)

        for stage in STAGES:
            first_col, final_col = f"{stage}_ok_first", f"{stage}_ok"
            base = scored if stage == "plausible" else sub
            if len(base) == 0:
                continue
            if first_col in base:
                row[f"{stage}_first_pct"] = round(100.0 * base[first_col].mean(), 1)
            if final_col in base:
                row[f"{stage}_final_pct"] = round(100.0 * base[final_col].mean(), 1)

        # success-vs-repair-cycles curve: P(executes | at most k repairs)
        if {"executes_ok", "repair_cycles"} <= set(sub.columns):
            for k in range(max_repairs + 1):
                ok = (sub["executes_ok"]) & (sub["repair_cycles"] <= k)
                row[f"executes_le_{k}_repairs_pct"] = round(100.0 * ok.mean(), 1)

        if "repair_cycles" in sub:
            solved = sub[sub.get("executes_ok", False) == True]  # noqa: E712
            row["mean_repairs_when_solved"] = (
                round(float(solved["repair_cycles"].mean()), 2)
                if len(solved)
                else float("nan")
            )
            row["median_repairs_when_solved"] = (
                float(solved["repair_cycles"].median()) if len(solved) else float("nan")
            )
            row["max_repairs_used"] = int(sub["repair_cycles"].max())
        if "hit_repair_cap" in sub:
            row["hit_repair_cap"] = int(sub["hit_repair_cap"].sum())

        if {"n_reused_nodes", "n_new_nodes"} <= set(sub.columns):
            reused, new = (
                float(sub["n_reused_nodes"].sum()),
                float(sub["n_new_nodes"].sum()),
            )
            total = reused + new
            row["node_reuse_pct"] = (
                round(100.0 * reused / total, 1) if total else float("nan")
            )
        if "loc" in sub:
            row["mean_loc"] = round(float(sub["loc"].mean()), 1)
        if "composed" in sub:
            row["composed_pct"] = round(100.0 * float(sub["composed"].mean()), 1)
        if "timed_out" in sub:
            row["timed_out"] = int(sub["timed_out"].sum())
        # Failures the framework is not answerable for.  Reported next to the
        # pass rate because a pass rate that silently absorbs them is misleading
        # in whichever direction the broken node happened to fall.
        if "blamed_on" in sub:
            for who in ("library", "agent", "harness"):
                row[f"blamed_{who}"] = int((sub["blamed_on"] == who).sum())

        # The follow-up edit is only meaningful over the tasks that got one, and
        # a mean edit size taken over tasks that never reached it would silently
        # reward failing early.
        if "variant_attempted" in sub:
            tried = sub[sub["variant_attempted"] == True]  # noqa: E712
            row["n_variants"] = len(tried)
            if len(tried):
                row["variant_ok_pct"] = round(100.0 * tried["variant_ok"].mean(), 1)
                if "variant_diff_loc" in tried:
                    row["mean_variant_diff_loc"] = round(
                        float(tried["variant_diff_loc"].mean()), 1
                    )
                if "variant_seconds" in tried:
                    row["mean_variant_seconds"] = round(
                        float(tried["variant_seconds"].mean()), 1
                    )

        # A cost or token count no turn reported (a harness that cannot price
        # the model) stays unknown rather than adding up to a zero.
        for col, label in (
            ("total_seconds", "total_seconds"),
            ("cost_usd", "cost_usd"),
        ):
            if col in sub:
                row[label] = round(float(_known_sum(sub[col])), 2)
        if "total_seconds" in sub:
            row["mean_seconds_per_task"] = round(float(sub["total_seconds"].mean()), 1)

        # Token budget.  Cost alone cannot be compared across models or across
        # months — tokens are what the harness actually consumed, and the cache
        # split says how much of the input was paid for at full price.
        present = [c for c in TOKEN_COLUMNS if c in sub.columns]
        for col in present:
            total = _known_sum(sub[col])
            row[col] = int(total) if total == total else float("nan")
        known = [row[c] for c in present if row[c] == row[c]]
        if known:
            billed = sum(known)
            row["tokens_total"] = billed
            row["mean_tokens_per_task"] = int(round(billed / n))
            read = _or_zero(row.get("total_tokens_cache_read"))
            fresh = _or_zero(row.get("total_tokens_in")) + _or_zero(
                row.get("total_tokens_cache_write")
            )
            row["cache_read_pct"] = (
                round(100.0 * read / (read + fresh), 1)
                if read + fresh
                else float("nan")
            )
        if "num_turns" in sub:
            row["mean_turns"] = round(float(sub["num_turns"].mean()), 1)

        # What a usable answer cost, as opposed to what the attempt cost.  An
        # arm that is cheap per task and solves nothing is not the cheap arm.
        if "cost_usd" in sub and "final_stage" in sub:
            solved = int((sub["final_stage"] == "complete").sum())
            row["n_complete"] = solved
            row["cost_per_solved_task"] = (
                round(float(_known_sum(sub["cost_usd"])) / solved, 3)
                if solved
                else float("nan")
            )

        rows.append(row)

    return pd.DataFrame(rows)


def find_freeze_manifest(df) -> Path | None:
    """The ``freeze_manifest.json`` covering the rows of *df*, if there is one.

    Every task directory holds the manifest of the condition it ran under; a
    directory above it is searched too.  Returns ``None`` when no manifest
    exists, which is itself worth reporting — results nobody can reproduce are
    results with an asterisk.
    """
    if df is None or "task_dir" not in getattr(df, "columns", ()):
        return None
    for value in df["task_dir"]:
        text = str(value or "").strip()
        if not text or text.lower() in ("nan", "none"):
            continue
        for directory in (Path(text), *Path(text).parents):
            candidate = directory / MANIFEST_NAME
            if candidate.is_file():
                return candidate
    return None


#: The record of the condition a task ran under, in its task directory.
MANIFEST_NAME = "freeze_manifest.json"


def format_provenance(df) -> list[str]:
    """Report what the run was made with, or say that the record is missing.

    Every number above is conditional on the harness, the model, the library
    and the prompts that produced it.  The freeze manifest records all of them
    (it is the run's :class:`~aiflow_evals.condition.RunCondition`); this puts
    it where the numbers are, so a reader never has to take the pass rate on
    trust.  Digests are shortened; the full record is linked.
    """
    manifest_path = find_freeze_manifest(df)
    if manifest_path is None:
        return [
            "",
            "Provenance:",
            "  no freeze_manifest.json next to these results — the harness, "
            "prompt digests",
            "  and settings this run used are not recorded, so it cannot be "
            "reproduced.",
        ]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ["", "Provenance:", f"  {manifest_path.name} is unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return ["", "Provenance:", f"  {manifest_path.name} is not a record"]

    def short(value) -> str:
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            return value[:12]
        if isinstance(value, dict):
            return ", ".join(f"{k}: {short(v)}" for k, v in sorted(value.items()))
        if isinstance(value, list):
            return " ".join(short(v) for v in value)
        return str(value)

    lines = ["", "Provenance:"]
    for key, value in manifest.items():
        lines.append(f"  {key:<40} {short(value)}")
    if "model_id" in df.columns:
        resolved = sorted({str(m) for m in df["model_id"].dropna() if str(m).strip()})
        if resolved:
            lines.append(f"  {'model as resolved':<40} {', '.join(resolved)}")
    lines.append(f"  {'full record':<40} {manifest_path}")
    return lines


def format_summary(stats, df=None) -> str:
    """Render :func:`summarize` output (and a few headline numbers) as text."""
    if stats is None or len(stats) == 0:
        return "no results"

    overall = stats[stats["group"] == "overall"].iloc[0]
    lines = [
        "=" * 78,
        "Agentic aiflow workflow generation — benchmark summary",
        "=" * 78,
        f"tasks: {int(overall['n_tasks'])}"
        + (
            f"   models: {', '.join(sorted(set(df['model'])))}"
            if df is not None and "model" in df
            else ""
        ),
        "",
        "Pass rate by ladder tier (first attempt → after repair):",
    ]
    for stage in STAGES:
        f_col, l_col = f"{stage}_first_pct", f"{stage}_final_pct"
        if f_col in overall and l_col in overall:
            suffix = ""
            if stage == "plausible" and "n_scored" in overall:
                suffix = f"   (over {int(overall['n_scored'])} scored task(s))"
            lines.append(
                f"  {stage:<11} {overall[f_col]:5.1f}%  →  {overall[l_col]:5.1f}%{suffix}"
            )
        else:
            # Keep the tier visible even when nothing measured it, so a reader
            # never mistakes an absent row for a silent 100 %.
            lines.append(f"  {stage:<11}     —  →      —   (not measured)")

    curve = [c for c in stats.columns if c.startswith("executes_le_")]
    if curve:
        lines += ["", "Execution success vs. repair budget:"]
        for c in sorted(curve, key=lambda s: int(s.split("_")[2])):
            k = int(c.split("_")[2])
            lines.append(f"  <= {k} repair(s):  {overall[c]:5.1f}%")

    extras = [
        ("mean_repairs_when_solved", "mean repair cycles (solved tasks)", "{:.2f}"),
        ("hit_repair_cap", "tasks that exhausted the repair budget", "{:.0f}"),
        ("node_reuse_pct", "aiflow_nodes reuse share", "{:.1f}%"),
        ("composed_pct", "workflows that are real graphs (>=3 nodes)", "{:.1f}%"),
        ("variant_ok_pct", "follow-up edits that still validated", "{:.1f}%"),
        ("mean_variant_diff_loc", "mean lines changed by the follow-up", "{:.1f}"),
        ("timed_out", "generations that ran out of wall clock", "{:.0f}"),
        ("blamed_library", "failures caused by a library node", "{:.0f}"),
        ("mean_seconds_per_task", "mean wall-clock per task", "{:.1f} s"),
        ("total_seconds", "total wall-clock", "{:.1f} s"),
        ("mean_turns", "mean agent turns per task", "{:.1f}"),
        ("tokens_total", "tokens used (all turns)", "{:,.0f}"),
        ("mean_tokens_per_task", "mean tokens per task", "{:,.0f}"),
        ("total_tokens_in", "  of which fresh input", "{:,.0f}"),
        ("total_tokens_cache_write", "  of which cache writes", "{:,.0f}"),
        ("total_tokens_cache_read", "  of which cache reads", "{:,.0f}"),
        ("total_tokens_out", "  of which output", "{:,.0f}"),
        ("cache_read_pct", "input served from cache", "{:.1f}%"),
        ("cost_usd", "total cost", "${:.2f}"),
        ("cost_per_solved_task", "cost per completed task", "${:.3f}"),
    ]
    lines += ["", "Aggregate:"]
    for key, label, fmt in extras:
        if key in overall and overall[key] == overall[key]:  # not NaN
            lines.append(f"  {label:<40} {fmt.format(overall[key])}")

    # Per-arm repair curve (first-attempt → after each repair)
    if df is not None and {"arm", "executes_ok", "repair_cycles"} <= set(df.columns):
        from aiflow_evals.bench_stats import repair_curve

        arm_vals = sorted(df["arm"].dropna().unique())
        if len(arm_vals) > 1:
            lines += ["", "Cumulative completion vs. repair budget by arm:"]
            for a in arm_vals:
                curve_df = repair_curve(df, arm=a)
                if len(curve_df):
                    cells = "  ".join(
                        f"k≤{int(r.k)}: {r.rate:.0%}" for _, r in curve_df.iterrows()
                    )
                    lines.append(f"  {a:<8} {cells}")

    # Failure-stage distribution by arm
    if df is not None and {"arm", "final_stage"} <= set(df.columns):
        arm_vals = sorted(df["arm"].dropna().unique())
        if len(arm_vals) > 1:
            lines += ["", "Failure stage distribution by arm:"]
            for a in arm_vals:
                counts = df[df["arm"] == a]["final_stage"].value_counts().to_dict()
                summary_parts = [f"{stage}: {n}" for stage, n in sorted(counts.items())]
                lines.append(f"  {a:<8} {', '.join(summary_parts)}")

    arm_rows = stats[stats["group"].str.startswith("arm=")]
    if len(arm_rows):
        lines += [
            "",
            "aiflow vs. from scratch (same tasks, same model, same budget):",
            "",
        ]
        metrics = [
            ("n_tasks", "tasks", "{:.0f}"),
            ("executes_final_pct", "executes", "{:.1f}%"),
            ("plausible_final_pct", "plausible", "{:.1f}%"),
            ("roundtrip_final_pct", "roundtrip", "{:.1f}%"),
            ("mean_repairs_when_solved", "mean repairs", "{:.2f}"),
            ("mean_loc", "mean LOC", "{:.0f}"),
            ("composed_pct", "composed", "{:.1f}%"),
            ("n_variants", "variants tried", "{:.0f}"),
            ("variant_ok_pct", "variant ok", "{:.1f}%"),
            ("mean_variant_diff_loc", "lines to edit", "{:.1f}"),
            ("mean_variant_seconds", "variant s", "{:.0f}"),
            ("timed_out", "timed out", "{:.0f}"),
            ("blamed_library", "library's fault", "{:.0f}"),
            ("mean_seconds_per_task", "mean s/task", "{:.0f}"),
            ("mean_turns", "mean turns", "{:.1f}"),
            ("mean_tokens_per_task", "tokens/task", "{:,.0f}"),
            ("tokens_total", "tokens", "{:,.0f}"),
            ("cache_read_pct", "from cache", "{:.0f}%"),
            ("cost_usd", "cost", "${:.2f}"),
            ("cost_per_solved_task", "$/solved", "${:.3f}"),
        ]
        names = [str(g).split("=", 1)[1] for g in arm_rows["group"]]
        lines.append("  " + " " * 16 + "".join(f"{nm:>12}" for nm in names))
        for key, label, fmt in metrics:
            if key not in arm_rows.columns:
                continue
            cells = []
            for value in arm_rows[key]:
                cells.append(
                    f"{fmt.format(value):>12}" if value == value else f"{'—':>12}"
                )
            lines.append(f"  {label:<16}" + "".join(cells))

    model_rows = stats[stats["group"].str.startswith("model=")]
    if len(model_rows):
        lines += ["", "Per model:"]
        cols = [
            "group",
            "n_tasks",
            "executes_first_pct",
            "executes_final_pct",
            "plausible_final_pct",
            "mean_repairs_when_solved",
            "cost_usd",
        ]
        cols = [c for c in cols if c in model_rows.columns]
        lines.append(model_rows[cols].to_string(index=False))

    per_tier = stats[~stats["group"].str.startswith(("overall", "arm=", "model="))]
    if len(per_tier):
        lines += ["", "Per tier:"]
        cols = [
            "group",
            "n_tasks",
            "n_scored",
            "syntax_final_pct",
            "constructs_final_pct",
            "executes_final_pct",
            "plausible_final_pct",
            "roundtrip_final_pct",
            "mean_repairs_when_solved",
        ]
        cols = [c for c in cols if c in per_tier.columns]
        lines.append(per_tier[cols].to_string(index=False))

    if df is not None:
        lines += format_provenance(df)

    lines.append("=" * 78)
    return "\n".join(lines)


#: Per-task columns :func:`task_table` keeps, in reading order: what the task
#: was, how far it got, what it cost, and where the evidence is.  Anything not
#: in the frame is skipped, so an older ``results.csv`` still renders.
TASK_TABLE_COLUMNS = (
    "task",
    "arm",
    "tier",
    "stage_first",
    "final_stage",
    "repair_cycles",
    "blamed_on",
    "timed_out",
    "num_turns",
    "tokens_total",
    "cost_usd",
    "total_seconds",
    "workflow_path",
    "variant_path",
    "reasoning_path",
    "session_id",
    "task_dir",
)

#: Prefix for the columns :func:`expand_measured` adds.  Namespaced so a
#: quantity called ``cost`` or ``loc`` cannot collide with a harness column.
MEASURED_PREFIX = "measured_"
VARIANT_MEASURED_PREFIX = "variant_measured_"


def expand_measured(df):
    """Turn the ``measured_json`` blobs into one column per physical quantity.

    The ladder records *that* a workflow produced a plausible number; this is
    what records *which* number — the diffusion barrier, the lattice constant,
    the formation energy.  Without it the result exists only inside a JSON
    string, which is to say it cannot be plotted, correlated or compared across
    models without re-parsing every row by hand.

    Keys differ per task, so the frame is sparse by construction: a column is
    ``NaN`` for every task that does not measure that quantity.  That is the
    honest shape — the alternative is one column of dicts, which no groupby can
    touch.  Non-numeric values are kept as they are rather than coerced, so a
    string verdict survives instead of silently becoming ``NaN``.
    """
    import pandas as pd

    if df is None or not len(df):
        return df

    out = df
    for source, prefix in (
        ("measured_json", MEASURED_PREFIX),
        ("variant_measured_json", VARIANT_MEASURED_PREFIX),
    ):
        if source not in out.columns:
            continue
        rows = [_measured_mapping(value) for value in out[source]]
        names = sorted({k for row in rows for k in row})
        if not names:
            continue
        if out is df:
            out = df.copy()
        for name in names:
            column = f"{prefix}{name}"
            # A task whose own column already exists must not be clobbered by
            # the expansion — the recorded measurement wins over a re-derived one.
            if column in out.columns:
                continue
            out[column] = pd.Series(
                [row.get(name) for row in rows], index=out.index, dtype="object"
            ).infer_objects()
    return out


def _measured_mapping(value) -> dict:
    """``measured_json`` as a flat ``{name: value}`` dict, whatever shape it is in.

    Rows come from JSON on disk, from a dataclass in memory, or from a CSV that
    turned a missing value into ``nan`` — and a malformed one must cost its own
    row's columns, never the whole table.
    """
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    text = str(value or "").strip()
    if not text or text in ("nan", "{}", "null"):
        return {}
    try:
        loaded = json.loads(text)
    except ValueError:
        return {}
    return {str(k): v for k, v in loaded.items()} if isinstance(loaded, dict) else {}


def task_table(df):
    """One row per task, trimmed to what a critical reader clicks through.

    The aggregate :func:`summarize` answers "how well did it do"; this answers
    "show me".  It keeps the identity of the task, how far up the ladder it got,
    what that cost in turns, tokens and dollars, and the three paths that make a
    number checkable: the artifact the agent wrote, the rendered transcript of
    its reasoning, and the scratch directory holding every intermediate attempt
    with the error that provoked the next one.

    ``workflow_path``, ``variant_path`` and ``reasoning_path`` are what the GUI
    turns into clickable links (``LINK_COLUMNS`` in
    ``aiflow.gui.gui_utilities``), so the column names matter: renaming them
    silently disables the links.  ``workflow_path`` is the version the ladder
    scored and ``variant_path`` the version after the follow-up edit — they are
    different files, and before they were split the table linked only the
    second one.

    The physical results come last, one column per quantity, so the number a
    task actually produced sits beside the verdict on it.
    """
    import pandas as pd

    if df is None or len(df) == 0:
        return pd.DataFrame(columns=list(TASK_TABLE_COLUMNS))

    out = expand_measured(df.copy())
    present = [c for c in TOKEN_COLUMNS if c in out.columns]
    if present:
        out["tokens_total"] = out[present].fillna(0).sum(axis=1).astype(int)
    measured = sorted(
        c for c in out.columns if c.startswith(MEASURED_PREFIX) and c != "measured_json"
    )
    columns = [c for c in TASK_TABLE_COLUMNS if c in out.columns] + measured
    return out[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Command line                                                                #
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--validate", metavar="FILE", help="internal: run tiers 2-5 on FILE"
    )
    parser.add_argument(
        "--out", metavar="JSON", help="internal: where to write the verdict"
    )
    parser.add_argument(
        "--arm",
        default="aiflow",
        choices=list(ARMS),
        help="internal: which ladder to apply to --validate FILE",
    )
    parser.add_argument(
        "--expect",
        metavar="JSON",
        default="",
        help="internal: {name: [lo, hi]} acceptance ranges for the plausible tier",
    )
    parser.add_argument(
        "--stop-after",
        default="roundtrip",
        choices=list(STAGES),
        help="internal: highest tier to check on --validate FILE",
    )
    parser.add_argument(
        "--run",
        "--smoke",
        dest="smoke",
        action="store_true",
        help="live end-to-end run",
    )
    parser.add_argument(
        "--arms", default="aiflow", choices=[*ARMS, "both"], help="which arm(s) to run"
    )
    parser.add_argument("--tier", default="generic", choices=[*TASK_SUITE, "all"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--harness",
        default=DEFAULT_HARNESS,
        help=f"the agent harness, by entry-point name (default: {DEFAULT_HARNESS})",
    )
    parser.add_argument(
        "--model", default="sonnet", help="any model the harness accepts"
    )
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--exec-timeout", type=int, default=300)
    parser.add_argument(
        "--agent-timeout",
        type=int,
        default=AGENT_TIMEOUT_S,
        help="wall-clock seconds per agent turn",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=AGENT_BUDGET_USD,
        help="spend cap per agent turn",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="where runs go (default: bench_runs under aiflow's AI storage)",
    )
    parser.add_argument(
        "--no-variant",
        action="store_true",
        help="skip the follow-up-edit turn on solved tasks",
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="skip saving per-turn chat logs (chat_<kind>_<n>.jsonl)",
    )
    parser.add_argument(
        "--allow-reference-workflows",
        action="store_true",
        help="let the agent read the live library and aiflow_nodes' workflows/",
    )
    parser.add_argument(
        "--effort",
        default=None,
        choices=["low", "medium", "high", "max"],
        help="reasoning effort for the harness (default: the harness's own)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        metavar="N",
        help="number of independent repetitions per cell (default: 1); "
        "each rep is saved to <workdir>/<config>/rep_NNN/ and "
        "results are aggregated across all reps at the end; "
        "raising it later only pays for the new repetitions",
    )
    parser.add_argument(
        "--rep-index",
        type=int,
        default=None,
        metavar="N",
        help="run only repetition N into <workdir>/<config>/rep_NNN; "
        "this is how a Slurm array fans repetitions out, one "
        "array task per repetition, all sharing one config "
        "directory so --aggregate can find them afterwards",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="re-run every task even if its directory already holds a "
        "finished result; by default a completed task is reused "
        "and costs nothing, so growing --repeats only pays for "
        "the new repetitions",
    )
    parser.add_argument(
        "--aggregate",
        metavar="DIR",
        help="post-hoc: load rep_*/results.csv under DIR and write "
        "stats_per_cell.csv; does not run any tasks",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="after a task reaches complete, run one LLM turn applying "
        "workflow_optimization_guide.md, then re-validate "
        "(aiflow arm only; scratch arm is skipped)",
    )
    args = parser.parse_args(argv)

    if args.validate:
        try:
            expect = json.loads(args.expect) if args.expect else {}
            child = (
                _validate_child_scratch if args.arm == "scratch" else _validate_child
            )
            verdict = child(Path(args.validate), expect, args.stop_after)
        except BaseException:
            verdict = failed_verdict(_short_traceback())
        write_verdict(verdict, args.out)
        return 0

    if args.aggregate:
        from aiflow_evals.bench_stats import aggregate_repeats

        agg_dir = Path(args.aggregate).resolve()
        print(f"aggregating repetitions under {agg_dir} …")
        stats = aggregate_repeats(agg_dir)
        out_path = agg_dir / "stats_per_cell.csv"
        print(f"wrote {len(stats)} cell(s) to {out_path}")
        print(stats.to_string())
        return 0

    if args.smoke:
        import pandas as pd

        # Drive the same WorkflowAgent node the GUI workflow uses, so the
        # generate/validate/repair loop has exactly one implementation.
        from aiflow_evals.condition import build_condition, library_for
        from aiflow_evals.nodes import WorkflowAgent

        problem = harness_problem(args.harness)
        if problem:
            print(f"the `{args.harness}` harness cannot run here: {problem}")
            return 1
        tasks = get_tasks(args.tier, args.limit)
        arms = list(ARMS) if args.arms == "both" else [args.arms]
        base = Path(args.workdir).resolve() if args.workdir else default_workdir()
        lib_dir = str(library_for(args.allow_reference_workflows, base))
        n_reps = max(1, args.repeats)
        # A directory per condition under the work dir, so runs that differ in
        # model or repair budget keep their own results instead of landing on
        # top of each other.  ``--aggregate`` is pointed at one of these.
        condition = build_condition(
            harness=args.harness,
            model=args.model,
            effort=args.effort,
            lib_dir=lib_dir,
            max_repairs=args.max_repairs,
            exec_timeout_s=args.exec_timeout,
            agent_timeout_s=args.agent_timeout,
            budget_usd=args.budget_usd,
            run_variant=not args.no_variant,
            run_optimize=args.optimize,
        )
        root = base / condition.tag()
        root.mkdir(parents=True, exist_ok=True)
        condition.write_manifest(root)
        print(
            f"running {len(tasks)} task(s) × {len(arms)} arm(s) × {n_reps} rep(s) "
            f"with {args.harness}/{args.model} into {root}\n"
            f"node library visible to the agent: {lib_dir}\n"
        )

        DISPLAY_COLS = [
            "arm",
            "tier",
            "stage_first",
            "final_stage",
            "repair_cycles",
            "n_nodes",
            "n_edges",
            "composed",
            "n_reused_nodes",
            "n_new_nodes",
            "loc",
            "blamed_on",
            "timed_out",
            "variant_ok",
            "variant_diff_loc",
            "measured_json",
            "total_seconds",
            "num_turns",
            "cost_usd",
            "model_id",
        ]

        # --rep-index claims one repetition rather than running a range, which
        # is how a Slurm array fans out: every task writes its own rep_NNN under
        # the one shared config directory.  Without it each array task would
        # write rep_001 of its own private directory -- and, with resume on,
        # tasks 2..N would reuse task 1's results and report five repetitions
        # that are one repetition copied five times.
        rep_indices = (
            [int(args.rep_index)] if args.rep_index else list(range(1, n_reps + 1))
        )
        for rep in rep_indices:
            # Always ``rep_NNN``, even for a single repetition: a first run with
            # --repeats 1 that wrote straight into the root could not be
            # extended by a later --repeats 5, which would look for rep_001 and
            # find nothing, and pay for all five.
            rep_dir = root / f"rep_{rep:03d}"
            rep_label = (
                f"rep {rep}"
                if args.rep_index
                else (f"rep {rep}/{n_reps}" if n_reps > 1 else "run")
            )

            print(f"\n{'=' * 70}")
            print(f"  {rep_label.upper()}  →  {rep_dir}")
            print(f"{'=' * 70}\n")

            outcomes = []
            for arm in arms:
                for task in tasks:
                    agent = WorkflowAgent(
                        task=task,
                        arm=arm,
                        lib_dir=lib_dir,
                        harness=args.harness,
                        model=args.model,
                        max_repairs=args.max_repairs,
                        workdir=str(rep_dir),
                        exec_timeout_s=args.exec_timeout,
                        max_budget_usd=args.budget_usd,
                        agent_timeout_s=args.agent_timeout,
                        run_variant=not args.no_variant,
                        run_optimize=args.optimize,
                        verbose=True,
                        effort=args.effort or "",
                        save_chat=not args.no_chat,
                        resume=not args.no_resume,
                    )
                    agent.run()
                    outcomes.append(agent.outputs.result.value)

            df = pd.DataFrame([asdict(o) for o in outcomes])
            print()
            print(df[[c for c in DISPLAY_COLS if c in df.columns]].to_string())
            print()
            print(format_summary(summarize(df, args.max_repairs), df))
            df.to_csv(rep_dir / "results.csv", index=False)
            print(f"\nper-task results written to {rep_dir / 'results.csv'}")

        if args.rep_index:
            print(
                f"\nrepetition {args.rep_index} written to {rep_dir}\n"
                f"aggregate the array with:\n"
                f"  python -m aiflow_evals.workflow_bench --aggregate {root}"
            )
        elif n_reps > 1:
            from aiflow_evals.bench_stats import aggregate_repeats

            print(f"\n{'=' * 70}")
            print(f"  AGGREGATING {n_reps} REPETITIONS")
            print(f"{'=' * 70}\n")
            stats = aggregate_repeats(root)
            print(f"wrote {len(stats)} cell(s) to {root / 'stats_per_cell.csv'}")
            print(stats.to_string())

        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
