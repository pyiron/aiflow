"""
workflow_bench
──────────────
Benchmark harness for *agentic generation of aiflow workflows*, with a
from-scratch control arm.

Given a plain-English task, a headless **Claude Code** session (``claude -p``)
writes one solution file.  The harness — not the agent — then validates that
file through a five-tier ladder and, on failure, hands the error back to the
same Claude Code session (``--resume``) for repair.  Because the generating
agent has no ``Bash`` tool it cannot silently self-verify, so every repair is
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

Both arms get the same model, tools, wall clock (:data:`AGENT_TIMEOUT_S`) and
spend cap (:data:`AGENT_BUDGET_USD`).  What the aiflow arm gets on top is
``NODE_INDEX.md``, a generated catalogue of the node library
(:func:`build_node_index`) seeded into its working directory: the arm is meant
to be tested on composing a library, not on grepping 73 MB of it.

This module holds everything benchmark-specific that can be tested without an
LLM.  What it shares with the GUI assistant — driving ``claude -p``, the
validation ladder, the node index — lives in :mod:`aiflow.ai` and is
re-exported here.  The GUI-loadable workflow that wires it into aiflow nodes
lives in ``evals/workflows/workflow_agent_benchmark.py``.

Command line
------------
    python -m aiflow_evals.workflow_bench --validate FILE --out VERDICT.json
    python -m aiflow_evals.workflow_bench --run --tier generic --limit 2
    python -m aiflow_evals.workflow_bench --run --tier atomistic_hard --arms both
"""

from __future__ import annotations

import ast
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

from aiflow.ai.claude_cli import (  # noqa: F401  (re-exported for the harness)
    AGENT_BUDGET_USD,
    AGENT_TIMEOUT_S,
    AGENT_TOOLS,
    CLAUDE_BIN_ENV,
    CLAUDE_BIN_GLOBS,
    ISOLATION_ARGS,
    ClaudeRun,
    _claude_version,
    _clip,
    _tool_line,
    agent_env,
    claude_bin,
    describe_stream_event,
    discover_claude_bin,
    progress_listener,
)
from aiflow.ai.claude_cli import run_claude_code as _run_claude_code
from aiflow.ai.node_library import (  # noqa: F401  (re-exported for the harness)
    DEFAULT_EXCLUDE,
    NODE_DECORATORS,
    NODE_INDEX_NAME,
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
from aiflow.ai.workflow_assistant import GUIDES_DIR as AIFLOW_GUIDES_DIR
from aiflow.ai.workflow_assistant import WORKFLOW_GUIDE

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
#: with the stack :data:`SCRATCH_GEN_PROMPT` names — a package the prompt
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

    :data:`SCRATCH_PACKAGES` is the same list :data:`SCRATCH_GEN_PROMPT` names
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

GEN_PROMPT = """\
You are writing an **aiflow** workflow.

TASK
----
{task}

MANDATORY FIRST STEPS
---------------------
1. Read `./{index}` — the complete catalogue of the node library, one line per
   node with its input and output ports. Pick the nodes your task needs from it.
2. Read `{guide}` in full. It is the authoritative reference for aiflow's API;
   do not guess from general Python knowledge.
3. Read `{node_guide}` — how this node library is laid out and how to reuse
   its nodes.

REUSE EXISTING NODES
--------------------
The node library lives at `{nodes}` (importable as `aiflow_nodes`). Read a
node's source only once the index tells you that node exists and you intend to
use it — do not Grep the tree blind, it is large and you have limited time.
Only write a new `@as_function_node` when the index confirms nothing equivalent
exists.

What the library already gives you, so you never hand-roll it:
- interatomic-potential engines in `aiflow_nodes.atomistic.engine` — `EMT`,
  `GRACE` (a universal machine-learning potential, no download needed), and the
  LAMMPS nodes in `...engine.lammps` (`GetPotential`, `ListPotentials`,
  `CreateLammpsStructure`, `CreateLammpsMDInput`, `RunLammpsCalculation`,
  `ParseLammpsOutput`);
- structure building and manipulation in `aiflow_nodes.atomistic.structure`;
- calculators (static, minimise, MD) in `aiflow_nodes.atomistic.calculator`.
LAMMPS potentials: `./{potentials}` lists every potential installed here
(`name` | species | pair_style) — Grep it for your elements; a potential not
listed there is not installed. Select one with
`GetPotential(structure, type_filter=..., name_filter="<words from a listed name>")`;
it returns `potentials, potential_name`, and `potential_name` is ready to pass
on. `GetPotential` only offers potentials covering every species in
`structure`: pass the structure that already contains all elements (e.g. with
the interstitial added) — a pure host gives a host-only potential that fails
later with `KeyError: '<element>'`. You cannot read the conda environment; do
not look for the catalogue or potential files there.

OUTPUT
------
Write exactly ONE file, `workflow.py`, in the current working directory.

Use the **Write** tool (not Edit) to create or overwrite `workflow.py`.
`workflow.py` may already exist from a previous run — Write overwrites it;
Edit will fail with "Cannot create new file — file already exists."

Hard requirements:
1. It must end with a module-level, fully wired `wf = Workflow("...")`.
2. It must NOT call `wf.run()`, `.pull()` or plot-showing code at import time —
   the harness runs the workflow itself after importing the module. Anything at
   module scope other than imports, node definitions and the `wf = ...` wiring
   is a failure.
3. No `input()`, no network access, no file downloads. `aiflow_nodes`, `aiflow`,
   `numpy`, `pandas`, `matplotlib`, `ase`, `scipy`, `sklearn`, `lammps`,
   `calphy`, `phonopy` and `pymatgen` are installed.
4. It must run headless in under {timeout} seconds.
5. Do not add `sys.path` manipulation — `aiflow` and `aiflow_nodes` are installed.
6. Use descriptive node labels (`wf.energy_sweep`, not `wf.n1`).
7. Build a graph, not a script in disguise: every physically distinct step
   (build structure, choose engine, relax, evaluate, post-process) is its own
   node, wired through ports. A workflow that puts the whole calculation inside
   one `@as_function_node` does not satisfy the task.
8. **Port names must come from the NODE_INDEX, not from intuition.**
   Every `NodeName(port=...)` input and every `.outputs.portname` reference
   must exactly match a name listed after `->` in `./{index}`.
   Wrong guesses (e.g. `.outputs.vector` when the index says `-> linspace`)
   are the single most common cause of a `constructs` failure.
{result_contract}
Reply with a one-line summary only; the file is the deliverable.
"""

#: Appended to the generation prompt for scored tasks.  The task text names the
#: result; this says where the harness will look for it.
AIFLOW_RESULT_CONTRACT = """\
9. The task names {names}. Expose {each} on its own node, labelled exactly that
   name (e.g. `wf.{first} = ...`), so the value can be read after the run. A
   single-output node whose label matches is what the harness looks for.
"""

REPAIR_PROMPT = """\
The workflow you wrote failed validation at the **{stage}** stage.

{stage_hint}

Error
-----
{error}

Fix `workflow.py` in place. The same hard requirements still apply — in
particular the file must not call `wf.run()` at import time, and it must end
with a fully wired module-level `wf`. If the error suggests a wrong port name or
a missing node, re-check `./{index}` (the complete node catalogue) and then the
node's source under `{nodes}`; consult `{guide}` for API questions and
`{node_guide}` for how the library is organised.

`./{index}` is the complete and authoritative list of what the library
contains — and therefore of what it does not. It is generated from the library
itself, so a node listed there exists at the import path and with the port names
shown. Do not grep to confirm that a node is missing: a search that finds
nothing means your pattern was wrong, not that the node is absent. **Never write
your own version of a node the index lists.** If wiring the listed node failed,
fix the wiring — the import path and the `-> portname` in the index are exact,
and a hand-rolled replacement fails the task even when it computes the right
number.

If the traceback's deepest frame is inside `aiflow_nodes` rather than inside
`workflow.py`, the library node itself is broken: switch to a different node
that achieves the same thing rather than reimplementing its job by hand.

If the problem is the interatomic potential, choose from `./{potentials}`; a
potential not listed there is not installed.

Base the fix on the error, the index and the sources you can read. Do not rest
it on numbers you have not computed (literature values, which site or phase is
stable): if a result is implausible, find what in the workflow produced it.

Reply with a one-line summary only; the corrected file is the deliverable.
"""


# ---- from-scratch control arm ---------------------------------------------- #

SCRATCH_GEN_PROMPT = """\
You are writing a **plain Python** program. No workflow framework.

TASK
----
{task}

OUTPUT
------
Write exactly ONE file, `solution.py`, in the current working directory.

Hard requirements:
1. It must define a function `main()` that performs the whole computation and
   returns a `dict` mapping result names to numbers.
2. Nothing may execute at import time. Put every computation inside `main()` or
   helpers it calls; module scope is for imports and function definitions only.
   The harness imports the file and calls `main()` itself.
3. Use ONLY plain Python and the installed third-party stack — `numpy`, `scipy`,
   `pandas`, `matplotlib`, `ase`, `lammps`, `phonopy`, `pymatgen`, `sklearn`.
   You must NOT import `aiflow`, `aiflow_nodes` or `core`; doing so
   fails validation. Their sources are not available to you.
4. No `input()`, no network access, no file downloads. LAMMPS potential files are
   on disk under `$CONDA_PREFIX/share/iprpy/potential_LAMMPS/<name>/` (the CSV
   catalogue is `$CONDA_PREFIX/share/iprpy/potentials_lammps.csv`); a cached
   universal machine-learning potential is reachable through
   `tensorpotential.calculator.grace_fm`.
5. It must run headless in under {timeout} seconds, and calling `main()` twice in
   two separate processes must give the same answer — seed anything random.
6. If you need to check an API, use Grep/Glob rather than guessing. These are
   the only directories you can read:
{lib_roots}
{result_contract}
Reply with a one-line summary only; the file is the deliverable.
"""

SCRATCH_RESULT_CONTRACT = """\
7. The dict returned by `main()` must contain the key(s) {names}, each mapped to
   a plain float or int.
"""

SCRATCH_REPAIR_PROMPT = """\
The program you wrote failed validation at the **{stage}** stage.

{stage_hint}

Error
-----
{error}

Fix `solution.py` in place. The same hard requirements still apply — `main()`
must return a dict of results, nothing may run at import time, and `aiflow` /
`aiflow_nodes` remain off limits. Readable library sources:
{lib_roots}

Reply with a one-line summary only; the corrected file is the deliverable.
"""

#: Asks for a readable write-up of a finished run.  Unlike the generation and
#: repair prompts this one is not part of the measurement — it describes a
#: result rather than producing one — but it is digested into the freeze
#: manifest alongside them, because a report is an artifact of the prompt that
#: wrote it and two runs summarised by different prompts are not comparable.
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

SCRATCH_STAGE_HINTS = {
    "syntax": "The file is not valid Python — it failed `ast.parse`.",
    "constructs": (
        "The file could not be imported, or it defines no callable `main`, or it "
        "imports a forbidden framework module. Remember that nothing may run at "
        "import time — a computation at module scope will surface as an import "
        "error here."
    ),
    "executes": (
        "`main()` raised, or it did not return a dict of results. Typical causes: "
        "a wrong library API, a missing file path, or returning a bare number "
        "instead of a `{{name: value}}` dict."
    ),
    "plausible": (
        "`main()` returned, but the physical result is outside the range any "
        "reasonable calculation would give — or the expected key is missing from "
        "the dict. Check the units, check that the calculation actually "
        "converged, and check the reference energies and the sign."
    ),
    "roundtrip": (
        "`main()` gave a different answer when re-run in a fresh process. The "
        "program is not reproducible. Typical causes: an unseeded random number "
        "generator, reliance on dict/set iteration order, a temporary file left "
        "behind from the first run, or state cached in a module-level global."
    ),
    "timeout": "The program did not finish within the time limit — make it cheaper.",
}


def render_chat_log(paths, title: str = "", outcome=None, task_dir=None) -> str:
    """Turn saved ``stream-json`` chat logs into a readable transcript.

    The logs :func:`run_claude_code` writes are one raw event per line — the
    agent's reasoning is in there, but reading it means reading JSON.  This
    renders the same events through :func:`describe_stream_event`, i.e. what
    the GUI chat shows while a run is in flight, with a longer clip.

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
        for m in (re.search(r"repair_(\d+)$", Path(p).stem) for p in paths)
        if m
    }
    section_stages = _section_stages(outcome or {})
    for path in paths:
        path = Path(path)
        stem = path.stem
        heading = stem.replace("chat_", "").replace("_", " ")
        lines += [f"── {heading} ".ljust(78, "─"), ""]
        match = re.search(r"repair_(\d+)$", stem)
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
        names: dict[str, str] = {}
        said = 0
        tools: dict[str, int] = {}
        failed = denied = 0
        for line in raw:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "result":
                denied = len(event.get("permission_denials") or [])
                lines += [f"  ─ {_turn_summary(event)}", ""]
                said += 1
            for content, extra in describe_stream_event(event, names, clip=4000):
                tool = extra.get("tool")
                status = extra.get("status")
                if status == "error":
                    prefix = "  ⚠ "
                    failed += 1
                elif tool:
                    prefix = "  · "
                    tools[tool] = tools.get(tool, 0) + 1
                else:
                    prefix = ""
                lines.append(f"{prefix}{content}" if prefix else content)
                if not tool:
                    lines.append("")
                said += 1
        if not said:
            lines += ["(no events recorded)", ""]
        if tools:
            stat = "Tools: " + ", ".join(
                f"{k}×{v}" for k, v in sorted(tools.items(), key=lambda kv: -kv[1])
            )
            if failed:
                stat += f" | {failed} failed"
                if denied:
                    stat += f", {denied} of them outside the allowed directories"
            lines += [f"  ─ {stat}", ""]
        if n_repair is not None and task_dir is not None:
            diff = _attempt_diff(Path(task_dir), n_repair)
            if diff:
                lines += ["Change made by this repair:", "```diff", *diff, "```", ""]
        # The agent cannot run code; this is where its file was actually tested.
        check = _harness_check(section_stages.get(stem.replace("chat_", "", 1), ""))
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


def _turn_summary(event: dict) -> str:
    """One line of cost, tokens, turns and time from a ``result`` event."""
    cost = event.get("total_cost_usd") or 0
    u = event.get("usage") or {}
    turns = event.get("num_turns", "?")
    dur_s = (event.get("duration_ms") or 0) / 1000
    model_str = next(iter(event.get("modelUsage") or {}), "")
    # Uncached input is a handful of tokens per turn; the cost is in the cache.
    written = (u.get("cache_creation_input_tokens") or 0) // 1000
    read = (u.get("cache_read_input_tokens") or 0) // 1000
    out = (u.get("output_tokens") or 0) // 1000
    parts = [
        f"${cost:.4f}",
        f"cache write {written}k / read {read}k / out {out}k tokens",
        f"{turns} turns",
        f"{dur_s:.0f}s",
    ]
    if model_str:
        parts.append(model_str)
    return "Turn: " + " | ".join(parts)


_STAGE_LABELS = {
    "syntax": "syntax",
    "constructs": "imports",
    "executes": "run",
    "plausible": "plausible",
    "roundtrip": "save/reload",
}


def _section_stages(outcome: dict) -> dict[str, str]:
    """Validation stage reached after each agent turn, keyed like ``chat_<key>.jsonl``."""
    stages = {"gen": outcome.get("stage_first") or ""}
    for c in _loads(outcome.get("repair_details_json")) or []:
        stages[f"repair_{c.get('cycle')}"] = c.get("stage_after") or ""
    if outcome.get("variant_attempted"):
        stages["variant"] = outcome.get("variant_stage") or ""
    if outcome.get("optimize_attempted"):
        stages["optimize"] = outcome.get("optimize_stage") or ""
    return stages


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
    if g("cost_usd") is not None:
        parts.append(f"cost=${g('cost_usd'):.4f}")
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
        v += f"  cost=${g('variant_cost_usd') or 0:.4f}  edit={g('variant_diff_loc') or 0} lines"
        vm = _measured_text(_loads(g("variant_measured_json")))
        lines.append(v + (f"  measured: {vm}" if vm else ""))
    if g("optimize_attempted"):
        o = f"Optimize: {'PASS' if g('optimize_ok') else 'FAIL'}  stage={g('optimize_stage') or '?'}"
        o += f"  cost=${g('optimize_cost_usd') or 0:.4f}  edit={g('optimize_diff_loc') or 0} lines"
        o += (
            f"  C1 {g('c1_violations')}→{g('c1_violations_after')}"
            f"  C2 {g('c2_violations')}→{g('c2_violations_after')}"
        )
        lines.append(o)
    lines.append("")

    cycles = _loads(g("repair_details_json")) if repair_cycles else None
    if cycles:
        lines += [
            "| Cycle | Stage before | Stage after | Result | s | Cost $ | Cache write k | Cache read k | Out k |",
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
                f"| {result or '–'} | {c.get('seconds') or 0:.0f} | {c.get('cost_usd') or 0:.4f} "
                f"| {(c.get('tokens_cache_created') or 0) // 1000} "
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


#: The order the turns of a task happened in, which is not alphabetical.
_CHAT_LOG_STAGES = ("gen", "repair", "optimize", "variant")


def _chat_log_order(path) -> tuple:
    """Sort key putting ``chat_gen`` first and ``chat_repair_10`` after ``_2``."""
    stem = Path(path).stem
    stage = stem.split("_")[1] if "_" in stem else stem
    try:
        rank = _CHAT_LOG_STAGES.index(stage)
    except ValueError:
        rank = len(_CHAT_LOG_STAGES)
    digits = re.findall(r"\d+", stem)
    return (rank, int(digits[0]) if digits else 0, stem)


def arm_dirs(arm: str = "aiflow", lib_dir: str | Path | None = None) -> tuple[str, ...]:
    """Directories an arm is allowed to read, beyond its own scratch directory.

    The two arms get deliberately symmetric access: the aiflow arm may read the
    node library and the workflow guides, the scratch arm may read the
    third-party library sources it has to drive instead.  Neither may read the
    other's reference material.

    The scratch arm gets :func:`scratch_lib_dirs` rather than
    :data:`SITE_PACKAGES` itself, because the aiflow stack is installed into
    that same directory — see :data:`SCRATCH_HIDDEN`.

    Reading the live library rather than a mirror is the reference condition,
    which also grants :data:`REFERENCE_WORKFLOWS`.
    """
    if arm == "scratch":
        return scratch_lib_dirs()
    library = Path(lib_dir or NODE_LIBRARY_ROOT)
    dirs = (str(library), str(AIFLOW_GUIDES_DIR), str(GUIDES_DIR))
    if library == NODE_LIBRARY_ROOT and REFERENCE_WORKFLOWS.is_dir():
        dirs += (str(REFERENCE_WORKFLOWS),)
    return dirs


def run_claude_code(
    prompt: str,
    workdir: str | Path,
    model: str = "sonnet",
    resume: str | None = None,
    max_budget_usd: float = AGENT_BUDGET_USD,
    timeout_s: int = AGENT_TIMEOUT_S,
    extra_dirs: tuple[str, ...] = (),
    arm: str = "aiflow",
    lib_dir: str | Path | None = None,
    **kwargs: Any,
) -> ClaudeRun:
    """:func:`aiflow.ai.claude_cli.run_claude_code` for one benchmark arm.

    *arm* selects the readable directories (:func:`arm_dirs`, then
    *extra_dirs*); every other keyword is passed through.

    Keeping the agent out of this machine's own configuration (``bare``) is a
    correctness requirement for the scratch arm — the aiflow CLAUDE.md (which
    imports AGENTS.md), reachable by walking up from bench_runs/ inside the repo, describes
    ``@as_function_node``, ``@group_node`` and the whole API surface — so that
    arm is always bare, whatever the caller asks for.  For the aiflow arm it is
    a reproducibility requirement the benchmark sets itself.

    The scratch arm also runs in a fresh OS temp dir that has no connection to
    the aiflow or node-library repos, so the agent cannot browse its way to API
    hints through its initial working directory; the artifact is copied in for
    a repair turn and back out afterwards.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if arm == "scratch":
        kwargs["bare"] = True
    add_dirs = (*arm_dirs(arm, lib_dir), *(str(d) for d in extra_dirs))

    if arm != "scratch":
        return _run_claude_code(
            prompt,
            workdir,
            model=model,
            resume=resume,
            max_budget_usd=max_budget_usd,
            timeout_s=timeout_s,
            add_dirs=add_dirs,
            **kwargs,
        )

    artifact = ARM_ARTIFACT["scratch"]
    scratch_cwd = Path(tempfile.mkdtemp(prefix="bench_scratch_"))
    # Repair sessions need to see the file the agent wrote previously.
    if resume is not None and (workdir / artifact).is_file():
        shutil.copy2(workdir / artifact, scratch_cwd / artifact)
    try:
        return _run_claude_code(
            prompt,
            workdir,
            model=model,
            resume=resume,
            max_budget_usd=max_budget_usd,
            timeout_s=timeout_s,
            add_dirs=add_dirs,
            cwd=scratch_cwd,
            **kwargs,
        )
    finally:
        # Copy the artifact back to workdir (where the rest of the pipeline
        # expects it) and discard the isolated temp dir.
        if (scratch_cwd / artifact).is_file():
            shutil.copy2(scratch_cwd / artifact, workdir / artifact)
        shutil.rmtree(scratch_cwd, ignore_errors=True)


def _quoted_names(names) -> str:
    """``['a', 'b']`` → ``` `a` and `b` ```, for prose inside a prompt."""
    names = [f"`{n}`" for n in names]
    if len(names) <= 1:
        return names[0] if names else ""
    return ", ".join(names[:-1]) + " and " + names[-1]


def generation_prompt(
    task: str,
    exec_timeout_s: int = 300,
    arm: str = "aiflow",
    lib_dir: str | Path | None = None,
    expect: dict | None = None,
) -> str:
    """Render the first-turn prompt for *task* in *arm*."""
    names = list(expect or expect_of(task))

    if arm == "scratch":
        contract = (
            SCRATCH_RESULT_CONTRACT.format(names=_quoted_names(names)) if names else ""
        )
        return SCRATCH_GEN_PROMPT.format(
            task=task.strip(),
            timeout=exec_timeout_s,
            lib_roots=scratch_lib_roots_text(),
            result_contract=contract,
        )

    contract = ""
    if names:
        contract = AIFLOW_RESULT_CONTRACT.format(
            names=_quoted_names(names),
            each="each of them" if len(names) > 1 else "it",
            first=names[0],
        )
    return GEN_PROMPT.format(
        task=task.strip(),
        guide=WORKFLOW_GUIDE,
        node_guide=NODE_GUIDE,
        nodes=lib_dir or NODE_LIBRARY_ROOT,
        index=NODE_INDEX_NAME,
        potentials=POTENTIALS_NAME,
        timeout=exec_timeout_s,
        result_contract=contract,
    )


def repair_prompt(
    stage: str,
    error: str,
    arm: str = "aiflow",
    lib_dir: str | Path | None = None,
) -> str:
    """Render the follow-up prompt for a failure at *stage* in *arm*."""
    error = normalise_error(error)
    if arm == "scratch":
        return SCRATCH_REPAIR_PROMPT.format(
            stage=stage,
            stage_hint=SCRATCH_STAGE_HINTS.get(stage, ""),
            error=error,
            lib_roots=scratch_lib_roots_text(),
        )
    return REPAIR_PROMPT.format(
        stage=stage,
        stage_hint=STAGE_HINTS.get(stage, ""),
        error=error,
        guide=WORKFLOW_GUIDE,
        node_guide=NODE_GUIDE,
        nodes=lib_dir or NODE_LIBRARY_ROOT,
        index=NODE_INDEX_NAME,
        potentials=POTENTIALS_NAME,
    )


VARIANT_PROMPT = """\
Your {artifact} passed validation. Now change it.

FOLLOW-UP
---------
{variant}

Edit `{artifact}` in place — do not start over and do not write a second file.
Every rule from the original task still holds: {rules}

{result_contract}
Reply with a one-line summary only; the edited file is the deliverable.
"""

AIFLOW_VARIANT_RULES = (
    "the module must still end with a fully wired module-level `wf`, it must not "
    "run itself, and existing library nodes are still preferred over new ones "
    "(`./" + NODE_INDEX_NAME + "` lists them)."
)

SCRATCH_VARIANT_RULES = (
    "`main()` must still return a dict of results, nothing may run at import "
    "time, and `aiflow` / `aiflow_nodes` remain off limits."
)

OPTIMIZE_PROMPT = """\
Your workflow.py passed validation. Now improve its graph structure and naming for
readability, following the optimization guide at `{guide_opt}`.

Read the guide in full before editing. Then apply every applicable rule:

STRUCTURAL RULES (from the guide)
----------------------------------
C1 — every terminal (sink) node must expose exactly ONE output.
     Split multi-output terminal nodes into separate single-output nodes,
     or wrap each result in a thin single-output group.
C2 — no edge may skip a topological layer (N -> N+2 or beyond).
     Use Strategy B (context bundle) or Strategy C (passthrough port) to eliminate them.

Strategy A — wrap 3+ nodes sharing the same inputs into a @group_node.
Strategy B — introduce a BuildXxxContext function node to consolidate fan-out.
Strategy C — thread a value through an intermediate group via a passthrough parameter.
Strategy D — use @as_out_dataclass_node (not a plain dict) when a bundle crosses
             a group boundary.

NAMING AND DOCUMENTATION (always apply these)
----------------------------------------------
N1 — Node labels must be CamelCase nouns that describe the physical or computational
     step, not generic indices or snake_case verbs.
     Good: `wf.BulkStructure`, `wf.EnergyVolumeCurve`, `wf.MeltingTemperature`
     Bad:  `wf.n1`, `wf.run_md`, `wf.result`
N2 — The Workflow name (first argument to `Workflow(...)`) must be a concise,
     human-readable slug that identifies the study, e.g.
     `Workflow("al_vacancy_formation_energy")` or `Workflow("gan_surface_phase_diagram")`.
     Replace generic names like `Workflow("workflow")` or `Workflow("task")`.
N3 — Add or replace the module-level docstring (the very first string literal in
     the file) with one to three sentences describing what the workflow computes,
     which material system it targets, and which property it reports.

Edit workflow.py in place. The workflow must still pass full validation after your
edits — do not change what it computes, only how it is structured and named.

Reply with a one-line summary of what you changed.
"""

VARIANT_RESULT_CONTRACT = """\
The result the harness reads is unchanged in form: {names} must still be
available, {each} a plain number.
"""


def variant_prompt(
    variant: str,
    arm: str = "aiflow",
    expect: dict | None = None,
) -> str:
    """Render the follow-up-edit turn.

    Deliberately short and identical in shape for both arms: what is being timed
    is the cost of *changing* a working solution, so anything the two arms do not
    share would end up in the measurement.
    """
    names = list(expect or {})
    contract = ""
    if names:
        contract = VARIANT_RESULT_CONTRACT.format(
            names=_quoted_names(names),
            each="each" if len(names) > 1 else "as",
        )
    return VARIANT_PROMPT.format(
        artifact=ARM_ARTIFACT[arm],
        variant=variant.strip(),
        rules=SCRATCH_VARIANT_RULES if arm == "scratch" else AIFLOW_VARIANT_RULES,
        result_contract=contract,
    )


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

    gen_seconds: float = 0.0
    repair_seconds: float = 0.0
    total_seconds: float = 0.0
    cost_usd: float = 0.0
    num_turns: int = 0

    #: cost of the generation turn alone (excluding repairs and variant)
    gen_cost_usd: float = 0.0
    #: token breakdown for the generation turn
    gen_tokens_in: int = 0  # fresh (non-cached) input tokens
    gen_tokens_cache_created: int = 0  # tokens written to prompt cache
    gen_tokens_cache_read: int = 0  # tokens read from prompt cache
    gen_tokens_out: int = 0  # output tokens
    #: cumulative token breakdown across all turns (generation + repairs + variant)
    total_tokens_in: int = 0
    total_tokens_cache_created: int = 0
    total_tokens_cache_read: int = 0
    total_tokens_out: int = 0
    #: per-repair-cycle detail: JSON list of {cycle, stage_before, stage_after,
    #: seconds, cost_usd, tokens_in, tokens_cache_created, tokens_cache_read,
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
    variant_seconds: float = 0.0
    variant_cost_usd: float = 0.0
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
    #: :func:`run_config_tag` of the settings that produced this row.  Stored so
    #: a resumed run can tell its own result from one left by a different model
    #: or repair budget in the same directory, and refuse to reuse the latter.
    run_tag: str = ""
    #: readable transcript of every agent turn, written by
    #: :func:`write_reasoning_digest`; empty when the run kept no chat logs
    reasoning_path: str = ""
    #: Claude Code session the task ran in.  Resuming it (``claude --resume``)
    #: replays what the agent saw, which is the only way to ask it afterwards
    #: why it did what it did.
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

    #: full model identifier returned by the API (e.g. ``claude-sonnet-4-5-20251022``);
    #: differs from ``model`` which is the alias passed to the CLI.
    model_id_actual: str = ""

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
    optimize_cost_usd: float = 0.0
    optimize_seconds: float = 0.0
    c1_violations_after: int = -1
    c2_violations_after: int = -1


#: Filename of the per-task completion record that makes a run resumable.
OUTCOME_NAME = "outcome.json"
#: Bumped whenever the record's meaning changes.  Records written under an
#: older schema are recomputed rather than guessed at.
OUTCOME_SCHEMA = 1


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


# --------------------------------------------------------------------------- #
#  The record: one task's whole output as a string the database can keep       #
# --------------------------------------------------------------------------- #

#: Files of a task directory that make up its audit trail, as globs.  The
#: ``outcome`` key of a record already holds ``outcome.json``, so that file is
#: not repeated.
RECORD_ARTIFACT_GLOBS = (
    *ARM_ARTIFACT.values(),
    "*_attempt_*.py",
    "error_attempt_*.txt",
    "*_primary.py",
    "*_variant.py",
    "*_optimized.py",
    "chat_*.jsonl",
    "reasoning.md",
)


def build_record(task_dir, outcome: BenchOutcome) -> str:
    """One task's complete output as a JSON string.

    ``{"schema", "outcome", "artifacts"}``: the :class:`BenchOutcome` fields
    plus the text of every file in *task_dir* that explains them — attempt
    snapshots, the error behind each repair, the primary / variant / optimized
    sources, the chat logs and ``reasoning.md``.  The outcome only holds the
    *paths* of those files, which stop meaning anything on another machine or
    after a clean-up; the record is what a node can return to have them stored
    with the result (``store=True``).  :func:`restore_artifacts` writes them
    back.

    Call it after ``reasoning.md`` has been written: a file that does not
    exist yet cannot be inlined.  Files that cannot be read are skipped.
    """
    task_dir = Path(task_dir)
    artifacts: dict[str, str] = {}
    for pattern in RECORD_ARTIFACT_GLOBS:
        for path in sorted(task_dir.glob(pattern)):
            if path.name not in artifacts and path.is_file():
                try:
                    artifacts[path.name] = path.read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    continue
    return json.dumps(
        {
            "schema": OUTCOME_SCHEMA,
            "outcome": asdict(outcome),
            "artifacts": artifacts,
        },
        sort_keys=True,
        default=str,
    )


def _load_record(text) -> dict:
    """The parsed record, or ``ValueError`` if *text* is not one."""
    try:
        blob = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("not a benchmark record: not JSON") from exc
    if (
        not isinstance(blob, dict)
        or blob.get("schema") != OUTCOME_SCHEMA
        or not isinstance(blob.get("outcome"), dict)
        or not isinstance(blob.get("artifacts"), dict)
    ):
        raise ValueError("not a benchmark record: unknown layout or schema")
    return blob


def outcome_from_record(text: str) -> BenchOutcome:
    """The :class:`BenchOutcome` inside a record from :func:`build_record`.

    Raises ``ValueError`` unless the record has exactly today's fields, for
    the reason :func:`load_outcome` gives: a silently defaulted field is
    indistinguishable from a measured zero.
    """
    stored = _load_record(text)["outcome"]
    if set(stored) != {f.name for f in fields(BenchOutcome)}:
        raise ValueError("benchmark record was written with different outcome fields")
    return BenchOutcome(**stored)


def restore_artifacts(text: str, dest) -> list[Path]:
    """Write the files inlined in a record into *dest*; return what was written.

    Rebuilds the audit trail of a task from its stored record, so the snapshot,
    transcript and chat-log paths of the outcome can be opened again.
    """
    artifacts = _load_record(text)["artifacts"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in artifacts.items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"unsafe artifact name in record: {name!r}")
        target = dest / name
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


def expand_records(df, column: str = "result"):
    """Turn a column of records into one column per :class:`BenchOutcome` field.

    This is the table :class:`IterToDataFrame` used to produce when the agent
    node returned the dataclass itself.  The artifacts stay in the stored
    record and out of the table, so a ``results.csv`` does not carry every chat
    log.  A cell that failed (``NaN``) keeps its sweep inputs and its ``error``
    and gets ``NaN`` for every outcome field, as before.

    A frame without such a column, or whose column holds no records, is
    returned unchanged — so this is safe to apply twice.
    """
    import pandas as pd

    if df is None or column not in getattr(df, "columns", ()):
        return df
    parsed = []
    for value in df[column]:
        try:
            parsed.append(outcome_from_record(value))
        except ValueError:
            parsed.append(None)
    if not any(o is not None for o in parsed):
        return df
    frame = pd.DataFrame(
        [asdict(o) if o is not None else {} for o in parsed], index=df.index
    )
    rest = df.drop(columns=[column])
    clash = [c for c in rest.columns if c in frame.columns]
    failed = pd.Series([o is None for o in parsed], index=df.index)
    for c in clash:  # the sweep input names the task a failed cell never reported
        frame.loc[failed, c] = rest.loc[failed, c]
    return pd.concat([rest.drop(columns=clash), frame], axis=1)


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


#: Settings that change *what is measured*, and therefore decide which results
#: may be reused.  Anything absent from this list — ``tier``, ``limit``,
#: ``arms``, ``max_workers``, ``verbose`` — only selects or schedules tasks; it
#: does not change the number a finished task reports.
#:
#: ``lib_dir`` is deliberately **not** here.  The default node-library mirror is
#: a fresh ``mkdtemp`` on every call, so hashing the path would give every run a
#: new tag and no run would ever resume.  ``allow_reference_workflows`` is the
#: flag that actually changes what the agent can see.
RUN_CONFIG_KEYS = (
    "model",
    "effort",
    "max_repairs",
    "exec_timeout_s",
    "agent_timeout_s",
    "max_budget_usd",
    "run_variant",
    "run_optimize",
    "allow_reference_workflows",
)


def run_config_tag(**cfg) -> str:
    """Short directory name identifying one benchmark configuration.

    Results are reused by directory, so two runs may share one only if they
    would measure the same thing: a Sonnet run and an Opus run of the same
    task suite get different tags and cannot overwrite — or silently be
    mistaken for — each other.

    The model alias stays readable at the front because it is the knob people
    actually scan a directory listing for; the rest is folded into the digest,
    since a path spelling out every flag would not leave room for the task
    directory inside it.  Keys not supplied count as ``None``, so a caller that
    knows fewer settings still gets a stable tag.
    """
    unknown = sorted(set(cfg) - set(RUN_CONFIG_KEYS))
    if unknown:
        raise ValueError(
            f"unknown run-config key(s) {unknown}; expected a subset of "
            f"{list(RUN_CONFIG_KEYS)}. A setting that changes the measurement "
            "has to be added to RUN_CONFIG_KEYS, or runs that differ by it "
            "would share a directory and reuse each other's results."
        )
    # The tool set and isolation flags change what the agent can do, so they
    # are part of every tag; no caller has to remember to pass them.
    payload = json.dumps(
        {
            **{key: cfg.get(key) for key in RUN_CONFIG_KEYS},
            "_agent_tools": AGENT_TOOLS,
            "_isolation_args": ISOLATION_ARGS,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:6]
    return f"{slugify(str(cfg.get('model') or 'model'), 16)}_{digest}"


# --------------------------------------------------------------------------- #
#  Freeze manifest — reproducibility record for one benchmark run              #
# --------------------------------------------------------------------------- #


def _replace_atomically(path: Path, write) -> None:
    """Write *path* via a uniquely named sibling and ``os.replace``.

    Cells of a sweep that share a ``rep_NNN`` directory write its manifest
    concurrently, from different Slurm nodes.  ``os.replace`` is atomic on the
    same file system, so a reader sees one complete version or another — never
    a file half-written by one job and truncated by the next.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_freeze_manifest(
    run_dir: Path,
    model: str,
    tier: str,
    arms: list[str],
    max_repairs: int,
    exec_timeout: int,
    effort: str | None = None,
) -> dict:
    """Write ``freeze_manifest.json`` to *run_dir* before any tasks are launched.

    Captures everything an independent reviewer would need to reproduce the run:
    git commit hashes for both source repos, SHA-256 digests of every prompt
    template and reference document, and the API/harness parameters.

    ``model_id_actual`` is left ``null`` and back-filled by
    :func:`update_freeze_manifest_model_id` once the first Claude Code response
    arrives with the resolved model identifier.
    """
    import datetime
    import hashlib

    def _git_rev(cwd: Path) -> str:
        try:
            return (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
                )
                .decode()
                .strip()
            )
        except Exception:
            return "unknown"

    def _sha256_file(path: Path) -> str:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception:
            return "missing"

    def _sha256_str(s: str) -> str:
        return hashlib.sha256(s.encode()).hexdigest()

    manifest = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "aiflow_commit": _git_rev(AIFLOW_ROOT),
        "aiflow_nodes_commit": _git_rev(NODE_LIBRARY_ROOT),
        "model_alias": model,
        "model_id_actual": None,
        "tier": tier,
        "arms": arms,
        "max_repairs": max_repairs,
        "exec_timeout_s": exec_timeout,
        "agent_budget_usd": AGENT_BUDGET_USD,
        "agent_timeout_s": AGENT_TIMEOUT_S,
        "tools": AGENT_TOOLS,
        # Both arms run isolated, so no CLAUDE.md, auto-memory or hook on the
        # operator's machine can reach the agent.  Recorded because a run made
        # without it is not comparable with one made with it.
        "bare": True,
        "isolation_args": ISOLATION_ARGS,
        "scratch_hidden": list(SCRATCH_HIDDEN),
        "effort": effort or "cli_default",
        "backend": "claude_code",
        "claude_code_version": _claude_version(),
        "api_provider": "Anthropic (Claude Code CLI)",
        "temperature": "model default (not configurable via Claude Code CLI)",
        "top_p": "model default (not configurable via Claude Code CLI)",
        "max_tokens": None,
        "system_prompt": None,
        "gen_prompt_sha256": _sha256_str(GEN_PROMPT),
        "scratch_gen_prompt_sha256": _sha256_str(SCRATCH_GEN_PROMPT),
        "repair_prompt_sha256": _sha256_str(REPAIR_PROMPT),
        "scratch_repair_prompt_sha256": _sha256_str(SCRATCH_REPAIR_PROMPT),
        "summary_prompt_sha256": _sha256_str(SUMMARY_PROMPT),
        "stage_hints_sha256": _sha256_str(repr(STAGE_HINTS)),
        "guide_sha256": _sha256_file(WORKFLOW_GUIDE),
        "node_guide_sha256": _sha256_file(NODE_GUIDE),
        "claude_md_sha256": _sha256_file(AIFLOW_ROOT / "CLAUDE.md"),
        "agents_md_sha256": _sha256_file(AIFLOW_ROOT / "AGENTS.md"),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "freeze_manifest.json"
    _replace_atomically(
        manifest_path,
        lambda tmp: tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8"),
    )

    # Snapshot the workflow guides alongside the manifest so the run is
    # self-contained even if the files are later edited.
    frozen_dir = run_dir / "frozen_inputs"
    frozen_dir.mkdir(exist_ok=True)
    for guide in (WORKFLOW_GUIDE, NODE_GUIDE):
        if guide.is_file():
            _replace_atomically(
                frozen_dir / guide.name,
                lambda tmp, guide=guide: shutil.copy2(guide, tmp),
            )

    return manifest


def update_freeze_manifest_model_id(run_dir: Path, model_id: str) -> None:
    """Back-fill the actual model ID into the manifest after the first API response."""
    manifest_path = run_dir / "freeze_manifest.json"
    if not manifest_path.is_file() or not model_id:
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_id_actual") is None:
            manifest["model_id_actual"] = model_id
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  Aggregation                                                                 #
# --------------------------------------------------------------------------- #

#: Per-task token columns summed by :func:`summarize`, in billing order.  They
#: are kept apart rather than pre-summed because the three input kinds are
#: priced differently and a cache read is roughly a tenth of a fresh token.
TOKEN_COLUMNS = (
    "total_tokens_in",
    "total_tokens_cache_created",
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

        for col, label in (
            ("total_seconds", "total_seconds"),
            ("cost_usd", "cost_usd"),
        ):
            if col in sub:
                row[label] = round(float(sub[col].sum()), 2)
        if "total_seconds" in sub:
            row["mean_seconds_per_task"] = round(float(sub["total_seconds"].mean()), 1)

        # Token budget.  Cost alone cannot be compared across models or across
        # months — tokens are what the harness actually consumed, and the cache
        # split says how much of the input was paid for at full price.
        present = [c for c in TOKEN_COLUMNS if c in sub.columns]
        for col in present:
            row[col] = int(sub[col].sum())
        if present:
            billed = sum(row[c] for c in present)
            row["tokens_total"] = billed
            row["mean_tokens_per_task"] = int(round(billed / n))
            read = row.get("total_tokens_cache_read", 0)
            fresh = row.get("total_tokens_in", 0) + row.get(
                "total_tokens_cache_created", 0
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
                round(float(sub["cost_usd"].sum()) / solved, 3)
                if solved
                else float("nan")
            )

        rows.append(row)

    return pd.DataFrame(rows)


def find_freeze_manifest(df) -> Path | None:
    """The ``freeze_manifest.json`` covering the rows of *df*, if there is one.

    A task directory is ``<run>/<arm>/<task>``, so the manifest is two levels
    up; a repetition adds one more (``<run>/rep_003/<arm>/<task>``) and is found
    by walking the same way.  Returns ``None`` when no manifest exists, which is
    itself worth reporting — results nobody can reproduce are results with an
    asterisk.
    """
    if df is None or "task_dir" not in getattr(df, "columns", ()):
        return None
    for value in df["task_dir"]:
        text = str(value or "").strip()
        if not text or text.lower() in ("nan", "none"):
            continue
        for parent in Path(text).parents:
            candidate = parent / "freeze_manifest.json"
            if candidate.is_file():
                return candidate
    return None


def format_provenance(df) -> list[str]:
    """Report what the run was made with, or say that the record is missing.

    Every number above is conditional on the agent, the library and the prompts
    that produced it.  :func:`write_freeze_manifest` records all three; this
    puts the short version where the numbers are, so a reader never has to take
    the pass rate on trust.
    """
    manifest_path = find_freeze_manifest(df)
    if manifest_path is None:
        return [
            "",
            "Provenance:",
            "  no freeze_manifest.json next to these results — the commits, "
            "prompt digests",
            "  and CLI version this run used are not recorded, so it cannot be "
            "reproduced.",
            "  The CLI and `RunBenchmarkSuite` write one; a hand-wired canvas "
            "does not.",
        ]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return ["", "Provenance:", f"  {manifest_path.name} is unreadable: {exc}"]

    def _short(key: str) -> str:
        return str(manifest.get(key) or "unknown")[:12]

    lines = ["", "Provenance:"]
    for label, value in (
        ("run started", manifest.get("timestamp_utc")),
        (
            "model requested / resolved",
            f"{manifest.get('model_alias')} / {manifest.get('model_id_actual')}",
        ),
        ("effort", manifest.get("effort")),
        ("claude code", manifest.get("claude_code_version")),
        ("aiflow commit", _short("aiflow_commit")),
        ("aiflow_nodes commit", _short("aiflow_nodes_commit")),
        ("agent ran isolated", manifest.get("bare")),
        ("agent tools", manifest.get("tools")),
        ("budget per turn", f"${manifest.get('agent_budget_usd')}"),
        ("agent timeout", f"{manifest.get('agent_timeout_s')} s"),
        ("gen prompt sha256", _short("gen_prompt_sha256")),
        ("guide sha256", _short("guide_sha256")),
    ):
        if value not in (None, "", "None / None"):
            lines.append(f"  {label:<40} {value}")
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
        ("total_tokens_cache_created", "  of which cache writes", "{:,.0f}"),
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
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--exec-timeout", type=int, default=300)
    parser.add_argument("--workdir", default="bench_runs")
    parser.add_argument(
        "--no-variant",
        action="store_true",
        help="skip the follow-up-edit turn on solved tasks",
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="skip saving per-turn chat logs (chat_gen.jsonl etc.)",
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
        help="reasoning effort level forwarded as --effort to claude "
        "(default: omitted — CLI uses its own default)",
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
        from aiflow_evals.nodes import WorkflowAgent

        tasks = get_tasks(args.tier, args.limit)
        arms = list(ARMS) if args.arms == "both" else [args.arms]
        lib_dir = str(build_node_library_mirror(args.allow_reference_workflows))
        n_reps = max(1, args.repeats)
        # A directory per configuration under the work dir, so runs that differ
        # in model or repair budget keep their own results instead of landing on
        # top of each other.  ``--aggregate`` is pointed at one of these.
        tag = run_config_tag(
            model=args.model,
            effort=args.effort,
            max_repairs=args.max_repairs,
            exec_timeout_s=args.exec_timeout,
            run_variant=not args.no_variant,
            run_optimize=getattr(args, "optimize", False),
            allow_reference_workflows=args.allow_reference_workflows,
        )
        root = Path(args.workdir).resolve() / tag
        print(
            f"running {len(tasks)} task(s) × {len(arms)} arm(s) × {n_reps} rep(s) "
            f"with model={args.model} into {root}\n"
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
            "model_id_actual",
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

            # Write freeze manifest before launching any tasks.
            write_freeze_manifest(
                rep_dir,
                model=args.model,
                tier=args.tier,
                arms=arms,
                max_repairs=args.max_repairs,
                exec_timeout=args.exec_timeout,
                effort=args.effort,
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
                        model=args.model,
                        max_repairs=args.max_repairs,
                        workdir=str(rep_dir),
                        exec_timeout_s=args.exec_timeout,
                        run_variant=not args.no_variant,
                        run_optimize=getattr(args, "optimize", False),
                        verbose=True,
                        effort=args.effort or "",
                        save_chat=not getattr(args, "no_chat", False),
                        run_tag=tag,
                        resume=not args.no_resume,
                    )
                    agent.run()
                    result = outcome_from_record(agent.outputs.result.value)
                    # Back-fill model_id_actual into the freeze manifest on first occurrence.
                    model_id = getattr(result, "model_id_actual", "")
                    if model_id:
                        update_freeze_manifest_model_id(rep_dir, model_id)
                    outcomes.append(result)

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
