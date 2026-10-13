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
    The agent composes an aiflow ``Workflow`` from the ``pyiron_nodes`` library.
``scratch``
    The agent writes plain Python — no ``core``, no ``pyiron_nodes`` — with only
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

This module holds everything that can be tested without an LLM.  The
GUI-loadable workflow that wires it into aiflow nodes lives in
``pyiron_nodes/Workflows/workflow_agent_benchmark.py``.

Command line
------------
    python -m pyiron_ai.workflow_bench --validate FILE --out VERDICT.json
    python -m pyiron_ai.workflow_bench --run --tier generic --limit 2
    python -m pyiron_ai.workflow_bench --run --tier atomistic_hard --arms both
"""

from __future__ import annotations

import ast
import functools
import glob
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

# --------------------------------------------------------------------------- #
#  Repository locations                                                        #
# --------------------------------------------------------------------------- #

AIFLOW_ROOT = Path(__file__).resolve().parents[3]          # …/aiflow
WORKFLOW_GUIDE = AIFLOW_ROOT / "docs" / "llm_workflow_guide.md"
WORKFLOW_OPT_GUIDE = AIFLOW_ROOT / "docs" / "workflow_optimization_guide.md"


def _pyiron_nodes_root() -> Path:
    """Locate the ``pyiron_nodes`` source tree (a sibling repo, not vendored)."""
    try:
        import pyiron_nodes

        return Path(pyiron_nodes.__file__).resolve().parent
    except Exception:
        return AIFLOW_ROOT.parent / "pyiron_nodes"


PYIRON_NODES_ROOT = _pyiron_nodes_root()

#: Third-party stack (ASE, LAMMPS, phonopy, …).  The scratch arm is allowed to
#: read it, mirroring the aiflow arm's access to the node library.
SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])

#: Ladder tiers in order.  ``final_stage`` is ``"<tier>_fail"`` or ``"complete"``.
STAGES = ("syntax", "constructs", "executes", "plausible", "roundtrip")

#: The two arms of the benchmark.  ``aiflow`` composes a graph from
#: ``pyiron_nodes``; ``scratch`` writes plain Python and is the control.
ARMS = ("aiflow", "scratch")

#: Filename the agent must produce, per arm.
ARM_ARTIFACT = {"aiflow": "workflow.py", "scratch": "solution.py"}

#: Ceilings for a single agent turn.  They apply to **both** arms — an
#: asymmetric ceiling measures the harness, not the framework.  The 900 s / $2
#: they replace bound only the aiflow arm in practice, which lost three of six
#: hard tasks to the wall clock before writing a single line.
AGENT_TIMEOUT_S = 1800
AGENT_BUDGET_USD = 4.0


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
        _t("Sample sin(x) at 50 points between 0 and 2*pi, compute the mean of the "
           "samples, and plot the samples against x."),
        _t("Build a linear ramp of 100 values from -5 to 5, square every value, and "
           "plot the result as a scatter plot."),
        _t("Create an array of the integers from 1 to 20, compute their sum and their "
           "mean, and print both."),
        _t("Generate 200 points between 0 and 4*pi, compute sin(x) and cos(x), and "
           "show both curves in a single plot."),
        _t("Take a linspace of 30 values between 1 and 10, apply a natural logarithm, "
           "and report the mean of the transformed values."),
    ],
    "pyiron_nodes": [
        _t("Sweep a scalar parameter x over the integers 1 to 10, computing x**3 for "
           "each, and collect the results into a pandas DataFrame."),
        _t("Define a group node that shifts a number by an offset and then squares it, "
           "and sweep the input over 10 values, collecting the results in a DataFrame."),
        _t("Sweep the standard deviation of a Gaussian over 8 values, computing the "
           "full width at half maximum for each, collect into a DataFrame and plot "
           "FWHM against the standard deviation."),
        _t("Fit a straight line to a noisy synthetic dataset and report the fitted "
           "slope and intercept."),
        _t("Sweep a damping coefficient over 6 values, computing the decay time of a "
           "damped harmonic oscillator for each, and run the sweep in parallel with a "
           "thread pool executor, collecting results into a DataFrame."),
    ],
    "atomistic": [
        _t("Build a bulk fcc aluminium structure and report its number of atoms and "
           "cell volume."),
        _t("Compute an energy-volume curve for bulk fcc aluminium using the ASE EMT "
           "calculator by scaling the lattice constant over 9 values, and plot energy "
           "against volume."),
        _t("Build a 2x2x2 fcc copper supercell, remove one atom to create a vacancy, "
           "and report the number of atoms before and after."),
        _t("Construct an fcc aluminium (111) surface slab with 4 layers and 10 "
           "angstrom of vacuum, and report the cell dimensions."),
    ],
    # Real simulation protocols.  Every one of these is a multi-step study that a
    # researcher would recognise as a day of work, and every one is scored.
    "atomistic_hard": [
        _t("Compute the migration barrier for an interstitial hydrogen atom in fcc "
           "aluminum. Use an EAM potential. Report the barrier in "
           "electronvolts as `barrier_eV`.",
           expect={"barrier_eV": (0.05, 0.5)}, timeout_s=900,
           variant="Now compute the same barrier in fcc palladium instead of aluminium, "
                   "but this time use the GRACE universal machine-learning potential "
                   "instead of EAM. Report it again as `barrier_eV`."),
        _t("Estimate the melting temperature of aluminium using "
           "an EAM potential. Report "
           "the melting temperature in kelvin as `melting_temperature_K` and the potential used.",
           expect={"melting_temperature_K": (300.0, 1400.0)}, timeout_s=1800,
           variant="Now do the same for copper instead of aluminium. Report the value "
                   "again as `melting_temperature_K`."),
        _t("Compute and visualize a surface phase diagram for the GaN (0001) surface as a function of "
           "the gallium chemical potential. Use a GRACE universal "
           "machine-learning interatomic potential. Report the number of distinct stable configurations as "
           "`n_stable_phases`.",
           expect={"n_stable_phases": (2, 6)}, timeout_s=1800,
           variant="Now do the same for AlN"),
        _t("Compute the vacancy formation energy of fcc aluminium with a LAMMPS EAM "
           "potential. Report the value in electronvolts as "
           "`vacancy_formation_energy_eV`.",
           expect={"vacancy_formation_energy_eV": (0.4, 1.1)}, timeout_s=600,
           variant="Now converge the result with respect to supercell size starting from a "
                   "2×2×2 supercell until the vacancy formation energy changes by less than "
                   "0.1 meV between consecutive sizes. Report the converged value as "
                   "`vacancy_formation_energy_eV` and plot the energy vs supercell size convergence.",
           variant_expect={"vacancy_formation_energy_eV": (0.4, 1.1)}),
        _t("Compute the intrinsic stacking fault energy of fcc aluminium with an "
           "EAM potential. Report the result in "
           "millijoule per square metre as `isf_energy_mJ_per_m2`.",
           expect={"isf_energy_mJ_per_m2": (50.0, 300.0)}, timeout_s=600,
           variant="Now compute the generalised stacking fault energy curve: evaluate "
                   "the GSFE at 21 evenly spaced shift fractions from 0 to 1 along the "
                   "[11-2] direction. Report the intrinsic and unstable stacking fault "
                   "energy in `mJ_per_m2`.",
           variant_expect={"isf_energy_mJ_per_m2": (50.0, 300.0),
                           "usf_energy_mJ_per_m2": (40.0, 1800.0)}),
        _t("Compute the cubic elastic constants C11, C12 and C44 of fcc aluminium with an "
           "EAM potential. Report them in gigapascal as "
           "`C11_GPa`, `C12_GPa` and `C44_GPa`.",
           expect={"C11_GPa": (90.0, 140.0), "C12_GPa": (45.0, 85.0),
                   "C44_GPa": (20.0, 45.0)}, timeout_s=600,
           variant="Now compute the same three elastic constants for fcc copper as "
                   "well. "
                   "Report the copper values as `C11_GPa`, `C12_GPa` and `C44_GPa`.",
           variant_expect={"C11_GPa": (140.0, 200.0), "C12_GPa": (90.0, 160.0),
                           "C44_GPa": (55.0, 100.0)}),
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
        raise ValueError(f"Unknown tier {tier!r}. Use one of {list(TASK_SUITE)} or 'all'.")
    return tasks[:limit] if limit and limit > 0 else tasks


def tier_of(task: str) -> str:
    """Reverse-lookup the tier a curated *task* belongs to (``"custom"`` if none)."""
    for name, tasks in TASK_SUITE.items():
        if task in tasks:
            return name
    return "custom"


def spec_of(task: str) -> Optional[TaskSpec]:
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
FRAMEWORK_MODULES = ("core", "pyiron_nodes", "pyiron_ai", "pyironflow")

#: Installed in the same ``site-packages`` the scratch arm reads from, and the
#: reason that arm gets an allowlist instead — see :func:`scratch_lib_dirs`.
SCRATCH_HIDDEN = FRAMEWORK_MODULES + ("pyiron_database", "pyiron_workflow")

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

#: Directories omitted from the mirror.  ``Workflows`` is the important one: it
#: holds complete, hand-written solutions to several benchmark tasks (GaN surface
#: phase diagram, melting temperature, H diffusion NEB, grain-boundary energy).
#: Leaving it visible would turn the aiflow arm into a retrieval benchmark and
#: make the comparison against the from-scratch arm meaningless.
#: ``benchmark.py`` is the harness's own node library.  It used to live under
#: ``Workflows/`` and was hidden by that entry; as a top-level module it has to
#: be named, or the agent's index advertises the benchmark that is grading it.
MIRROR_EXCLUDE = (
    "Workflows",
    "benchmark.py",
    "__pycache__",
    ".git",
    "tests",
    ".ipynb_checkpoints",
)


def build_node_library_mirror(
    allow_reference_workflows: bool = False,
    dest: Optional[str | Path] = None,
) -> Path:
    """Copy ``pyiron_nodes`` to a scratch location with reference solutions removed.

    The agent is pointed at this mirror instead of the live repository, so it has
    to compose a workflow out of the node library rather than adapt a finished
    one.  Roughly 40 MB and about a second; build it once and share it across
    every task of a benchmark run.

    Parameters
    ----------
    allow_reference_workflows :
        ``True`` skips the copy entirely and returns the real repository root —
        the deliberately contaminated condition, kept so the retrieval-assisted
        case stays measurable rather than merely forbidden.
    dest :
        Where to put the mirror.  Defaults to a fresh temporary directory.

    Returns
    -------
    Path
        Directory to hand to ``--add-dir``.
    """
    if allow_reference_workflows:
        return PYIRON_NODES_ROOT

    dest = Path(dest) if dest else Path(tempfile.mkdtemp(prefix="pyiron_nodes_mirror_"))
    target = dest / PYIRON_NODES_ROOT.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        PYIRON_NODES_ROOT,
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
    includes ``core`` (the framework this arm exists to do without) and
    ``pyiron_ai`` (the harness — the task suite and the ``plausible``-tier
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

#: Filename of the generated catalogue, dropped into the agent's working
#: directory so it is readable without an extra ``--add-dir``.
NODE_INDEX_NAME = "NODE_INDEX.md"

#: Decorators that mark a callable as a node.  Same set the GUI's tree view
#: recognises (``TreeView.list_pyiron_nodes``), plus ``group_node``.
NODE_DECORATORS = (
    "as_function_node",
    "as_macro_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
    "group_node",
)

#: ``lib_dir -> markdown``.  Building the index parses ~150 files; a benchmark
#: run asks for it once per task and per repair turn.
_NODE_INDEX_CACHE: dict[str, str] = {}


def _decorator_name(deco: ast.expr) -> str:
    """``@as_function_node`` / ``@as_function_node("x")`` / ``@mod.deco`` → name."""
    if isinstance(deco, ast.Call):
        deco = deco.func
    if isinstance(deco, ast.Attribute):
        return deco.attr
    if isinstance(deco, ast.Name):
        return deco.id
    return ""


def _decorator_labels(deco: ast.expr) -> list[str]:
    """Output labels named in the decorator call, e.g. ``@as_function_node("a", "b")``."""
    if not isinstance(deco, ast.Call):
        return []
    labels: list[str] = []
    for arg in deco.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            labels.append(arg.value)
        elif isinstance(arg, (ast.List, ast.Tuple)):
            labels += [
                e.value
                for e in arg.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
    return labels


def _return_labels(func: ast.AST) -> list[str]:
    """Output port names inferred from the ``return`` statement, as aiflow does.

    ``return a, b`` → ``["a", "b"]``; anything that is not a plain identifier is
    reported as ``?`` so the index never claims a name the engine would reject.
    """
    # Walk only the function's own body: a nested helper's ``return`` is not
    # the node's output and would otherwise win as the "last" return.
    returns: list[ast.Return] = []
    stack = list(getattr(func, "body", []))
    while stack:
        node = stack.pop(0)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.Return) and node.value:
            returns.append(node)
        stack.extend(ast.iter_child_nodes(node))
    if not returns:
        return []
    value = returns[-1].value
    elements = value.elts if isinstance(value, ast.Tuple) else [value]
    return [e.id if isinstance(e, ast.Name) else "?" for e in elements]


#: A handful of nodes annotate a port with a 20-option ``Literal``, which would
#: otherwise dominate the index.  Keep the first few options and elide the rest.
_LONG_LITERAL = re.compile(r"Literal\[([^\]]{40,})\]")


def _shorten_signature(signature: str, max_len: int = 240) -> str:
    """Keep an index line readable without hiding the ports that matter."""
    signature = _LONG_LITERAL.sub(
        lambda m: "Literal[" + ", ".join(m.group(1).split(", ")[:3]) + ", …]",
        signature,
    )
    return signature if len(signature) <= max_len else signature[: max_len - 1] + "…"


def _first_doc_line(node: ast.AST, max_len: int = 100) -> str:
    """First non-empty line of the docstring, squeezed onto one line."""
    doc = ast.get_docstring(node) or ""
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line if len(line) <= max_len else line[: max_len - 1] + "…"
    return ""


def _module_nodes(path: Path) -> list[str]:
    """One index line per node defined in *path*; ``[]`` if it holds none."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, OSError):
        return []

    lines = []
    for item in tree.body:                       # top level only — nodes never nest
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for deco in item.decorator_list:
            name = _decorator_name(deco)
            if name not in NODE_DECORATORS:
                continue
            if isinstance(item, ast.ClassDef):
                signature, outputs = "", []
            else:
                signature = _shorten_signature(ast.unparse(item.args))
                outputs = _decorator_labels(deco) or _return_labels(item)
            kind = " [group]" if name == "group_node" else ""
            if isinstance(item, ast.ClassDef):
                kind = " [dataclass]"
            out = f" -> {', '.join(outputs)}" if outputs else ""
            doc = _first_doc_line(item)
            lines.append(
                f"- `{item.name}({signature})`{out}{kind}"
                + (f" — {doc}" if doc else "")
            )
            break                                # one decorator is enough
    return lines


def build_node_index(lib_dir: str | Path) -> str:
    """Render every node in *lib_dir* as a single markdown page.

    Parsing is pure :mod:`ast`: nothing in the library is imported, so a module
    whose third-party dependency drifted (or is not installed at all) still
    contributes its nodes instead of taking the index down with it.

    The page exists because the alternative — telling the agent to ``Grep`` a
    73 MB, ~150-file, ~500-node tree — is what made three of six aiflow tasks
    run out of wall clock before they wrote anything.
    """
    lib_dir = Path(lib_dir).resolve()
    key = str(lib_dir)
    if key in _NODE_INDEX_CACHE:
        return _NODE_INDEX_CACHE[key]

    package = lib_dir.name
    sections: list[tuple[str, list[str]]] = []
    total = 0
    for path in sorted(lib_dir.rglob("*.py")):
        parts = path.relative_to(lib_dir).parts
        if any(p in MIRROR_EXCLUDE for p in parts) or path.name == "__init__.py":
            continue
        entries = _module_nodes(path)
        if not entries:
            continue
        module = ".".join((package, *parts[:-1], path.stem))
        sections.append((module, entries))
        total += len(entries)

    body = "\n\n".join(
        f"## {module}\n" + "\n".join(entries) for module, entries in sections
    )
    text = f"""\
# pyiron_nodes node index

Every node in the library — {total} nodes across {len(sections)} modules.
This list is complete: if a node is not here, it does not exist.

Each entry is `NodeName(input ports) -> output ports`. Import a node from the
module heading above it, e.g.

    from pyiron_nodes.atomistic.structure.build import Bulk

The source of module `{package}.a.b` is the file `{lib_dir}/a/b.py`.

`[group]` marks a `@group_node` factory, `[dataclass]` an input/output dataclass
node. `?` as an output name means the label could not be read statically — open
that node's source to check it.

Read the source of a node only once you have decided to use it.

{body}
"""
    _NODE_INDEX_CACHE[key] = text
    return text


def write_node_index(lib_dir: str | Path, workdir: str | Path) -> Path:
    """Drop :func:`build_node_index` into *workdir* as ``NODE_INDEX.md``.

    The agent's own working directory is used rather than the library mirror so
    that the contaminated (``allow_reference_workflows``) condition, which points
    at the live repository, does not get a generated file written into it.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / NODE_INDEX_NAME
    target.write_text(build_node_index(lib_dir), encoding="utf-8")
    return target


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
        from pyiron_lammps.potential import (
            LammpsPotentialFile,
            get_resource_path_from_conda,
        )
        from pyiron_nodes.atomistic.engine.lammps import (
            _pair_style_of,
            _potential_rejection_reason,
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


def write_potential_index(workdir: str | Path) -> Optional[Path]:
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

REUSE EXISTING NODES
--------------------
The node library lives at `{nodes}` (importable as `pyiron_nodes`). Read a
node's source only once the index tells you that node exists and you intend to
use it — do not Grep the tree blind, it is large and you have limited time.
Only write a new `@as_function_node` when the index confirms nothing equivalent
exists.

What the library already gives you, so you never hand-roll it:
- interatomic-potential engines in `pyiron_nodes.atomistic.engine` — `EMT`,
  `GRACE` (a universal machine-learning potential, no download needed), and the
  LAMMPS nodes in `...engine.lammps` (`GetPotential`, `ListPotentials`,
  `CreateLammpsStructure`, `CreateLammpsMDInput`, `RunLammpsCalculation`,
  `ParseLammpsOutput`);
- structure building and manipulation in `pyiron_nodes.atomistic.structure`;
- calculators (static, minimise, MD) in `pyiron_nodes.atomistic.calculator`.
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
3. No `input()`, no network access, no file downloads. `pyiron_nodes`, `core`,
   `numpy`, `pandas`, `matplotlib`, `ase`, `scipy`, `sklearn`, `lammps`,
   `calphy`, `phonopy` and `pymatgen` are installed.
4. It must run headless in under {timeout} seconds.
5. Do not add `sys.path` manipulation — `core` and `pyiron_nodes` are installed.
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
node's source under `{nodes}`; consult `{guide}` for API questions.

`./{index}` is the complete and authoritative list of what the library
contains — and therefore of what it does not. It is generated from the library
itself, so a node listed there exists at the import path and with the port names
shown. Do not grep to confirm that a node is missing: a search that finds
nothing means your pattern was wrong, not that the node is absent. **Never write
your own version of a node the index lists.** If wiring the listed node failed,
fix the wiring — the import path and the `-> portname` in the index are exact,
and a hand-rolled replacement fails the task even when it computes the right
number.

If the traceback's deepest frame is inside `pyiron_nodes` rather than inside
`workflow.py`, the library node itself is broken: switch to a different node
that achieves the same thing rather than reimplementing its job by hand.

If the problem is the interatomic potential, choose from `./{potentials}`; a
potential not listed there is not installed.

Base the fix on the error, the index and the sources you can read. Do not rest
it on numbers you have not computed (literature values, which site or phase is
stable): if a result is implausible, find what in the workflow produced it.

Reply with a one-line summary only; the corrected file is the deliverable.
"""

STAGE_HINTS = {
    "syntax": "The file is not valid Python — it failed `ast.parse`.",
    "constructs": (
        "The file could not be imported, or it did not leave a module-level "
        "`wf` bound to a `Workflow`. The most common cause is a **wrong "
        "output-port name**: look at the `-> portname` in `./NODE_INDEX.md` "
        "for every node you wired — the name there is exact, names like "
        "`vector` or `result` that feel natural are often wrong. Other causes: "
        "a wrong import path, or wiring a multi-output node without naming the "
        "port."
    ),
    "executes": (
        "The workflow imported fine but `wf.run()` raised. Typical causes: an "
        "input port left without a value or edge, a shape/type mismatch "
        "between connected ports, or a node called with the wrong argument."
    ),
    "plausible": (
        "The workflow ran, but the physical result is outside the range any "
        "reasonable calculation would give — or the node holding it was not "
        "found. Check the units, check that the calculation actually converged, "
        "check the reference energies and the sign, and make sure a node is "
        "labelled exactly as the task asked."
    ),
    "roundtrip": (
        "`wf.run()` worked, but saving the workflow with `wf.save()` and "
        "reloading it with `Workflow.load()` did not reproduce it. Typical "
        "causes: node inputs that cannot be serialised, or state captured from "
        "the enclosing scope instead of passed through ports."
    ),
    "reload": (
        "The workflow reached the canvas but did not survive being stored and "
        "read back. The stored file is written from the graph — the node "
        "definitions, their input values and the connections — so nothing that "
        "merely stood beside them in your module is written with it. A "
        "`NameError` for a module-level constant is the usual form. Put that "
        "state where the graph carries it: a default argument on the node that "
        "needs it, a literal inside the node body, or a node of its own wired "
        "to the port that reads it."
    ),
    "timeout": "The workflow did not finish within the time limit — make it cheaper.",
    "apply": (
        "The workflow is valid as a file but the editor could not turn it into "
        "a graph on the canvas. The canvas executes the module in one namespace "
        "rather than importing it, so what it rejects is usually module-level "
        "scaffolding rather than the workflow itself: an `if __name__` block, a "
        "conditional or wrapped `wf`, or state built outside the nodes. Keep the "
        "imports, the node definitions and a plainly assigned module-level `wf`, "
        "and drop the rest."
    ),
}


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
   You must NOT import `core`, `pyiron_nodes` or any aiflow module; doing so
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
must return a dict of results, nothing may run at import time, and `core` /
`pyiron_nodes` remain off limits. Readable library sources:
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
nodes from the `pyiron_nodes` library into a workflow, and `scratch`, where it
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


# --------------------------------------------------------------------------- #
#  Claude Code driver                                                          #
# --------------------------------------------------------------------------- #

#: Read/search/write only.  Withholding Bash is deliberate: the agent cannot run
#: the workflow, so every repair is driven by — and counted by — the harness.
AGENT_TOOLS = "Read,Grep,Glob,Write,Edit"

#: Isolation from the operator's machine.  Not ``--bare``: it sets
#: CLAUDE_CODE_SIMPLE=1, which silently cuts the tools to Read and Edit whatever
#: ``--tools`` says (CLI 2.1.287-2.1.295).  ``--setting-sources ""`` alone still
#: loads auto-memory, hence the explicit ``autoMemoryEnabled: false``.
ISOLATION_ARGS = [
    "--setting-sources", "",
    "--settings", '{"autoMemoryEnabled": false, "disableAllHooks": true}',
]


@dataclass
class ClaudeRun:
    """Outcome of one headless ``claude -p`` invocation."""

    text: str = ""
    session_id: str = ""
    cost_usd: float = 0.0
    num_turns: int = 0
    #: ``usage.input_tokens`` — fresh (non-cached) input tokens for this turn
    tokens_in: int = 0
    #: ``usage.cache_creation_input_tokens`` — tokens written to the prompt cache
    tokens_cache_created: int = 0
    #: ``usage.cache_read_input_tokens`` — tokens read from the prompt cache
    tokens_cache_read: int = 0
    #: ``usage.output_tokens`` — output tokens generated
    tokens_out: int = 0
    seconds: float = 0.0
    is_error: bool = False
    error: str = ""
    #: actual model identifier from the API response (e.g. ``claude-sonnet-4-5-20251022``)
    model_id: str = ""


#: Cached output of ``claude --version``, populated once on first use.
_CLAUDE_VERSION_CACHE: Optional[str] = None

#: Environment variable holding an explicit path to the ``claude`` binary.
CLAUDE_BIN_ENV = "AIFLOW_CLAUDE_BIN"

#: Globs for the usual install locations, searched when ``claude`` is not on
#: ``PATH``.  The IDE extensions ship a version-stamped binary and keep several
#: versions side by side, so those patterns are globbed and the newest wins.
CLAUDE_BIN_GLOBS = (
    "~/.claude/local/claude",
    "~/.local/bin/claude",
    "~/.npm-global/bin/claude",
    "~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.vscode-server-insiders/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.cursor-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.windsurf-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
)


def _version_sort_key(path: str) -> tuple:
    """Sort key ordering version-stamped paths numerically, so 2.1.9 < 2.1.10."""
    return tuple(int(part) for part in re.findall(r"\d+", path))


def discover_claude_bin() -> Optional[str]:
    """Return the newest executable ``claude`` in :data:`CLAUDE_BIN_GLOBS`, if any."""
    found = [
        match
        for pattern in CLAUDE_BIN_GLOBS
        for match in glob.glob(os.path.expanduser(pattern))
        if os.access(match, os.X_OK)
    ]
    if not found:
        return None
    return max(found, key=_version_sort_key)


def claude_bin() -> Optional[str]:
    """Locate the ``claude`` CLI: ``$AIFLOW_CLAUDE_BIN``, then ``PATH``, then disk.

    A Jupyter kernel inherits the environment of whatever launched Jupyter, not
    of the shell the user works in, so ``claude`` is routinely absent from a
    kernel's ``PATH`` while being perfectly available in a terminal — and a
    benchmark that cannot start the agent reports every task as a failure of the
    agent.  Hence the fallback to :func:`discover_claude_bin`, which finds the
    binary the IDE extension ships even when nothing is on ``PATH``.  Setting
    ``AIFLOW_CLAUDE_BIN`` overrides both and pins a specific build.

    Returns ``None`` when nothing executable can be found, which the callers
    turn into an explicit harness error.
    """
    override = os.environ.get(CLAUDE_BIN_ENV, "").strip()
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("claude") or discover_claude_bin()


def agent_env() -> Optional[dict[str, str]]:
    """Extra environment the ``claude`` subprocess needs, or ``None``.

    A key stored in the keyring by the settings panel is invisible to a child
    process unless a caller hands it over.  A key already in ``os.environ`` is
    inherited anyway and needs no help, and when the CLI has its own
    subscription credentials there is nothing to pass at all — hence ``None``
    in both of those cases rather than an empty dict.

    Every caller that starts an agent should merge this in, so the GUI
    assistant and the benchmark authenticate by the same rule.
    """
    extra = _settings_provider_env()
    if os.environ.get("ANTHROPIC_API_KEY") or extra.get("ANTHROPIC_API_KEY"):
        return extra or None
    try:
        from pyiron_ai.node_store import get_anthropic_api_key
    except Exception:  # pragma: no cover - node_store is an optional import here
        return extra or None
    key = get_anthropic_api_key()
    if key:
        extra["ANTHROPIC_API_KEY"] = key
    return extra or None


#: Settings ``env`` entries that pick and authenticate the API provider and map
#: model aliases.  Nothing else from the operator's settings may reach the agent.
_PROVIDER_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_USE_", "AWS_", "CLOUD_ML_", "VERTEX_")


def _settings_provider_env() -> dict[str, str]:
    """Provider variables from the user's Claude Code ``settings.json`` ``env`` block.

    The isolated agent runs with ``--setting-sources ""``, which also drops this
    block — and with it the credentials of a Foundry/Bedrock/Vertex setup, so the
    CLI reports "Not logged in".  Values already in ``os.environ`` win.
    """
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    try:
        env = json.loads((root / "settings.json").read_text(encoding="utf-8")).get("env")
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(env, dict):
        return {}
    return {
        k: str(v)
        for k, v in env.items()
        if k.startswith(_PROVIDER_ENV_PREFIXES) and k not in os.environ
    }


#: Input fields worth showing next to a tool name, most telling first.  A
#: `Read` is about its path, a `Bash` about its command; showing the whole
#: input object instead would bury that in JSON.
_TOOL_ARG_KEYS = (
    "file_path", "path", "notebook_path", "command", "pattern", "query",
    "label", "name", "node_path", "url", "description",
)


def _tool_line(name: str, args: Any) -> str:
    """One line describing a tool call, e.g. ``Read(NODE_INDEX.md)``."""
    name = str(name or "tool").replace("mcp__aiflow__", "")
    if not isinstance(args, dict) or not args:
        return f"{name}()"
    detail = ""
    used = None
    for key in _TOOL_ARG_KEYS:
        if args.get(key):
            detail, used = str(args[key]), key
            break
    else:
        detail = str(next(iter(args.values())))
    detail = " ".join(detail.split())
    if len(detail) > 70:
        # Paths differ in their tail, everything else in its head.
        if used in ("file_path", "path", "notebook_path"):
            detail = "…" + detail[-69:]
        else:
            detail = detail[:69] + "…"
    extra = ""
    if args.get("offset") or args.get("limit"):
        extra = f" @{args.get('offset') or 0}+{args.get('limit') or '…'}"
    elif "old_string" in args or "new_string" in args:
        old = len(str(args.get("old_string") or "").splitlines())
        new = len(str(args.get("new_string") or "").splitlines())
        extra = f" -{old}/+{new} lines"
    elif name == "Write" and "content" in args:
        extra = f" {len(str(args['content']).splitlines())} lines"
    return f"{name}({detail}){extra}"


def _clip(text: str, limit: int = 800) -> str:
    """*text* trimmed to something a progress line can carry.

    Every one of these is re-sent with the whole transcript on the next update,
    so an agent that thinks in essays would otherwise make the chat slower the
    longer it worked.
    """
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_stream_event(
    event: dict, tool_names: Optional[dict[str, str]] = None, clip: int = 800
) -> list[tuple[str, dict]]:
    """``stream-json`` event → the chat lines it is worth showing, if any.

    Claude Code emits one JSON object per step of its own reasoning.  Most of
    them say nothing a waiting user can use — the interesting ones are what the
    agent is thinking, which tool it just reached for, and which tool call came
    back an error.  Everything else is dropped here rather than in the UI, so
    the transcript that gets saved is already the readable version.
    """
    tool_names = {} if tool_names is None else tool_names
    kind = event.get("type")
    lines: list[tuple[str, dict]] = []

    if kind == "system" and event.get("subtype") == "init":
        model = event.get("model") or ""
        return [(f"Session started{f' on {model}' if model else ''}.", {})]

    if kind == "assistant":
        for block in (event.get("message") or {}).get("content") or []:
            btype = block.get("type")
            if btype == "text" and block.get("text", "").strip():
                lines.append((_clip(block["text"], clip), {}))
            elif btype == "thinking" and block.get("thinking", "").strip():
                lines.append((_clip(block["thinking"], clip), {}))
            elif btype == "tool_use":
                name = block.get("name", "tool")
                tool_names[block.get("id", "")] = name
                lines.append(
                    (_tool_line(name, block.get("input")),
                     {"tool": name, "status": "running"})
                )
        return lines

    if kind == "user":
        # Only failures: a successful tool result repeats what the tool line
        # already said, at twenty times the length.
        for block in (event.get("message") or {}).get("content") or []:
            if block.get("type") == "tool_result" and block.get("is_error"):
                name = tool_names.get(block.get("tool_use_id", ""), "tool")
                body = block.get("content")
                if isinstance(body, list):
                    body = " ".join(
                        p.get("text", "") for p in body if isinstance(p, dict)
                    )
                body = " ".join(str(body or "").split())[:200]
                lines.append(
                    (f"{name} failed: {body}", {"tool": name, "status": "error"})
                )
        return lines


    return lines


def progress_listener(emit) -> Optional[Any]:
    """An ``on_event`` callback that narrates the run through *emit*.

    Returns ``None`` when *emit* is falsy, which is load-bearing: a ``None``
    ``on_event`` keeps :func:`run_claude_code` on its plain single-blob path.
    Callers can therefore write ``on_event=progress_listener(say if verbose
    else None)`` and get the quiet behaviour for free.

    *emit* is called as ``emit(line)`` for a plain reporter such as ``print``,
    or as ``emit(line, **extra)`` when it accepts the tool/status keywords the
    GUI chat uses.
    """
    if not emit:
        return None
    names: dict[str, str] = {}

    # Decided once, by signature: catching TypeError around the call instead
    # would also swallow a TypeError raised *inside* emit and then call it a
    # second time.
    try:
        params = list(inspect.signature(emit).parameters.values())
        takes_extra = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params
        ) or {"tool", "status"} <= {p.name for p in params}
    except (TypeError, ValueError):  # builtins such as print have no signature
        takes_extra = False

    def listen(event: dict) -> None:
        for content, extra in describe_stream_event(event, names):
            if takes_extra:
                emit(content, **extra)
            else:
                emit(content)

    return listen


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
    "syntax": "syntax", "constructs": "imports", "executes": "run",
    "plausible": "plausible", "roundtrip": "save/reload",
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
            diff = list(difflib.unified_diff(
                _read_text(before).splitlines(), _read_text(after).splitlines(),
                before.name, after.name, lineterm="", n=1,
            ))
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
    last = next((ln.strip() for ln in reversed((text or "").splitlines()) if ln.strip()), "")
    return _clip(last.replace("|", "/"), 70)


def _loads(value) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else None
        except ValueError:
            return None
    return value


def _measured_text(measured, expect: Optional[dict] = None) -> str:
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
        parts.append(f"repairs={repair_cycles}" + (" (cap hit)" if g("hit_repair_cap") else ""))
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
            lines.append(f"Code: {g('n_nodes')} top-level definitions, {g('loc') or 0} lines")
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
        o += (f"  C1 {g('c1_violations')}→{g('c1_violations_after')}"
              f"  C2 {g('c2_violations')}→{g('c2_violations_after')}")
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
                result = _measured_in_error(_read_text(Path(task_dir) / c["error_file"]))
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


def _claude_version() -> str:
    """Return the installed ``claude`` CLI version string (cached after first call)."""
    global _CLAUDE_VERSION_CACHE
    if _CLAUDE_VERSION_CACHE is not None:
        return _CLAUDE_VERSION_CACHE
    try:
        claude = claude_bin()
        if claude is None:
            _CLAUDE_VERSION_CACHE = "unknown (claude not found)"
        else:
            _CLAUDE_VERSION_CACHE = subprocess.check_output(
                [claude, "--version"], stderr=subprocess.DEVNULL, text=True
            ).strip()
    except Exception as exc:
        _CLAUDE_VERSION_CACHE = f"unknown ({exc})"
    return _CLAUDE_VERSION_CACHE


def arm_dirs(arm: str = "aiflow", lib_dir: Optional[str | Path] = None) -> tuple[str, ...]:
    """Directories an arm is allowed to read, beyond its own scratch directory.

    The two arms get deliberately symmetric access: the aiflow arm may read the
    node library and the workflow guide, the scratch arm may read the
    third-party library sources it has to drive instead.  Neither may read the
    other's reference material.

    The scratch arm gets :func:`scratch_lib_dirs` rather than
    :data:`SITE_PACKAGES` itself, because the aiflow stack is installed into
    that same directory — see :data:`SCRATCH_HIDDEN`.
    """
    if arm == "scratch":
        return scratch_lib_dirs()
    return (str(lib_dir or PYIRON_NODES_ROOT), str(AIFLOW_ROOT / "docs"))


def run_claude_code(
    prompt: str,
    workdir: str | Path,
    model: str = "sonnet",
    resume: Optional[str] = None,
    max_budget_usd: float = AGENT_BUDGET_USD,
    timeout_s: int = AGENT_TIMEOUT_S,
    extra_dirs: tuple[str, ...] = (),
    arm: str = "aiflow",
    lib_dir: Optional[str | Path] = None,
    mcp_config: Optional[str | Path] = None,
    allowed_tools: Optional[str] = None,
    env: Optional[dict[str, str]] = None,
    on_event: Optional[Any] = None,
    should_stop: Optional[Any] = None,
    effort: Optional[str] = None,
    chat_log_path: Optional[str | Path] = None,
    bare: bool = False,
) -> ClaudeRun:
    """Run one headless Claude Code turn in *workdir* and parse its JSON result.

    Parameters
    ----------
    prompt :
        The instruction, fed on stdin so its length is not bounded by ARG_MAX.
    workdir :
        Scratch directory that becomes the agent's cwd — it writes its artifact
        (``workflow.py`` or ``solution.py``) here.
    model :
        ``"haiku"``, ``"sonnet"``, ``"opus"`` or a full model id.
    resume :
        Session id of a previous run; continues that conversation (used for
        repair turns, so the agent still remembers what it wrote and why).
    max_budget_usd :
        Hard spend cap for this single call.
    arm :
        ``"aiflow"`` or ``"scratch"`` — selects which directories are readable.
    lib_dir :
        Node-library root for the aiflow arm; normally the mirror produced by
        :func:`build_node_library_mirror`, which omits the reference workflows.
    mcp_config :
        Path to an MCP server config.  Passed with ``--strict-mcp-config`` so
        only these servers are loaded, never the user's own.  Used by the GUI
        assistant to hand the agent live graph tools; the benchmark leaves it
        unset, so its measurements are unaffected.
    allowed_tools :
        Comma-separated ``--allowedTools`` list, e.g. ``"mcp__aiflow"`` to
        pre-approve every tool of the ``aiflow`` MCP server.
    env :
        Extra environment variables for the agent process (merged over
        ``os.environ``) — the tool bridge passes its socket path and token here.
    on_event :
        ``callable(event: dict)`` invoked for every event the agent emits while
        it works.  Passing it switches the CLI to ``--output-format stream-json``
        so the caller can show progress instead of a blank wait; the parsed
        result is identical either way.  The benchmark leaves it unset and keeps
        the single-blob path, so its timings are unaffected.
    should_stop :
        ``callable() -> bool``, polled while streaming.  When it returns true
        the agent's process group is killed and the run comes back as an error.
        Only consulted together with *on_event*.
    bare :
        Run with :data:`ISOLATION_ARGS`, so the agent sees none of this
        machine's own CLAUDE.md, auto-memory or settings-defined hooks.  The benchmark sets it on
        both arms, which is what makes a score independent of the operator's
        setup; the GUI assistant leaves it off, because there the user's own
        configuration is the point.  The scratch arm is always bare regardless.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    claude = claude_bin()
    if claude is None:
        return ClaudeRun(
            is_error=True,
            error=(
                "`claude` CLI not found — it is not on this process's PATH, "
                f"${CLAUDE_BIN_ENV} is unset or does not point at an "
                "executable, and none of the usual install locations "
                f"({', '.join(CLAUDE_BIN_GLOBS)}) hold one. Install the CLI, or "
                f"set os.environ['{CLAUDE_BIN_ENV}'] to the binary before running."
            ),
        )

    # When a chat log is requested we need streaming events; combine with any
    # caller-supplied on_event so neither callback is lost.
    _log_fh = None
    if chat_log_path is not None:
        _log_fh = open(chat_log_path, "w", encoding="utf-8")

        def _log_event(event: dict) -> None:
            import json as _json
            _log_fh.write(_json.dumps(event) + "\n")
            _log_fh.flush()

        if on_event is not None:
            _orig_on_event = on_event

            def _combined_on_event(event: dict) -> None:
                _log_event(event)
                _orig_on_event(event)

            on_event = _combined_on_event
        else:
            on_event = _log_event

    cmd = [
        claude,
        "-p",
        # Streaming costs an extra flag and gives one JSON object per event;
        # without a listener there is nobody to read them, so stay on the
        # single-blob format the benchmark has always used.
        *(["--output-format", "stream-json", "--verbose"] if on_event
          else ["--output-format", "json"]),
        "--model", model,
        "--tools", AGENT_TOOLS,
        "--permission-mode", "acceptEdits",
        "--max-budget-usd", str(max_budget_usd),
    ]
    # Keep the agent out of this machine's own configuration: no CLAUDE.md
    # auto-discovery, no auto-memory, no hooks or plugins.  For the scratch arm
    # that is a correctness requirement — the aiflow CLAUDE.md, reachable by
    # walking up from bench_runs/ inside the repo, describes @as_function_node,
    # @group_node and the whole API surface.  For the aiflow arm it is a
    # reproducibility requirement: without it the arm's score depends on which
    # directory the kernel happened to start in, and on whose memory files are
    # on the machine.  The benchmark asks for it on both arms; scratch gets it
    # unconditionally so no caller can switch it off there.
    if bare or arm == "scratch":
        cmd += ISOLATION_ARGS
    for d in arm_dirs(arm, lib_dir):
        cmd += ["--add-dir", d]
    for d in extra_dirs:
        cmd += ["--add-dir", str(d)]
    if mcp_config:
        cmd += ["--mcp-config", str(mcp_config), "--strict-mcp-config"]
    if allowed_tools:
        cmd += ["--allowedTools", allowed_tools]
    if resume:
        cmd += ["--resume", resume]
    if effort:
        cmd += ["--effort", effort]

    # Scratch arm: run in a fresh OS temp dir that has no connection to the aiflow
    # or pyiron_nodes repos, so the agent cannot browse its way to API hints.
    # ISOLATION_ARGS (added above) prevent auto-loading CLAUDE.md; this prevents any
    # filesystem tool from reaching repo files via the initial working directory.
    scratch_cwd: Path | None = None
    if arm == "scratch":
        scratch_cwd = Path(tempfile.mkdtemp(prefix="bench_scratch_"))
        # Repair sessions need to see the file the agent wrote previously.
        if resume is not None:
            _a = ARM_ARTIFACT["scratch"]
            _s = workdir / _a
            if _s.is_file():
                shutil.copy2(_s, scratch_cwd / _a)
        effective_cwd = scratch_cwd
    else:
        effective_cwd = workdir

    timed_out = False
    stopped = False
    t0 = time.time()
    try:
        if on_event is not None:
            proc, timed_out, stopped = _stream_claude(
                cmd,
                cwd=effective_cwd,
                prompt=prompt,
                timeout_s=timeout_s,
                env={**os.environ, **env} if env else None,
                on_event=on_event,
                should_stop=should_stop,
            )
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(effective_cwd),
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={**os.environ, **env} if env else None,
            )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Copy the artifact back to workdir (where the rest of the pipeline
        # expects it) and discard the isolated temp dir.
        if scratch_cwd is not None:
            _artifact = ARM_ARTIFACT["scratch"]
            _written = scratch_cwd / _artifact
            if _written.is_file():
                shutil.copy2(_written, workdir / _artifact)
            shutil.rmtree(scratch_cwd, ignore_errors=True)
        if _log_fh is not None:
            _log_fh.close()

    if timed_out:
        return ClaudeRun(
            seconds=round(time.time() - t0, 1),
            is_error=True,
            error=f"claude timed out after {timeout_s}s",
        )
    if stopped:
        return ClaudeRun(
            seconds=round(time.time() - t0, 1),
            is_error=True,
            error="stopped at the user's request",
        )

    seconds = round(time.time() - t0, 1)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return ClaudeRun(
            text=proc.stdout[-2000:],
            seconds=seconds,
            is_error=True,
            error=f"unparsable claude output (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-500:]}",
        )

    usage = payload.get("usage") or {}
    # `model` field absent in Claude Code ≥2.1; the resolved model identifier is
    # the first key of `modelUsage` (a dict keyed by canonical model name).
    model_usage = payload.get("modelUsage") or {}
    model_id = next(iter(model_usage), "") or str(payload.get("model", ""))
    return ClaudeRun(
        text=str(payload.get("result", "")),
        session_id=str(payload.get("session_id", "")),
        cost_usd=float(payload.get("total_cost_usd") or 0.0),
        num_turns=int(payload.get("num_turns") or 0),
        tokens_in=int(usage.get("input_tokens") or 0),
        tokens_cache_created=int(usage.get("cache_creation_input_tokens") or 0),
        tokens_cache_read=int(usage.get("cache_read_input_tokens") or 0),
        tokens_out=int(usage.get("output_tokens") or 0),
        seconds=seconds,
        is_error=bool(payload.get("is_error")),
        # A CLI-level failure ("Not logged in") has no api_error_status; its
        # message is the result text.  Leaving it empty blamed the agent.
        error=str(
            payload.get("api_error_status")
            or (payload.get("result") if payload.get("is_error") else "")
            or ""
        ),
        model_id=model_id,
    )


@dataclass
class _StreamedProcess:
    """What the rest of ``run_claude_code`` needs from a streamed run.

    Shaped like ``subprocess.CompletedProcess`` so both paths can be parsed by
    the same code below.
    """

    stdout: str
    stderr: str
    returncode: int


def _stream_claude(
    cmd: list[str],
    cwd: str | Path,
    prompt: str,
    timeout_s: int,
    env: Optional[dict[str, str]],
    on_event,
    should_stop=None,
) -> tuple[_StreamedProcess, bool, bool]:
    """Run *cmd*, handing each ``stream-json`` event to *on_event* as it lands.

    Returns ``(process, timed_out, stopped)``.  ``stdout`` on the returned
    object is only the final ``result`` event, so the caller's JSON parsing is
    unchanged; the events in between have already been delivered.

    A watchdog thread does the killing rather than the read loop, because a run
    that produces no output at all would otherwise never reach a timeout check.
    """
    import threading

    # A pipe would deadlock if the agent wrote more diagnostics than fit in the
    # buffer while we are busy reading stdout.
    stderr_file = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_file,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True,     # so the whole group can be killed at once
    )

    state = {"timed_out": False, "stopped": False}

    def watchdog() -> None:
        deadline = time.time() + timeout_s
        while proc.poll() is None:
            if time.time() >= deadline:
                state["timed_out"] = True
                _kill_group(proc)
                return
            if should_stop is not None and should_stop():
                state["stopped"] = True
                _kill_group(proc)
                return
            time.sleep(0.25)

    guard = threading.Thread(target=watchdog, name="claude-watchdog", daemon=True)
    guard.start()

    final = ""
    try:
        if proc.stdin is not None:
            proc.stdin.write(prompt)
            proc.stdin.close()
        for line in proc.stdout:                      # type: ignore[union-attr]
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                final = line
            try:
                on_event(event)
            except Exception:
                pass          # a listener that throws must not kill the agent
    except (BrokenPipeError, ValueError):
        pass                  # the watchdog killed it mid-write
    finally:
        proc.wait()
        guard.join(timeout=6)
        stderr_file.seek(0)
        stderr = stderr_file.read()
        stderr_file.close()

    return (
        _StreamedProcess(stdout=final, stderr=stderr, returncode=proc.returncode),
        state["timed_out"],
        state["stopped"],
    )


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
    lib_dir: Optional[str | Path] = None,
    expect: Optional[dict] = None,
) -> str:
    """Render the first-turn prompt for *task* in *arm*."""
    names = list(expect or expect_of(task))

    if arm == "scratch":
        contract = SCRATCH_RESULT_CONTRACT.format(names=_quoted_names(names)) if names else ""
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
        nodes=lib_dir or PYIRON_NODES_ROOT,
        index=NODE_INDEX_NAME,
        potentials=POTENTIALS_NAME,
        timeout=exec_timeout_s,
        result_contract=contract,
    )


def normalise_error(error: str, max_chars: int = 4000, max_line: int = 400) -> str:
    """Squeeze a failure message down to something a repair turn can act on.

    A generated workflow once emitted an absolute path repeated between every
    character of a filename; the resulting multi-kilobyte line filled the whole
    error budget and the repair turn saw no signal at all.  Collapsing repeats
    and capping single lines keeps the useful traceback frames in view.
    """
    error = (error or "").strip()
    if not error:
        return ""
    # An absolute path repeated many times keeps its first occurrence only, so
    # whatever was interleaved with it survives.
    for path in set(re.findall(r"/(?:[\w.\-+]+/){2,}[\w.\-+]*", error)):
        if error.count(path) < 3:
            continue
        cut = error.index(path) + len(path)
        error = error[:cut] + error[cut:].replace(path, "")
    lines = []
    for line in error.splitlines():
        lines.append(line if len(line) <= max_line else line[: max_line - 1] + "…")
    error = "\n".join(lines)
    if len(error) <= max_chars:
        return error
    # Keep both ends: the head names the failing stage, the tail the exception.
    head, tail = max_chars // 3, max_chars - max_chars // 3
    return f"{error[:head]}\n…[truncated]…\n{error[-tail:]}"


def repair_prompt(
    stage: str,
    error: str,
    arm: str = "aiflow",
    lib_dir: Optional[str | Path] = None,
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
        nodes=lib_dir or PYIRON_NODES_ROOT,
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
    "time, and `core` / `pyiron_nodes` remain off limits."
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
    expect: Optional[dict] = None,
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


@dataclass
class ValidationResult:
    """Verdict of the five-tier ladder for one generated file."""

    syntax_ok: bool = False
    constructs_ok: bool = False
    executes_ok: bool = False
    plausible_ok: bool = False
    roundtrip_ok: bool = False
    stage: str = "syntax_fail"
    error: str = ""
    n_nodes: int = 0
    n_edges: int = 0
    wf_name: str = ""
    stdout_tail: str = ""
    #: Named results extracted for the ``plausible`` tier, ``{}`` when unscored.
    measured: dict[str, Any] = field(default_factory=dict)
    #: Graph-quality metrics; -1 when not checked (e.g. executes tier was not reached).
    c1_violations: int = -1   # terminal nodes with more than one output port
    c2_violations: int = -1   # edges that skip at least one topological layer

    @property
    def complete(self) -> bool:
        return self.stage == "complete"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stage_from_flags(*flags: bool) -> str:
    for name, ok in zip(STAGES, flags):
        if not ok:
            return f"{name}_fail"
    return "complete"


def check_syntax(source: str) -> tuple[bool, str]:
    """Tier 1 — pure parse, no execution."""
    try:
        ast.parse(source)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno}, offset {exc.offset})"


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


def check_plausible(
    values: dict[str, Any], expect: dict[str, Any]
) -> tuple[bool, str]:
    """Tier 4 — are the named results physically sensible?

    *expect* maps a result name to an inclusive ``(low, high)`` range.  A missing
    name, a non-numeric value and an out-of-range value all fail, each with a
    message aimed at the repair turn.  An empty *expect* passes: unscored tasks
    are not penalised.
    """
    if not expect:
        return True, ""

    problems = []
    for name, bounds in expect.items():
        low, high = float(bounds[0]), float(bounds[1])
        if name not in values or values[name] is None:
            problems.append(
                f"`{name}` was not found — expected it in the range "
                f"[{low:g}, {high:g}]."
            )
            continue
        try:
            value = float(values[name])
        except (TypeError, ValueError):
            problems.append(f"`{name}` is {values[name]!r}, which is not a number.")
            continue
        if not (low <= value <= high):
            problems.append(
                f"`{name}` = {value:g} lies outside the physically expected range "
                f"[{low:g}, {high:g}]."
            )

    if problems:
        return False, "Implausible result:\n  " + "\n  ".join(problems)
    return True, ""


def validate_workflow_file(
    path: str | Path,
    timeout_s: int = 300,
    arm: str = "aiflow",
    expect: Optional[dict] = None,
    stop_after: str = "roundtrip",
) -> ValidationResult:
    """Run the ladder on *path*, up to and including *stop_after*.

    Tier 1 runs here; tiers 2–5 run in a fresh child process so a hanging or
    process-killing artifact cannot take the benchmark down with it.

    Parameters
    ----------
    arm :
        ``"aiflow"`` validates a workflow module, ``"scratch"`` a plain-Python
        ``main()`` program.
    expect :
        Acceptance ranges for the ``plausible`` tier; empty or ``None`` makes
        that tier pass.
    stop_after :
        Highest tier to check, one of :data:`STAGES`.  The default runs all
        five, which is what the benchmark measures.  The GUI assistant passes
        ``"constructs"`` when the user asked for a check that must never execute
        generated code.  Tiers above the requested one are left ``False`` and
        the verdict is ``"complete"`` once the requested tier passes.
    """
    if stop_after not in STAGES:
        raise ValueError(f"stop_after must be one of {STAGES}, got {stop_after!r}")
    # Absolute: the child runs with cwd=path.parent, so a relative path would
    # be re-resolved against the wrong directory.
    path = Path(path).resolve()
    if not path.is_file():
        return ValidationResult(stage="constructs_fail", error=f"no such file: {path}")

    source = path.read_text(encoding="utf-8", errors="replace")
    syntax_ok, syntax_err = check_syntax(source)
    if not syntax_ok:
        return ValidationResult(stage="syntax_fail", error=syntax_err)

    if stop_after == "syntax":
        return ValidationResult(syntax_ok=True, stage="complete")

    # Cheap static gate, before paying for a child process.
    if arm == "scratch":
        clean, why = check_no_framework_imports(source)
        if not clean:
            return ValidationResult(syntax_ok=True, stage="constructs_fail", error=why)

    with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as fh:
        verdict_path = Path(fh.name)

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cmd = [
        sys.executable, "-m", "pyiron_ai.workflow_bench",
        "--validate", str(path),
        "--out", str(verdict_path),
        "--arm", arm,
        "--stop-after", stop_after,
    ]
    if expect:
        cmd += ["--expect", json.dumps({k: list(v) for k, v in expect.items()})]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=str(path.parent),
        start_new_session=True,      # own process group → we can kill grandchildren
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, _ = proc.communicate()
        verdict_path.unlink(missing_ok=True)
        return ValidationResult(
            syntax_ok=True,
            # With stop_after="constructs" nothing was ever run, so blaming the
            # executes tier would be wrong.
            stage="constructs_fail" if stop_after == "constructs" else "executes_fail",
            error=f"TimeoutError: it did not finish within {timeout_s}s",
            stdout_tail=(out or "")[-1500:],
        )

    try:
        data = json.loads(verdict_path.read_text())
    except Exception:
        verdict_path.unlink(missing_ok=True)
        return ValidationResult(
            syntax_ok=True,
            stage="constructs_fail",
            error="validator child produced no verdict:\n" + (out or "")[-2000:],
            stdout_tail=(out or "")[-1500:],
        )
    verdict_path.unlink(missing_ok=True)

    data["syntax_ok"] = True
    data.setdefault("stdout_tail", (out or "")[-1500:])
    return ValidationResult(**{k: v for k, v in data.items() if k in ValidationResult.__annotations__})


def validate_workflow_source(
    code: str,
    timeout_s: int = 300,
    arm: str = "aiflow",
    expect: Optional[dict] = None,
    stop_after: str = "roundtrip",
    workdir: str | Path | None = None,
) -> ValidationResult:
    """Run the ladder on workflow *code* held in memory.

    The GUI assistant validates what the model just wrote, which never lives on
    disk as a benchmark artifact.  The code is written to ``workflow.py`` in
    *workdir* (a fresh temporary directory when omitted, kept for the caller to
    inspect when given) and handed to :func:`validate_workflow_file`, so both
    callers are scored by exactly the same ladder.
    """
    if workdir is None:
        tmp = tempfile.mkdtemp(prefix="aiflow_validate_")
        target = Path(tmp) / "workflow.py"
    else:
        target = Path(workdir) / "workflow.py"
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return validate_workflow_file(
        target,
        timeout_s=timeout_s,
        arm=arm,
        expect=expect,
        stop_after=stop_after,
    )


def _kill_group(proc: subprocess.Popen) -> None:
    """Terminate the child *and* anything it spawned."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            continue


# ---- child-process side ---------------------------------------------------- #


def _short_traceback(limit: int = 3000) -> str:
    """The current traceback within *limit* chars, cut between whole lines.

    Keeps the header and outermost frame plus as many innermost frames as fit;
    a plain tail cut started mid-line and dropped the frame that failed.
    """
    import traceback

    tb = traceback.format_exc()
    if len(tb) <= limit:
        return tb
    lines = tb.splitlines()
    head, marker = lines[:3], "  … [middle frames omitted] …"
    size = sum(len(line) + 1 for line in head) + len(marker) + 1
    tail: list[str] = []
    for line in reversed(lines[3:]):
        if size + len(line) + 1 > limit:
            break
        tail.append(line)
        size += len(line) + 1
    return "\n".join([*head, marker, *reversed(tail)])


def _results_equal(a: Any, b: Any) -> Optional[bool]:
    """Compare two ``wf.run()`` results; ``None`` when they are not comparable."""
    try:
        import numpy as np
        import pandas as pd

        if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
            return a.shape == b.shape and list(a.columns) == list(b.columns)
        if isinstance(a, (np.ndarray, list, tuple)) and isinstance(b, (np.ndarray, list, tuple)):
            aa, bb = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
            if aa.shape != bb.shape:
                return False
            try:
                return bool(np.allclose(np.asarray(a, float), np.asarray(b, float)))
            except (TypeError, ValueError):
                return None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) <= 1e-8 * max(1.0, abs(float(a)))
        if a is None and b is None:
            return True
        if type(a) is not type(b):
            return False
        return None
    except Exception:
        return None


def _import_workflow_module(path: Path):
    """Import *path* under its own stem so ``wf.save()`` emits resolvable imports.

    ``Graph.save_as_code`` writes ``from <module> import <NodeClass>`` for nodes
    defined in the workflow file itself.  Importing the file as ``workflow``
    (its stem) with its directory on ``sys.path`` is what makes the tier-4
    reload find those classes again.
    """
    import importlib.util

    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    name = path.stem
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def extract_named_results_aiflow(wf, names) -> dict[str, Any]:
    """Read the outputs of the nodes whose *labels* are *names*.

    The generation prompt tells the agent to put each scored result on its own
    node labelled exactly as the task named it, so a label lookup in the graph is
    all that is needed.  A node with several outputs contributes its first port;
    a name with no matching node is simply absent from the result, which
    :func:`check_plausible` reports as a missing value.
    """
    found: dict[str, Any] = {}
    try:
        nodes = wf._graph.nodes
    except Exception:
        return found

    for name in names:
        node = nodes.get(name) if hasattr(nodes, "get") else None
        if node is None:
            continue
        try:
            ports = list(node.outputs.keys())
            # Prefer a port named like the request, else the node's only/first one.
            port = name if name in ports else (ports[0] if ports else None)
            if port is not None:
                found[name] = node.outputs[port].value
        except Exception:
            continue
    return found


def _validate_child(
    path: Path,
    expect: Optional[dict] = None,
    stop_after: str = "roundtrip",
) -> dict[str, Any]:
    """Tiers 2–5 for the **aiflow** arm, inside the throwaway child process.

    *stop_after* names the highest tier to check; once it passes the verdict is
    ``"complete"`` and the remaining tiers are left ``False``.
    """
    import io
    import contextlib

    from core import Workflow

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

    # ── tier 2 — import and find a wired Workflow ────────────────────────────
    try:
        with contextlib.redirect_stdout(buf):
            module = _import_workflow_module(path)
        wf = getattr(module, "wf", None)
        if not isinstance(wf, Workflow):
            result["error"] = (
                "The module imported but left no module-level `wf` bound to a "
                f"core.Workflow (found {type(wf).__name__})."
            )
            return result
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["constructs_ok"] = True
    result["stage"] = "executes_fail"
    result["wf_name"] = wf.name
    try:
        result["n_nodes"] = len(wf._graph.nodes)
        result["n_edges"] = len(wf._graph.edges)
    except Exception:
        pass
    result["c1_violations"] = count_c1_violations(wf)
    result["c2_violations"] = count_c2_violations(wf)

    if stop_after == "constructs":
        result["stage"] = "complete"
        return result

    # ── tier 3 — execute ─────────────────────────────────────────────────────
    try:
        with contextlib.redirect_stdout(buf):
            first = wf.run()
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["executes_ok"] = True
    result["stage"] = "plausible_fail"
    result["c1_violations"] = count_c1_violations(wf)
    result["c2_violations"] = count_c2_violations(wf)

    # ── tier 4 — is the answer physically sensible? ──────────────────────────
    measured = extract_named_results_aiflow(wf, list(expect)) if expect else {}
    result["measured"] = _jsonable(measured)

    if stop_after == "executes":
        result["stage"] = "complete"
        return result

    ok, why = check_plausible(measured, expect)
    if not ok:
        result["error"] = why
        return result

    result["plausible_ok"] = True
    result["stage"] = "roundtrip_fail"

    if stop_after == "plausible":
        result["stage"] = "complete"
        return result

    # ── tier 5 — save / load / re-run ────────────────────────────────────────
    try:
        with contextlib.redirect_stdout(buf):
            tmpdir = tempfile.mkdtemp(prefix="aiflow_roundtrip_")
            saved = wf.save(tmpdir)
            reloaded = Workflow.load(saved)
            second = reloaded.run()
        same = _results_equal(first, second)
        if same is False:
            result["error"] = (
                "Round-trip mismatch: the reloaded workflow produced a different "
                f"result.\n  before: {first!r:.400}\n  after:  {second!r:.400}"
            )
            return result
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["roundtrip_ok"] = True
    result["stage"] = "complete"
    return result


def _jsonable(values: dict[str, Any]) -> dict[str, Any]:
    """Coerce extracted results to something ``json.dumps`` will accept."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            out[key] = repr(value)[:200]
    return out


def _validate_child_scratch(
    path: Path,
    expect: Optional[dict] = None,
    stop_after: str = "roundtrip",
) -> dict[str, Any]:
    """Tiers 2–5 for the **scratch** arm, inside the throwaway child process.

    Tier 5 is the plain-Python analogue of aiflow's save/load round-trip: the
    program is re-executed from its file in a *fresh* interpreter and must give
    the same answer.  Both arms are therefore scored on the same question — does
    the persisted artifact reproduce the result — which is what makes the two
    ladders comparable.
    """
    import io
    import contextlib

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
                return None       # non-numeric → _results_equal returns None → pass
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

    *Reused* = distinct names imported from ``pyiron_nodes.*``.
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
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("pyiron_nodes"):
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
        1 for line in diff
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    )


# --------------------------------------------------------------------------- #
#  Graph-quality metrics — C1/C2 violation counters                           #
# --------------------------------------------------------------------------- #


def count_c1_violations(wf) -> int:
    """Count terminal (sink) nodes that expose more than one output port.

    C1 from ``workflow_optimization_guide.md``: every terminal node must expose
    exactly ONE output.  Counted *structurally* — number of output ports, not
    whether each port has a value — to stay meaningful before and after a run.
    Returns -1 on any graph-access error.
    """
    try:
        graph = wf._graph
        sources = {e.source for e in graph.edges}
        violations = 0
        for label, node in graph.nodes.items():
            if label in sources:
                continue
            try:
                if len(list(node.outputs.keys())) > 1:
                    violations += 1
            except Exception:
                continue
        return violations
    except Exception:
        return -1


def _topological_layers(graph) -> dict:
    """Map each node label to its BFS depth from all source nodes."""
    in_degree: dict[str, int] = {label: 0 for label in graph.nodes}
    children: dict[str, list[str]] = {label: [] for label in graph.nodes}
    for edge in graph.edges:
        in_degree[edge.target] = in_degree.get(edge.target, 0) + 1
        children[edge.source].append(edge.target)
    queue = [label for label, deg in in_degree.items() if deg == 0]
    layer: dict[str, int] = {label: 0 for label in queue}
    while queue:
        nxt: list[str] = []
        for node in queue:
            for child in children[node]:
                layer[child] = max(layer.get(child, 0), layer[node] + 1)
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    nxt.append(child)
        queue = nxt
    return layer


def count_c2_violations(wf) -> int:
    """Count edges that skip at least one topological layer (N to N+2 or beyond).

    C2 from ``workflow_optimization_guide.md``: no edge may connect nodes more
    than one layer apart.  Returns -1 on any graph-access error.
    """
    try:
        layers = _topological_layers(wf._graph)
        return sum(
            1 for e in wf._graph.edges
            if layers.get(e.target, 0) - layers.get(e.source, 0) > 1
        )
    except Exception:
        return -1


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
    lib_root = str(PYIRON_NODES_ROOT)
    harness = str(Path(__file__).resolve())
    frames = _TB_FRAME.findall(error)

    for frame in reversed(frames):
        path = str(Path(frame).resolve()) if frame.startswith("/") else frame
        if artifact and path == artifact:
            return "agent"
        if Path(path).name in ARM_ARTIFACT.values():
            return "agent"
        if path == harness or Path(path).name == Path(harness).name:
            return "harness"
        if path.startswith(lib_root) or f"/{PYIRON_NODES_ROOT.name}/" in path:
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
    #: ``pyiron_nodes``), ``"agent"`` (inside the generated artifact),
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
    gen_tokens_in: int = 0            # fresh (non-cached) input tokens
    gen_tokens_cache_created: int = 0  # tokens written to prompt cache
    gen_tokens_cache_read: int = 0     # tokens read from prompt cache
    gen_tokens_out: int = 0            # output tokens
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


def save_outcome(task_dir, outcome: BenchOutcome) -> Optional[str]:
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
    task: Optional[str] = None,
    arm: Optional[str] = None,
    run_tag: Optional[str] = None,
) -> Optional[BenchOutcome]:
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
    effort: Optional[str] = None,
) -> dict:
    """Write ``freeze_manifest.json`` to *run_dir* before any tasks are launched.

    Captures everything an independent reviewer would need to reproduce the run:
    git commit hashes for both source repos, SHA-256 digests of every prompt
    template and reference document, and the API/harness parameters.

    ``model_id_actual`` is left ``null`` and back-filled by
    :func:`update_freeze_manifest_model_id` once the first Claude Code response
    arrives with the resolved model identifier.
    """
    import hashlib
    import datetime

    def _git_rev(cwd: Path) -> str:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
            ).decode().strip()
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
        "pyiron_nodes_commit": _git_rev(PYIRON_NODES_ROOT),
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
        "claude_md_sha256": _sha256_file(AIFLOW_ROOT / "CLAUDE.md"),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "freeze_manifest.json"
    _replace_atomically(
        manifest_path,
        lambda tmp: tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8"),
    )

    # Snapshot the workflow guide alongside the manifest so the run is
    # self-contained even if the file is later edited.
    frozen_dir = run_dir / "frozen_inputs"
    frozen_dir.mkdir(exist_ok=True)
    if WORKFLOW_GUIDE.is_file():
        _replace_atomically(
            frozen_dir / WORKFLOW_GUIDE.name,
            lambda tmp: shutil.copy2(WORKFLOW_GUIDE, tmp),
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
        scored = sub[sub["scored"] == True] if "scored" in sub.columns else sub.iloc[0:0]  # noqa: E712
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
                round(float(solved["repair_cycles"].mean()), 2) if len(solved) else float("nan")
            )
            row["median_repairs_when_solved"] = (
                float(solved["repair_cycles"].median()) if len(solved) else float("nan")
            )
            row["max_repairs_used"] = int(sub["repair_cycles"].max())
        if "hit_repair_cap" in sub:
            row["hit_repair_cap"] = int(sub["hit_repair_cap"].sum())

        if {"n_reused_nodes", "n_new_nodes"} <= set(sub.columns):
            reused, new = float(sub["n_reused_nodes"].sum()), float(sub["n_new_nodes"].sum())
            total = reused + new
            row["node_reuse_pct"] = round(100.0 * reused / total, 1) if total else float("nan")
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

        for col, label in (("total_seconds", "total_seconds"), ("cost_usd", "cost_usd")):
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
                round(100.0 * read / (read + fresh), 1) if read + fresh else float("nan")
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


def find_freeze_manifest(df) -> Optional[Path]:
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
        ("model requested / resolved",
         f"{manifest.get('model_alias')} / {manifest.get('model_id_actual')}"),
        ("effort", manifest.get("effort")),
        ("claude code", manifest.get("claude_code_version")),
        ("aiflow commit", _short("aiflow_commit")),
        ("pyiron_nodes commit", _short("pyiron_nodes_commit")),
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
        + (f"   models: {', '.join(sorted(set(df['model'])))}" if df is not None and "model" in df else ""),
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
        ("node_reuse_pct", "pyiron_nodes reuse share", "{:.1f}%"),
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
        from pyiron_ai.bench_stats import repair_curve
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
        lines += ["", "aiflow vs. from scratch (same tasks, same model, same budget):", ""]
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
                cells.append(f"{fmt.format(value):>12}" if value == value else f"{'—':>12}")
            lines.append(f"  {label:<16}" + "".join(cells))

    model_rows = stats[stats["group"].str.startswith("model=")]
    if len(model_rows):
        lines += ["", "Per model:"]
        cols = ["group", "n_tasks", "executes_first_pct", "executes_final_pct",
                "plausible_final_pct", "mean_repairs_when_solved", "cost_usd"]
        cols = [c for c in cols if c in model_rows.columns]
        lines.append(model_rows[cols].to_string(index=False))

    per_tier = stats[~stats["group"].str.startswith(("overall", "arm=", "model="))]
    if len(per_tier):
        lines += ["", "Per tier:"]
        cols = ["group", "n_tasks", "n_scored", "syntax_final_pct", "constructs_final_pct",
                "executes_final_pct", "plausible_final_pct", "roundtrip_final_pct",
                "mean_repairs_when_solved"]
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
    ``pyironflow.gui_utilities``), so the column names matter: renaming them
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
        c for c in out.columns
        if c.startswith(MEASURED_PREFIX) and c != "measured_json"
    )
    columns = [c for c in TASK_TABLE_COLUMNS if c in out.columns] + measured
    return out[columns].reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Command line                                                                #
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validate", metavar="FILE", help="internal: run tiers 2-5 on FILE")
    parser.add_argument("--out", metavar="JSON", help="internal: where to write the verdict")
    parser.add_argument("--arm", default="aiflow", choices=list(ARMS),
                        help="internal: which ladder to apply to --validate FILE")
    parser.add_argument("--expect", metavar="JSON", default="",
                        help="internal: {name: [lo, hi]} acceptance ranges for the plausible tier")
    parser.add_argument("--stop-after", default="roundtrip", choices=list(STAGES),
                        help="internal: highest tier to check on --validate FILE")
    parser.add_argument("--run", "--smoke", dest="smoke", action="store_true",
                        help="live end-to-end run")
    parser.add_argument("--arms", default="aiflow", choices=[*ARMS, "both"],
                        help="which arm(s) to run")
    parser.add_argument("--tier", default="generic", choices=[*TASK_SUITE, "all"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--exec-timeout", type=int, default=300)
    parser.add_argument("--workdir", default="bench_runs")
    parser.add_argument("--no-variant", action="store_true",
                        help="skip the follow-up-edit turn on solved tasks")
    parser.add_argument("--no-chat", action="store_true",
                        help="skip saving per-turn chat logs (chat_gen.jsonl etc.)")
    parser.add_argument("--allow-reference-workflows", action="store_true",
                        help="do NOT hide pyiron_nodes/Workflows/ from the agent")
    parser.add_argument("--effort", default=None,
                        choices=["low", "medium", "high", "max"],
                        help="reasoning effort level forwarded as --effort to claude "
                             "(default: omitted — CLI uses its own default)")
    parser.add_argument("--repeats", type=int, default=1, metavar="N",
                        help="number of independent repetitions per cell (default: 1); "
                             "each rep is saved to <workdir>/<config>/rep_NNN/ and "
                             "results are aggregated across all reps at the end; "
                             "raising it later only pays for the new repetitions")
    parser.add_argument("--rep-index", type=int, default=None, metavar="N",
                        help="run only repetition N into <workdir>/<config>/rep_NNN; "
                             "this is how a Slurm array fans repetitions out, one "
                             "array task per repetition, all sharing one config "
                             "directory so --aggregate can find them afterwards")
    parser.add_argument("--no-resume", action="store_true",
                        help="re-run every task even if its directory already holds a "
                             "finished result; by default a completed task is reused "
                             "and costs nothing, so growing --repeats only pays for "
                             "the new repetitions")
    parser.add_argument("--aggregate", metavar="DIR",
                        help="post-hoc: load rep_*/results.csv under DIR and write "
                             "stats_per_cell.csv; does not run any tasks")
    parser.add_argument("--optimize", action="store_true",
                        help="after a task reaches complete, run one LLM turn applying "
                             "workflow_optimization_guide.md, then re-validate "
                             "(aiflow arm only; scratch arm is skipped)")
    args = parser.parse_args(argv)

    if args.validate:
        try:
            expect = json.loads(args.expect) if args.expect else {}
            child = _validate_child_scratch if args.arm == "scratch" else _validate_child
            verdict = child(Path(args.validate), expect, args.stop_after)
        except BaseException:
            verdict = {
                "syntax_ok": True,
                "constructs_ok": False,
                "executes_ok": False,
                "plausible_ok": False,
                "roundtrip_ok": False,
                "stage": "constructs_fail",
                "error": _short_traceback(),
            }
        payload = json.dumps(verdict)
        if args.out:
            Path(args.out).write_text(payload)
        else:
            print(payload)
        return 0

    if args.aggregate:
        from pyiron_ai.bench_stats import aggregate_repeats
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
        from pyiron_nodes.benchmark import WorkflowAgent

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
            "arm", "tier", "stage_first", "final_stage", "repair_cycles",
            "n_nodes", "n_edges", "composed", "n_reused_nodes", "n_new_nodes",
            "loc", "blamed_on", "timed_out", "variant_ok", "variant_diff_loc",
            "measured_json", "total_seconds", "num_turns", "cost_usd",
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
                    result = agent.outputs.result.value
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
                f"  python -m pyiron_ai.workflow_bench --aggregate {root}"
            )
        elif n_reps > 1:
            from pyiron_ai.bench_stats import aggregate_repeats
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
