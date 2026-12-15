"""What each arm of the benchmark is given, and under which limits.

Both arms (:data:`ARMS`) get the same harness, model, wall clock
(:data:`AGENT_TIMEOUT_S`) and spend cap (:data:`AGENT_BUDGET_USD`).  This module
builds what differs between them: the node-library mirror the aiflow arm reads
(:func:`build_node_library_mirror`, without the library's reference workflows),
the third-party stack the scratch arm reads instead, the ``NODE_INDEX.md`` and
``POTENTIALS.md`` seeded into the aiflow arm's working directory, each arm's
prompt set and prompt values, the task text with its result contract, and the
file-access :class:`~aiflow.ai.harness.Policy` (:func:`arm_policy`).
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
import sysconfig
import tempfile
from pathlib import Path

from aiflow.ai.harness import Policy
from aiflow.ai.loop import GUIDES_DIR as AIFLOW_GUIDES_DIR
from aiflow.ai.loop import (
    PromptSet,
    library_prompt_values,
    load_prompt_set,
)
from aiflow.ai.node_index import render_node_index
from aiflow.ai.node_index import write_node_index as _write_node_index
from aiflow.discovery import DiscoveryConfig, NodeDiscovery, NodeLibrary

# --------------------------------------------------------------------------- #
#  Repository locations                                                        #
# --------------------------------------------------------------------------- #

AIFLOW_ROOT = Path(__file__).resolve().parents[3]  # …/aiflow

#: Import name of the node library the task suite is written for.
LIBRARY_NAME = "aiflow_nodes"


class BenchDiscovery(NodeDiscovery):
    """Node discovery as the benchmark's agent sees it.

    The library the task suite is written for, installed as a plugin, and
    nothing of the operator's: no other plugin and no ``discovery`` settings,
    so a score cannot depend on whose machine ran it.  Its modules are those
    the mirror keeps (:data:`MIRROR_EXCLUDE`), so the index never advertises
    the harness, even when the agent reads the live library.
    """

    def __init__(self):
        super().__init__(DiscoveryConfig())

    def libraries(self) -> list[NodeLibrary]:
        return [lib for lib in super().libraries() if lib.name == LIBRARY_NAME]

    def modules(self, library: str) -> list[str]:
        return [
            module
            for module in super().modules(library)
            if f"{module.rpartition('.')[2]}.py" not in MIRROR_EXCLUDE_SET
        ]


#: The library, from :mod:`aiflow.discovery`; ``None`` when it is not
#: installed.
LIBRARY = next(iter(BenchDiscovery().libraries()), None)

#: The library's source tree.  Without the plugin, a sibling checkout is
#: assumed, which need not exist.
NODE_LIBRARY_ROOT = (
    LIBRARY.root
    if LIBRARY
    else AIFLOW_ROOT.parent / "aiflow_nodes" / "src" / LIBRARY_NAME
)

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
MIRROR_EXCLUDE = ("benchmark.py", "__pycache__", ".git", ".ipynb_checkpoints", "tests")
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
        Directory to give the agent as a readable root of its policy.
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
    """Package sources the scratch arm may read, each a readable root.

    The scratch arm needs to read the third-party stack it has to drive by
    hand — the counterpart of the aiflow arm's access to the node library.
    Granting the whole of :data:`SITE_PACKAGES` is the obvious way to do that
    and it is wrong, because the aiflow stack is installed into that same
    directory: that one readable root also hands over :data:`SCRATCH_HIDDEN`, which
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
    """:func:`aiflow.ai.node_index.render_node_index` of :class:`BenchDiscovery`,
    with the library shown at *lib_dir* (the mirror, or the live library)."""
    return render_node_index(BenchDiscovery(), lambda library: Path(lib_dir))


def write_node_index(lib_dir: str | Path, workdir: str | Path) -> Path:
    """Drop :func:`build_node_index` into *workdir* as ``NODE_INDEX.md``.

    The agent's own working directory is used rather than the library mirror so
    that the contaminated (``allow_reference_workflows``) condition, which points
    at the live repository, does not get a generated file written into it.
    """
    return _write_node_index(BenchDiscovery(), workdir, lambda library: Path(lib_dir))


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
    mirror)."""
    root = Path(lib_dir)
    if LIBRARY is not None:
        return dataclasses.replace(LIBRARY, root=root)
    return NodeLibrary(LIBRARY_NAME, root, "plugin")


def arm_prompt_values(arm: str, lib_dir: str | Path, timeout_s: int) -> dict[str, str]:
    """The template values of *arm* beyond what the loop fills in itself.

    Library-specific text reaches the aiflow arm only through
    :func:`aiflow.ai.loop.library_prompt_values`, as it does in the assistant.
    """
    if arm == "scratch":
        return {"timeout": str(timeout_s), "lib_roots": scratch_lib_roots_text()}
    return {**library_prompt_values([arm_library(lib_dir)]), "timeout": str(timeout_s)}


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
