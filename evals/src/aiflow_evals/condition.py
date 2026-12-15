"""What a benchmark run measures under: :class:`RunCondition`.

Everything that can change a measurement is a field of :class:`RunCondition`.
The run tag that names a run's directory and decides which results a resumed
run may reuse is derived from it, and so is the freeze manifest written beside
every result.  There is no second list of settings to keep in step: a setting
that is not a field cannot change the tag, and every field does.

:func:`build_condition` is the one place a condition is made from the settings
of a run, reading the prompts, guides and library a run actually hands out.

The run directory is laid out as ``<work dir>/<tag>/rep_NNN/<arm>/<task>``:
:func:`default_workdir` is the work dir and :func:`task_dirname` a task's
directory name.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiflow.ai.harness import get_harness
from aiflow.ai.loop import WORKFLOW_GUIDE, WORKFLOW_OPT_GUIDE, PromptSet
from aiflow.ai.node_index import NODE_INDEX_NAME
from aiflow.core.settings import storage_paths
from aiflow_evals import arm_setup
from aiflow_evals.ladder import LADDER_VERSION

#: The record of the condition a task ran under, in its task directory.
MANIFEST_NAME = "freeze_manifest.json"


@dataclass(frozen=True)
class RunCondition:
    """Everything that changes what a benchmark run measures.

    Attributes
    ----------
    harness, harness_version :
        The harness that runs the agent (:func:`aiflow.ai.harness.get_harness`)
        and its :meth:`~aiflow.ai.harness.Harness.version`.
    model, effort :
        What the harness is asked for; the model the provider actually ran is
        recorded per result row.
    prompt_sets :
        ``arm -> (prompt-set id, sha256)`` for every arm.
    guides_sha256 :
        The guides the aiflow arm reads: ``llm_workflow_guide.md`` and
        ``workflow_optimization_guide.md``.
    task_text_sha256 :
        What the benchmark adds to each task's text: the arms' result
        contracts and the pointer to the potentials catalogue.
    library_sha256 :
        The node library the aiflow arm reads (the mirror, or the live library
        in the reference condition, with the reference workflows it grants)
        and the catalogues seeded into its workspace: ``NODE_INDEX.md`` and
        ``POTENTIALS.md``.
    policy :
        Both arms' file access in words, without host paths
        (:func:`aiflow_evals.arm_setup.describe_policy`).
    ladder_version :
        How the validation ladder judges an artifact
        (:data:`aiflow_evals.ladder.LADDER_VERSION`).
    max_repairs, exec_timeout_s, agent_timeout_s, budget_usd :
        The repair budget, the validation timeout, and the agent's wall clock
        and spend cap per turn.
    run_variant, run_optimize :
        Whether the follow-up edit and the optimization turn run.
    allow_reference_workflows :
        Whether the agent reads the live library and its reference workflows.
    """

    harness: str
    harness_version: str
    model: str
    effort: str | None
    prompt_sets: Mapping[str, tuple[str, str]]
    guides_sha256: str
    task_text_sha256: str
    library_sha256: str
    policy: str
    ladder_version: int
    max_repairs: int
    exec_timeout_s: int
    agent_timeout_s: int
    budget_usd: float | None
    run_variant: bool
    run_optimize: bool
    allow_reference_workflows: bool

    def manifest(self) -> dict[str, Any]:
        """The condition as JSON-ready data; :meth:`from_manifest` reads it back."""
        record = dataclasses.asdict(self)
        record["prompt_sets"] = {
            arm: list(entry) for arm, entry in sorted(self.prompt_sets.items())
        }
        return record

    @classmethod
    def from_manifest(cls, record: Mapping[str, Any]) -> RunCondition:
        """The condition :meth:`manifest` described."""
        return cls(
            **{
                **record,
                "prompt_sets": {
                    arm: tuple(entry) for arm, entry in record["prompt_sets"].items()
                },
            }
        )

    def tag(self) -> str:
        """A short directory name for the condition: the harness and model,
        readable, and a digest of every field."""
        digest = hashlib.sha256(
            json.dumps(self.manifest(), sort_keys=True).encode()
        ).hexdigest()[:10]
        return f"{slugify(self.harness, 12)}-{slugify(self.model, 24)}_{digest}"

    def write_manifest(self, directory: str | Path) -> Path:
        """Write :meth:`manifest` to ``freeze_manifest.json`` in *directory*."""
        path = Path(directory) / MANIFEST_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.manifest(), indent=2), encoding="utf-8")
        return path


def _digest(parts) -> str:
    """sha256 over ``(name, bytes)`` pairs, each part delimited."""
    digest = hashlib.sha256()
    for name, data in parts:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def _file_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def _tree_digest(root: Path) -> str:
    """The content of every file under *root*, by path relative to it.

    Leaves out what the mirror and the node index leave out
    (:data:`~aiflow_evals.arm_setup.MIRROR_EXCLUDE`), such as the
    ``__pycache__`` a run's own imports write into the live library."""
    files = (
        sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and not arm_setup.MIRROR_EXCLUDE_SET.intersection(p.parts)
        )
        if root.is_dir()
        else []
    )
    return _digest((p.relative_to(root).as_posix(), p.read_bytes()) for p in files)


def library_digest(lib_dir: str | Path) -> str:
    """The node library the aiflow arm reads, and the catalogues seeded beside it.

    Independent of where *lib_dir* lies, so two copies of one library give one
    digest: the node index names its own root, which is left out.  The live
    library also covers :data:`~aiflow_evals.arm_setup.REFERENCE_WORKFLOWS`,
    which the reference condition lets the agent read.
    """
    root = Path(lib_dir).resolve()
    index = arm_setup.build_node_index(root) if root.is_dir() else ""
    parts = [
        ("library", _tree_digest(root).encode()),
        (NODE_INDEX_NAME, index.replace(str(root), "<library>").encode()),
        (arm_setup.POTENTIALS_NAME, arm_setup.build_potential_index().encode()),
    ]
    if arm_setup.uses_reference_workflows(lib_dir):
        parts.append(
            ("workflows", _tree_digest(arm_setup.REFERENCE_WORKFLOWS).encode())
        )
    return _digest(parts)


def task_text_digest() -> str:
    """What the benchmark adds to a task before the agent reads it
    (:func:`~aiflow_evals.arm_setup.task_text`)."""
    texts = [
        *sorted(arm_setup.RESULT_CONTRACT.items()),
        ("potentials", arm_setup.POTENTIALS_NOTE),
    ]
    return _digest((name, text.encode()) for name, text in texts)


def guides_digest(guides=None) -> str:
    """The guides the aiflow arm is pointed at; *guides* replaces the list."""
    paths = guides or (WORKFLOW_GUIDE, WORKFLOW_OPT_GUIDE)
    return _digest((Path(p).name, _file_bytes(Path(p))) for p in paths)


def build_condition(
    *,
    harness: str,
    model: str,
    effort: str | None,
    lib_dir: str | Path,
    max_repairs: int,
    exec_timeout_s: int,
    agent_timeout_s: int,
    budget_usd: float | None,
    run_variant: bool,
    run_optimize: bool,
    prompt_sets: Mapping[str, PromptSet] | None = None,
    guides=None,
) -> RunCondition:
    """The condition of a run with these settings, read from what it hands out.

    *lib_dir* is the node library the aiflow arm reads; the live library is the
    reference condition.  *prompt_sets* (``arm -> PromptSet``) and *guides*
    replace what the arms use, for a caller that hands out something else.
    """
    sets = prompt_sets or {arm: arm_setup.arm_prompt_set(arm) for arm in arm_setup.ARMS}
    return RunCondition(
        harness=harness,
        harness_version=get_harness(harness).version(),
        model=model,
        effort=effort or None,
        prompt_sets={arm: (ps.id, ps.sha256) for arm, ps in sorted(sets.items())},
        guides_sha256=guides_digest(guides),
        task_text_sha256=task_text_digest(),
        library_sha256=library_digest(lib_dir or arm_setup.NODE_LIBRARY_ROOT),
        policy=arm_setup.describe_policy(lib_dir),
        ladder_version=LADDER_VERSION,
        max_repairs=int(max_repairs),
        exec_timeout_s=int(exec_timeout_s),
        agent_timeout_s=int(agent_timeout_s),
        budget_usd=None if budget_usd is None else float(budget_usd),
        run_variant=bool(run_variant),
        run_optimize=bool(run_optimize),
        allow_reference_workflows=arm_setup.uses_reference_workflows(lib_dir),
    )


def library_for(allow_reference_workflows: bool, workdir: str | Path) -> Path:
    """The node library a run hands the aiflow arm, under *workdir*.

    The reference condition reads the live library.  Otherwise the mirror lies
    in ``<workdir>/mirrors/<digest>/``, named after its own content, so every
    run of one library shares it and a rebuild never pulls it out from under a
    run that is still reading it.  On shared storage, Slurm jobs reach it too.
    """
    if allow_reference_workflows:
        return arm_setup.NODE_LIBRARY_ROOT
    mirrors = Path(workdir).resolve() / "mirrors"
    mirrors.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=mirrors))
    built = arm_setup.build_node_library_mirror(False, dest=staging)
    final = mirrors / library_digest(built)[:16]
    try:
        staging.rename(final)
    except OSError:
        # Already there: the same content, built by an earlier run.
        shutil.rmtree(staging, ignore_errors=True)
    return final / built.name


def default_workdir() -> Path:
    """Where runs go unless told otherwise: ``bench_runs`` in the AI storage.

    Outside the repository on purpose: an agent working inside it could read
    the task suite, its ranges and earlier results.
    """
    return storage_paths().ai / "bench_runs"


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
