"""The validation ladder for each arm, and what is measured on a solution.

Tiers 2–5 run in a child process with a hard timeout, started as
``python -m aiflow_evals.workflow_bench --validate FILE`` (:data:`CHILD_MODULE`):
the aiflow arm's ladder is :mod:`aiflow.ai.validation`'s, the scratch arm's is
:func:`validate_child_scratch`.  :func:`arm_artifact` hands an arm's ladder to
the loop.  Static measures of a solution (node reuse, lines of code, the size of
an edit) and :func:`blame_error`, which attributes a failure, are here too.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from aiflow.ai.loop import Artifact
from aiflow.ai.validation import (
    ValidationResult,
    _import_workflow_module,
    _jsonable,
    _results_equal,
    _short_traceback,
    check_plausible,
)
from aiflow.ai.validation import validate_workflow_file as _validate_workflow_file
from aiflow_evals.arm_setup import (
    ARM_ARTIFACT,
    FRAMEWORK_MODULES,
    NODE_LIBRARY_ROOT,
)

#: The command line whose ``--validate`` entry point runs tiers 2–5 of both arms.
CHILD_MODULE = "aiflow_evals.workflow_bench"

#: Version of how the ladder judges an artifact, here and in
#: :mod:`aiflow.ai.validation`; part of the run condition, so results judged
#: one way are never reused for another.  Bump it with any such change.
#: 2: the workflow file runs as ``__main__``, so its own nodes are saved by
#: source in the round-trip tier.
LADDER_VERSION = 2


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
    Tiers 2–5 run in a child started from :data:`CHILD_MODULE`, whose
    ``--validate`` entry point knows both arms.
    """
    return _validate_workflow_file(
        path,
        timeout_s=timeout_s,
        expect=expect,
        stop_after=stop_after,
        child_module=CHILD_MODULE,
        child_args=("--arm", arm),
        static_check=check_no_framework_imports if arm == "scratch" else None,
        safe_path=arm != "scratch",  # the control arm as before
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


def arm_artifact(arm: str, timeout_s: int, expect: dict | None) -> Artifact:
    """The file *arm* must write, and the arm's ladder
    (:func:`validate_workflow_file`) that judges it against *expect*."""

    def validate(path: Path, stop_after: str) -> ValidationResult:
        return validate_workflow_file(
            path, timeout_s=timeout_s, arm=arm, expect=expect, stop_after=stop_after
        )

    return Artifact(ARM_ARTIFACT[arm], validate)


# ---- child-process side ---------------------------------------------------- #


def validate_child_scratch(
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
            module = _import_workflow_module(path, path.stem)  # not __main__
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
    # The ladder runs partly here and partly in aiflow.ai's validation module,
    # in a child started from the command line module.
    import aiflow.ai.validation as _ladder

    here = Path(__file__).resolve()
    harness = {
        str(here),
        str(here.with_name(f"{CHILD_MODULE.rpartition('.')[2]}.py")),
        str(Path(_ladder.__file__).resolve()),
    }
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
