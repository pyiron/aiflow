"""The validation ladder a generated aiflow workflow module has to climb.

    ==== ============ ==============================================
    tier name         check
    ==== ============ ==============================================
    1    syntax       ``ast.parse(source)``
    2    constructs   module-level ``wf`` is a ``Workflow``
    3    executes     ``wf.run()`` completes
    4    plausible    named node output within an expected range
    5    roundtrip    ``Workflow.load(wf.save())`` agrees
    ==== ============ ==============================================

Tier 1 runs in-process; tiers 2–5 run in an isolated child process with a hard
timeout (``python -m aiflow.ai.validation``), because LLM-generated code may
hang, call ``sys.exit`` or spawn an external engine.

The GUI assistant and any benchmark harness score code with the same ladder.
A harness that validates other kinds of artifacts can reuse
:func:`validate_workflow_file` with its own ``child_module``.
"""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from aiflow.core import NotData

#: Ladder tiers in order.  ``final_stage`` is ``"<tier>_fail"`` or ``"complete"``.
STAGES = ("syntax", "constructs", "executes", "plausible", "roundtrip")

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
    c1_violations: int = -1  # terminal nodes with more than one output port
    c2_violations: int = -1  # edges that skip at least one topological layer


def check_syntax(source: str) -> tuple[bool, str]:
    """Tier 1 — pure parse, no execution."""
    try:
        ast.parse(source)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno}, offset {exc.offset})"


def check_plausible(values: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str]:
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


#: Module run as ``python -m <module> --validate FILE --out JSON …`` for tiers 2–5.
CHILD_MODULE = "aiflow.ai.validation"


def validate_workflow_file(
    path: str | Path,
    timeout_s: int = 300,
    expect: dict | None = None,
    stop_after: str = "roundtrip",
    *,
    child_module: str = CHILD_MODULE,
    child_args: Sequence[str] = (),
    static_check: Callable[[str], tuple[bool, str]] | None = None,
) -> ValidationResult:
    """Run the ladder on *path*, up to and including *stop_after*.

    Tier 1 runs here; tiers 2–5 run in a fresh child process so a hanging or
    process-killing artifact cannot take the caller down with it.

    Parameters
    ----------
    expect :
        Acceptance ranges for the ``plausible`` tier; empty or ``None`` makes
        that tier pass.
    stop_after :
        Highest tier to check, one of :data:`STAGES`.  The default runs all
        five.  The GUI assistant passes ``"constructs"`` when the user asked
        for a check that must never execute generated code.  Tiers above the
        requested one are left ``False`` and the verdict is ``"complete"`` once
        the requested tier passes.
    child_module, child_args :
        The module that runs tiers 2–5 (``python -m child_module --validate
        FILE --out JSON --stop-after TIER [--expect JSON] *child_args``).  A
        harness that validates a different kind of artifact supplies its own.
    static_check :
        ``source -> (ok, message)``, run after tier 1 and before paying for a
        child process; a failure is reported at the ``constructs`` tier.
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
    if static_check is not None:
        clean, why = static_check(source)
        if not clean:
            return ValidationResult(syntax_ok=True, stage="constructs_fail", error=why)

    with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as fh:
        verdict_path = Path(fh.name)

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cmd = [
        sys.executable,
        "-m",
        child_module,
        "--validate",
        str(path),
        "--out",
        str(verdict_path),
        "--stop-after",
        stop_after,
        *child_args,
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
        start_new_session=True,  # own process group → we can kill grandchildren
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
    return ValidationResult(
        **{k: v for k, v in data.items() if k in ValidationResult.__annotations__}
    )


def validate_workflow_source(
    code: str,
    timeout_s: int = 300,
    expect: dict | None = None,
    stop_after: str = "roundtrip",
    workdir: str | Path | None = None,
    filename: str = "workflow.py",
    **ladder: Any,
) -> ValidationResult:
    """Run the ladder on workflow *code* held in memory.

    The GUI assistant validates what the model just wrote, which never lives on
    disk as a file of its own.  The code is written to *filename* in *workdir*
    (a fresh temporary directory when omitted, kept for the caller to inspect
    when given) and handed to :func:`validate_workflow_file` — together with
    any further keyword in *ladder* — so every caller is scored by exactly the
    same ladder.
    """
    if workdir is None:
        tmp = tempfile.mkdtemp(prefix="aiflow_validate_")
        target = Path(tmp) / filename
    else:
        target = Path(workdir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return validate_workflow_file(
        target,
        timeout_s=timeout_s,
        expect=expect,
        stop_after=stop_after,
        **ladder,
    )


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


def _results_equal(a: Any, b: Any) -> bool | None:
    """Compare two ``wf.run()`` results; ``None`` when they are not comparable.

    A run's result, ``{label: {port: value}}``, is compared value by value: it
    differs when any value differs, and is equal when every value is.  A port
    without a value in one run (``NotData``: the node was skipped because a
    stored result made it unnecessary) decides nothing.
    """
    if a is b:
        return True
    if a is NotData or b is NotData:
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        verdicts = [_results_equal(a[key], b[key]) for key in a]
        if False in verdicts:
            return False
        return True if all(verdicts) else None
    try:
        import numpy as np
        import pandas as pd

        if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
            return a.shape == b.shape and list(a.columns) == list(b.columns)
        if isinstance(a, (np.ndarray, list, tuple)) and isinstance(
            b, (np.ndarray, list, tuple)
        ):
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


def _import_workflow_module(path: Path, name: str = "__main__"):
    """Run *path* as module *name* and return it; ``sys.path`` is left alone.

    As ``__main__`` (a workflow file), nodes defined in the file are local, so
    ``wf.save()`` writes their source rather than an import of a module that
    exists only here, and a saved workflow reloads anywhere.  The ladder's
    only way of loading an artifact.  For the throwaway child process only,
    which this replaces as ``__main__``.
    """
    import types

    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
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
        nodes = wf.graph.nodes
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
    expect: dict | None = None,
    stop_after: str = "roundtrip",
) -> dict[str, Any]:
    """Tiers 2–5 for an aiflow workflow module, inside the throwaway child process.

    *stop_after* names the highest tier to check; once it passes the verdict is
    ``"complete"`` and the remaining tiers are left ``False``.
    """
    import contextlib
    import io

    from aiflow.core import Workflow

    # ``python -m`` put the working directory (the workflow's folder) first on
    # sys.path; what the workflow imports must be installed, so what passes
    # reloads anywhere.  Only here: processes the workflow starts are unchanged.
    sys.path[:] = [p for p in sys.path if p not in ("", os.getcwd())]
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
                f"aiflow.core.Workflow (found {type(wf).__name__})."
            )
            return result
    except BaseException:
        result["error"] = _short_traceback()
        return result

    result["constructs_ok"] = True
    result["stage"] = "executes_fail"
    result["wf_name"] = wf.name
    try:
        result["n_nodes"] = len(wf.graph.nodes)
        result["n_edges"] = len(wf.graph.edges)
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
        graph = wf.graph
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
        layers = _topological_layers(wf.graph)
        return sum(
            1
            for e in wf.graph.edges
            if layers.get(e.target, 0) - layers.get(e.source, 0) > 1
        )
    except Exception:
        return -1


# --------------------------------------------------------------------------- #
#  Child entry point                                                           #
# --------------------------------------------------------------------------- #


def failed_verdict(error: str) -> dict[str, Any]:
    """The verdict a child reports when the ladder itself could not run."""
    return {
        "syntax_ok": True,
        "constructs_ok": False,
        "executes_ok": False,
        "plausible_ok": False,
        "roundtrip_ok": False,
        "stage": "constructs_fail",
        "error": error,
    }


def write_verdict(verdict: dict[str, Any], out: str | None) -> None:
    """Hand *verdict* back to the parent: to the *out* file, else stdout."""
    payload = json.dumps(verdict)
    if out:
        Path(out).write_text(payload)
    else:
        print(payload)


def add_child_arguments(parser) -> None:
    """The ``--validate`` arguments :func:`validate_workflow_file` passes."""
    parser.add_argument(
        "--validate", metavar="FILE", help="internal: run tiers 2-5 on FILE"
    )
    parser.add_argument(
        "--out", metavar="JSON", help="internal: where to write the verdict"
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


def _main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Validation-ladder child process (tiers 2-5)."
    )
    add_child_arguments(parser)
    args = parser.parse_args(argv)
    if not args.validate:
        parser.print_help()
        return 1
    try:
        expect = json.loads(args.expect) if args.expect else {}
        verdict = _validate_child(Path(args.validate), expect, args.stop_after)
    except BaseException:
        verdict = failed_verdict(_short_traceback())
    write_verdict(verdict, args.out)
    return 0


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


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
