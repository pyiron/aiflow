"""What the agent did, turn by turn: the chat logs and their readable digest.

:func:`write_chat_logs` writes each of the loop's turns as
``chat_<kind>_<n>.jsonl`` of neutral :class:`~aiflow.ai.harness.Event` lines,
the same for every harness; :func:`render_chat_log` and
:func:`write_reasoning_digest` turn a task's logs into markdown, with the
ladder's verdict on each attempt.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aiflow.ai.harness import Event, Turn
from aiflow.ai.validation import STAGES
from aiflow_evals.arm_setup import ARM_ARTIFACT
from aiflow_evals.task_suite import expect_of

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
