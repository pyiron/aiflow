"""From per-task outcomes to the results table, its statistics and their text.

:func:`summarize` reduces a results frame to per-arm statistics,
:func:`format_summary` writes them up as text (with the run's provenance from
its ``freeze_manifest.json``), and :func:`task_table` lists the tasks one per
row; :func:`write_suite_results` writes a suite run's tables and prints its
summary.  Statistics over repeated runs are in :mod:`aiflow_evals.bench_stats`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from aiflow.ai.validation import STAGES
from aiflow_evals.condition import (
    MANIFEST_NAME,
)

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


def warn_if_the_harness_never_ran(df) -> str:
    """Shout when every row failed before the agent started, and return the text.

    A benchmark that could not start the agent still produces a perfectly
    formatted report full of zeros, which reads as "aiflow scored 0 %" when it
    actually means "this harness is broken".  The distinction is the
    ``agent_error`` column, so it is checked here rather than left to the eye.
    """
    if df is None or not len(df) or "final_stage" not in df:
        return ""
    if not (df["final_stage"] == "no_file").all():
        return ""
    reasons = sorted(
        {str(e).strip() for e in df.get("agent_error", []) if str(e).strip()}
    )
    if not reasons:
        return ""
    banner = "\n".join(
        [
            "!" * 78,
            "  NOT A RESULT: every task failed before the agent ran.",
            f"  {len(df)} row(s), all `no_file`, blamed on the harness.",
            "",
            *(f"    {r}" for r in reasons),
            "",
            "  Fix the above and re-run; the 0 % below measures this harness,",
            "  not aiflow.",
            "!" * 78,
        ]
    )
    print(banner, flush=True)
    return banner


def workdir_of_runs(df) -> str:
    """The work dir every row of *df* ran in, from its ``task_dir`` column.

    ``task_dir`` is ``<workdir>/<config_tag>/rep_NNN/<arm>/<task>``, so the work
    dir is three levels above the task.  Several models give several config
    tags under one work dir, so the rows still agree on it.
    """
    from pathlib import Path

    if "task_dir" not in df.columns:
        raise ValueError("next_to_runs needs a `task_dir` column — wire `workdir`")
    roots = set()
    for task_dir in df["task_dir"].dropna().astype(str):
        if not task_dir.strip():
            continue
        path = Path(task_dir)
        if len(path.parents) < 4 or not path.parents[1].name.startswith("rep_"):
            raise ValueError(
                f"task_dir {task_dir!r} is not <workdir>/<tag>/rep_NNN/<arm>/<task> "
                "— rows not from RunSingleBenchmark; wire `workdir` instead"
            )
        roots.add(str(path.parents[3]))
    if not roots:
        # Every cell failed before the agent made a directory; nothing to anchor
        # the file to, and the failure is the news, not the missing CSV.
        print("no row has a task_dir — results.csv not written")
        return ""
    if len(roots) != 1:
        raise ValueError(
            f"rows ran in {len(roots)} work dirs {sorted(roots)}; wire `workdir`"
        )
    return roots.pop()


def write_suite_results(per_rep, *, rep_dirs, root, max_repairs, started):
    """Write a suite run's results and print its summary.

    *per_rep* maps each repetition to its result frames.  Each repetition gets
    a ``results.csv`` in its ``rep_NNN`` directory and *root* the combined one.
    Returns ``(df, stats, summary)``; with more than one repetition, *stats*
    are those of :func:`~aiflow_evals.bench_stats.aggregate_repeats`.
    """
    import time

    import pandas as pd

    frames = []
    for rep, rep_frames in sorted(per_rep.items()):
        if not rep_frames:
            continue
        rep_dir = rep_dirs[rep]
        # One results.csv per repetition, which is the layout
        # ``aggregate_repeats`` reads back; the combined file goes to the root.
        rep_df = expand_measured(pd.concat(rep_frames, ignore_index=True))
        rep_df.to_csv(rep_dir / "results.csv", index=False)
        frames.append(rep_df)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "results.csv", index=False)
    warn_if_the_harness_never_ran(df)

    stats = summarize(df, max_repairs=max_repairs)
    summary = format_summary(stats, df)
    print(f"\n{summary}", flush=True)
    print(
        f"\n{len(df)} row(s) in {time.time() - started:.0f} s → {root / 'results.csv'}",
        flush=True,
    )

    if len(rep_dirs) > 1:
        from aiflow_evals.bench_stats import aggregate_repeats

        stats = aggregate_repeats(root)

    return df, stats, summary
