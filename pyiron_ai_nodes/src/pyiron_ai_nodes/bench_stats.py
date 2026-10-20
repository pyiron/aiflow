"""
bench_stats
──────────
Statistical utilities for multi-repeat benchmark runs.

Functions
---------
wilson_ci(k, n)          — Wilson score 95% CI for a proportion
aggregate_repeats(dir)   — merge rep_*/results.csv and compute per-cell statistics
repair_curve(df, ...)    — cumulative P(complete | ≤k repairs) with CI
format_repair_curve(df)  — render repair_curve output as a text table
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pandas as pd


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for k successes in n trials.

    Returns (lower, upper) as proportions in [0, 1].
    Returns (0.0, 1.0) when n == 0 (full uncertainty).
    """
    if n == 0:
        return 0.0, 1.0
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


_BINARY_COLS = [
    "syntax_ok_first",
    "constructs_ok_first",
    "executes_ok_first",
    "plausible_ok_first",
    "roundtrip_ok_first",
    "syntax_ok",
    "constructs_ok",
    "executes_ok",
    "plausible_ok",
    "roundtrip_ok",
    "variant_ok",
    "hit_repair_cap",
    "timed_out",
    "composed",
    "optimize_attempted",
    "optimize_ok",
]

_NUMERIC_COLS = [
    "cost_usd",
    "total_seconds",
    "repair_cycles",
    "loc",
    "n_nodes",
    "n_edges",
    "n_reused_nodes",
    "n_new_nodes",
    "variant_diff_loc",
    "variant_seconds",
    "variant_cost_usd",
    "gen_cost_usd",
    "gen_tokens_in",
    "gen_tokens_out",
    "gen_tokens_cache_created",
    "gen_tokens_cache_read",
    "total_tokens_in",
    "total_tokens_out",
    "total_tokens_cache_created",
    "total_tokens_cache_read",
    "num_turns",
    "c1_violations",
    "c2_violations",
    "optimize_diff_loc",
    "optimize_cost_usd",
    "optimize_seconds",
    "c1_violations_after",
    "c2_violations_after",
]


def aggregate_repeats(parent_dir: Path | str) -> pd.DataFrame:
    """Load all rep_*/results.csv files under *parent_dir* and compute per-cell statistics.

    Writes two files to *parent_dir*:

    ``results_aggregated.csv``
        Raw rows from all reps concatenated, with an added ``rep`` column.
    ``stats_per_cell.csv``
        One row per (task, arm, model) group with mean/CI for every column.

    Returns the ``stats_per_cell`` DataFrame.
    """
    parent_dir = Path(parent_dir)
    rep_dirs = sorted(parent_dir.glob("rep_*/"))

    if not rep_dirs:
        raise FileNotFoundError(f"No rep_*/ directories found under {parent_dir}")

    frames = []
    for rep_dir in rep_dirs:
        csv = rep_dir / "results.csv"
        if not csv.is_file():
            continue
        df = pd.read_csv(csv)
        df["rep"] = rep_dir.name
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"No results.csv files found in rep_*/ directories under {parent_dir}"
        )

    combined = pd.concat(frames, ignore_index=True)

    # Derive a boolean `complete_ok` column from `final_stage` if available
    if "final_stage" in combined.columns and "complete_ok" not in combined.columns:
        combined["complete_ok"] = combined["final_stage"] == "complete"

    combined.to_csv(parent_dir / "results_aggregated.csv", index=False)

    group_cols = [c for c in ("task", "arm", "model") if c in combined.columns]

    rows = []
    for keys, sub in combined.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict = dict(zip(group_cols, keys))
        row["n_reps"] = len(sub)

        for col in ("tier", "scored", "model_id_actual"):
            if col in sub.columns:
                vals = sub[col].dropna().unique()
                row[col] = (
                    str(vals[0]) if len(vals) == 1 else "; ".join(str(v) for v in vals)
                )

        binary_all = _BINARY_COLS + (
            ["complete_ok"] if "complete_ok" in sub.columns else []
        )
        for col in binary_all:
            if col not in sub.columns:
                continue
            valid = sub[col].dropna().astype(bool)
            if len(valid) == 0:
                continue
            k = int(valid.sum())
            n = len(valid)
            lo, hi = wilson_ci(k, n)
            row[f"{col}_mean"] = k / n
            row[f"{col}_lo95"] = round(lo, 4)
            row[f"{col}_hi95"] = round(hi, 4)

        for col in _NUMERIC_COLS:
            if col not in sub.columns:
                continue
            valid = sub[col].dropna()
            if len(valid) == 0:
                continue
            row[f"{col}_mean"] = round(float(valid.mean()), 4)
            row[f"{col}_std"] = (
                round(float(valid.std(ddof=1)), 4) if len(valid) > 1 else float("nan")
            )

        if "final_stage" in sub.columns:
            row["final_stage_distribution"] = (
                sub["final_stage"].value_counts().to_dict()
            )

        rows.append(row)

    stats = pd.DataFrame(rows)
    stats.to_csv(parent_dir / "stats_per_cell.csv", index=False)
    return stats


def repair_curve(
    df: pd.DataFrame,
    arm: Optional[str] = None,
    model: Optional[str] = None,
    max_k: int = 3,
    complete_col: str = "executes_ok",
) -> pd.DataFrame:
    """Cumulative P(complete | ≤k repair turns) for k = 0, 1, …, max_k.

    Parameters
    ----------
    df :
        DataFrame with columns including *complete_col*, ``repair_cycles``,
        optionally ``arm`` and ``model``.
    arm :
        Filter to this arm; ``None`` = all.
    model :
        Filter to this model; ``None`` = all.
    max_k :
        Maximum repair turns to show (inclusive).
    complete_col :
        Column that marks a task as done (default: ``executes_ok``).

    Returns a DataFrame with columns:
        k, n_tasks, k_success, rate, lo95, hi95
    """
    sub = df.copy()
    if arm is not None and "arm" in sub.columns:
        sub = sub[sub["arm"] == arm]
    if model is not None and "model" in sub.columns:
        sub = sub[sub["model"] == model]

    if (
        len(sub) == 0
        or complete_col not in sub.columns
        or "repair_cycles" not in sub.columns
    ):
        return pd.DataFrame(
            columns=["k", "n_tasks", "k_success", "rate", "lo95", "hi95"]
        )

    rows = []
    for k in range(max_k + 1):
        ok = sub[complete_col].fillna(False).astype(bool) & (sub["repair_cycles"] <= k)
        n = len(sub)
        k_success = int(ok.sum())
        lo, hi = wilson_ci(k_success, n)
        rows.append(
            {
                "k": k,
                "n_tasks": n,
                "k_success": k_success,
                "rate": k_success / n if n > 0 else float("nan"),
                "lo95": round(lo, 4),
                "hi95": round(hi, 4),
            }
        )
    return pd.DataFrame(rows)


def format_repair_curve(curve_df: pd.DataFrame, label: str = "") -> str:
    """Render a :func:`repair_curve` result as a text table."""
    prefix = f"[{label}] " if label else ""
    lines = [f"{prefix}Cumulative completion vs. repair budget:"]
    for _, row in curve_df.iterrows():
        ci = f"[{row['lo95']:.0%}, {row['hi95']:.0%}]"
        lines.append(
            f"  k≤{int(row['k'])}: {row['rate']:.0%}"
            f"  ({int(row['k_success'])}/{int(row['n_tasks'])})"
            f"  95% CI {ci}"
        )
    return "\n".join(lines)
