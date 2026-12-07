"""The benchmark's figures, drawn from a results frame and its statistics.

Five figures, one per output of :func:`aiflow_evals.nodes.PlotBenchmark`: the
headline (ladder pass rates and the success-vs-repair-budget curve), failure
anatomy, cost, per-task reliability and node reuse.  matplotlib is imported
only when a figure is drawn.
"""

from __future__ import annotations

import pandas as pd

from aiflow.ai.validation import STAGES

# ── Figure styling ──────────────────────────────────────────────────────────
#
# The palette is computed, not chosen.  Validated against the light chart
# surface with the dataviz validator:
#
#     node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a" \
#         --mode light --pairs all            -> every check passes
#
# The slot *ordering* is the colour-blindness safety mechanism rather than a
# cosmetic choice, so substituting or re-ordering a hue means re-running the
# validator — never eyeballing whether two colours "look different enough".

SURFACE = "#fcfcfb"
GRID = "#e1e0d9"
INK_MUTED = "#898781"
INK_SECONDARY = "#52514e"

#: Identity of the two arms.  Keyed by arm name and never by position, so
#: dropping one arm from a run cannot repaint the other — a reader who learned
#: "aiflow is blue" keeps being right.
ARM_COLORS = {"aiflow": "#2a78d6", "scratch": "#eb6834"}

#: Who a failure is blamed on — identity, so three categorical slots.  Slot 3
#: measures 2.74:1 against the surface, under the 3:1 bar, so anything drawn in
#: it carries a direct value label instead of relying on the colour alone.
BLAME_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
BLAME_KINDS = ("agent", "library", "harness")

#: One hue light→dark for the ladder, because its stages are *ordered*: giving
#: them categorical hues would say they are unrelated categories.  Starts at the
#: lightest step that still clears 2:1 against the surface.
LADDER_RAMP = (
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#184f95",
)

#: Where a task finally stopped, in ladder order, so the ramp runs
#: failure → success and the darkest segment is the one that worked.
FINAL_STAGES = (
    "no_file",
    "syntax",
    "constructs",
    "executes",
    "plausible",
    "roundtrip",
    "complete",
)


def _new_figure(*args, **kwargs):
    """A Figure that pyplot does not hold a reference to.

    ``plt.subplots`` registers every figure in a global list that is only
    emptied by ``plt.close``, and a node that *returns* its figures can never
    close them.  Five per run then accumulate until matplotlib warns about a
    leak — which is exactly what it would be.  Constructing the Figure directly
    keeps it out of that registry; it renders and saves identically.
    """
    from matplotlib.figure import Figure

    return Figure(*args, **kwargs)


def _style(ax, title="", xlabel="", ylabel="", grid_axis="y"):
    """Recessive hairline chrome — solid, one shade off the surface, never dashed.

    Dashing a gridline makes it read as a threshold or a projection when it is
    only a grid, so the rule here is a solid hairline and no top/right spine.
    """
    if title:
        ax.set_title(title, fontsize=10, color=INK_SECONDARY)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=INK_SECONDARY)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK_SECONDARY)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=0)
    return ax


def _unavailable(ax, why: str):
    """Say why a panel is empty rather than drawing an empty one.

    An axes with no marks reads as a measured zero, and an output port left at
    ``None`` renders as the literal word in the GUI and reads as a bug.  A
    sentence naming the missing ingredient is better than either.
    """
    ax.text(
        0.5,
        0.5,
        why,
        ha="center",
        va="center",
        fontsize=9,
        color=INK_MUTED,
        transform=ax.transAxes,
        wrap=True,
    )
    ax.set_axis_off()
    return ax


def _arm_color(arm) -> str:
    return ARM_COLORS.get(str(arm), LADDER_RAMP[4])


def _arms_of(df) -> list:
    """The arms present, in a fixed order, so colours never shuffle."""
    if df is None or not len(df) or "arm" not in getattr(df, "columns", ()):
        return []
    present = set(df["arm"].dropna().astype(str))
    known = [a for a in ARM_COLORS if a in present]
    return known + sorted(present - set(known))


def _overall(stats):
    """The ``overall`` row, or ``None`` when there is nothing to summarise."""
    if stats is None or not len(stats) or "group" not in getattr(stats, "columns", ()):
        return None
    rows = stats[stats["group"] == "overall"]
    return rows.iloc[0] if len(rows) else None


def _label_bars(ax, bars, values, fmt="{:.0f}", horizontal=False, suffix=""):
    """Direct-label a bar series at its end, outside the mark.

    Selective by construction: this is used on the short series where the value
    *is* the message, never on a per-point basis across a dense chart.
    """
    import math

    for bar, value in zip(bars, values):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        text = fmt.format(value) + suffix
        if horizontal:
            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f" {text}",
                va="center",
                ha="left",
                fontsize=8,
                color=INK_SECONDARY,
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                text,
                va="bottom",
                ha="center",
                fontsize=8,
                color=INK_SECONDARY,
            )


def _label_segment(ax, x, y, width, value, on_dark: bool, min_width=7.0):
    """Label a stacked segment only when the text fits inside it with padding.

    A label clipped by its own segment is worse than no label: the value stays
    in the legend and the table either way, but a cropped number is read as a
    different number.  The ink is chosen from the *segment's* darkness rather
    than from its value — the two are unrelated, and picking by value puts grey
    text on a dark fill whenever a small share lands late in the ramp.
    """
    if value < min_width:
        return
    ax.text(
        x + width / 2,
        y,
        f"{value:.0f}%",
        ha="center",
        va="center",
        fontsize=8,
        color=SURFACE if on_dark else INK_SECONDARY,
    )


def _headroom(ax, factor=1.22):
    """Leave room above the tallest bar so the legend never sits on the data."""
    top = max((p.get_height() for p in ax.patches), default=0)
    if top > 0:
        ax.set_ylim(0, top * factor)


def _plot_headline(df, stats, overall, arms, max_repairs):
    """Ladder, repair curve and arm comparison — the three-number summary.

    The panel count is load-bearing: two panels for one arm, three for two.
    """
    import numpy as np

    stages = list(STAGES)
    arm_rows = (
        stats[stats["group"].str.startswith("arm=")]
        if stats is not None and len(stats) and "group" in stats.columns
        else stats.iloc[0:0]
        if stats is not None
        else None
    )
    n_panels = 3 if arm_rows is not None and len(arm_rows) > 1 else 2

    fig = _new_figure(figsize=(5.5 * n_panels, 4))
    axes = fig.subplots(1, n_panels)
    ax_l, ax_m = axes[0], axes[1]

    if overall is None:
        for ax in axes:
            _unavailable(ax, "no results yet — run the benchmark first")
        fig.tight_layout()
        return fig

    # Before → after on the same measure, so one hue in two shades rather than
    # two categorical hues, which would imply two unrelated things.
    x = np.arange(len(stages))
    first = [overall.get(f"{s}_first_pct", np.nan) for s in stages]
    final = [overall.get(f"{s}_final_pct", np.nan) for s in stages]
    ax_l.bar(x - 0.2, first, width=0.4, color=LADDER_RAMP[1], label="first attempt")
    ax_l.bar(
        x + 0.2,
        final,
        width=0.4,
        color=LADDER_RAMP[5],
        label=f"after <= {max_repairs} repairs",
    )
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(stages, rotation=20, ha="right")
    ax_l.set_ylim(0, 105)
    _style(ax_l, "Validation ladder", ylabel="tasks passing (%)")
    ax_l.legend(frameon=False, fontsize=8)

    # The interval is the point of repeating a run, so the curve carries it.
    _repair_curve_panel(ax_m, df, arms, max_repairs, overall)

    if n_panels == 3:
        ax_r = axes[2]
        width = 0.8 / len(arm_rows)
        for i, (_, row) in enumerate(arm_rows.iterrows()):
            arm = str(row["group"]).split("=", 1)[1]
            ax_r.bar(
                x + (i - (len(arm_rows) - 1) / 2) * width,
                [row.get(f"{s}_final_pct", np.nan) for s in stages],
                width=width,
                color=_arm_color(arm),
                label=f"{arm} (n={int(row['n_tasks'])})",
            )
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(stages, rotation=20, ha="right")
        ax_r.set_ylim(0, 105)
        _style(
            ax_r,
            f"aiflow vs. from scratch (<= {max_repairs} repairs)",
            ylabel="tasks passing (%)",
        )
        ax_r.legend(frameon=False, fontsize=8)

    n = int(overall["n_tasks"])
    models = (
        ", ".join(sorted(set(df["model"]))) if df is not None and "model" in df else ""
    )
    fig.suptitle(
        f"Agentic workflow generation — {n} runs, {models}",
        fontsize=10,
        color=INK_SECONDARY,
    )
    fig.tight_layout()
    return fig


def _repair_curve_panel(ax, df, arms, max_repairs, overall):
    """P(executes | <= k repairs), with the interval that says whether it means anything.

    Drawn from :func:`aiflow_evals.bench_stats.repair_curve`, which already returns
    the Wilson bounds — recomputing the rate here would be a second opinion on a
    number the harness already has.
    """
    import numpy as np

    from aiflow_evals.bench_stats import repair_curve

    ks = list(range(max_repairs + 1))
    series = [(a, repair_curve(df, arm=a, max_k=max_repairs)) for a in arms] or [
        (None, repair_curve(df, max_k=max_repairs))
    ]
    drew = False
    for arm, curve in series:
        if curve is None or not len(curve):
            continue
        drew = True
        color = _arm_color(arm) if arm else LADDER_RAMP[4]
        rate = curve["rate"] * 100
        ax.plot(
            curve["k"],
            rate,
            marker="o",
            markersize=5,
            linewidth=2,
            color=color,
            label=str(arm) if arm else None,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
        )
        ax.fill_between(
            curve["k"],
            curve["lo95"] * 100,
            curve["hi95"] * 100,
            color=color,
            alpha=0.15,
            linewidth=0,
        )

    if not drew:
        # The frame predates the columns the curve needs; fall back to the
        # point estimates rather than leaving the panel blank.
        ax.plot(
            ks,
            [overall.get(f"executes_le_{k}_repairs_pct", np.nan) for k in ks],
            marker="o",
            color=LADDER_RAMP[4],
            linewidth=2,
        )

    ax.set_xticks(ks)
    ax.set_ylim(0, 105)
    _style(
        ax,
        "Success vs. repair budget",
        xlabel="repair cycles allowed",
        ylabel="solutions that execute (%)",
    )
    if len(arms) > 1:
        ax.legend(frameon=False, fontsize=8)


def _plot_failures(df, stats, arms):
    """Where tasks died, and who is answerable for it.

    The second panel is the one that keeps a broken afternoon from being
    reported as a capability result: a pass rate that silently absorbs harness
    failures is misleading in whichever direction the breakage happened to fall.
    """
    import numpy as np

    fig = _new_figure(figsize=(13, 4.2))
    ax_l, ax_r = fig.subplots(1, 2)

    if df is None or not len(df) or "final_stage" not in getattr(df, "columns", ()):
        _unavailable(ax_l, "no results yet — run the benchmark first")
        _unavailable(ax_r, "no results yet — run the benchmark first")
        fig.tight_layout()
        return fig

    rows = arms or ["all tasks"]
    y = np.arange(len(rows))

    # Part-to-whole across an *ordered* set of outcomes, so one hue light→dark
    # and the darkest segment is the one that finished.
    for i, arm in enumerate(rows):
        sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
        total = len(sub)
        if not total:
            continue
        left = 0.0
        for step, (stage, color) in enumerate(zip(FINAL_STAGES, LADDER_RAMP)):
            share = 100.0 * (sub["final_stage"] == stage).sum() / total
            if share <= 0:
                continue
            ax_l.barh(
                i,
                share,
                left=left,
                height=0.42,
                color=color,
                # A 2px surface-coloured gap, not an outline drawn to separate.
                edgecolor=SURFACE,
                linewidth=2,
                label=stage if i == 0 else None,
            )
            _label_segment(ax_l, left, i, share, share, on_dark=step >= 3)
            left += share

    ax_l.set_yticks(y)
    ax_l.set_yticklabels(rows)
    ax_l.set_xlim(0, 100)
    ax_l.set_ylim(-0.6, len(rows) - 0.4)
    _style(ax_l, "Where tasks stopped on the ladder", xlabel="tasks (%)", grid_axis="x")
    handles, labels = ax_l.get_legend_handles_labels()
    if handles:
        ax_l.legend(
            handles,
            labels,
            frameon=False,
            fontsize=7,
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
        )

    # Who is to blame — identity, so categorical slots, every bar labelled
    # because slot 3 sits under the 3:1 contrast bar.
    if "blamed_on" not in df.columns:
        _unavailable(ax_r, "this run recorded no blame attribution")
    else:
        width = 0.8 / max(len(BLAME_KINDS), 1)
        x = np.arange(len(rows))
        for j, (kind, color) in enumerate(zip(BLAME_KINDS, BLAME_COLORS)):
            counts = [
                int(
                    (
                        (df if a == "all tasks" else df[df["arm"].astype(str) == a])[
                            "blamed_on"
                        ]
                        == kind
                    ).sum()
                )
                for a in rows
            ]
            bars = ax_r.bar(
                x + (j - (len(BLAME_KINDS) - 1) / 2) * width,
                counts,
                width=width,
                color=color,
                label=kind,
            )
            _label_bars(ax_r, bars, counts)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(rows)
        _style(ax_r, "Failures by who is answerable", ylabel="tasks")
        _headroom(ax_r)
        ax_r.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)

        notes = []
        if "timed_out" in df.columns:
            notes.append(f"{int(df['timed_out'].sum())} timed out")
        if "hit_repair_cap" in df.columns:
            notes.append(
                f"{int(df['hit_repair_cap'].sum())} exhausted the repair budget"
            )
        if notes:
            ax_r.text(
                0.5,
                -0.22,
                " · ".join(notes),
                transform=ax_r.transAxes,
                ha="center",
                fontsize=8,
                color=INK_MUTED,
            )

    fig.tight_layout()
    return fig


def _plot_cost(df, stats, arms, max_repairs):
    """What the run cost, and what a usable answer cost.

    Cost per task and cost per *solved* task share one axis because they share
    one unit; putting a rate on a second y-axis beside them would invent a
    correlation that is not in the data.
    """
    import numpy as np

    fig = _new_figure(figsize=(16, 4.2))
    ax_l, ax_m, ax_r = fig.subplots(1, 3)

    if df is None or not len(df) or "cost_usd" not in getattr(df, "columns", ()):
        for ax in (ax_l, ax_m, ax_r):
            _unavailable(ax, "this run recorded no cost")
        fig.tight_layout()
        return fig

    rows = arms or ["all tasks"]

    # Panel 1 — mean cost per task against cost per solved task.
    x = np.arange(len(rows))
    per_task, per_solved = [], []
    for arm in rows:
        sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
        per_task.append(float(sub["cost_usd"].mean()) if len(sub) else float("nan"))
        solved = (
            int((sub["final_stage"] == "complete").sum()) if "final_stage" in sub else 0
        )
        per_solved.append(
            float(sub["cost_usd"].sum()) / solved if solved else float("nan")
        )
    b1 = ax_l.bar(
        x - 0.2, per_task, width=0.4, color=LADDER_RAMP[1], label="per task attempted"
    )
    b2 = ax_l.bar(
        x + 0.2, per_solved, width=0.4, color=LADDER_RAMP[5], label="per task solved"
    )
    _label_bars(ax_l, b1, per_task, fmt="${:.2f}")
    _label_bars(ax_l, b2, per_solved, fmt="${:.2f}")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(rows)
    _style(ax_l, "Cost of an attempt vs. cost of an answer", ylabel="USD")
    _headroom(ax_l, 1.45)
    ax_l.legend(frameon=False, fontsize=8, loc="upper left")
    if any(np.isnan(per_solved)):
        ax_l.text(
            0.5,
            -0.2,
            "a missing bar means the arm solved nothing",
            transform=ax_l.transAxes,
            ha="center",
            fontsize=8,
            color=INK_MUTED,
        )

    # Panel 2 — one point per task; two series at most, so colour is safe here.
    if "total_seconds" not in df.columns:
        _unavailable(ax_m, "this run recorded no wall-clock time")
    else:
        for arm in rows:
            sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
            ax_m.scatter(
                sub["total_seconds"],
                sub["cost_usd"],
                s=60,
                color=_arm_color(arm),
                label=str(arm),
                edgecolor=SURFACE,
                linewidth=2,
                zorder=3,
            )
        _style(
            ax_m, "Cost against wall clock, per task", xlabel="seconds", ylabel="USD"
        )
        if len(rows) > 1:
            ax_m.legend(frameon=False, fontsize=8)

    # Panel 3 — emphasis, not two categorical hues: solved is the point and
    # unsolved is the context it has to be read against.
    if "repair_cycles" not in df.columns:
        _unavailable(ax_r, "this run recorded no repair cycles")
    else:
        ks = list(range(int(max_repairs) + 1))
        solved_mask = (
            df["final_stage"] == "complete"
            if "final_stage" in df.columns
            else df.get("executes_ok", pd.Series(False, index=df.index))
        )
        solved = [int(((df["repair_cycles"] == k) & solved_mask).sum()) for k in ks]
        unsolved = [int(((df["repair_cycles"] == k) & ~solved_mask).sum()) for k in ks]
        ax_r.bar(
            ks,
            solved,
            width=0.6,
            color=LADDER_RAMP[4],
            label="solved",
            edgecolor=SURFACE,
            linewidth=2,
        )
        ax_r.bar(
            ks,
            unsolved,
            width=0.6,
            bottom=solved,
            color=GRID,
            label="unsolved",
            edgecolor=SURFACE,
            linewidth=2,
        )
        ax_r.set_xticks(ks)
        _style(
            ax_r,
            "How the repair budget was spent",
            xlabel="repair cycles used",
            ylabel="tasks",
        )
        top = max((s + u for s, u in zip(solved, unsolved)), default=0)
        if top:
            ax_r.set_ylim(0, top * 1.25)
        ax_r.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    fig.tight_layout()
    return fig


def _plot_reliability(df, arms):
    """Per-task pass rate with the interval that says whether to believe it.

    Sorted hardest first, because the useful question is which tasks to look at
    next, and a task that fails every repetition is a different problem from one
    that fails half of them.
    """
    import numpy as np

    from aiflow_evals.bench_stats import wilson_ci

    fig = _new_figure(figsize=(11, 5.5))
    ax = fig.subplots()

    if df is None or not len(df) or "task" not in getattr(df, "columns", ()):
        _unavailable(ax, "no results yet — run the benchmark first")
        fig.tight_layout()
        return fig
    if "final_stage" not in df.columns:
        _unavailable(ax, "this run recorded no per-task outcome")
        fig.tight_layout()
        return fig

    rows = arms or ["all tasks"]
    cells = {}
    for arm in rows:
        sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
        for task, grp in sub.groupby("task"):
            n = len(grp)
            k = int((grp["final_stage"] == "complete").sum())
            lo, hi = wilson_ci(k, n)
            cells[(str(task), arm)] = (k / n if n else float("nan"), lo, hi, n)

    if not cells:
        _unavailable(ax, "no tasks to report")
        fig.tight_layout()
        return fig

    tasks = sorted(
        {t for t, _ in cells},
        key=lambda t: np.nanmean([cells[(t, a)][0] for a in rows if (t, a) in cells]),
    )
    capped = len(tasks) > 25
    tasks = tasks[:25]

    y = np.arange(len(tasks))
    height = 0.8 / len(rows)
    for i, arm in enumerate(rows):
        offset = (i - (len(rows) - 1) / 2) * height
        rates = [
            100 * cells[(t, arm)][0] if (t, arm) in cells else np.nan for t in tasks
        ]
        lo = [
            100 * (cells[(t, arm)][0] - cells[(t, arm)][1]) if (t, arm) in cells else 0
            for t in tasks
        ]
        hi = [
            100 * (cells[(t, arm)][2] - cells[(t, arm)][0]) if (t, arm) in cells else 0
            for t in tasks
        ]
        ax.barh(
            y + offset,
            rates,
            height=height,
            color=_arm_color(arm),
            label=str(arm),
            edgecolor=SURFACE,
            linewidth=2,
        )
        ax.errorbar(
            rates,
            y + offset,
            xerr=[lo, hi],
            fmt="none",
            ecolor=INK_SECONDARY,
            elinewidth=1,
            capsize=3,
            zorder=4,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [t[:52] + ("…" if len(t) > 52 else "") for t in tasks], fontsize=8
    )
    ax.set_xlim(0, 105)
    _style(
        ax,
        "Pass rate per task, hardest first",
        xlabel="repetitions reaching complete (%)",
        grid_axis="x",
    )
    if len(rows) > 1:
        # Outside the axes: with one row per task there is no empty corner left
        # for it to sit in without covering a bar.
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=len(rows),
        )

    reps = max(n for *_, n in cells.values())
    note = (
        f"{reps} repetition(s) per task — the bars are a single run, so the "
        "intervals span almost everything; set repeats > 1 to narrow them"
        if reps < 2
        else f"95 % Wilson intervals over {reps} repetitions"
    )
    if capped:
        note += "  ·  showing the 25 hardest tasks"
    ax.text(
        0.5,
        -0.13,
        note,
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color=INK_MUTED,
    )
    fig.tight_layout()
    return fig


def _plot_reuse(df, stats, arms):
    """The arm × tier grid, and how much of each answer was already in the library.

    Node reuse is the claim aiflow exists to make, so it is reported next to the
    grid that says whether the reuse bought a higher pass rate.
    """
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    fig = _new_figure(figsize=(13, 4.4))
    ax_l, ax_r = fig.subplots(1, 2)

    if df is None or not len(df):
        _unavailable(ax_l, "no results yet — run the benchmark first")
        _unavailable(ax_r, "no results yet — run the benchmark first")
        fig.tight_layout()
        return fig

    rows = arms or ["all tasks"]
    tiers = sorted(df["tier"].dropna().astype(str).unique()) if "tier" in df else []

    # Magnitude on a grid: one hue light→dark, with the value in every cell so
    # the chart carries its own table and needs no colour bar.
    if not tiers or "final_stage" not in df.columns:
        _unavailable(ax_l, "this run recorded no tiers to compare")
    else:
        cmap = LinearSegmentedColormap.from_list("aiflow_blue", LADDER_RAMP)
        grid = np.full((len(rows), len(tiers)), np.nan)
        for i, arm in enumerate(rows):
            sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
            for j, tier in enumerate(tiers):
                cell = sub[sub["tier"].astype(str) == tier]
                if len(cell):
                    grid[i, j] = 100.0 * (cell["final_stage"] == "complete").mean()
        # pcolormesh rather than imshow: it takes a 2px surface gap between
        # cells, which keeps a small grid from reading as two solid slabs.
        ax_l.pcolormesh(
            np.arange(len(tiers) + 1),
            np.arange(len(rows) + 1),
            grid,
            cmap=cmap,
            vmin=0,
            vmax=100,
            edgecolors=SURFACE,
            linewidth=2,
        )
        for i in range(len(rows)):
            for j in range(len(tiers)):
                if np.isnan(grid[i, j]):
                    continue
                ax_l.text(
                    j + 0.5,
                    i + 0.5,
                    f"{grid[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=SURFACE if grid[i, j] > 55 else INK_SECONDARY,
                )
        ax_l.set_xticks(np.arange(len(tiers)) + 0.5)
        ax_l.set_xticklabels(tiers, rotation=20, ha="right")
        ax_l.set_yticks(np.arange(len(rows)) + 0.5)
        ax_l.set_yticklabels(rows)
        # Row 0 on top, matching the panel beside it.
        ax_l.set_ylim(len(rows), 0)
        _style(ax_l, "Tasks reaching complete, by arm and tier", grid_axis=None)

    if {"n_reused_nodes", "n_new_nodes"} - set(df.columns):
        _unavailable(ax_r, "this run recorded no node provenance")
    else:
        y = np.arange(len(rows))
        for i, arm in enumerate(rows):
            sub = df if arm == "all tasks" else df[df["arm"].astype(str) == arm]
            reused = float(sub["n_reused_nodes"].sum())
            new = float(sub["n_new_nodes"].sum())
            total = reused + new
            if not total:
                continue
            pct = 100.0 * reused / total
            ax_r.barh(
                i,
                pct,
                height=0.42,
                color=LADDER_RAMP[4],
                edgecolor=SURFACE,
                linewidth=2,
                label="reused from aiflow_nodes" if i == 0 else None,
            )
            ax_r.barh(
                i,
                100 - pct,
                left=pct,
                height=0.42,
                color=GRID,
                edgecolor=SURFACE,
                linewidth=2,
                label="written fresh" if i == 0 else None,
            )
            ax_r.text(
                101,
                i,
                f"{pct:.0f}%  ({int(reused)}/{int(total)})",
                va="center",
                fontsize=8,
                color=INK_SECONDARY,
            )
        ax_r.set_yticks(y)
        ax_r.set_yticklabels(rows)
        ax_r.set_xlim(0, 100)
        # Top-down, matching the heatmap beside it: the same two arms listed in
        # opposite orders on one figure is a misreading waiting to happen.
        ax_r.set_ylim(len(rows) - 0.4, -0.6)
        _style(
            ax_r, "Where the graph nodes came from", xlabel="nodes (%)", grid_axis="x"
        )
        handles, labels = ax_r.get_legend_handles_labels()
        if handles:
            ax_r.legend(
                handles,
                labels,
                frameon=False,
                fontsize=8,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=2,
            )

    fig.tight_layout()
    return fig
