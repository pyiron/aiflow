"""The figures' house style: the palette and the helpers every figure draws with."""

from __future__ import annotations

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


def new_figure(*args, **kwargs):
    """A Figure that pyplot does not hold a reference to.

    ``plt.subplots`` registers every figure in a global list that is only
    emptied by ``plt.close``, and a node that *returns* its figures can never
    close them.  Five per run then accumulate until matplotlib warns about a
    leak — which is exactly what it would be.  Constructing the Figure directly
    keeps it out of that registry; it renders and saves identically.
    """
    from matplotlib.figure import Figure

    return Figure(*args, **kwargs)


def style_axes(ax, title="", xlabel="", ylabel="", grid_axis="y"):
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


def mark_unavailable(ax, why: str):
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


def arm_color(arm) -> str:
    return ARM_COLORS.get(str(arm), LADDER_RAMP[4])


def arms_of(df) -> list:
    """The arms present, in a fixed order, so colours never shuffle."""
    if df is None or not len(df) or "arm" not in getattr(df, "columns", ()):
        return []
    present = set(df["arm"].dropna().astype(str))
    known = [a for a in ARM_COLORS if a in present]
    return known + sorted(present - set(known))


def overall_row(stats):
    """The ``overall`` row, or ``None`` when there is nothing to summarise."""
    if stats is None or not len(stats) or "group" not in getattr(stats, "columns", ()):
        return None
    rows = stats[stats["group"] == "overall"]
    return rows.iloc[0] if len(rows) else None


def label_bars(ax, bars, values, fmt="{:.0f}", horizontal=False, suffix=""):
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


def label_segment(ax, x, y, width, value, on_dark: bool, min_width=7.0):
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


def headroom(ax, factor=1.22):
    """Leave room above the tallest bar so the legend never sits on the data."""
    top = max((p.get_height() for p in ax.patches), default=0)
    if top > 0:
        ax.set_ylim(0, top * factor)
