"""The run's write-up: the prompt that asks the agent for it, and its files.

:func:`aiflow_evals.nodes.SummarizeBenchmark` hands the agent the statistics and
the figures' captions (:data:`SUMMARY_PROMPT`), then inlines the figures where
the agent placed their markers (:data:`FIGURE_MARKER`) and writes the report as
markdown and HTML.
"""

from __future__ import annotations

from aiflow.ai.validation import STAGES
from aiflow_evals import (
    aggregate,
    runner,
)

#: Asks for a readable write-up of a finished run.  Unlike the generation and
#: repair prompts this one is not part of the measurement — it describes a
#: result rather than producing one — so it is not part of the run's
#: :class:`~aiflow_evals.condition.RunCondition`.
SUMMARY_PROMPT = """\
You are writing the summary of a finished benchmark of agentic workflow
generation. The benchmark compares two arms: `aiflow`, where the agent wires
nodes from the `aiflow_nodes` library into a workflow, and `scratch`, where it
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


# ── Turning a finished run into something a person reads ────────────────────

#: Marker the summary agent places in its text, and the node replaces with the
#: rendered image.  The indirection is the point: the model decides *where* each
#: figure belongs in the narrative without ever handling a base64 blob.
FIGURE_MARKER = "{{figure:%s}}"

#: One line per figure, told to the agent so it can choose placements sensibly.
#: Keys are also the port names of :func:`PlotBenchmark`, in the order an
#: unplaced figure is appended.
FIGURE_CAPTIONS = {
    "figure": "the headline — ladder pass rates, the repair-budget curve and "
    "the arm comparison",
    "failures": "where tasks stopped on the ladder, and who each failure is blamed on",
    "cost": "cost per attempt and per solved task, cost against wall clock, "
    "and how the repair budget was spent",
    "reliability": "per-task pass rate with 95 % Wilson intervals, hardest task first",
    "reuse": "pass rate by arm and tier, and how many graph nodes were reused "
    "from the library rather than written fresh",
}


def _figure_png(fig, dpi: int = 100) -> bytes:
    """Render a Figure to PNG bytes without disturbing it.

    ``bbox_inches="tight"`` matches what the GUI does when it captures a Figure
    port, so what lands in the report is what the canvas would have shown.
    """
    import io

    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor()
    )
    return buf.getvalue()


def _note(title: str, *lines: str) -> str:
    """A markdown note explaining why there is no report.

    Starts with a ``# `` heading because the GUI decides whether a string is
    markdown by looking at its first characters; without one this renders as
    preformatted text with its quotes showing.
    """
    return "\n\n".join((f"# {title}", *lines)) + "\n"


def _compose_report(raw: str, images: dict) -> str:
    """Substitute the markers the model placed, and append the ones it did not.

    A figure that was computed and then silently dropped is one the reader is
    entitled to assume does not exist, so an unplaced figure goes to the end
    rather than nowhere.
    """
    out, placed = raw, set()
    for name, image in images.items():
        marker = FIGURE_MARKER % name
        if marker in out:
            out = out.replace(marker, image)
            placed.add(name)

    missing = [n for n in images if n not in placed]
    if missing:
        out += "\n\n## Figures\n\n" + "\n\n".join(
            f"**{n}** — {FIGURE_CAPTIONS[n]}\n\n{images[n]}" for n in missing
        )
    # The GUI decides whether a string is markdown from its first characters.
    if not out.lstrip().startswith("#"):
        out = f"# Benchmark summary\n\n{out}"
    return out


def _write_summary_files(run_dir, body, markdown_body, figures, say) -> str:
    """Write the portable copies beside the results; never fail the node for it.

    Two forms, because they are read in different places: ``summary.html`` is
    self-contained and opens anywhere, while ``summary.md`` with sibling PNGs is
    what a repository or a paper draft wants.
    """
    import html as html_mod
    from pathlib import Path

    if not str(run_dir).strip():
        return ""
    try:
        root = Path(run_dir).resolve()
        if figures:
            figure_dir = root / "figures"
            figure_dir.mkdir(parents=True, exist_ok=True)
            for name, fig in figures.items():
                (figure_dir / f"{name}.png").write_bytes(_figure_png(fig, dpi=150))
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.md").write_text(markdown_body)

        try:
            import markdown as markdown_mod

            rendered = markdown_mod.markdown(body, extensions=["tables", "fenced_code"])
        except Exception:
            # No converter available: the text is still readable, which matters
            # more than it being pretty.
            rendered = f"<pre>{html_mod.escape(body)}</pre>"
        (root / "summary.html").write_text(
            "<!doctype html><meta charset='utf-8'>"
            "<title>Benchmark summary</title>"
            "<style>body{max-width:52rem;margin:3rem auto;padding:0 1rem;"
            "font:16px/1.6 system-ui,-apple-system,'Segoe UI',sans-serif;"
            "color:#0b0b0b;background:#fcfcfb}"
            "img{max-width:100%;height:auto;display:block;margin:1.5rem 0}"
            "table{border-collapse:collapse}td,th{border:1px solid #e1e0d9;"
            "padding:.3rem .6rem;text-align:left}"
            "code{background:#f0efec;padding:.1rem .3rem;border-radius:3px}"
            "</style>\n" + rendered
        )
        say(f"wrote {root / 'summary.html'}")
        return str(root / "summary.html")
    except OSError as exc:
        # The report itself is already in hand; losing the copy on disk must not
        # cost the caller the thing they asked for.
        say(f"could not write the summary files: {exc}")
        return ""


def summarize_run(
    *,
    summary,
    stats,
    df,
    figure,
    failures,
    cost,
    reliability,
    reuse,
    run_dir,
    harness,
    model,
    effort,
    max_words,
    max_budget_usd,
    agent_timeout_s,
    verbose,
):
    """Write the run up.

    The body of :func:`aiflow_evals.nodes.SummarizeBenchmark`, whose docstring
    describes the arguments.
    """
    import base64
    import tempfile
    from pathlib import Path

    from aiflow.ai.harness import HarnessSettings, Policy, get_harness

    figures = {
        name: fig
        for name, fig in (
            ("figure", figure),
            ("failures", failures),
            ("cost", cost),
            ("reliability", reliability),
            ("reuse", reuse),
        )
        if fig is not None
    }

    def say(msg):
        if verbose:
            print(f"[summary] {msg}", flush=True)

    have_rows = df is not None and len(df)
    have_stats = stats is not None and len(stats)
    if not have_rows and not have_stats and not str(summary).strip():
        return (
            _note(
                "Nothing to summarise",
                "No results were wired in, so there is nothing for the agent to "
                "read and no reason to pay for a turn.",
                "Wire `summary` and `stats` from `BenchmarkReport`, and `df` from "
                "`RunBenchmarkSuite`.",
            ),
            "",
        )

    problem = runner.harness_problem(harness)
    if problem:
        return (
            _note(
                f"The `{harness}` harness is not available, so no summary",
                "The agent could not be reached, so nothing was written and nothing "
                "was spent. Reporting a benchmark without the write-up is better "
                "than reporting a write-up nobody produced.",
                problem,
            ),
            "",
        )

    with tempfile.TemporaryDirectory(prefix="bench_summary_") as tmp:
        work = Path(tmp)
        text = str(summary).strip() or aggregate.format_summary(stats, df)
        (work / "summary.txt").write_text(text)
        (work / "stats.md").write_text(
            stats.to_markdown(index=False) if have_stats else "no per-group statistics"
        )
        (work / "provenance.txt").write_text(
            "\n".join(aggregate.format_provenance(df)) if have_rows else "unrecorded"
        )

        if figures:
            listing = "\n".join(
                f"- `{FIGURE_MARKER % name}` — {FIGURE_CAPTIONS[name]}"
                for name in figures
            )
            figure_rule = SUMMARY_FIGURE_RULE.format(figures=listing)
        else:
            figure_rule = SUMMARY_NO_FIGURE_RULE

        prompt = SUMMARY_PROMPT.format(
            stages=" → ".join(STAGES),
            max_words=int(max_words),
            figure_rule=figure_rule,
        )

        say(f"asking {model} for a write-up of {len(df) if have_rows else 0} row(s)")
        session = get_harness(harness).open(
            Policy(work, isolated=True),
            HarnessSettings(
                model,
                effort or None,
                timeout_s=agent_timeout_s,
                budget_usd=max_budget_usd,
            ),
        )
        try:
            turn = session.send(prompt)
        finally:
            session.close()

        written = work / "SUMMARY.md"
        if not written.is_file():
            return (
                _note(
                    "The agent wrote no summary",
                    f"`{model}` was asked for `SUMMARY.md` and produced nothing.",
                    f"Reported error: {turn.error or 'none'}",
                    f"Its reply was: {(turn.text or '').strip()[:400] or '(empty)'}",
                ),
                "",
            )
        body = written.read_text()

    usage = turn.usage
    cost = "cost unknown" if usage.cost_usd is None else f"${usage.cost_usd:.3f}"
    say(f"{len(body.split())} words, {cost}, {usage.seconds:.0f}s")

    # The same text composed twice against two sets of images: base64 for the
    # panel, which cannot load a file path, and relative links for the copy on
    # disk, which stays diffable and legible that way.
    inline = {
        name: f"![{FIGURE_CAPTIONS[name]}]"
        f"(data:image/png;base64,{base64.b64encode(_figure_png(fig)).decode()})"
        for name, fig in figures.items()
    }
    linked = {
        name: f"![{FIGURE_CAPTIONS[name]}](figures/{name}.png)" for name in figures
    }
    report = _compose_report(body, inline)
    path = _write_summary_files(
        run_dir, report, _compose_report(body, linked), figures, say
    )
    return report, path
