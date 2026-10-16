"""Plain HTML tables for the notebook display of graphs, nodes and ports.

Written out by hand so that ``core`` does not need pandas just to show a
table in Jupyter.
"""

from __future__ import annotations

import html


def html_table(rows: list[dict], columns: list[str] | None = None) -> str:
    """An HTML table with one row per dict in *rows*.

    *columns* fixes the column order; by default it is the order in which the
    keys first appear.  Missing entries are left empty.
    """
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in columns)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(row.get(c, '')))}</td>" for c in columns)
        + "</tr>"
        for row in rows
    )
    return (
        '<table class="dataframe">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )
