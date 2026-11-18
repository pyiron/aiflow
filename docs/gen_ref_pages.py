"""Write one API-reference page per module for mkdocstrings.

Run before building the site::

    python docs/gen_ref_pages.py

It rewrites the gitignored ``docs/reference/``: a ``::: module`` page per
public module and ``SUMMARY.md``, which drives the navigation through
``literate-nav``.  Modules are only read statically, so the packages do not
have to be installed to build the docs.
"""

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE_ROOTS = [
    REPO / "src",
    REPO / "evals/src",
]
REFERENCE = REPO / "docs/reference"

pages = {}  # module name parts -> page path
for root in SOURCE_ROOTS:
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
            doc_path = Path(*parts, "index.md")
        else:
            doc_path = Path(*parts).with_suffix(".md")
        if parts and not any(p.startswith("_") or p == "static" for p in parts):
            pages[parts] = doc_path

shutil.rmtree(REFERENCE, ignore_errors=True)
summary = []
# Sorting by name parts lists each package before its modules.
for parts, doc_path in sorted(pages.items()):
    (REFERENCE / doc_path).parent.mkdir(parents=True, exist_ok=True)
    (REFERENCE / doc_path).write_text(f"::: {'.'.join(parts)}\n")
    indent = "    " * (len(parts) - 1)
    summary.append(f"{indent}* [{parts[-1]}]({doc_path.as_posix()})\n")

(REFERENCE / "SUMMARY.md").write_text("".join(summary))
