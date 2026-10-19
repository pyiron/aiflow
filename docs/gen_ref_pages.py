"""Generate one API-reference page per module for mkdocstrings.

Run by the ``gen-files`` plugin at build time.  Pages are virtual: nothing is
written to ``docs/``.  ``reference/SUMMARY.md`` drives the navigation through
``literate-nav``.  Modules are only read statically, so the packages do not
have to be installed to build the docs.
"""

from pathlib import Path

import mkdocs_gen_files

SOURCE_ROOTS = [
    "pyiron_core/src",
    "pyiron_database/src",
    "pyiron_ai/src",
    "pyiron_ai_nodes/src",
    "pyironflow/src",
]

nav = mkdocs_gen_files.Nav()

for root in SOURCE_ROOTS:
    for path in sorted(Path(root).rglob("*.py")):
        rel = path.relative_to(root).with_suffix("")
        parts = tuple(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        elif parts[-1].startswith("_"):
            continue
        if not parts or any(p.startswith("_") or p == "static" for p in parts):
            continue

        if path.name == "__init__.py":
            doc_path = Path(*parts, "index.md")
        else:
            doc_path = Path(*parts).with_suffix(".md")
        full_doc_path = Path("reference") / doc_path

        nav[parts] = doc_path.as_posix()
        with mkdocs_gen_files.open(full_doc_path, "w") as fd:
            fd.write(f"::: {'.'.join(parts)}\n")
        mkdocs_gen_files.set_edit_path(full_doc_path, path)

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
