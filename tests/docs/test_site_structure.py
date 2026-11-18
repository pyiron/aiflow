"""Structural checks on the docs site that `zensical build --strict` doesn't make.

Zensical fails on broken links and anchors, but builds a page that no `nav`
entry reaches, and a link to a file that `exclude_docs` leaves out of the site,
without a warning.
"""

import re
from pathlib import Path

import pathspec
import yaml

ROOT = Path(__file__).parents[2]
DOCS = ROOT / "docs"


class _ConfigLoader(yaml.SafeLoader):
    """Reads mkdocs.yml, ignoring its `!!python/name:` tags."""


_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/", lambda loader, suffix, node: None
)


def _config():
    return yaml.load((ROOT / "mkdocs.yml").read_text(), Loader=_ConfigLoader)


def _excluded():
    return pathspec.GitIgnoreSpec.from_lines(_config()["exclude_docs"].splitlines())


def _nav_entries(nav):
    if isinstance(nav, str):
        yield nav
    elif isinstance(nav, list):
        for item in nav:
            yield from _nav_entries(item)
    elif isinstance(nav, dict):
        for item in nav.values():
            yield from _nav_entries(item)


def _pages():
    excluded = _excluded()
    return [
        path.relative_to(DOCS).as_posix()
        for path in sorted(DOCS.rglob("*.md"))
        if not excluded.match_file(path.relative_to(DOCS).as_posix())
    ]


def test_every_page_is_in_the_nav():
    entries = list(_nav_entries(_config()["nav"]))
    directories = [entry for entry in entries if entry.endswith("/")]
    orphans = [
        page
        for page in _pages()
        if page not in entries and not page.startswith(tuple(directories))
    ]
    assert not orphans, f"add these pages to `nav` or `exclude_docs`: {orphans}"


# The target of an inline Markdown link: `[text](target)` or `[text](target "title")`.
_LINK = re.compile(r"\]\(\s*<?([^)\s>#]+)")


def test_pages_do_not_link_to_files_left_out_of_the_site():
    excluded = _excluded()
    to_excluded = []
    for page in _pages():
        for link in _LINK.findall((DOCS / page).read_text()):
            target = (DOCS / page).parent.joinpath(link).resolve()
            if "://" in link or not target.is_relative_to(DOCS):
                continue
            # A trailing slash, so that a directory pattern like `notebooks/`
            # matches a link to the directory itself.
            path = target.relative_to(DOCS).as_posix() + (
                "/" if target.is_dir() else ""
            )
            if excluded.match_file(path):
                to_excluded.append(f"{page}: {link}")
    assert not to_excluded, f"links to files in `exclude_docs`: {to_excluded}"
