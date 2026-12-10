"""A node of a server that is not installed reaches the canvas only through
the sidebar's dialog: installed by the user, or used locally after the user
confirms "use locally" for that node.

Dropping it or choosing it never runs its source; confirming writes the
server's record into the custom package (``NodeDiscovery.use_locally``) and
adds the node by its new import path.  Servers are faked at the HTTP layer.
"""

import json
import urllib.error
import urllib.request

import pytest

ATLAS_URL = "https://catalog.example.org/api/v1"
REMOTE = "remote_pkg.tools.Twice"

#: A record's source, as aiflow's parser stores it; importing it leaves a
#: marker file.
SOURCE = """\
import pathlib

with open({marker!r}, "a") as _marker:
    _marker.write(__name__ + "\\n")


@as_function_node
def Twice(x: float = 1.0):
    y = 2 * x
    return y
"""


class _Response:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


@pytest.fixture
def marker(tmp_path):
    return tmp_path / "ran"


@pytest.fixture
def record(marker):
    return {
        "id": "id-twice",
        "name": "Twice",
        "python_import": REMOTE,
        "artifact_type": "function",
        "keywords": ["aiflow", "function_node"],
        "source_code": SOURCE.format(marker=str(marker)),
        "packages": [{"ecosystem": "pypi", "name": "remote-pkg", "version": "1.0"}],
    }


@pytest.fixture
def server(widget, node_package, configure_discovery, monkeypatch, record):
    """A server holding *record*; ``server(custom_nodes=…)`` configures it,
    with the widget's custom package unless told otherwise."""

    def respond(request, timeout=None):
        if request.full_url.startswith(f"{ATLAS_URL}/nodes/"):
            if request.full_url == f"{ATLAS_URL}/nodes/{record['id']}":
                return _Response(record)
            raise urllib.error.HTTPError(request.full_url, 404, "", None, None)
        return _Response({"results": {"data": [{"score": 1.0, "node": record}]}})

    monkeypatch.setattr(urllib.request, "urlopen", respond)

    def configure(custom_nodes=node_package.name):
        configure_discovery(widget, custom_nodes=custom_nodes, servers=(ATLAS_URL,))

    return configure


def _row(widget):
    """The search result row of the remote node."""
    widget._dispatch_command(
        "search_catalog", json.dumps({"query": "twice", "mode": "search"})
    )
    tree = json.loads(widget.flow_widget.tree_data or "[]")
    results = next(n for n in tree if n.get("path") == "remote::results")
    (row,) = [c for c in results["children"] if c["importPath"] == REMOTE]
    return row


def _files(root):
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if "__pycache__" not in p.parts
    )


def _confirm(widget, row, **changes):
    """Confirm "Use locally" in the dialog of *row*, as the frontend does."""
    payload = {
        "import_path": row["importPath"],
        "name": row["name"],
        "atlas_id": row["atlasId"],
        "server": row["server"],
        "source_sha256": row["sourceSha256"],
        "install_hint": row["installHint"],
        "x": 10,
        "y": 10,
        **changes,
    }
    widget._dispatch_command("useNodeLocally", json.dumps(payload))


@pytest.mark.parametrize("custom", [True, False], ids=["custom", "no-custom"])
def test_a_row_of_a_node_not_installed_carries_what_the_dialog_offers(
    widget, server, custom
):
    server(**({} if custom else {"custom_nodes": ""}))

    row = _row(widget)

    assert row["installed"] is False
    assert row["server"] == ATLAS_URL
    assert row["atlasId"] == "id-twice"
    assert row["installHint"] == "pip install remote-pkg==1.0"
    assert row["canUseLocally"] is custom
    assert "def Twice" in row["source"]


@pytest.mark.parametrize("with_source", [True, False], ids=["source", "no-source"])
def test_dropping_a_node_not_installed_adds_nothing_and_runs_nothing(
    widget, node_package, server, marker, with_source
):
    server()
    row = _row(widget)
    before_nodes, before_files = set(widget.graph.nodes), _files(node_package)
    payload = {"import_path": REMOTE, "name": "Twice", "x": 10, "y": 10}
    if with_source:  # what the frontend sent before "use locally"
        payload["source"] = row["source"]

    widget._dispatch_command("dropNode", json.dumps(payload))

    assert set(widget.graph.nodes) == before_nodes
    assert _files(node_package) == before_files
    assert not marker.exists()


def test_a_row_without_source_cannot_be_used_locally(widget, server, record):
    record["source_code"] = ""
    server()

    assert _row(widget)["canUseLocally"] is False


def test_confirming_use_locally_adds_the_node_by_its_new_import_path(
    widget, node_package, server, marker
):
    server()
    row = _row(widget)
    before = set(widget.graph.nodes)

    _confirm(widget, row)

    (added,) = set(widget.graph.nodes) - before
    module = f"{node_package.name}.atlas.remote_pkg_tools"
    assert type(widget.graph.nodes[added]).__module__ == module
    assert (node_package / "atlas" / "remote_pkg_tools.py").is_file()
    assert marker.read_text() == f"{module}\n", "run once, by its import"


def test_use_locally_writes_the_source_the_dialog_showed(
    widget, node_package, server, record, marker
):
    """The user consents to the code they read: a server answering
    differently afterwards changes nothing."""
    server()
    row = _row(widget)
    shown = record["source_code"]
    record["source_code"] = "raise SystemExit('not what was shown')\n"

    _confirm(widget, row)

    written = (node_package / "atlas" / "remote_pkg_tools.py").read_text()
    assert shown.strip() in written
    assert "not what was shown" not in written


@pytest.mark.parametrize(
    "changes",
    [
        {"source_sha256": "0" * 64},
        {"atlas_id": "id-other"},
        {"server": "https://other.example/api/v1"},
    ],
    ids=["other-source", "other-id", "other-server"],
)
def test_use_locally_of_a_node_not_offered_adds_and_writes_nothing(
    widget, node_package, server, marker, changes
):
    server()
    row = _row(widget)
    before_nodes, before_files = set(widget.graph.nodes), _files(node_package)

    _confirm(widget, row, **changes)

    assert set(widget.graph.nodes) == before_nodes
    assert _files(node_package) == before_files
    assert not marker.exists()


def test_a_node_that_cannot_be_used_locally_shows_why_and_the_install_hint(
    widget, node_package, server, record
):
    record["source_code"] = "raise RuntimeError('broken on import')\n"
    server()
    row = _row(widget)
    before_nodes, before_files = set(widget.graph.nodes), _files(node_package)

    _confirm(widget, row)

    assert set(widget.graph.nodes) == before_nodes
    assert _files(node_package) == before_files
    shown = widget.flow_widget.output_data
    assert "broken on import" in shown
    assert "pip install remote-pkg==1.0" in shown
