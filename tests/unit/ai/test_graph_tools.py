"""The tool registry the workflow assistant acts through.

Everything here runs against a real ``WorkflowHost`` on an in-memory graph — no
LLM, no network.  What is being checked is that a model calling these tools by
name can build a working workflow, that a wrong call gets a message it can
recover from, and that a destructive call cannot slip past the user.  What
every host must do for the tools (confirmation, locking, refusing edits during
a run) is ``tests/unit/contracts/assistant_host.py``.
"""

import json
import sys
import threading
import urllib.request

import pytest

from aiflow.ai import graph_tools as gt
from aiflow.ai.graph_tools import TOOL_SPECS, TOOLS_BY_NAME, GraphToolContext
from aiflow.ai.headless import WorkflowHost
from aiflow.discovery import DiscoveryConfig, NodeDiscovery

#: Nodes of the toy library (``tests/unit/fixtures/toy_nodes``).
BULK = "toy_nodes.structure.Bulk"
STATIC_ENERGY = "toy_nodes.calculator.StaticEnergy"

WORKFLOW_CODE = (
    "from aiflow.core import Workflow\n"
    f"from {BULK.rsplit('.', 1)[0]} import {BULK.rsplit('.', 1)[1]}\n"
    'wf = Workflow("w")\n'
    f"wf.al = {BULK.rsplit('.', 1)[1]}(name='Al')\n"
)

#: Builds without complaint and only fails once something runs it.
RUNTIME_ERROR_CODE = (
    "from aiflow.core import Workflow, as_function_node\n"
    '\n@as_function_node("out")\n'
    "def Boom(x: int = 1):\n"
    '    raise RuntimeError("only reachable by running it")\n'
    "    out = x\n"
    "    return out\n"
    '\nwf = Workflow("boom")\n'
    "wf.b = Boom(x=1)\n"
)


@pytest.fixture
def host(tmp_path, toy_library):
    return WorkflowHost(workflow_dir=tmp_path)


@pytest.fixture
def custom_nodes(tmp_path, monkeypatch):
    """An empty package ``my_custom_nodes`` for the assistant to write into,
    importable like an editable install."""
    parent = tmp_path / "custom"
    root = parent / "my_custom_nodes"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(parent))
    yield root
    for name in [m for m in sys.modules if m.split(".")[0] == "my_custom_nodes"]:
        del sys.modules[name]


@pytest.fixture
def discovery(toy_library, custom_nodes):
    """The toy library to read, and the custom package to write into."""
    return NodeDiscovery(
        DiscoveryConfig(libraries=("toy_nodes",), custom_nodes="my_custom_nodes")
    )


@pytest.fixture
def ctx(host, discovery):
    """A context that approves destructive calls without asking."""
    return GraphToolContext(host, auto_approve=True, discovery=discovery)


# --------------------------------------------------------------------------- #
#  The registry itself                                                         #
# --------------------------------------------------------------------------- #


def test_every_spec_has_a_handler_and_a_schema(host):
    ctx = GraphToolContext(host)
    for spec in TOOL_SPECS:
        assert hasattr(ctx, f"_tool_{spec.name}"), f"{spec.name} has no handler"
        assert spec.parameters["type"] == "object"
        assert spec.description.strip()
        for name, prop in spec.parameters["properties"].items():
            assert "type" in prop, f"{spec.name}.{name} has no type"


def test_tool_names_are_unique():
    assert len(TOOLS_BY_NAME) == len(TOOL_SPECS)


# --------------------------------------------------------------------------- #
#  Building a graph through the tools                                          #
# --------------------------------------------------------------------------- #


def test_add_node_reports_the_ports_the_model_can_wire(ctx):
    out = ctx.call("add_node", {"node_path": BULK, "label": "al"})

    assert "Added 'al'" in out
    assert "name" in out  # Bulk's element input
    assert "al" in ctx.graph.nodes


def test_a_workflow_built_by_tool_calls_round_trips_through_code(ctx):
    from aiflow.core.workflow_to_graph import workflow_code_to_graph

    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.call("set_node_input", {"label": "al", "port": "name", "value": '"Al"'})
    ctx.call(
        "add_node",
        {
            "node_path": STATIC_ENERGY,
            "label": "energy",
        },
    )
    edge = ctx.call(
        "add_edge",
        {
            "source": "al",
            "source_port": "structure",
            "target": "energy",
            "target_port": "structure",
        },
    )
    assert "Connected" in edge, edge

    code = ctx.call("get_workflow_code", {})
    rebuilt = workflow_code_to_graph(code)

    assert set(rebuilt.nodes) == {"al", "energy"}
    assert len(rebuilt.edges) == 1


def test_set_node_input_parses_json_and_falls_back_to_the_raw_string(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    assert "= 'Al'" in ctx.call(
        "set_node_input", {"label": "al", "port": "name", "value": '"Al"'}
    )
    # A model that forgets the JSON quotes still gets the string it meant.
    ctx.call("set_node_input", {"label": "al", "port": "name", "value": "Cu"})
    assert ctx.graph.nodes["al"].inputs["name"].value == "Cu"

    ctx.call("set_node_input", {"label": "al", "port": "cubic", "value": "true"})
    assert ctx.graph.nodes["al"].inputs["cubic"].value is True


def test_list_nodes_and_list_edges_describe_the_canvas(ctx):
    assert "empty" in ctx.call("list_nodes", {})
    assert "no connections" in ctx.call("list_edges", {})

    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.call("set_node_input", {"label": "al", "port": "name", "value": '"Al"'})

    listing = ctx.call("list_nodes", {})
    assert listing.startswith("al: ")
    assert "name='Al'" in listing
    assert "-> structure" in listing


def test_rename_node_keeps_the_connection(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.call(
        "add_node",
        {
            "node_path": STATIC_ENERGY,
            "label": "energy",
        },
    )
    ctx.call(
        "add_edge",
        {
            "source": "al",
            "source_port": "structure",
            "target": "energy",
            "target_port": "structure",
        },
    )

    assert "Renamed" in ctx.call(
        "rename_node", {"old_label": "al", "new_label": "aluminium"}
    )
    assert ctx.graph.edges[0].source == "aluminium"


# --------------------------------------------------------------------------- #
#  Wrong calls come back as text the model can act on                          #
# --------------------------------------------------------------------------- #


def test_an_unknown_tool_lists_the_real_ones(ctx):
    out = ctx.call("delete_everything", {})

    assert out.startswith("Error: no tool named")
    assert "clear_workflow" in out


def test_a_missing_node_names_the_ones_that_exist(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    out = ctx.call("delete_node", {"label": "typo"})

    assert "no node labelled 'typo'" in out
    assert "Nodes on the canvas: al" in out


def test_a_wrong_port_lists_the_ports_that_are_there(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.call(
        "add_node",
        {
            "node_path": STATIC_ENERGY,
            "label": "energy",
        },
    )

    out = ctx.call(
        "add_edge",
        {
            "source": "al",
            "source_port": "atoms",
            "target": "energy",
            "target_port": "structure",
        },
    )

    assert "no output port 'atoms'" in out
    assert "structure" in out
    assert len(ctx.graph.edges) == 0


def test_missing_arguments_are_reported_with_the_schema(ctx):
    out = ctx.call("add_node", {"node_path": BULK})

    assert out.startswith("Error calling add_node")
    assert "label" in out


def test_malformed_json_arguments_do_not_raise(ctx):
    out = ctx.call("add_node", "{not json")

    assert "not valid JSON" in out


def test_an_unimportable_node_path_is_reported(ctx):
    out = ctx.call("add_node", {"node_path": "nope.not.a.Node", "label": "x"})

    assert "could not be added" in out
    assert "x" not in ctx.graph.nodes


def test_run_workflow_reports_every_nodes_outputs(ctx):
    """A long value upstream must not push the sink's out of the report."""
    ctx.call(
        "apply_workflow_code",
        {
            "code": (
                "from aiflow.core import Workflow, as_function_node\n"
                '\n@as_function_node("text")\n'
                "def Long(n: int = 5000):\n"
                '    text = "x" * n\n'
                "    return text\n"
                '\n@as_function_node("length")\n'
                "def Length(text: str = ''):\n"
                "    length = len(text)\n"
                "    return length\n"
                '\nwf = Workflow("long")\n'
                "wf.long = Long()\n"
                "wf.size = Length(text=wf.long)\n"
            )
        },
    )

    out = ctx.call("run_workflow", {})

    assert "long: text='xxx" in out
    assert "size: length=5000" in out


def test_apply_workflow_code_reports_a_parse_failure_without_touching_the_canvas(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    out = ctx.call("apply_workflow_code", {"code": "this is not a workflow at all"})

    assert "could not be turned into a graph" in out
    assert "al" in ctx.graph.nodes


# --------------------------------------------------------------------------- #
#  Search and validation                                                       #
# --------------------------------------------------------------------------- #


def test_applying_code_leaves_it_where_the_validation_loop_looks(host, tmp_path):
    """Delivering through the tool must not be a way round the ladder.

    ``apply_workflow_code`` puts a workflow on the canvas without anything
    having built or run it, so the source is mirrored into the ``workflow.py``
    the assistant loop judges and the repair turn is told to fix.
    """
    ctx = GraphToolContext(host, auto_approve=True, session_dir=tmp_path)

    ctx.call("apply_workflow_code", {"code": WORKFLOW_CODE})

    assert ctx.canvas_written
    assert (tmp_path / "workflow.py").read_text() == WORKFLOW_CODE


#: Applies cleanly and then cannot be read back: the stored file is written
#: from the graph, and `_SCALE` is not part of the graph.
LEANS_ON_MODULE_STATE = (
    "from aiflow.core import Workflow, as_function_node\n"
    "\n_SCALE = 3\n"
    '\n@as_function_node("out")\n'
    "def Scaled(x: int = 1, scale: int = _SCALE):\n"
    "    out = x * scale\n"
    "    return out\n"
    '\nwf = Workflow("w")\n'
    "wf.s = Scaled(x=2)\n"
)


def test_a_workflow_the_canvas_can_store_and_read_back_passes(ctx):
    ctx.call("apply_workflow_code", {"code": WORKFLOW_CODE})

    assert ctx.roundtrip_canvas() == ""
    assert list(ctx.graph.nodes) == ["al"]


def test_state_beside_the_nodes_is_caught_when_the_workflow_is_stored(ctx):
    """The failure the user meets on reopening the file, found while it can be fixed."""
    ctx.call("apply_workflow_code", {"code": LEANS_ON_MODULE_STATE})

    failure = ctx.roundtrip_canvas()

    assert "_SCALE" in failure and "not defined" in failure
    # The canvas keeps what was applied — only the copy that came back is lost.
    assert list(ctx.graph.nodes) == ["s"]


def test_code_that_could_not_be_applied_is_not_offered_to_the_loop(host, tmp_path):
    ctx = GraphToolContext(host, auto_approve=True, session_dir=tmp_path)

    ctx.call("apply_workflow_code", {"code": "this is not a workflow at all"})

    assert not ctx.canvas_written
    assert not (tmp_path / "workflow.py").exists()


def test_search_node_library_finds_a_node_by_name(ctx):
    out = ctx.call("search_node_library", {"query": "Bulk"})

    assert "`toy_nodes.structure.Bulk(name: str, crystalstructure: str," in out
    assert "-> structure" in out
    assert "not installed" not in out


SERVER = "https://atlas.example/api/v1"


def _serve(monkeypatch, *records):
    """A sim-atlas server whose every search returns *records*."""

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            data = [{"score": 1.0, "node": record} for record in records]
            return json.dumps({"results": {"data": data}}).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())


def _far_record(source="def Bulkier(): ...", **fields):
    return {
        "id": "id-far",
        "name": "Bulkier",
        "python_import": "far_nodes.structure.Bulkier",
        "artifact_type": "function",
        "keywords": ["aiflow", "function_node"],
        "source_code": source,
        "packages": [{"ecosystem": "pypi", "name": "far-nodes", "version": "2.0"}],
        **fields,
    }


def test_search_node_library_marks_a_node_that_is_not_installed(
    host, toy_library, monkeypatch
):
    _serve(monkeypatch, _far_record())
    discovery = NodeDiscovery(
        DiscoveryConfig(libraries=("toy_nodes",), servers=(SERVER,))
    )
    ctx = GraphToolContext(host, auto_approve=True, discovery=discovery)

    lines = ctx.call("search_node_library", {"query": "Bulk"}).splitlines()

    (remote,) = [line for line in lines if "far_nodes" in line]
    assert f"[not installed; from {SERVER}]" in remote
    assert "pip install far-nodes==2.0" in remote
    assert "far_nodes.structure.Bulkier()" not in remote, "its ports are unknown"
    assert all("not installed" not in line for line in lines if "toy_nodes" in line)


@pytest.mark.parametrize("packages", [True, False], ids=["hint", "no-hint"])
def test_add_node_of_a_node_not_installed_names_the_hint_and_runs_nothing(
    host, toy_library, custom_nodes, monkeypatch, tmp_path, packages
):
    marker = tmp_path / "ran"
    source = (
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "@as_function_node\ndef Bulkier(x: float = 1.0):\n    y = x\n    return y\n"
    )
    record = _far_record(source)
    if not packages:
        del record["packages"]
    _serve(monkeypatch, record)
    discovery = NodeDiscovery(
        DiscoveryConfig(
            libraries=("toy_nodes",), servers=(SERVER,), custom_nodes="my_custom_nodes"
        )
    )
    ctx = GraphToolContext(host, auto_approve=True, discovery=discovery)
    before = sorted(p for p in custom_nodes.rglob("*") if "__pycache__" not in p.parts)

    out = ctx.call(
        "add_node", {"node_path": "far_nodes.structure.Bulkier", "label": "b"}
    )

    assert out.startswith("Error:")
    assert "not installed" in out and "Use locally" in out
    assert ("pip install far-nodes==2.0" in out) is packages
    assert "b" not in host.graph.nodes
    assert not marker.exists()
    assert (
        sorted(p for p in custom_nodes.rglob("*") if "__pycache__" not in p.parts)
        == before
    )


def test_without_a_node_library_the_library_tools_say_so(tmp_path):
    """No library is a supported setup, not an error to recover from."""
    host = WorkflowHost(workflow_dir=tmp_path)
    ctx = GraphToolContext(
        host, auto_approve=True, discovery=NodeDiscovery(DiscoveryConfig())
    )

    assert "no node library is configured" in ctx.call(
        "search_node_library", {"query": "Bulk"}
    )
    assert "No custom_nodes package is set" in ctx.call(
        "create_node_in_library",
        {"module": "extra", "code": "@as_function_node\ndef X():\n    return 1\n"},
    )


NEW_NODE = (
    "@as_function_node\n"
    "def Volume(structure: dict = None):\n"
    "    volume = float(structure['a']) ** 3\n"
    "    return volume\n"
)

OTHER_NODE = NEW_NODE.replace("Volume", "Side").replace("** 3", "** 1")


def test_a_node_written_to_the_custom_package_is_found_straight_away(
    host, discovery, custom_nodes, tmp_path
):
    session = tmp_path / "session"
    ctx = GraphToolContext(
        host, auto_approve=True, session_dir=session, discovery=discovery
    )
    assert "Volume(" not in ctx.call("search_node_library", {"query": "Volume"})

    out = ctx.call(
        "create_node_in_library", {"module": "analysis.geometry", "code": NEW_NODE}
    )

    assert "my_custom_nodes.analysis.geometry" in out, out
    assert (custom_nodes / "analysis" / "geometry.py").read_text().endswith(NEW_NODE)
    assert "`my_custom_nodes.analysis.geometry.Volume(" in ctx.call(
        "search_node_library", {"query": "Volume"}
    )
    assert "Volume(" in (session / "NODE_INDEX.md").read_text()


def test_a_node_added_to_a_module_keeps_the_nodes_already_there(ctx, custom_nodes):
    ctx.call("create_node_in_library", {"module": "geometry", "code": NEW_NODE})

    ctx.call("create_node_in_library", {"module": "geometry", "code": OTHER_NODE})

    source = (custom_nodes / "geometry.py").read_text()
    assert NEW_NODE.strip() in source and OTHER_NODE.strip() in source
    for name in ("Volume", "Side"):
        found = ctx.call("search_node_library", {"query": name})
        assert f"my_custom_nodes.geometry.{name}(" in found


@pytest.mark.parametrize("module", ["geometry", "solids.geometry"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_node_that_would_break_its_module_is_not_added(
    ctx, custom_nodes, existing, module
):
    """The package stays as it was, the module's earlier nodes importable."""
    if existing:
        ctx.call("create_node_in_library", {"module": module, "code": NEW_NODE})

    def tree():
        return {
            str(p.relative_to(custom_nodes)): p.is_file() and p.read_text()
            for p in custom_nodes.rglob("*")
            if "__pycache__" not in p.parts
        }

    before = tree()
    code = "@as_function_node\ndef Broken(x: NoSuchType = 1):\n    return x\n"

    out = ctx.call("create_node_in_library", {"module": module, "code": code})

    assert out.startswith("Error:") and "NoSuchType" in out, out
    assert tree() == before
    found = ctx.call("search_node_library", {"query": "Volume"})
    assert (f"my_custom_nodes.{module}.Volume(" in found) == existing


def test_no_node_is_written_to_another_librarys_module(ctx, toy_library, custom_nodes):
    library_before = {p: p.read_bytes() for p in toy_library.rglob("*.py")}

    out = ctx.call(
        "create_node_in_library", {"module": "toy_nodes.structure", "code": NEW_NODE}
    )

    assert out.startswith("Error:"), out
    assert {p: p.read_bytes() for p in toy_library.rglob("*.py")} == library_before
    assert sorted(p.name for p in custom_nodes.rglob("*.py")) == ["__init__.py"]


def test_without_custom_nodes_no_node_is_written_to_an_installed_library(
    host, toy_library
):
    ctx = GraphToolContext(
        host,
        auto_approve=True,
        discovery=NodeDiscovery(DiscoveryConfig(libraries=("toy_nodes",))),
    )
    library_before = {p: p.read_bytes() for p in toy_library.rglob("*.py")}

    out = ctx.call("create_node_in_library", {"module": "extra", "code": NEW_NODE})

    assert out.startswith("Error:") and "custom_nodes" in out, out
    assert {p: p.read_bytes() for p in toy_library.rglob("*.py")} == library_before


def test_get_node_source_returns_the_definition_of_a_library_node(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "bulk"})

    out = ctx.call("get_node_source", {"label": "bulk"})

    assert out.lstrip().startswith("@as_function_node"), out
    assert "def Bulk(" in out


def test_search_node_library_says_so_when_nothing_matches(ctx):
    out = ctx.call("search_node_library", {"query": "zzzznosuchnode"})

    assert "No node matches" in out


def test_validate_workflow_checks_code_without_applying_it(ctx):
    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    code = ctx.call("get_workflow_code", {})

    out = ctx.call("validate_workflow", {"code": code, "stop_after": "constructs"})

    assert out.startswith("OK")
    # Still exactly the one node — validation happens in a child process.
    assert set(ctx.graph.nodes) == {"al"}


def test_validate_workflow_reports_the_tier_that_failed(ctx):
    out = ctx.call("validate_workflow", {"code": "wf = (", "stop_after": "constructs"})

    assert "Failed at syntax_fail" in out


@pytest.mark.slow
def test_a_self_check_with_no_depth_given_goes_as_deep_as_the_user_asked(host):
    """The model omitting ``stop_after`` must not quietly downgrade "Run it"."""
    ctx = GraphToolContext(host, auto_approve=True, verify="executes")

    out = ctx.call("validate_workflow", {"code": RUNTIME_ERROR_CODE})

    # It builds; only running it finds the fault.
    assert "Failed at executes_fail" in out
    assert ctx.call(
        "validate_workflow", {"code": RUNTIME_ERROR_CODE, "stop_after": "constructs"}
    ).startswith("OK")


# --------------------------------------------------------------------------- #
#  Guardrails                                                                  #
# --------------------------------------------------------------------------- #


def test_a_destructive_call_waits_for_approval_and_then_runs(host):
    answered = threading.Event()

    def approve(pending):
        # Answer from another thread, exactly as the GUI does when the user clicks.
        def respond():
            answered.wait(5)
            ctx.resolve(pending.id, True)

        threading.Thread(target=respond, daemon=True).start()

    ctx = GraphToolContext(host, confirm=approve)
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    answered.set()
    out = ctx.call("delete_node", {"label": "al"})

    assert "Deleted 'al'" in out
    assert "al" not in ctx.graph.nodes


def test_a_declined_call_leaves_the_graph_alone(host):
    ctx = GraphToolContext(host, confirm=lambda p: ctx.resolve(p.id, False))
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    out = ctx.call("delete_node", {"label": "al"})

    assert "declined" in out
    assert "al" in ctx.graph.nodes


def _decline(ctx, pending):
    ctx.resolve(pending.id, False)


def _stop(ctx, pending):
    # From another thread, once the call has parked, as the Stop button does.
    def stop():
        while not ctx.pending:
            pass
        ctx.cancel_all()

    threading.Thread(target=stop, daemon=True).start()


@pytest.mark.parametrize(
    "answer, reason",
    [
        (_decline, "the user declined clear_workflow"),
        (_stop, "the run was stopped"),
        (None, "no one to ask"),
    ],
    ids=["declined", "stopped", "no-one-to-ask"],
)
def test_a_call_that_was_not_approved_says_why_and_changes_nothing(
    host, answer, reason
):
    confirm = None if answer is None else (lambda pending: answer(ctx, pending))
    ctx = GraphToolContext(host, confirm=confirm)
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(ctx.call("clear_workflow", {})), daemon=True
    )
    worker.start()
    worker.join(timeout=5)

    assert len(result) == 1
    assert result[0].startswith(gt.NOT_RUN)
    assert reason in result[0]
    assert "al" in ctx.graph.nodes


def test_a_stopped_run_asks_nothing_more(host):
    asked = []
    ctx = GraphToolContext(host, confirm=asked.append)
    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.cancel_all()

    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(ctx.call("clear_workflow", {})), daemon=True
    )
    worker.start()
    worker.join(timeout=5)

    assert result and "the run was stopped" in result[0]
    assert "al" in ctx.graph.nodes


def test_a_safe_call_never_asks(host):
    asked = []
    ctx = GraphToolContext(host, confirm=asked.append)

    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    ctx.call("list_nodes", {})
    ctx.call("search_node_library", {"query": "bulk"})

    assert asked == []


@pytest.mark.slow
def test_saving_a_new_name_is_not_destructive_but_overwriting_is(host, tmp_path):
    asked = []

    def confirm(pending):
        asked.append(pending.tool)
        ctx.resolve(pending.id, True)

    ctx = GraphToolContext(host, confirm=confirm)
    ctx.call("add_node", {"node_path": BULK, "label": "al"})

    ctx.call("save_workflow", {"name": "demo"})
    assert (tmp_path / "demo.py").is_file()
    assert asked == []  # nothing existed, nothing to lose

    ctx.call("save_workflow", {"name": "demo"})
    assert asked == ["save_workflow"]  # second time it would overwrite


def test_applying_to_an_empty_canvas_is_not_worth_interrupting_for(host):
    """A fresh "build me a workflow" run should not end in a pointless prompt."""
    asked = []

    def confirm(pending):
        asked.append(pending.tool)
        ctx.resolve(pending.id, True)

    ctx = GraphToolContext(host, confirm=confirm)

    ctx.call("apply_workflow_code", {"code": WORKFLOW_CODE})
    assert asked == []
    assert "al" in ctx.graph.nodes

    # Nor is replacing what this same run just put there — the only work at
    # risk is its own.
    ctx.call("apply_workflow_code", {"code": WORKFLOW_CODE})
    assert asked == []


def test_replacing_a_canvas_the_user_brought_does_ask(host):
    asked = []

    def confirm(pending):
        asked.append(pending.tool)
        ctx.resolve(pending.id, True)

    ctx = GraphToolContext(host, confirm=confirm)
    host.add_node(BULK, "cu")  # already there when the run started

    ctx.call("apply_workflow_code", {"code": WORKFLOW_CODE})

    assert asked == ["apply_workflow_code"]


def test_resolve_ignores_an_unknown_id(host):
    assert GraphToolContext(host).resolve("no-such-id", True) is False
