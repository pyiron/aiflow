"""
tests/unit/core/test_workflow_to_graph.py
─────────────────────────────────────────
Tests for turning workflow code into a graph: ``workflow_code_to_graph``,
``Graph.load_from_code`` and ``workflow_code_to_graph_and_run`` (the GUI's run
action).  They must load the same code into the same graph, so the tests of
how code is loaded run through every one of them (the ``load`` fixture).

The code runs as a module of its own, with the real aiflow API.  So a node it
defines must be the same kind of node as an imported one, although no import
reaches its class: a copy is rebuilt from the definition the decorator captured.
"""

import copy
import importlib.util
import pickle
import runpy
import sys
import textwrap
import types
from pathlib import Path

import pytest

from aiflow.core import get_hash
from aiflow.core.graph import Graph
from aiflow.core.node import (
    FunctionNode,
    GroupNode,
    Node,
    create_node_from_source,
    run_as_module,
)
from aiflow.core.ports import get_port_list
from aiflow.core.workflow_to_graph import (
    workflow_code_to_graph,
    workflow_code_to_graph_and_run,
)


@pytest.fixture(
    params=[
        "workflow_code_to_graph",
        "workflow_code_to_graph(path)",
        "Graph.load_from_code",
        "workflow_code_to_graph_and_run",
    ]
)
def load(request, tmp_path):
    """Every way of turning workflow code into a graph."""
    if request.param == "workflow_code_to_graph":
        return workflow_code_to_graph
    if request.param == "workflow_code_to_graph_and_run":
        return lambda code: workflow_code_to_graph_and_run(code)[0]
    from_file = (
        Graph.load_from_code
        if request.param == "Graph.load_from_code"
        else workflow_code_to_graph
    )

    def via_file(code):
        path = tmp_path / "workflow.py"
        path.write_text(code, encoding="utf-8")
        return from_file(path)

    return via_file


LONG_DOCSTRING = (
    '"""\n' + "\n".join(f"documentation line {i}" for i in range(45)) + '\n"""'
)

BODY = (
    "from aiflow.core import Workflow, as_function_node\n"
    "\n"
    '@as_function_node("out")\n'
    "def Double(x: int = 2):\n"
    "    out = 2 * x\n"
    "    return out\n"
    "\n"
    'wf = Workflow("w")\n'
    "wf.d = Double(x=3)\n"
)


def test_a_docstring_above_a_future_import_becomes_the_description(load):
    code = f"{LONG_DOCSTRING}\n\nfrom __future__ import annotations\n\n{BODY}"

    graph = load(code)

    assert list(graph.nodes) == ["d"]
    assert graph.description.startswith("documentation line 0")


@pytest.mark.parametrize("future", ["from __future__ import annotations\n", ""])
def test_a_future_import_makes_no_difference_to_port_types(load, future):
    code = future + (
        "from typing import Optional\n"
        "from aiflow.core import Node, Workflow, as_function_node\n"
        "class Structure: pass\n"
        '@as_function_node("out")\n'
        "def Typed(s: Structure = None, n: Node = None, o: Optional[int] = None):\n"
        "    out = 1\n"
        "    return out\n"
        'wf = Workflow("w")\n'
        "wf.t = Typed()\n"
    )

    inputs = load(code).nodes["t"].inputs

    assert inputs["s"].type.__name__ == "Structure"
    assert inputs["n"].type is Node
    assert inputs["o"].type == int | None


@pytest.mark.parametrize(
    "node, message",
    [
        (
            '@as_function_node("out")\ndef Double(x: NotDefinedAnywhere = 2):\n'
            "    out = 2 * x\n    return out\n",
            "NotDefinedAnywhere",
        ),
        (
            "@as_function_node\ndef Double(x: int = 2):\n    return 2 * x\n",
            "output_label",
        ),
    ],
    ids=["undefined_annotation", "unnamed_return"],
)
def test_code_that_fails_as_a_script_fails_the_load(load, node, message):
    code = (
        "from aiflow.core import Workflow, as_function_node\n"
        f"{node}"
        'wf = Workflow("w")\n'
        "wf.d = Double(x=3)\n"
    )

    with pytest.raises(Exception, match=message):
        load(code)


# --------------------------------------------------------------------------- #
#  Which graph the code defines                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "definition",
    [
        'anything = Workflow("w")',
        'anything = Graph("w")',
        'wf = again = Workflow("w")',
        'wf = Workflow("w")\ngraph = wf.graph',
    ],
)
def test_the_one_module_level_graph_is_loaded_whatever_its_name(load, definition):
    graph = load(f"from aiflow.core import Graph, Workflow\n{definition}\n")

    assert isinstance(graph, Graph)
    assert graph.label == "w"


@pytest.mark.parametrize(
    "definitions, found",
    [
        ("x = 1\n", ["found none"]),
        ("def build():\n    return Workflow('w')\n", ["found none"]),
        (
            "wf = Workflow('a')\nother = Workflow('b')\n",
            ["wf (Workflow)", "other (Workflow)"],
        ),
        (
            "wf = Workflow('a')\nother = Graph('b')\n",
            ["wf (Workflow)", "other (Graph)"],
        ),
    ],
)
def test_code_without_exactly_one_graph_is_refused_naming_what_it_has(
    load, definitions, found
):
    with pytest.raises(ValueError) as exc:
        load(f"from aiflow.core import Graph, Workflow\n{definitions}")

    assert all(name in str(exc.value) for name in found)


@pytest.mark.parametrize(
    "line", ["wf = (", "return 1"], ids=["parser", "compiler only"]
)
def test_a_syntax_error_is_raised_as_itself(load, line):
    with pytest.raises(SyntaxError) as exc:
        load(f"x = 1\n{line}\n")

    assert exc.value.lineno == 2


# --------------------------------------------------------------------------- #
#  A node the code defines is like an imported one                             #
# --------------------------------------------------------------------------- #


_DEFINITIONS = {
    "Total": """\
@as_function_node("total", isolate=True)
def Total(values: PortList = PortList(["a", "b"], item_type=int), start: int = 0):
    return start + sum(values.values())
""",
    "Settings": """\
@as_inp_dataclass_node
@dataclass
class Settings:
    size: int = 1
    tags: list = field(default_factory=list)
""",
    "Report": """\
@as_out_dataclass_node
@dataclass
class Report:
    size: int = 1
""",
}

_IMPORTS = """\
from dataclasses import dataclass, field
from aiflow.core import (
    Graph, PortList, Workflow, as_function_node, as_inp_dataclass_node,
    as_out_dataclass_node, group_node,
)
"""


@pytest.fixture(params=["imported", "workflow code", "rebuilt from source"])
def node_class(request, tmp_path, monkeypatch):
    """``node_class(name)`` is the class of one of ``_DEFINITIONS``, and the
    module it must report, for each way a node class comes to exist."""

    def get(name):
        if request.param == "imported":
            module = f"imported_{name.lower()}"
            (tmp_path / f"{module}.py").write_text(_IMPORTS + _DEFINITIONS[name])
            monkeypatch.syspath_prepend(tmp_path)
            return getattr(importlib.import_module(module), name), module
        if request.param == "workflow code":
            code = f"{_IMPORTS}{_DEFINITIONS[name]}wf = Workflow('w')\nwf.n = {name}()"
            return type(workflow_code_to_graph(code).nodes["n"]), "__main__"
        node, error = create_node_from_source(_DEFINITIONS[name], name)
        assert error is None
        return type(node), "__main__"

    yield get
    for name in _DEFINITIONS:
        sys.modules.pop(f"imported_{name.lower()}", None)


_COPIES = [
    copy.deepcopy,
    lambda obj: obj.copy(),
    lambda obj: pickle.loads(pickle.dumps(obj)),
]


def test_a_function_node_works_the_same_wherever_it_is_defined(node_class):
    Total, module = node_class("Total")
    node = Total(values=["p", "q"], p=1, q=2, start=3, label="t")

    assert isinstance(node, FunctionNode)
    assert node._module_path == f"{module}.Total"
    assert node.isolate is True
    assert get_port_list(node.inputs["values"]).item_type is int
    assert node.run() == 6

    reserved = Total(store=True, executor="pool", debug=True)
    assert [reserved.inputs[p].value for p in ("store", "executor", "debug")] == [
        True,
        "pool",
        True,
    ]


@pytest.mark.parametrize(
    "name, values",
    [
        ("Total", {"values": ["p", "q"], "p": 1, "q": 2, "start": 3}),
        ("Settings", {"size": 4, "tags": ["x"]}),
        ("Report", {}),
    ],
)
@pytest.mark.parametrize("duplicate", _COPIES, ids=["deepcopy", "copy", "pickle"])
def test_a_node_and_a_graph_of_it_survive_a_copy(node_class, name, values, duplicate):
    cls, module = node_class(name)
    node = cls(label="n", **values)
    graph = Graph("g")
    graph.add_node(cls(label="n", **values))

    for twin, of_node in (
        (duplicate(node), True),
        (duplicate(graph).nodes["n"], False),
    ):
        assert twin.label == "n"
        assert twin._module_path == f"{module}.{name}"
        assert list(twin.outputs.ports) == list(node.outputs.ports)
        for port, value in values.items():
            if port != "values":
                assert twin.inputs[port].value == value
        assert list(twin.inputs.ports) == list(node.inputs.ports)
        if name == "Total":
            # Node.copy() loses the switch, for imported nodes as well.
            if not (of_node and duplicate is _COPIES[1]):
                assert twin.isolate is True
            assert get_port_list(twin.inputs["values"]).item_type is int
            assert twin.run() == 6


def _hashes(graph, prefix=""):
    out = {}
    for label, node in graph.nodes.items():
        out[prefix + label] = (node._module_path, get_hash(node))
        if isinstance(node, GroupNode):
            out |= _hashes(node.subgraph, f"{prefix}{label}/")
    return out


def test_a_loaded_file_hashes_like_the_same_file_run_as_a_script(load, tmp_path):
    """Every kind of node a file can define reports the module ``__main__``, and
    so do the other classes and functions whose values its nodes take."""
    code = (
        "from enum import Enum\n"
        + _IMPORTS
        + "".join(_DEFINITIONS.values())
        + """
@group_node("total")
def Grouped(start: int = 1):
    inner = Workflow("inner")
    inner.total = Total(start=start, a=1, b=2)
    return inner.total

@as_function_node("report")
def MakeReport(settings=None):
    return Report.pure_dataclass(size=settings.size)

wf = Workflow("w")
wf.settings = Settings(size=3)
wf.make = MakeReport(settings=wf.settings)
wf.report = Report(input=wf.make)
wf.grouped = Grouped(start=2)

class Mode(Enum):
    FAST = 1

@dataclass
class Box:
    size: int = 1
    class Lid:
        pass

@as_function_node("out")
def Use(value=None):
    return value

def box():
    @dataclass
    class Local:
        size: int = 1
    return Local()

wf.use_enum = Use(Mode.FAST)
wf.use_instance = Use(Box(2))
wf.use_class = Use(Box)
wf.use_nested_class = Use(Box.Lid)
wf.use_function = Use(box)
"""
    )
    script = tmp_path / "script.py"
    script.write_text(code)

    graph = load(code)
    loaded = _hashes(graph)

    assert loaded == _hashes(
        runpy.run_path(str(script), run_name="__main__")["wf"]._graph
    )
    assert loaded["settings"][0] == "__main__.Settings"
    assert loaded["grouped"][0] == "__main__.Grouped"
    # A class one of its functions defines only when it is called.
    box = graph.nodes["use_function"].inputs["value"].value
    assert type(box()).__module__ == "__main__"


# --------------------------------------------------------------------------- #
#  Copying a node whose class was defined by the workflow file                 #
# --------------------------------------------------------------------------- #


ALLOY = (
    "from aiflow.core import Workflow, as_function_node, group_node\n"
    '\n@as_function_node("composition")\n'
    "def AlloyComposition(host: str = 'Ni', solute: str = 'Al', x: float = 0.1):\n"
    "    composition = (host, solute, x)\n"
    "    return composition\n"
    '\n@group_node("composition")\n'
    "def SfeModel(host: str = 'Ni', solute: str = 'Al', x: float = 0.1):\n"
    '    wf = Workflow("sfe")\n'
    "    wf.sweep_alloy = AlloyComposition(host=host, solute=solute, x=x)\n"
    "    return wf.sweep_alloy\n"
    '\nwf = Workflow("w")\n'
    "wf.a = AlloyComposition(x=0.2)\n"
    "wf.g = SfeModel(x=0.3)\n"
)


@pytest.mark.parametrize("duplicate", _COPIES, ids=["deepcopy", "copy", "pickle"])
def test_a_group_of_such_nodes_can_be_copied(duplicate):
    """What the port loss actually broke.

    A group is copied whenever it is passed to another node as a value — a
    plotting node reading a parameter sweep, say — so a workflow that ran
    perfectly well failed the moment anything consumed the group.
    """
    group = workflow_code_to_graph(ALLOY).nodes["g"]

    twin = duplicate(group)

    assert twin._module_path == "__main__.SfeModel"
    assert list(twin.subgraph.nodes) == ["sweep_alloy"]
    child = twin.subgraph.nodes["sweep_alloy"]
    assert child._module_path == "__main__.AlloyComposition"
    assert list(child.inputs.ports) == ["host", "solute", "x"]
    assert twin.run() == group.run()


@pytest.mark.parametrize("duplicate", _COPIES, ids=["deepcopy", "copy", "pickle"])
def test_a_node_its_group_defines_when_called_later_can_be_copied(duplicate):
    """A group is built again long after its code ran (the GUI rebuilds it)."""
    code = """\
from aiflow.core import Workflow, as_function_node, group_node

@group_node("out")
def Outer(x: int = 1):
    @as_function_node("out")
    def Inner(x: int = 1):
        out = x + 1
        return out
    inner = Workflow("inner")
    inner.i = Inner(x=x)
    return inner.i

"""
    node = run_as_module(code)["Outer"](x=2).subgraph.nodes["i"]

    twin = duplicate(node)

    assert twin._module_path == "__main__.Inner"
    assert twin.run() == 3


@pytest.mark.parametrize(
    "decorator, call",
    [
        ("as_inp_dataclass_node", "SettingsNode(size=2)"),
        ("as_out_dataclass_node", "SettingsNode(Settings(size=2))"),
    ],
)
def test_an_imported_class_made_a_node_in_the_file_keeps_its_module(
    load, decorator, call, tmp_path, monkeypatch, request
):
    """Only what the file defines reports ``__main__``; the library's class is
    left as it is, and the node hashes as when the file is run as a script."""
    (tmp_path / "library_settings.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Settings:\n"
        "    size: int = 1\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    request.addfinalizer(lambda: sys.modules.pop("library_settings", None))
    code = (
        f"from aiflow.core import Workflow, {decorator}\n"
        "from library_settings import Settings\n"
        f"SettingsNode = {decorator}(Settings)\n"
        "wf = Workflow('w')\n"
        f"wf.s = {call}\n"
    )
    script = tmp_path / "script.py"
    script.write_text(code)

    loaded = load(code).nodes["s"]

    assert sys.modules["library_settings"].Settings.__module__ == "library_settings"
    ran = runpy.run_path(str(script), run_name="__main__")["wf"]._graph.nodes["s"]
    assert (loaded._module_path, get_hash(loaded)) == (
        ran._module_path,
        get_hash(ran),
    )


def test_loading_a_file_leaves_the_classes_of_the_running_script_alone(monkeypatch):
    """A notebook and a workflow file may both define ``Report``; instances of
    the notebook's still pickle after the file is loaded."""
    main = types.ModuleType("__main__")
    monkeypatch.setitem(sys.modules, "__main__", main)
    exec(_IMPORTS + _DEFINITIONS["Report"], vars(main))
    instance = main.Report.pure_dataclass(size=3)

    workflow_code_to_graph(
        _IMPORTS + _DEFINITIONS["Report"] + "wf = Workflow('w')\nwf.r = Report()\n"
    )

    assert pickle.loads(pickle.dumps(instance)) == instance


# --------------------------------------------------------------------------- #
#  How the workflow file imports the framework                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("indent", ["", "    "])
@pytest.mark.parametrize(
    "header, deco, wf",
    [
        ("from aiflow.core import Workflow, as_function_node", "as_function_node", ""),
        (
            "from aiflow.core import Workflow\n"
            "from aiflow.core.node import as_function_node",
            "as_function_node",
            "",
        ),
        ("import aiflow.core", "aiflow.core.as_function_node", "aiflow.core."),
        ("import aiflow.core as ac", "ac.as_function_node", "ac."),
    ],
)
def test_every_import_style_gives_the_same_node(load, header, deco, wf, indent):
    """Indented code (pasted from inside a function or a notebook cell) is
    dedented first, and the definition is captured from the dedented code."""
    code = (
        f"{header}\n"
        f"@{deco}\n"
        "def Triple(x: int = 2):\n"
        "    tripled = 3 * x\n"
        "    return tripled\n"
        f'wf = {wf}Workflow("w")\n'
        "wf.t = Triple(x=4, store=True)\n"
    )

    node = load(textwrap.indent(code, indent)).nodes["t"]

    assert isinstance(node, FunctionNode)
    assert node.inputs["store"].value is True
    # The output label is inferred from the captured source.
    assert list(node.outputs.ports) == ["tripled"]


def test_a_node_that_cannot_stand_on_its_own_says_so():
    """A definition that reaches outside itself cannot be rebuilt from itself.

    Silence here is what produced the portless copies; the message names the
    node and the reason instead.
    """
    code = (
        "from aiflow.core import Workflow, as_function_node\n"
        "\n_SCALE = 3\n"
        '\n@as_function_node("out")\n'
        "def Scaled(x: int = 1, scale: int = _SCALE):\n"
        "    out = x * scale\n"
        "    return out\n"
        '\nwf = Workflow("w")\n'
        "wf.s = Scaled(x=2)\n"
    )
    node = workflow_code_to_graph(code).nodes["s"]

    with pytest.raises(RuntimeError) as exc:
        copy.deepcopy(node)

    assert "Scaled" in str(exc.value)
    assert "_SCALE" in str(exc.value)


def test_a_bare_run_call_is_not_executed_while_the_graph_is_built(tmp_path):
    """The caller decides whether to run; building the graph must not."""
    marker = tmp_path / "ran"
    code = (
        "from aiflow.core import Workflow, as_function_node\n"
        "\n@as_function_node\n"
        "def Touch(path: str):\n"
        "    import pathlib\n"
        "    pathlib.Path(path).write_text('ran')\n"
        "    done = True\n"
        "    return done\n"
        '\nwf = Workflow("w")\n'
        f"wf.t = Touch(path={str(marker)!r})\n"
        "wf.run()\n"
    )
    graph = workflow_code_to_graph(code)

    assert "t" in graph.nodes
    assert not marker.exists()


def test_a_bare_run_call_does_not_run_the_workflow_twice(tmp_path, capsys):
    """The GUI's run action runs the graph itself, so only once, and returns
    what the code printed while loading and running."""
    log = tmp_path / "runs"
    code = (
        "from aiflow.core import Workflow, as_function_node\n"
        "print('loading')\n"
        "\n@as_function_node\n"
        "def Count(path: str):\n"
        "    print('running')\n"
        "    with open(path, 'a') as f:\n"
        "        f.write('x')\n"
        "    done = True\n"
        "    return done\n"
        '\nwf = Workflow("w")\n'
        f"wf.c = Count(path={str(log)!r})\n"
        "wf.run()\n"
    )
    _, _, stdout_output = workflow_code_to_graph_and_run(code)

    assert log.read_text() == "x"
    assert stdout_output == "loading\nrunning\n"
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "line, stripped",
    [
        ("wf.run()", True),
        ("    wf.run( )  ", True),
        ("result = wf.run()", False),
        ("wf.run(executor=pool)", False),
        ("wf.runner()", False),
    ],
)
def test_only_bare_run_calls_are_stripped(line, stripped):
    from aiflow.core.workflow_to_graph import _strip_run_calls

    assert ("[stripped]" in _strip_run_calls(line)) is stripped


def test_a_main_block_does_not_run_on_load(load, tmp_path):
    marker = tmp_path / "ran"
    code = (
        "from pathlib import Path\n"
        "from aiflow.core import Workflow\n"
        'wf = Workflow("w")\n'
        'if __name__ == "__main__":\n'
        f"    Path({str(marker)!r}).touch()\n"
        'if __name__ == "__main__":\n'
        "    wf.run()\n"
    )

    assert load(code) is not None
    assert not marker.exists()


# --------------------------------------------------------------------------- #
#  The workflows of the node library                                           #
# --------------------------------------------------------------------------- #


def _library_workflows():
    spec = importlib.util.find_spec("aiflow_nodes")
    if spec is None or spec.origin is None:
        return []
    return sorted((Path(spec.origin).parents[2] / "workflows").glob("*.py"))


@pytest.mark.slow
@pytest.mark.parametrize("path", _library_workflows(), ids=lambda path: path.stem)
def test_every_workflow_of_the_node_library_loads(path, tmp_path, monkeypatch):
    pytest.importorskip("aiflow_nodes")
    monkeypatch.chdir(tmp_path)

    assert Graph.load_from_code(path).nodes
