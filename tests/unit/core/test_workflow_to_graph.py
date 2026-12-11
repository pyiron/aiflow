"""
tests/unit/core/test_workflow_to_graph.py
─────────────────────────────────────────
Tests for turning workflow code into a graph: ``workflow_code_to_graph``,
``Graph.load_from_code`` and ``workflow_code_to_graph_and_run`` (the GUI's run
action).  They must load the same code into the same graph, so the tests of
how code is loaded run through every one of them (the ``load`` fixture).

Two things are interesting here.

What happens to a module *before* it is executed: PEP 563 lazy annotations are
asked for on the module's behalf so that type hints on locally-defined
``@as_function_node`` functions are not evaluated at exec time.  That rewriting
has to leave a module that already asks for them alone.

And what the nodes it produces are like afterwards: their classes exist only in
the namespace the workflow ran in, so copying one cannot go through an import
and has to go through the definition the decorator captured.
"""

import copy
import pickle
import textwrap

import pytest

from aiflow.core.graph import Graph
from aiflow.core.workflow_to_graph import (
    workflow_code_to_graph,
    workflow_code_to_graph_and_run,
)


@pytest.fixture(
    params=[
        "workflow_code_to_graph",
        "Graph.load_from_code",
        "workflow_code_to_graph_and_run",
    ]
)
def load(request, tmp_path):
    """Every way of turning workflow code into a graph."""
    if request.param == "workflow_code_to_graph":
        return workflow_code_to_graph
    if request.param == "Graph.load_from_code":

        def via_file(code):
            path = tmp_path / "workflow.py"
            path.write_text(code, encoding="utf-8")
            return Graph.load_from_code(path)

        return via_file
    return lambda code: workflow_code_to_graph_and_run(code)[0]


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


def test_a_workflow_that_asks_for_lazy_annotations_itself_still_applies(load):
    """Regression: the second `from __future__` line was a SyntaxError.

    Prepending one demotes the docstring above it to an ordinary statement, so
    the module's own future import is no longer at the top of the file.  A long
    markdown docstring is how a generated workflow usually gets there.
    """
    code = f"{LONG_DOCSTRING}\n\nfrom __future__ import annotations\n\n{BODY}"

    graph = load(code)

    assert list(graph.nodes) == ["d"]
    assert graph.description.startswith("documentation line 0")


def test_a_workflow_without_one_is_given_lazy_annotations_anyway(load):
    """The point of the rewriting: an unimportable hint must not stop exec."""
    code = (
        '"""Wraps a thing."""\n'
        "from aiflow.core import Workflow, as_function_node\n"
        "\n"
        '@as_function_node("out")\n'
        "def Wrap(thing: NotDefinedAnywhere = None):\n"
        "    out = thing\n"
        "    return out\n"
        "\n"
        'wf = Workflow("w")\n'
        "wf.w = Wrap()\n"
    )

    graph = load(code)

    assert list(graph.nodes) == ["w"]
    assert graph.description == "Wraps a thing."


def test_a_syntax_error_is_reported_as_the_one_the_user_wrote(load):
    with pytest.raises(SyntaxError) as exc:
        load("wf = (\n")

    assert "__future__" not in str(exc.value)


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


def test_a_node_defined_in_the_workflow_file_keeps_its_ports_when_copied():
    """Regression: the copy came back with no ports at all.

    Nothing rebuilt them, because the class is not importable and the fallback
    (``__new__`` plus ``__setstate__``) can only put port values back into
    ports that already exist.
    """
    node = workflow_code_to_graph(ALLOY).nodes["a"]

    duplicate = copy.deepcopy(node)

    assert list(duplicate.inputs.ports) == ["host", "solute", "x"]
    assert list(duplicate.outputs.ports) == ["composition"]
    assert duplicate.inputs["x"].value == 0.2
    assert duplicate.label == "a"


def test_a_group_of_such_nodes_can_be_copied():
    """What the port loss actually broke.

    A group is copied whenever it is passed to another node as a value — a
    plotting node reading a parameter sweep, say — so a workflow that ran
    perfectly well failed the moment anything consumed the group.
    """
    group = workflow_code_to_graph(ALLOY).nodes["g"]

    duplicate = group.copy()

    assert list(duplicate.subgraph.nodes) == ["sweep_alloy"]
    child = duplicate.subgraph.nodes["sweep_alloy"]
    assert list(child.inputs.ports) == ["host", "solute", "x"]


def test_such_a_node_can_also_be_pickled():
    """Same mechanism, and the same silent corruption before it was there."""
    node = workflow_code_to_graph(ALLOY).nodes["a"]

    duplicate = pickle.loads(pickle.dumps(node))

    assert list(duplicate.inputs.ports) == ["host", "solute", "x"]
    assert duplicate.inputs["x"].value == 0.2


# --------------------------------------------------------------------------- #
#  How the workflow file imports the framework                                 #
# --------------------------------------------------------------------------- #

_WRAP = (
    '\n@{deco}("out")\n'
    "def Triple(x: int = 2):\n"
    "    out = 3 * x\n"
    "    return out\n"
    '\nwf = {wf}("w")\n'
    "wf.t = Triple(x=4)\n"
)


@pytest.mark.parametrize("indent", ["", "    "])
def test_from_imports_get_the_exec_safe_decorator(load, indent):
    """Only the exec-safe ``as_function_node`` captures the definition, which
    is what lets a node whose class lives in the workflow file be copied.

    Indented code (pasted from inside a function or a notebook cell) is
    dedented first, and the definition is captured from the dedented code.
    """
    header = "from aiflow.core import Workflow, as_function_node"
    code = header + "\n" + _WRAP.format(deco="as_function_node", wf="Workflow")
    code += (
        "\n@as_function_node\n"
        "def Add(a: int = 1):\n"
        "    result = a + 1\n"
        "    return result\n"
        "\nwf.a = Add()\n"
    )
    graph = load(textwrap.indent(code, indent))

    duplicate = copy.deepcopy(graph.nodes["t"])

    assert list(duplicate.inputs.ports) == ["x"]
    assert duplicate.inputs["x"].value == 4
    # The output label is inferred from the captured source.
    assert list(graph.nodes["a"].outputs.ports) == ["result"]


def test_a_plain_module_import_builds_the_graph(load):
    code = "import aiflow.core\n" + _WRAP.format(
        deco="aiflow.core.as_function_node", wf="aiflow.core.Workflow"
    )

    assert list(load(code).nodes) == ["t"]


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


def test_stripping_run_calls_leaves_valid_python_when_the_call_is_a_whole_block():
    """A workflow file may end in ``if __name__ == "__main__": wf.run()``."""
    from aiflow.core.workflow_to_graph import workflow_code_to_graph

    code = (
        "from aiflow.core import Workflow\n"
        'wf = Workflow("w")\n'
        'if __name__ == "__main__":\n'
        "    wf.run()\n"
    )

    assert workflow_code_to_graph(code) is not None
