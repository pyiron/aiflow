"""The cache key (``get_hash``): its contract.

Two nodes share a key only if they compute the same outputs: the key covers
the node's code (for a group, its children and their wiring), every input
value with its type, and the keys of the nodes its inputs come from.  A node
keeps its key in every process, and computing it costs one step per node.

Code identity is the normalized AST of the node's function plus the
``__version__`` of its top-level package: an edited body or a new version
changes the key, a comment or reformatting does not.  A helper or global the
function reads is not part of it.
"""

import importlib
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from aiflow.core import (
    Edge,
    FileStore,
    Graph,
    Workflow,
    as_function_node,
    get_hash,
    group_node,
)
from aiflow.core.identity import Keys
from fixtures.nodes import Add, Mul

# Cases the key does not satisfy yet, by the rule they break.
SEPARATES = pytest.mark.xfail(
    strict=True, reason="keys separate different computations"
)
SHARES = pytest.mark.xfail(strict=True, reason="equal computations share a key")


@as_function_node
def Echo(x: object = None):
    result = x
    return result


# Same signature and defaults, different code: only the code tells them apart.
@as_function_node
def Plus(x: float = 0.0, y: float = 0.0) -> float:
    result = x + y
    return result


@as_function_node
def Minus(x: float = 0.0, y: float = 0.0) -> float:
    result = x - y
    return result


# --------------------------------------------------------------------- values

BIG = np.arange(20_000)
BIG_CHANGED = BIG.copy()
BIG_CHANGED[-1] = -1

DIFFERENT_VALUES = {
    "int key vs str key": pytest.param({1: "a"}, {"1": "a"}, marks=SEPARATES),
    "tuple vs list": ((1, 2), [1, 2]),
    "False vs 0": (False, 0),
    "1 vs 1.0": (1, 1.0),
    "set vs frozenset": ({"a"}, frozenset({"a"})),
    "large arrays differing in one element": (BIG, BIG_CHANGED),
    "array dtypes": (np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.float64)),
    "array shapes": (np.zeros((2, 3)), np.zeros((3, 2))),
    "nested int key": pytest.param([{1: "a"}], [{"1": "a"}], marks=SEPARATES),
}

EQUAL_VALUES = {
    "set in other insertion order": pytest.param(
        set(["alpha", "beta", "gamma", "delta"]),
        set(["delta", "gamma", "beta", "alpha"]),
        # Not strict: whether the two orders agree depends on PYTHONHASHSEED.
        marks=pytest.mark.xfail(reason="equal computations share a key"),
    ),
    "dict in other insertion order": ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    "equal large arrays": (BIG, BIG.copy()),
    "explicit default": (None, "unset"),
}


@pytest.mark.parametrize("a, b", DIFFERENT_VALUES.values(), ids=DIFFERENT_VALUES)
def test_inputs_that_differ_in_value_or_type_get_different_keys(a, b):
    assert get_hash(Echo(x=a)) != get_hash(Echo(x=b))


@pytest.mark.parametrize("a, b", EQUAL_VALUES.values(), ids=EQUAL_VALUES)
def test_equal_inputs_get_equal_keys(a, b):
    node_b = Echo() if isinstance(b, str) and b == "unset" else Echo(x=b)
    assert get_hash(Echo(x=a)) == get_hash(node_b)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({1: "a", "b": 2}, marks=SHARES),
        pytest.param({(1, 2): "t"}, marks=SHARES),
        {None: 0},
    ],
    ids=["mixed key types", "tuple key", "None key"],
)
def test_every_dict_input_gets_a_key(value):
    assert get_hash(Echo(x=value)) != get_hash(Echo(x={}))


def test_a_key_follows_an_edit_of_the_node_or_its_sources():
    wf = Workflow("w")
    wf.a = Plus(x=1.0)
    wf.b = Plus(x=wf.a.outputs.result)
    before = get_hash(wf.a), get_hash(wf.b)
    wf.a.inputs.x.value = 2.0
    after = get_hash(wf.a), get_hash(wf.b)
    assert after[0] != before[0]
    assert after[1] != before[1]


@group_node("result")
def Shifted(x: float = 1.0):
    wf = Workflow("Shifted")
    wf.a = Plus(x=x, y=1.0, store=True)
    return wf.a


def _plain(x, store):
    wf = Workflow("w", store=store)
    wf.a = Plus(x=x)
    wf.b = Plus(x=wf.a.outputs.result, y=1.0, store=True)
    return wf, "b"


def _grouped(x, store):
    wf = Workflow("w", store=store)
    wf.a = Plus(x=x)
    wf.g = Shifted(x=wf.a.outputs.result)
    return wf, "g"


@pytest.mark.parametrize("build", [_plain, _grouped], ids=["chain", "group input"])
@pytest.mark.parametrize("same_workflow", [True, False], ids=["rerun", "rebuilt"])
def test_a_run_after_an_edit_of_a_source_does_not_restore_the_old_result(
    tmp_path, build, same_workflow
):
    wf, name = build(1.0, FileStore(tmp_path))
    assert wf.run()[name]["result"] == 2.0
    if same_workflow:
        wf.a.inputs.x.value = 2.0
    else:
        wf, name = build(2.0, FileStore(tmp_path))
    assert wf.run()[name]["result"] == 3.0


class _Engine:
    """A value that is keyed by its ``engine_id``, never encoded."""

    _do_not_serialize = True

    def __init__(self, engine_id):
        self.engine_id = engine_id


@pytest.mark.parametrize(
    "value",
    [2.0, None, "a", [1, 2], np.arange(3), _Engine("e1")],
    ids=["number", "the default", "str", "list", "array", "unencodable"],
)
def test_a_value_given_for_a_port_is_keyed_as_if_it_were_set_on_it(value):
    template = Echo(x=1.0)
    keys = Keys()  # one run's keys: the template's own key is not replaced
    plain = keys.of(template)
    given = keys.of(template, {"x": value})
    assert keys.of(template) == plain
    template.inputs.x.value = value
    assert given == Keys().of(template)


# --------------------------------------------------------------------- groups


def _list_group(cls, x=1.0):
    wf = Workflow("w")
    wf.a = cls(x=x, y=1.0)
    wf.b = Add(x=wf.a.outputs.result, y=1.0)
    wf.g = [wf.a, wf.b]
    return wf.g


def _graph_group(first, second, wire_from="A"):
    g = Graph()
    a = first(x=2.0, y=3.0)
    a.label = "A"
    b = second(x=1.0, y=1.0)
    b.label = "B"
    c = Add(x=4.0, y=4.0)
    c.label = "C"
    for n in (a, b, c):
        g.add_node(n)
    g.add_edge(Edge(wire_from, "result", "B", "x"))
    return g.group_nodes(["A", "B", "C"], group_name="G")


def _downstream_of_list_group(cls):
    wf = Workflow("w")
    wf.a = cls(x=1.0, y=1.0)
    wf.g = [wf.a]
    wf.d = Add(x=wf.g.outputs.result, y=1.0)
    return wf.d


DIFFERENT_GROUPS = {
    "list group, other child type": pytest.param(
        lambda: _list_group(Plus),
        lambda: _list_group(Minus),
        marks=SEPARATES,
    ),
    "group_nodes, other child type": pytest.param(
        lambda: _graph_group(Add, Mul),
        lambda: _graph_group(Mul, Mul),
        marks=SEPARATES,
    ),
    "group_nodes, other internal wiring": pytest.param(
        lambda: _graph_group(Add, Add, wire_from="A"),
        lambda: _graph_group(Add, Add, wire_from="C"),
        marks=SEPARATES,
    ),
    "node downstream of a group with other children": pytest.param(
        lambda: _downstream_of_list_group(Plus),
        lambda: _downstream_of_list_group(Minus),
        marks=SEPARATES,
    ),
}


@pytest.mark.parametrize(
    "build_a, build_b", DIFFERENT_GROUPS.values(), ids=DIFFERENT_GROUPS
)
def test_groups_that_compute_differently_get_different_keys(build_a, build_b):
    assert get_hash(build_a()) != get_hash(build_b())


def test_a_group_built_twice_keeps_its_key():
    assert get_hash(_graph_group(Add, Mul)) == get_hash(_graph_group(Add, Mul))
    assert get_hash(_list_group(Add)) == get_hash(_list_group(Add))


@SEPARATES
def test_a_stored_group_is_not_restored_for_a_group_with_other_children(tmp_path):
    def run(cls):
        wf = Workflow("w", store=FileStore(tmp_path))
        wf.a = cls(x=1.0, y=1.0)
        wf.g = [wf.a]
        return wf.run(store_all=True)["g"]["result"], wf.g.last_run_status

    assert run(Plus) == (2.0, "Success")
    assert run(Minus) == (0.0, "Success")


# -------------------------------------------------------------- code identity


@pytest.fixture
def node_module(tmp_path, monkeypatch):
    """Write a package ``keylib`` and (re)import its ``nodes`` module."""
    monkeypatch.syspath_prepend(str(tmp_path))
    # An edit of the same size within one second would reuse a stale .pyc.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    pkg = tmp_path / "keylib"
    pkg.mkdir()

    def load(source, version="1.0"):
        init = f'__version__ = "{version}"\n' if version else ""
        (pkg / "__init__.py").write_text(init)
        (pkg / "nodes.py").write_text(textwrap.dedent(source))
        for name in [
            m for m in sys.modules if m == "keylib" or m.startswith("keylib.")
        ]:
            del sys.modules[name]
        importlib.invalidate_caches()
        return importlib.import_module("keylib.nodes")

    yield load
    for name in [m for m in sys.modules if m == "keylib" or m.startswith("keylib.")]:
        del sys.modules[name]


FUNCTION = """
from aiflow.core import as_function_node

@as_function_node
def F(x: float = 0.0) -> float:
    result = {expr}
    return result
"""

FUNCTION_REFORMATTED = """
from aiflow.core import as_function_node


@as_function_node
def F(x: float = 0.0) -> float:
    # a comment
    result = (x + 1)
    return result
"""

GROUP = """
from aiflow.core import Workflow, as_function_node, group_node

@as_function_node
def Inc(x: float = 0.0) -> float:
    result = x + 1
    return result

@as_function_node
def Dec(x: float = 0.0) -> float:
    result = x - 1
    return result

@group_node("r")
def G(x: float = 1.0):
    wf = Workflow("G")
    wf.a = {inner}(x=x)
    return wf.a
"""


def _key(module, name="F"):
    return get_hash(getattr(module, name)(x=1.0))


@SEPARATES
def test_an_edited_function_body_changes_the_key(node_module):
    before = _key(node_module(FUNCTION.format(expr="x + 1")))
    assert _key(node_module(FUNCTION.format(expr="x * 100"))) != before


@SEPARATES
def test_an_edited_group_body_changes_the_key(node_module):
    before = _key(node_module(GROUP.format(inner="Inc")), "G")
    assert _key(node_module(GROUP.format(inner="Dec")), "G") != before


def test_a_new_package_version_changes_the_key(node_module):
    before = _key(node_module(FUNCTION.format(expr="x + 1"), version="1.0"))
    assert _key(node_module(FUNCTION.format(expr="x + 1"), version="2.0")) != before


def test_comments_and_formatting_keep_the_key(node_module):
    before = _key(node_module(FUNCTION.format(expr="x + 1")))
    assert _key(node_module(FUNCTION_REFORMATTED)) == before


@SEPARATES
def test_a_package_without_a_version_is_keyed_by_its_code(node_module):
    before = _key(node_module(FUNCTION.format(expr="x + 1"), version=None))
    assert _key(node_module(FUNCTION.format(expr="x * 100"), version=None)) != before


# ------------------------------------------------ processes and cost (slow)

_SET_KEY = """
import sys
sys.path.insert(0, {root!r})
from aiflow.core import get_hash
from keyset import S
print(get_hash(S(x={{"alpha", "beta", "gamma", "delta", "epsilon"}})))
"""


@pytest.mark.slow
@SHARES
def test_a_set_input_has_the_same_key_in_every_process(tmp_path):
    (tmp_path / "keyset.py").write_text(
        "from aiflow.core import as_function_node\n\n"
        "@as_function_node\n"
        "def S(x: object = None):\n"
        "    result = sorted(x)\n"
        "    return result\n"
    )
    keys = set()
    for seed in ("1", "2", "3"):
        p = subprocess.run(
            [sys.executable, "-c", _SET_KEY.format(root=str(tmp_path))],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
        )
        keys.add(p.stdout.strip().splitlines()[-1])
    assert len(keys) == 1


_DIAMONDS = """
from aiflow.core import FileStore, Workflow, get_hash
from fixtures.nodes import Add

wf = Workflow("d", store=FileStore("results"))
prev = wf.n0 = Add(x=1.0)
for i in range(40):
    left = Add(x=prev.outputs.result)
    right = Add(x=prev.outputs.result)
    setattr(wf, f"l{i}", left)
    setattr(wf, f"r{i}", right)
    prev = Add(x=left.outputs.result, y=right.outputs.result)
    setattr(wf, f"j{i}", prev)
get_hash(prev)

# A run takes the same keys (trim, store lookup), once per node.
prev.inputs.store.value = True
wf.run()
"""


@pytest.mark.slow
def test_the_key_of_a_graph_with_many_paths_costs_one_step_per_node(tmp_path):
    # 40 diamonds: 121 nodes, 2**40 paths.  A key that follows every path
    # again never finishes; one that computes each source's key once takes
    # well under a second.
    unit = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([unit, *sys.path])}
    subprocess.run(
        [sys.executable, "-c", _DIAMONDS],
        env=env,
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
