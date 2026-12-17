"""
tests/unit/core/test_roundtrip_corpus.py
────────────────────────────────────────
Empirical backing for **Proposition 2** (code–graph round-trip soundness) from
``docs/publication_concept.md``:

    For every workflow *w* in a representative corpus,
        load(save(w))  is graph-isomorphic to  w      (structural soundness)
        run(load(save(w))) == run(w)                  (semantic soundness)

This is the corpus-level check the concept doc recommends running in CI, as
opposed to validating on *every* ``save()`` call (which would re-execute the
emitted source on each save — see the "Round-trip test" section of the doc).

The reusable helper ``graph_iso`` compares two graphs up to the deterministic
label-renaming allowed by assumption (A3): node set, node class, isolate
switch, per-node unconnected input-port values, and the full edge-tuple set — recursing into
``GroupNode`` subgraphs.

NOTE: this module deliberately does NOT use ``from __future__ import
annotations``. Stringizing annotations turns a ``: Node`` higher-order port into
the string ``"Node"``, which the self-edge injection in
``graph._execute_nodes`` can fail to resolve — breaking execution of the
"higher-order" corpus member.
"""

import ast
import importlib
import tempfile
import unittest
from concurrent.futures import Executor
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest

from aiflow.core import Edge, NotData, Workflow, get_hash
from aiflow.core.groups import GroupNode, group_node
from aiflow.core.node import Node, as_function_node
from aiflow.core.stdlib.utilities import And, ListOf, Not, Or
from fixtures.nodes import (
    Add,
    AddGroup,
    ContainerDefaults,
    Echo,
    EchoGroup,
    FloatZeroDefault,
    JoinValues,
    Mul,
    MulAddGroup,
    ScaleBy,
    ZeroDefault,
    ZeroDefaultGroup,
)

# =========================================================================== #
#  Reusable structural-isomorphism helper                                       #
# =========================================================================== #


def _input_values(node) -> dict:
    """Map of unconnected input-port label -> value.

    Connected ports get their value from an edge at run time, so only
    unconnected ports carry standalone state that must survive a round-trip.
    """
    ports = node.inputs.ports
    items = ports.items() if hasattr(ports, "items") else ports
    return {
        label: port.value
        for label, port in items
        if not getattr(port, "connected", False)
    }


def _importable(entry):
    """Whether another session can import the factory of the group *entry*."""
    module = entry.get("factory_module")
    if not module or module == "__main__":
        return False
    try:
        return hasattr(importlib.import_module(module), entry["factory_name"])
    except ImportError:
        return False


def _without_printed_factory_sources(doc):
    """*doc* without the saved source of each group factory that code prints
    from its group's subgraph (one defined in a script or nested in a
    function): the reloaded factory's source is the printed one."""
    doc = dict(doc)
    nodes = {}
    for label, entry in doc.get("nodes", {}).items():
        if "subgraph" in entry:
            entry = dict(
                entry, subgraph=_without_printed_factory_sources(entry["subgraph"])
            )
            if entry.get("factory_nested") or not _importable(entry):
                entry.pop("factory_source", None)
                entry.pop("factory_version", None)
        nodes[label] = entry
    doc["nodes"] = nodes
    return doc


def _differences(a, b, path: str = "") -> list[str]:
    """Where *a* and *b* are not the same value, at any depth.  The same means
    equal and of the same type, so ``False``, ``0`` and ``0.0`` are three
    different inputs, and so are ``0.0`` and ``-0.0``; ``nan`` is the same as
    ``nan``, and arrays are the same when their dtype, shape and elements are.
    A dataclass defined in workflow code is a new class at each load, so its
    instances are the same when their class names and fields are."""
    if is_dataclass(a) and is_dataclass(b) and not isinstance(a, type):
        names = [f"{type(x).__module__}.{type(x).__qualname__}" for x in (a, b)]
        if names[0] != names[1]:
            return [f"{path}: {a!r} != {b!r}"]
        a, b = ({f.name: getattr(x, f.name) for f in fields(x)} for x in (a, b))
    if type(a) is not type(b):
        return [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(map(str, a.keys() ^ b.keys()))}"]
        return [d for k in a for d in _differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list | tuple):
        if len(a) != len(b):
            return [f"{path}: {a!r} != {b!r}"]
        return [
            d for i, x in enumerate(a) for d in _differences(x, b[i], f"{path}/{i}")
        ]
    if isinstance(a, np.ndarray):
        same = (
            a.dtype == b.dtype
            and a.shape == b.shape
            and np.array_equal(a, b, equal_nan=True)
        )
    elif isinstance(a, float | np.floating):
        same = repr(a) == repr(b)
    else:
        same = a == b
    return [] if same else [f"{path}: {a!r} != {b!r}"]


def _edge_tuples(graph) -> set:
    """Every edge (recursively, including subgraphs) as a hashable 4-tuple."""
    result = set()
    for e in graph.edges:
        result.add((e.source, e.sourceHandle, e.target, e.targetHandle))
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            result |= _edge_tuples(node.subgraph)
    return result


def graph_iso(g1, g2) -> tuple[bool, list[str]]:
    """Return ``(is_isomorphic, differences)`` for two graphs.

    Structural isomorphism up to assumption (A3): identical node labels, node
    classes, isolate switches, unconnected input-port values, and edge tuples,
    recursing into ``GroupNode`` subgraphs; and the same storage switch
    (``Workflow.storage_enabled``).
    """
    diffs: list[str] = []
    if g1._recording_enabled != g2._recording_enabled:
        diffs.append(
            f"storage switch {g1._recording_enabled} != {g2._recording_enabled}"
        )

    n1, n2 = set(g1.nodes.keys()), set(g2.nodes.keys())
    if n1 != n2:
        diffs.append(f"node labels differ: {n1 ^ n2}")
        return False, diffs

    for label in n1:
        a, b = g1.nodes[label], g2.nodes[label]
        # Not the Python class: a class defined by a workflow file is made anew
        # by each loader, and its module path is what the hash and document hold.
        if a.module_path != b.module_path:
            diffs.append(f"{label}: class {a.module_path} != {b.module_path}")
        ia, ib = getattr(a, "isolate", False), getattr(b, "isolate", False)
        if ia != ib:
            diffs.append(f"{label}: isolate {ia} != {ib}")
        va, vb = _input_values(a), _input_values(b)
        if _differences(va, vb):
            diffs.append(f"{label}: input values {va} != {vb}")
        if isinstance(a, GroupNode) and isinstance(b, GroupNode):
            ok, sub = graph_iso(a.subgraph, b.subgraph)
            if not ok:
                diffs += [f"{label}/{d}" for d in sub]

    e1, e2 = _edge_tuples(g1), _edge_tuples(g2)
    if e1 != e2:
        diffs.append(f"edges differ: {e1 ^ e2}")

    return (not diffs), diffs


def _hashes(graph, prefix: str = "") -> dict[str, str]:
    """Every node's hash by its label path, recursing into groups."""
    out = {}
    for label, node in graph.nodes.items():
        out[prefix + label] = get_hash(node)
        if isinstance(node, GroupNode):
            out.update(_hashes(node.subgraph, f"{prefix}{label}/"))
    return out


def _results(wf) -> dict:
    """What running *wf* gives, without live executors: every run makes its own,
    and none (``NotData``) when the node using it was restored from its store."""
    return {
        label: {
            port: value
            for port, value in outputs.items()
            if not isinstance(value, Executor)
            and not (isinstance(value, str) and value == NotData)
        }
        for label, outputs in wf.run().items()
    }


# =========================================================================== #
#  Nodes of corpus members — module-level so that they serialize               #
# =========================================================================== #


@as_function_node("y")
def Linear(x: float = 0.0, slope: float = 1.0, intercept: float = 0.0):
    y = slope * x + intercept
    return y


@as_function_node("results")
def Evaluate(calculator: Node, x_values: list):
    """Higher-order node: pull *calculator* for every value in *x_values*."""
    results = []
    for x in x_values:
        calculator.inputs.x.value = x
        results.append(calculator.pull())
    return results


@as_function_node("y", isolate=True)
def Isolated(x: float = 0.0) -> float:
    y = x + 1.0
    return y


@group_node("result")
def LogicGroup(x: bool = True, y: bool = False):
    """Inner nodes whose output labels are Python keywords."""
    wf = Workflow("inner")
    wf.either = Or(x=x, y=y)
    wf.both = And(x=wf.either, y=x)
    wf.neither = Not(x=wf.both)
    return wf.neither


@group_node("items")
def ItemsGroup(keys: float = 1.0):
    """Boundary ports named like port-collection attributes."""
    wf = Workflow("inner")
    wf.collect = ListOf(items={"x1": keys, "x2": 2.0})
    return wf.collect


@group_node("items", "or")
def KeywordOutputsGroup(x: bool = True, y: bool = False):
    """Two outputs, labelled like a port-collection attribute and a keyword."""
    wf = Workflow("inner")
    wf.collect = ListOf(items={"x1": x, "x2": y})
    wf.either = Or(x=x, y=y)
    return wf.collect, wf.either


@group_node("items", "keys")
def CollectionOutputsGroup(x: float = 1.0, y: float = 2.0):
    """Two outputs, labelled like port-collection attributes."""
    wf = Workflow("inner")
    wf.collect = ListOf(items={"x1": x, "x2": y})
    wf.add = Add(x=x, y=y)
    return wf.collect, wf.add


@group_node("total")
def InnerGroup(x: float = 1.0, y: float = 2.0):
    wf = Workflow("inner")
    wf.add = Add(x=x, y=y)
    return wf.add


@group_node("total")
def OuterGroup(x: float = 5.0):
    wf = Workflow("outer")
    wf.inner = InnerGroup(x=x, y=10.0)
    wf.mul = Mul(x=wf.inner, y=3.0)
    return wf.mul


# =========================================================================== #
#  The corpus                                                                   #
# =========================================================================== #


def _wf_chain():
    wf = Workflow("chain")
    wf.add = Add(x=3.0, y=4.0)
    wf.mul = Mul(x=wf.add, y=2.0)
    return wf


def _wf_group():
    wf = Workflow("with_group")
    wf.grp = AddGroup(x=3.0, y=4.0)
    wf.tail = Mul(x=wf.grp.outputs.sum, y=10.0)
    return wf


def _wf_multi_output_group():
    wf = Workflow("multi_out_group")
    wf.grp = MulAddGroup(x=2.0, y=3.0, z=1.0)
    return wf


def _wf_higher_order():
    wf = Workflow("higher_order")
    wf.calc = Linear(slope=2.0, intercept=1.0)
    wf.eval = Evaluate(calculator=wf.calc, x_values=[0.0, 1.0, 2.0])
    return wf


def _wf_storage_off():
    wf = _wf_chain()
    wf.storage_enabled = False
    return wf


def _wf_equal_to_default():
    """Inputs that compare equal to their port's default and are not it."""
    wf = Workflow("equal_to_default")
    wf.zero = ZeroDefault(x=False)
    wf.negative = FloatZeroDefault(x=-0.0)
    wf.containers = ContainerDefaults(items=[False], mapping={"a": 1.0})
    wf.group = ZeroDefaultGroup(x=0.0)
    return wf


def _wf_numpy_equal_to_default():
    """numpy values that compare equal to their port's default ``0``."""
    wf = Workflow("numpy_equal_to_default")
    wf.int_scalar = ZeroDefault(x=np.int64(0))
    wf.float_scalar = ZeroDefault(x=np.float64(0.0))
    wf.size1_array = ZeroDefault(x=np.array([0]))
    return wf


def _wf_value(value):
    """A workflow holding *value* on an input whose default is ``None``."""

    def build():
        wf = Workflow("value")
        wf.echo = Echo(value=value, k=1.0)
        return wf

    return build


def _wf_group_value(value):
    """A workflow holding *value* on the call of a group."""

    def build():
        wf = Workflow("group_value")
        wf.group = EchoGroup(value=value, k=1.0)
        return wf

    return build


def _wf_explicit_none():
    """``None`` set on a port whose default is not ``None``."""
    wf = Workflow("explicit_none")
    wf.zero = ZeroDefault(x=None)
    return wf


def _wf_keyword_labels():
    wf = Workflow("keyword_labels")
    wf.logic = LogicGroup(x=False, y=True)
    wf.either = Or(x=wf.logic, y=False)
    wf.tail = Not(x=wf.either)
    return wf


def _wf_keyword_input_labels():
    """Inputs labelled with Python keywords, which can't be keyword arguments."""
    wf = Workflow("keyword_input_labels")
    wf.add = Add(x=1.0, y=2.0)
    wf.join = JoinValues(items={"or": 1, "class": wf.add})
    return wf


def _wf_collection_labels():
    wf = Workflow("collection_labels")
    wf.grp = ItemsGroup(keys=3.0)
    wf.tail = Echo(value=wf.grp.outputs["items"])
    return wf


def _wf_multi_output_collection_labels():
    """References to outputs labelled ``items`` and ``keys`` on a node with
    more than one output, which code spells out in full."""
    wf = Workflow("multi_output_collection_labels")
    wf.grp = CollectionOutputsGroup(x=3.0, y=4.0)
    wf.tail = Echo(value=wf.grp.outputs["items"])
    wf.double = Mul(x=wf.grp.outputs["keys"], y=2.0)
    return wf


def _wf_multi_output_keyword_labels():
    """References to outputs labelled ``items`` and ``or`` on a node with more
    than one output, which code spells out in full."""
    wf = Workflow("multi_output_keyword_labels")
    wf.grp = KeywordOutputsGroup(x=False, y=True)
    wf.tail = Echo(value=wf.grp.outputs["items"])
    wf.negated = Not(x=wf.grp.outputs["or"])
    return wf


def _wf_nested_group_defaults():
    """Groups with defaults of their own and overrides at each call site."""
    wf = Workflow("nested_group_defaults")
    wf.outer = OuterGroup(x=2.0)
    wf.default = OuterGroup()
    return wf


def _wf_isolate():
    wf = Workflow("isolate")
    wf.iso = Isolated(x=2.0)
    wf.plain = Linear(x=1.0)
    wf.plain.isolate = True
    wf.iso_off = Isolated(x=1.0)
    wf.iso_off.isolate = False
    return wf


def _wf_port_list():
    wf = Workflow("port_list")
    wf.join = JoinValues(items={"p": 1, "q": 2})
    return wf


def _wf_grouped_chain():
    """A chain grouped from the graph's own nodes, feeding a node outside."""
    wf = Workflow("grouped_chain")
    wf.a = Add(x=1.0, y=2.0)
    wf.m = Mul(x=wf.a)
    wf.d = Add(x=wf.m)
    wf.graph.group_nodes(["a", "m"], group_name="G")
    return wf


def _wf_grouped_single_node():
    """One node without edges, grouped: its outputs are exposed unconnected."""
    wf = Workflow("grouped_single_node")
    wf.n = Add(x=1.0, y=2.0)
    wf.graph.group_nodes(["n"], group_name="G")
    return wf


def _wf_grouped_shared_input():
    """One outside source feeding two inner ports of the same name."""
    wf = Workflow("grouped_shared_input")
    wf.s = Add(x=1.0)
    wf.p = Add(x=wf.s, y=2.0)
    wf.q = Add(x=wf.s, y=3.0)
    wf.graph.group_nodes(["p", "q"], group_name="G")
    return wf


def _wf_grouped_all_inputs():
    """Grouped with every unconnected input exposed, defaults included."""
    wf = Workflow("grouped_all_inputs")
    wf.a = Add(x=1.0)
    wf.m = Mul(x=wf.a)
    wf.graph.group_nodes(["a", "m"], group_name="G", expose_all_inputs=True)
    return wf


def _wf_grouped_nested():
    """A group grouped again with another node."""
    wf = Workflow("grouped_nested")
    wf.a = Add(x=1.0, y=2.0)
    wf.m = Mul(x=wf.a, y=3.0)
    wf.d = Add(x=wf.m)
    wf.graph.group_nodes(["a", "m"], group_name="inner")
    wf.graph.group_nodes(["inner", "d"], group_name="outer")
    return wf


def _wf_grouped_port_list():
    """A node with a PortList grouped, one of its ports fed from outside."""
    wf = Workflow("grouped_port_list")
    wf.s = Add(x=1.0)
    wf.k = JoinValues(items={"c": 1, "d": 2}, c=wf.s)
    wf.graph.group_nodes(["k"], group_name="G")
    return wf


def _wf_grouped_port_list_fed_inside():
    """Two grouped nodes, one feeding a PortList port of the other."""
    wf = Workflow("grouped_port_list_fed_inside")
    wf.j = JoinValues(items={"a": 1, "b": 2})
    wf.k = JoinValues(items={"c": None, "d": 3}, c=wf.j)
    wf.graph.group_nodes(["j", "k"], group_name="G")
    return wf


def _wf_grouped_port_lists_same_label():
    """Two grouped nodes whose PortLists have a port of the same name."""
    wf = Workflow("grouped_port_lists_same_label")
    wf.j = JoinValues(items={"c": 1})
    wf.k = JoinValues(items={"c": 2})
    wf.graph.group_nodes(["j", "k"], group_name="G")
    return wf


def _wf_grouped_outputs():
    """Two grouped nodes with outputs of the same name, each used outside."""
    wf = Workflow("grouped_outputs")
    wf.a = Add(x=1.0)
    wf.m = Mul(x=wf.a, y=2.0)
    wf.p = Add(x=wf.a)
    wf.q = Add(x=wf.m)
    wf.graph.group_nodes(["a", "m"], group_name="G")
    return wf


def _wf_grouped_node_value():
    """A node that takes another node, outside the group, as a value."""
    wf = Workflow("grouped_node_value")
    wf.linear = Linear()
    wf.e = Evaluate(calculator=wf.linear, x_values=[1.0, 2.0])
    wf.graph.group_nodes(["e"], group_name="G")
    return wf


def _wf_grouped_reserved_port():
    """A node whose reserved port is set."""
    wf = Workflow("grouped_reserved_port")
    wf.a = Add(x=1.0, store=True)
    wf.graph.group_nodes(["a"], group_name="G")
    return wf


def _wf_grouped_file_node():
    """A grouped node that is defined in the workflow file."""
    wf = _wf_from_code(_FILE_NODE)()
    wf.graph.group_nodes([next(iter(wf.graph.nodes))], group_name="G")
    return wf


def _wf_grouped_factory_group():
    """A group of an imported factory inside a group of the graph's nodes."""
    wf = Workflow("grouped_factory_group")
    wf.g = AddGroup(x=1.0, y=2.0)
    wf.m = Mul(x=wf.g)
    wf.graph.group_nodes(["g", "m"], group_name="G")
    return wf


def _wf_grouped_copy():
    """A group and an edited copy of it in the same graph."""
    wf = Workflow("grouped_copy")
    wf.s = Add(x=3.0)
    wf.a = Add(x=wf.s)
    wf.m = Mul(x=wf.a)
    group = wf.graph.group_nodes(["a", "m"], group_name="G")
    copy = group.copy()
    wf.graph.add_copy(copy)
    wf.graph.add_edge(Edge("s", "result", copy.label, "x"))
    copy.subgraph.nodes["m"].inputs["y"].value = 10.0
    return wf


def _wf_grouped_required_inputs():
    """Inputs without a default, one fed from outside and one set."""
    wf = Workflow("grouped_required_inputs")
    wf.s = Add(x=1.0)
    wf.k = ScaleBy(x=wf.s, factor=3.0)
    wf.graph.group_nodes(["k"], group_name="G")
    return wf


def _wf_grouped_container_defaults():
    """Exposed inputs whose defaults are lists, dicts and tuples."""
    wf = Workflow("grouped_container_defaults")
    wf.k = ContainerDefaults(items=[1, 2])
    wf.graph.group_nodes(["k"], group_name="G", expose_all_inputs=True)
    return wf


def _wf_list_group():
    """A group made by assigning a list of the workflow's nodes."""
    wf = Workflow("list_group")
    wf.a = Add(x=1.0, y=2.0)
    wf.m = Mul(x=wf.a)
    wf.d = Add(x=wf.m)
    wf.g = [wf.a, wf.m]
    return wf


_FILE_GROUP_GROUPED_INSIDE = """
from aiflow.core import Workflow, group_node
from fixtures.nodes import Add, Mul


@group_node("result")
def Chain(x: float = 1.0):
    wf = Workflow("inner")
    wf.a = Add(x=x)
    wf.b = Mul(x=wf.a, y=2.0)
    wf.c = Add(x=wf.b, y=3.0)
    wf.d = Mul(x=wf.c, y=4.0)
    return wf.d


wf = Workflow("grouped_inside_group")
wf.g = Chain(x=5.0)
wf.z = Add(x=wf.g)
"""


def _wf_grouped_inside_group():
    """Nodes grouped in the subgraph of a group factory."""
    wf = _wf_from_code(_FILE_GROUP_GROUPED_INSIDE)()
    wf.g.subgraph.group_nodes(["b", "c"], group_name="H")
    return wf


_FILE_NODE = """
from aiflow.core import Workflow, as_function_node


@as_function_node("y")
def Double(x: float = 1.0) -> float:
    y = 2 * x
    return y


wf = Workflow("file_node")
wf.double = Double(x=3.0)
"""

_FILE_DATACLASS_NODE = """
from dataclasses import dataclass

from aiflow.core import Workflow, as_inp_dataclass_node


@as_inp_dataclass_node
@dataclass
class Settings:
    scale: float = 1.0


wf = Workflow("file_dataclass_node")
wf.settings = Settings(scale=2.0)
"""

_FILE_NODE_USING_IMPORT = """
from math import sqrt as root

import numpy as np

from aiflow.core import Workflow, as_function_node


@as_function_node("y")
def Total(x: np.ndarray = None) -> float:
    y = root(np.sum(x))
    return y


wf = Workflow("file_node_using_import")
wf.total = Total(x=[1.0, 2.0])
"""

_FILE_NODE_RESERVED_PORTS = """
from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.executors import ThreadPoolExecutor


@as_function_node("y")
def Double(x: float = 1.0) -> float:
    y = 2 * x
    return y


wf = Workflow("file_node_reserved_ports")
wf.pool = ThreadPoolExecutor(max_workers=1)
wf.double = Double(x=3.0, store=True, executor=wf.pool, debug=True)
"""


_FILE_GROUP = """
from aiflow.core import Workflow, group_node
from aiflow.core.stdlib.utilities import ListOf, Not


@group_node("items")
def ItemsGroup(keys: float = 1.0):
    wf = Workflow("inner")
    wf.collect = ListOf(items={"x1": keys, "x2": 2.0})
    return wf.collect


wf = Workflow("file_group")
wf.grp = ItemsGroup(keys=3.0)
wf.tail = Not(x=wf.grp.outputs["items"])
"""

_FILE_GROUP_KEYWORD_LABELS = """
from aiflow.core import Workflow, group_node
from aiflow.core.stdlib.utilities import And, Not, Or


@group_node("result")
def LogicGroup(x: bool = True, y: bool = False):
    wf = Workflow("inner")
    wf.either = Or(x=x, y=y)
    wf.both = And(x=wf.either, y=x)
    wf.neither = Not(x=wf.both)
    return wf.neither


wf = Workflow("file_group_keyword_labels")
wf.logic = LogicGroup(x=False, y=True)
"""


_FILE_GROUP_VALUES = """
import pathlib

import numpy as np

from aiflow.core import Workflow, group_node
from fixtures.nodes import Echo


@group_node("first", "second", "third")
def ValuesGroup(limit=float("inf"), scale=float("inf")):
    wf = Workflow("inner")
    wf.first = Echo(value=limit, k=scale)
    wf.second = Echo(value=pathlib.Path("data") / "in.txt", k=np.float64(1.5))
    wf.third = Echo(value=np.array([[1.5, -2.0], [0.0, 3.0]]), k=float("-inf"))
    return wf.first, wf.second, wf.third


wf = Workflow("file_group_values")
wf.grp = ValuesGroup(limit=np.int64(3))
"""


_FILE_NESTED_GROUP = """
import numpy as np

from aiflow.core import Workflow, group_node
from fixtures.nodes import Echo


@group_node("echoed")
def InnerGroup(value=float("inf"), k=2.5):
    wf = Workflow("inner")
    wf.echo = Echo(value=value, k=k)
    return wf.echo


@group_node("echoed")
def OuterGroup(k=1.0):
    wf = Workflow("outer")
    wf.inner = InnerGroup(value=np.float64(-1.5), k=k)
    return wf.inner


wf = Workflow("file_nested_group")
wf.grp = OuterGroup(k=4.0)
"""


def _wf_from_code(code):
    """The workflow a workflow file holding *code* loads to."""

    def build():
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "workflow.py"
            path.write_text(code)
            return Workflow.load(path)

    return build


CORPUS = {
    "chain": _wf_chain,
    "collection_labels": _wf_collection_labels,
    "equal_to_default": _wf_equal_to_default,
    "explicit_none": _wf_explicit_none,
    "file_dataclass_node": _wf_from_code(_FILE_DATACLASS_NODE),
    "file_group": _wf_from_code(_FILE_GROUP),
    "file_group_keyword_labels": _wf_from_code(_FILE_GROUP_KEYWORD_LABELS),
    "file_group_values": _wf_from_code(_FILE_GROUP_VALUES),
    "file_nested_group": _wf_from_code(_FILE_NESTED_GROUP),
    "file_node": _wf_from_code(_FILE_NODE),
    "file_node_reserved_ports": _wf_from_code(_FILE_NODE_RESERVED_PORTS),
    "file_node_using_import": _wf_from_code(_FILE_NODE_USING_IMPORT),
    "group_value_inf": _wf_group_value(float("inf")),
    "group_value_nan": _wf_group_value(float("nan")),
    "group_value_ndarray": _wf_group_value(np.array([[1.5, -2.0], [0.0, 3.0]])),
    "group_value_neg_inf": _wf_group_value(float("-inf")),
    "group_value_np_float64": _wf_group_value(np.float64(1.5)),
    "group_value_np_int64": _wf_group_value(np.int64(3)),
    "group_value_path": _wf_group_value(Path("data") / "input.txt"),
    "group_value_tuple": _wf_group_value((1, 2.5)),
    "grouped_all_inputs": _wf_grouped_all_inputs,
    "grouped_chain": _wf_grouped_chain,
    "grouped_container_defaults": _wf_grouped_container_defaults,
    "grouped_copy": _wf_grouped_copy,
    "grouped_factory_group": _wf_grouped_factory_group,
    "grouped_file_node": _wf_grouped_file_node,
    "grouped_inside_group": _wf_grouped_inside_group,
    "grouped_nested": _wf_grouped_nested,
    "grouped_node_value": _wf_grouped_node_value,
    "grouped_outputs": _wf_grouped_outputs,
    "grouped_port_list": _wf_grouped_port_list,
    "grouped_port_list_fed_inside": _wf_grouped_port_list_fed_inside,
    "grouped_port_lists_same_label": _wf_grouped_port_lists_same_label,
    "grouped_reserved_port": _wf_grouped_reserved_port,
    "grouped_required_inputs": _wf_grouped_required_inputs,
    "grouped_shared_input": _wf_grouped_shared_input,
    "grouped_single_node": _wf_grouped_single_node,
    "higher_order": _wf_higher_order,
    "isolate": _wf_isolate,
    "keyword_input_labels": _wf_keyword_input_labels,
    "keyword_labels": _wf_keyword_labels,
    "list_group": _wf_list_group,
    "multi_out_group": _wf_multi_output_group,
    "multi_output_collection_labels": _wf_multi_output_collection_labels,
    "multi_output_keyword_labels": _wf_multi_output_keyword_labels,
    "nested_group_defaults": _wf_nested_group_defaults,
    "numpy_equal_to_default": _wf_numpy_equal_to_default,
    "port_list": _wf_port_list,
    "storage_off": _wf_storage_off,
    "value_inf": _wf_value(float("inf")),
    "value_nan": _wf_value(float("nan")),
    "value_ndarray": _wf_value(np.array([[1.5, -2.0], [0.0, 3.0]])),
    "value_neg_inf": _wf_value(float("-inf")),
    "value_np_float64": _wf_value(np.float64(1.5)),
    "value_np_int64": _wf_value(np.int64(3)),
    "value_path": _wf_value(Path("data") / "input.txt"),
    "value_tuple": _wf_value((1, 2.5)),
    "with_group": _wf_group,
}

FORMATS = ("code", "json")

# Every (entry, format) pair that does not round-trip today, and the rule it
# breaks.  One pair per line, sorted by entry: delete a line when its pair
# passes, and a reason when no line uses it any more.
_EXPECTED_FAILURES = {}

# How each reason fails, where it is not a failed comparison (AssertionError):
# a pair that starts failing in another way no longer counts as expected.
# Loading code wraps any error raised by the workflow code in a bare Exception.
_RAISES = {}


# =========================================================================== #
#  Round-trip corpus test                                                       #
# =========================================================================== #


def _cases():
    for name in sorted(CORPUS):
        for fmt in FORMATS:
            reason = _EXPECTED_FAILURES.get((name, fmt))
            raises = _RAISES.get(reason, AssertionError)
            marks = (
                [pytest.mark.xfail(strict=True, reason=reason, raises=raises)]
                if reason
                else []
            )
            yield pytest.param(name, fmt, marks=marks, id=f"{name}-{fmt}")


@pytest.mark.parametrize("name, fmt", list(_cases()))
def test_a_saved_workflow_reloads_to_the_same_graph(name, fmt, tmp_path):
    """load(save(w)) is graph-isomorphic to w, writes the same document, gives
    every node the same hash, and runs to the same results, in both formats;
    saving the loaded workflow again writes exactly the same document."""
    wf = CORPUS[name]()
    wf2 = Workflow.load(wf.save(tmp_path, format=fmt))

    # A printed factory's source settles: saving again changes nothing.
    again = tmp_path / "again"
    again.mkdir()
    wf3 = Workflow.load(wf2.save(again, format=fmt))
    assert not _differences(wf3._graph.to_dict(), wf2._graph.to_dict())

    ok, diffs = graph_iso(wf._graph, wf2._graph)
    assert ok, diffs
    docs = [w._graph.to_dict() for w in (wf2, wf)]
    if fmt == "code":
        docs = [_without_printed_factory_sources(d) for d in docs]
    assert not _differences(*docs)
    assert _hashes(wf2._graph) == _hashes(wf._graph)
    original = _results(wf)
    assert not _differences(_results(wf2), original)


@pytest.mark.parametrize("name", ["grouped_chain", "grouped_nested", "list_group"])
def test_a_canvas_group_is_the_local_factory_named_after_it(name, tmp_path):
    """Also its source, which the round-trip test leaves out, since a factory written
    by hand is printed differently; a group made from a graph's own nodes has
    the printed one from the start.  Compared without the definitions and
    imports it takes along."""

    def definitions(body, prefix=""):
        found = {}
        for label, entry in body["nodes"].items():
            if "subgraph" in entry:
                assert entry["type"] == f"__main__.{label}"
                assert entry["factory_name"] == label
                assert entry["factory_module"] == "__main__"
                assert not entry["factory_nested"]
                (definition,) = (
                    statement
                    for statement in ast.parse(entry["factory_source"]).body
                    if getattr(statement, "name", None) == label
                )
                found[prefix + label] = ast.dump(definition)
                found |= definitions(entry["subgraph"], f"{prefix}{label}/")
        return found

    wf = CORPUS[name]()
    reloaded = Workflow.load(wf.save(tmp_path, format="code"))
    assert definitions(wf.graph.to_dict()) == definitions(reloaded.graph.to_dict())


def test_every_expected_failure_names_a_corpus_entry_and_format():
    """A mark left behind for a renamed or removed entry would never run."""
    assert set(_EXPECTED_FAILURES) <= {(n, f) for n in CORPUS for f in FORMATS}


class TestGraphIso(unittest.TestCase):
    def test_iso_helper_detects_difference(self):
        """graph_iso must actually distinguish non-isomorphic graphs."""
        wf_a = _wf_chain()
        wf_b = Workflow("chain")
        wf_b.add = Add(x=99.0, y=4.0)  # different unconnected input value
        wf_b.mul = Mul(x=wf_b.add, y=2.0)
        ok, diffs = graph_iso(wf_a._graph, wf_b._graph)
        self.assertFalse(ok)
        self.assertTrue(diffs)


_DIFFERENT_VALUES = [
    (0, 0.0),
    (0, False),
    (0.0, -0.0),
    (1.0, np.float64(1.0)),
    ((1, 2), [1, 2]),
    (np.array([1]), np.array([1.0])),
    (np.array([1, 2]), np.array([[1, 2]])),
    (np.array([1, 2]), np.array([1, 3])),
    ({"a": 1}, {"a": 1.0}),
]
_SAME_VALUES = [
    (float("nan"), float("nan")),
    (np.array([1.0, float("nan")]), np.array([1.0, float("nan")])),
    ({"a": [1, (2.0,)]}, {"a": [1, (2.0,)]}),
]


@pytest.mark.parametrize("a, b", _DIFFERENT_VALUES, ids=repr)
def test_graph_iso_tells_apart_values_that_are_not_the_same_input(a, b):
    assert not graph_iso(_wf_value(a)()._graph, _wf_value(b)()._graph)[0]
    assert not graph_iso(_wf_value(b)()._graph, _wf_value(a)()._graph)[0]


@pytest.mark.parametrize("a, b", _SAME_VALUES, ids=repr)
def test_graph_iso_accepts_values_that_are_the_same_input(a, b):
    assert graph_iso(_wf_value(a)()._graph, _wf_value(b)()._graph) == (True, [])


def test_graph_iso_tells_apart_isolate_switches():
    isolated = _wf_isolate()
    plain = _wf_isolate()
    plain.plain.isolate = False
    assert not graph_iso(isolated._graph, plain._graph)[0]


class TestHasExplicitDefaultAfterFactoryCall(unittest.TestCase):
    """A factory-GroupNode boundary port sitting at its default must not enter
    the node hash, so that adding a defaulted parameter to a factory does not
    invalidate DB entries written before that parameter existed.

    ``_clear_sentinels`` marks *every* factory parameter that has a default as
    explicitly defaulted, which forces it into the hash.  That makes the hash a
    function of the factory signature rather than of the values: when ``Lammps``
    gained ``piston_species=None``, existing callers that never mention that
    parameter started hashing differently, so DB entry 226 stopped matching
    after a workflow save+reload.

    ``GroupNode._set_factory`` (``core/node.py``) keeps the rule: it clears
    ``_has_explicit_default`` on any boundary port whose value still equals its
    default.  Call syntax is deliberately not part
    of the rule — ``AddGroup()`` and ``AddGroup(x=0.0)`` compute the same thing
    and must hash the same (see ``test_group_hashing.py``).
    """

    def test_non_default_port_stays_in_the_hash(self):
        """A port set away from its default keeps _has_explicit_default=True."""
        wf = Workflow("t")
        wf.grp = AddGroup(x=3.0, y=4.0)

        port_x = wf.grp.inputs.ports.get("x")
        self.assertIsNotNone(port_x)
        self.assertNotEqual(port_x.value, port_x.default)
        self.assertTrue(
            getattr(port_x, "_has_explicit_default", False),
            "Port 'x' holds a non-default value and must stay in the hash.",
        )

    def test_default_valued_port_has_explicit_default_false(self):
        """A port left at its factory default has _has_explicit_default=False.

        Calling ``MulAddGroup(x=3.0, y=4.0)`` without ``z`` simulates a caller
        written against the schema that predates ``z``.
        """
        wf = Workflow("t")
        wf.grp = MulAddGroup(x=3.0, y=4.0)

        port_z = wf.grp.inputs.ports.get("z")
        self.assertIsNotNone(port_z, "Port 'z' should exist in MulAddGroup")
        self.assertEqual(
            port_z.value, port_z.default, "Port 'z' should be at its factory default"
        )
        self.assertFalse(
            getattr(port_z, "_has_explicit_default", True),
            "Port 'z' is at its factory default; _has_explicit_default must be "
            "False so it is excluded from the hash.",
        )

    def test_default_valued_port_excluded_from_hash(self):
        """A port at its default must not appear in the hash JSON at all."""
        from aiflow.core.identity import node_inputs_to_jsongroup

        wf = Workflow("t")
        wf.grp = MulAddGroup(x=3.0, y=4.0)  # z left at its default

        jg = node_inputs_to_jsongroup(wf.grp)
        self.assertNotIn(
            "z",
            jg.data,
            "Port 'z' (at its factory default) must not appear in the hash "
            "JSON, so a caller predating 'z' hashes identically.",
        )

    def test_adding_a_defaulted_parameter_preserves_the_hash(self):
        """The end-to-end invariant: the hash ignores ports left at default.

        ``MulAddGroup(x, y, z=0.0)`` must hash the same as a hypothetical
        two-parameter ``AddGroup``-style call would have, i.e. the presence of
        the extra defaulted port 'z' contributes nothing.
        """
        from aiflow.core.identity import node_inputs_to_jsongroup

        wf = Workflow("t")
        wf.with_z = MulAddGroup(x=3.0, y=4.0, z=0.0)  # z explicitly at default
        wf.without_z = MulAddGroup(x=3.0, y=4.0)  # z omitted

        self.assertEqual(
            node_inputs_to_jsongroup(wf.with_z).data,
            node_inputs_to_jsongroup(wf.without_z).data,
            "Passing a parameter at its default must not change the hash "
            "inputs; otherwise call syntax leaks into node identity.",
        )


if __name__ == "__main__":
    unittest.main()
