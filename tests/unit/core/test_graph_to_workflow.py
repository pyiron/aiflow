"""
tests/unit/core/test_graph_to_workflow.py
─────────────────────────────────────────
The workflow printer, ``aiflow.core.graph_to_workflow``.

The printed file loads back to the same workflow: these tests check that by
loading or running what was printed, not by its text, except for the marker
line and the docstring.  The round-trip corpus (``test_roundtrip_corpus.py``)
covers values, labels and groups in both formats; refusing unsavable values is
tested in both formats in ``test_graph_serialization.py``.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import pytest

from aiflow.core import PortList, Workflow, as_function_node
from aiflow.core.graph import Graph
from aiflow.core.graph_format import FORMAT_VERSION, graph_to_dict
from aiflow.core.graph_to_workflow import (
    PRINTED_MARKER,
    document_to_code,
    graph_to_workflow_code,
    group_node_definition_code,
    is_printed_by_aiflow,
)
from aiflow.core.ports import get_port_list
from aiflow.core.workflow_to_graph import workflow_code_to_graph
from fixtures.nodes import (
    Add,
    AddGroup,
    BroadcastGroup,
    Combine,
    HoldNumber,
    JoinValues,
    Mul,
    NestedEchoGroup,
    SumInts,
    SumIntsGroup,
    UpperBoundGroup,
)

# =========================================================================== #
#  Shared helpers                                                               #
# =========================================================================== #


def regenerate(graph):
    """Print *graph*, exec the code, return (code, namespace)."""
    code = graph_to_workflow_code(graph)
    ns: dict = {}
    exec(compile(code, "<generated>", "exec"), ns)
    return code, ns


def _local(group):
    """Make *group* look notebook-defined, so the printer writes its factory.

    The fixture groups live in an importable module, so on their own they are
    printed as ``from fixtures.nodes import ...`` and a call.
    """
    group._factory_module = "__main__"
    return group


# =========================================================================== #
#  The file: marker, docstring, and the document as its only input              #
# =========================================================================== #


def test_a_printed_file_starts_with_the_marker_and_the_description(tmp_path):
    """The marker names the document version and identifies the file as
    printed; the description is the module docstring and loads back, also
    with characters that end a docstring or a string literal."""
    description = 'Adds numbers.\n\nQuotes """ and \\ and "trailing"'
    wf = Workflow("described")
    wf.add = Add(x=1.0, y=2.0)
    wf._graph.description = description

    path = wf._graph.save_as_code(tmp_path / "described.py")

    code = path.read_text()
    assert code.splitlines()[0] == PRINTED_MARKER
    assert f"version {FORMAT_VERSION}" in PRINTED_MARKER
    assert Graph.load_from_code(path).description == description
    assert is_printed_by_aiflow(path)
    hand_written = tmp_path / "hand_written.py"
    hand_written.write_text(code.split("\n", 1)[1])
    assert not is_printed_by_aiflow(hand_written)
    other_version = tmp_path / "other_version.py"
    other_version.write_text(
        code.replace(f"version {FORMAT_VERSION}", f"version {FORMAT_VERSION + 1}", 1)
    )
    assert is_printed_by_aiflow(other_version)


def _graph_of_every_kind():
    wf = Workflow("kinds")
    wf.add = Add(x=1.0, y=2.0)
    wf.grp = AddGroup(x=wf.add, y=4.0)
    wf.local = _local(UpperBoundGroup(x=wf.grp, width=2.0))
    wf.nested = NestedEchoGroup(k=float("inf"))
    wf.ints = SumInts(a=1, b=2)
    wf.defined = Mul(x=wf.ints, y=3.0)
    wf.defined._module_path = "__main__.Mul"  # as if defined in a script
    return wf._graph


def test_the_printer_reads_only_the_document(tmp_path):
    """``document_to_code`` of a document read from JSON prints what the graph
    loaded from it prints, and needs none of the modules it names."""
    graph = _graph_of_every_kind()
    path = tmp_path / "kinds.json"
    graph.save(path)
    text = path.read_text()

    assert document_to_code(json.loads(text)) == graph_to_workflow_code(
        Graph.load(path)
    )

    # Nothing can import from a module of this name.
    absent = json.loads(text.replace("fixtures.nodes", "fixtures_absent.nodes"))
    code = document_to_code(absent)
    compile(code, "<printed>", "exec")
    assert code == graph_to_workflow_code(graph).replace(
        "fixtures.nodes", "fixtures_absent.nodes"
    )

    # What it prints loads and runs as the graph does.
    reloaded = workflow_code_to_graph(document_to_code(json.loads(text)))
    assert reloaded.run() == graph.run()


# =========================================================================== #
#  Groups                                                                       #
# =========================================================================== #


class TestGroups(unittest.TestCase):
    def test_an_importable_group_reloads_as_the_same_document(self):
        wf = Workflow("imp")
        wf.grp = AddGroup(x=3.0, y=4.0)

        reloaded = workflow_code_to_graph(graph_to_workflow_code(wf._graph))

        self.assertEqual(graph_to_dict(reloaded), graph_to_dict(wf._graph))

    def test_an_alias_off_a_multi_output_node_keeps_its_port(self):
        """``@group_node`` refuses a bare node with more than one output, so the
        printed factory must return the port the alias names."""
        wf = Workflow("bound_demo")
        wf.grp = _local(UpperBoundGroup(x=10.0, width=2.0))
        wf.run()

        _, ns = regenerate(wf._graph)

        regenerated = ns["wf"]
        regenerated.run()
        self.assertEqual(
            regenerated.grp.outputs["upper"].value, wf.grp.outputs["upper"].value
        )

    def test_a_group_defined_in_a_function_is_printed(self):
        # Its module is importable, but the factory itself is not.
        from aiflow.core import group_node

        @group_node("result")
        def nested_group(x: float = 1.0, y: float = 2.0):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("nested")
        wf.grp = nested_group(x=3.0, y=4.0)
        _, ns = regenerate(wf._graph)
        ns["wf"].run()
        self.assertEqual(ns["wf"].grp.outputs["result"].value, 7.0)

    def test_a_parameter_feeds_every_inner_port_it_fed(self):
        """A boundary input wired to several inner nodes stays a parameter for
        all of them: changing it after the reload changes every one."""
        wf = Workflow("fanout_rt")
        wf.grp = _local(BroadcastGroup(x=7.0))
        wf.run()
        original = wf.grp.outputs["result"].value
        self.assertAlmostEqual(original, 22.0)  # (7 + 1) + 7 * 2

        with tempfile.TemporaryDirectory() as td:
            wf2 = Workflow.load(wf.save(td))
        wf2.run()
        self.assertAlmostEqual(wf2.grp.outputs["result"].value, original)
        wf2.grp.inputs.x.value = 1.0
        wf2.run()
        self.assertAlmostEqual(wf2.grp.outputs["result"].value, 4.0)

    def test_required_parameters_come_before_defaulted_ones(self):
        from aiflow.core import group_node as _group_node

        @_group_node("result")
        def grp(x=1.0, y=2.0):
            wf = Workflow("grp")
            wf.add = Add(x=x, y=y)
            return wf.add

        outer = Workflow("outer")
        outer.grp = grp(x=3.0)
        # x, first in the signature, now has no default.
        outer.grp._factory_defaults.pop("x")
        outer.grp.inputs.ports["x"]._has_explicit_default = False

        _, ns = regenerate(outer._graph)
        ns["wf"].run()
        self.assertEqual(ns["wf"].grp.outputs["result"].value, 5.0)

    def test_group_node_definition_code_runs_on_its_own(self):
        """The GUI's group source view prints a factory that runs in an empty
        namespace and builds the group again."""
        group = SumIntsGroup(a=1, b=2)

        code = group_node_definition_code(group)

        ns: dict = {}
        exec(compile(code, "<group source>", "exec"), ns)
        self.assertIsNot(ns["SumIntsGroup"], SumIntsGroup)  # printed, not imported
        rebuilt = ns["SumIntsGroup"](a=1, b=2)
        self.assertEqual(graph_to_dict(rebuilt.subgraph), graph_to_dict(group.subgraph))
        self.assertEqual(rebuilt.run(), group.run())


class TestFactoryDefaultsSurviveExport(unittest.TestCase):
    """A printed factory keeps its signature's defaults, and the call keeps
    the call site's values (#80).

    ``GroupFactory.__call__`` clears ``_has_explicit_default`` on ports still at
    their default (to keep node hashes independent of the signature), so the
    printer cannot read the defaults from that flag.
    """

    @staticmethod
    def _group():
        from aiflow.core import group_node

        @group_node("out")
        def Scaled(x, factor=2.0, name="a", offset=None):
            from aiflow.core import Workflow
            from fixtures.nodes import Add, Greet, Mul

            inner = Workflow("Scaled")
            inner.mul = Mul(x=x, y=factor)
            inner.add = Add(x=inner.mul.outputs.result, y=offset)
            inner.greet = Greet(name=name)
            return inner.add

        return _local(Scaled(x=1.0, factor=8.0))

    def _export(self):
        wf = Workflow("fd")
        wf.group = self._group()
        return regenerate(wf._graph)

    def test_the_printed_factory_keeps_its_defaults(self):
        _, ns = self._export()
        rebuilt = ns["Scaled"](x=1.0)
        values = {k: p._value for k, p in rebuilt.inputs.items()}
        self.assertEqual(values["factor"], 2.0)
        self.assertEqual(values["name"], "a")
        self.assertIsNone(values["offset"])

    def test_the_call_keeps_the_call_site_values(self):
        _, ns = self._export()
        self.assertEqual(ns["wf"].group.inputs.factor.value, 8.0)

    def test_defaults_survive_save_and_transport(self):
        import pickle

        from aiflow.core.graph_format import group_from_dict, group_to_dict
        from aiflow.core.node import GroupNode

        group = self._group()
        doc = json.loads(json.dumps(group_to_dict(group)))
        for restored in (
            group_from_dict(GroupNode, doc),
            pickle.loads(pickle.dumps(group)),
        ):
            self.assertEqual(restored._factory_defaults, group._factory_defaults)

    def test_document_without_the_key_still_loads(self):
        from aiflow.core.graph_format import group_from_dict, group_to_dict
        from aiflow.core.node import GroupNode

        doc = group_to_dict(self._group())
        doc.pop("factory_defaults")
        self.assertEqual(group_from_dict(GroupNode, doc)._factory_defaults, {})

    def test_hash_flag_is_still_cleared_on_default_ports(self):
        # The hash must keep ignoring the signature's defaults.
        group = self._group()
        self.assertFalse(group.inputs.ports["name"]._has_explicit_default)


# =========================================================================== #
#  Nodes defined in a script or notebook                                        #
# =========================================================================== #


class TestLocalNodes(unittest.TestCase):
    """Pytest imports test modules under their dotted name (not ``__main__``),
    so a node defined here is importable.  To get a local node, the tests set
    its ``_module_path`` to ``__main__.<name>``, the shape a notebook-defined
    node has."""

    def test_a_local_node_is_printed_and_reloads(self):
        @as_function_node("doubled")
        def _Doubler(x: float = 0.0) -> float:
            doubled = x * 2.0
            return doubled

        wf = Workflow("local_top")
        wf.dbl = _Doubler(x=3.0)
        wf.dbl._module_path = "__main__._Doubler"

        _, ns = regenerate(wf._graph)

        self.assertEqual(ns["wf"].dbl.pull(), 6.0)

    def test_only_free_names_of_a_local_node_become_imports(self):
        """Names a node binds itself are never imported, even when the
        defining namespace has a same-named global (a notebook's ``_``, ``i``
        …); globals the node really reads still are."""
        import importlib.util
        import sys
        import textwrap

        # Every global below collides with a name the node binds locally,
        # except ``sqrt``, which the node genuinely reads from module scope.
        source = textwrap.dedent(
            """
            from collections import OrderedDict as _
            from collections import OrderedDict as i
            from collections import OrderedDict as x
            from collections import OrderedDict as k
            from collections import OrderedDict as fh
            from collections import OrderedDict as err
            from collections import OrderedDict as helper
            from collections import OrderedDict as json
            from math import sqrt

            from aiflow.core import as_function_node


            @as_function_node("out")
            def Local(x: float = 4.0) -> float:
                import json

                def helper(v):
                    return v

                _, rest = x, 0.0
                total = 0.0
                for i in range(2):
                    total += i
                squares = {k: k * k for k in range(2)}
                try:
                    raise ValueError
                except ValueError as err:
                    del err
                with open(__file__) as fh:
                    fh.read(0)
                out = sqrt(helper(_)) + rest + total + len(squares) + len(json.dumps(1))
                return out
            """
        )
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "local_free_names_mod.py"
            path.write_text(source)
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[path.stem] = mod
            try:
                spec.loader.exec_module(mod)
                wf = Workflow("free_names")
                wf.local = mod.Local(x=4.0)
                wf.local._module_path = "__main__.Local"
                code = graph_to_workflow_code(wf._graph)
            finally:
                del sys.modules[path.stem]

        self.assertNotIn("OrderedDict", code)
        self.assertIn("from math import sqrt", code)
        ns: dict = {"__file__": __file__}
        exec(compile(code, "<generated>", "exec"), ns)
        self.assertEqual(ns["wf"].local.pull(), 2.0 + 1.0 + 2 + 1)

    def test_a_local_node_saved_as_code_reloads_with_its_source(self):
        """save_as_code formats the file (with black, when installed) but
        leaves the node's saved source as it was, so the node reloads as
        saved."""

        @as_function_node('half')  # fmt: skip
        def _Halver(x: float = 0.0) -> float:
            half = x / 2.0
            return half

        wf = Workflow("quotes")
        wf.h = _Halver(x=3.0)
        wf.h._module_path = "__main__._Halver"

        with tempfile.TemporaryDirectory() as td:
            path = wf._graph.save_as_code(pathlib.Path(td) / "quotes.py")
            reloaded = Graph.load_from_code(path)

        self.assertEqual(graph_to_dict(reloaded), graph_to_dict(wf._graph))
        self.assertEqual(reloaded.nodes["h"].pull(), 1.5)


def _halves(x: float = 1.0):
    return x / 2, x / 2


# =========================================================================== #
#  Workflow.save / Workflow.load / Graph.save_as_code / Graph.load_from_code #
# =========================================================================== #


class TestWorkflowSaveLoadCode(unittest.TestCase):
    def test_a_node_made_by_calling_the_decorator_reloads(self):
        """With the labels the call gave it."""
        wf = Workflow("w")
        wf.h = as_function_node(["first", "second"], isolate=True)(_halves)(x=3.0)
        # As if defined in a script; a test module can be imported, so isn't local.
        wf.h._module_path = "__main__._halves"
        with tempfile.TemporaryDirectory() as td:
            loaded = Workflow.load(wf.save(td, format="code"))
        self.assertEqual(loaded.run(), {"h": {"first": 1.5, "second": 1.5}})

    def test_save_creates_py_file(self):
        wf = Workflow("save_test")
        wf.add = Add(x=1.0, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            py_file = pathlib.Path(wf.save(td))
            self.assertEqual(py_file.name, "save_test.py")
            self.assertEqual(Workflow.load(py_file).run(), wf.run())

    def test_roundtrip_py_preserves_nodes_and_edges(self):
        wf = Workflow("rt_test")
        wf.add = Add(x=3.0, y=4.0)
        wf.mul = Mul(x=wf.add, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            wf2 = Workflow.load(wf.save(td))
            self.assertEqual(set(wf2._graph.nodes.keys()), set(wf._graph.nodes.keys()))
            self.assertEqual(len(wf2._graph.edges), len(wf._graph.edges))

    def test_save_format_json_creates_json_file(self):
        wf = Workflow("json_test")
        wf.add = Add(x=1.0, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            json_file = pathlib.Path(wf.save(td, format="json"))
            self.assertEqual(json_file.suffix, ".json")
            self.assertTrue(json_file.is_file())

    def test_load_json_extension_dispatches_to_json(self):
        wf = Workflow("json_load")
        wf.add = Add(x=7.0, y=3.0)

        with tempfile.TemporaryDirectory() as td:
            wf2 = Workflow.load(wf.save(td, format="json"))
            self.assertEqual(set(wf2._graph.nodes.keys()), set(wf._graph.nodes.keys()))

    def test_graph_save_as_code_and_load_from_code(self):
        wf = Workflow("graph_code")
        wf.add = Add(x=10.0, y=20.0)

        with tempfile.TemporaryDirectory() as td:
            p = wf._graph.save_as_code(pathlib.Path(td) / "graph_code.py")
            g2 = Graph.load_from_code(p)
            self.assertEqual(graph_to_dict(g2), graph_to_dict(wf._graph))


# =========================================================================== #
#  Reserved port persistence through .py save/load                              #
# =========================================================================== #


class TestReservedPortPersistence(unittest.TestCase):
    def _add_store_port(self, node, value: bool):
        """Dynamically add a 'store' reserved port (mirrors the GUI toggle)."""
        node.inputs.add(
            "store",
            port_type=bool,
            default=False,
            value=value,
            has_explicit_default=True,
        )

    def test_roundtrip_py_preserves_reserved_port(self):
        for value in (True, False):
            with self.subTest(value=value):
                wf = Workflow("rp_rt")
                wf.add = Add(x=1.0, y=2.0)
                self._add_store_port(wf.add, value)

                with tempfile.TemporaryDirectory() as td:
                    wf2 = Workflow.load(wf.save(td))
                add_node = wf2._graph.nodes["add"]
                self.assertIn("store", add_node.inputs.ports)
                self.assertEqual(add_node.inputs["store"].value, value)

    def test_roundtrip_py_reserved_port_in_group_child(self):
        """Reserved port on a node inside a group survives .py round-trip."""
        wf = Workflow("rp_group")
        wf.grp = _local(AddGroup(x=3.0, y=4.0))
        child = list(wf.grp.subgraph.nodes.values())[0]
        self._add_store_port(child, True)

        with tempfile.TemporaryDirectory() as td:
            wf2 = Workflow.load(wf.save(td))
        child2 = list(wf2._graph.nodes["grp"].subgraph.nodes.values())[0]
        self.assertIn("store", child2.inputs.ports)
        self.assertEqual(child2.inputs["store"].value, True)

    def test_group_factory_store_kwarg(self):
        """store=True can be passed to a @group_node factory not declaring store."""
        from aiflow.core import group_node as _group_node

        @_group_node("result")
        def my_group(x=1.0, y=2.0):
            wf = Workflow("my_group")
            wf.add = Add(x=x, y=y)
            return wf.add

        grp = my_group(x=3.0, store=True)
        self.assertIn("store", grp.inputs.ports)
        self.assertEqual(grp.inputs["store"].value, True)

    def test_group_factory_store_kwarg_roundtrip(self):
        """store=True on GroupNode survives save → load round-trip."""
        from aiflow.core import group_node as _group_node

        @_group_node("result")
        def my_group(x=1.0, y=2.0):
            wf = Workflow("my_group")
            wf.add = Add(x=x, y=y)
            return wf.add

        outer = Workflow("rt_grp_store")
        outer.grp = my_group(x=3.0, store=True)

        with tempfile.TemporaryDirectory() as td:
            outer2 = Workflow.load(outer.save(td))
        grp2 = outer2._graph.nodes["grp"]
        self.assertIn("store", grp2.inputs.ports)
        self.assertEqual(grp2.inputs["store"].value, True)


class TestExecutorPort(unittest.TestCase):
    """Executor port on FunctionNode dispatches work to the executor."""

    def test_node_runs_without_executor_port(self):
        """Baseline: node without executor port runs normally."""
        node = Add(x=1.0, y=2.0)
        node.execute()
        self.assertAlmostEqual(node.outputs["result"].value, 3.0)

    def test_node_with_dynamically_added_executor_port_none(self):
        """executor port present but None → still runs synchronously."""
        node = Add(x=3.0, y=4.0)
        node.inputs.add(
            "executor",
            port_type=object,
            default=None,
            value=None,
            has_explicit_default=True,
        )
        node.execute()
        self.assertAlmostEqual(node.outputs["result"].value, 7.0)

    def test_node_with_thread_pool_executor(self):
        """executor port wired to a real ThreadPoolExecutor runs via submit()."""
        from concurrent.futures import ThreadPoolExecutor

        node = Add(x=5.0, y=6.0)
        executor = ThreadPoolExecutor(max_workers=1)
        node.inputs.add(
            "executor",
            port_type=object,
            default=None,
            value=executor,
            has_explicit_default=True,
        )
        node.execute()
        executor.shutdown(wait=False)
        self.assertAlmostEqual(node.outputs["result"].value, 11.0)

    def test_reserved_ports_not_passed_to_function(self):
        """Dynamically-added store/debug/executor never reach self.func."""

        node = Add(x=1.0, y=2.0)
        node.inputs.add(
            "store",
            port_type=bool,
            default=False,
            value=True,
            has_explicit_default=True,
        )
        node.inputs.add(
            "debug",
            port_type=bool,
            default=False,
            value=False,
            has_explicit_default=True,
        )
        # Should not raise TypeError for unexpected keyword arguments
        node.execute()
        self.assertAlmostEqual(node.outputs["result"].value, 3.0)


class TestStubSource(unittest.TestCase):
    def test_stub_source_required_before_defaulted_params(self):
        """Stub source for unavailable nodes must put required params first."""
        from aiflow.core.node_source import _stub_source_from_node

        node = Add(x=1.0, y=2.0)
        # Make x required (no default) and y defaulted — x is first in ports.
        node.inputs.ports["x"]._has_explicit_default = False
        node.inputs.ports["x"].default = None
        node.inputs.ports["y"]._has_explicit_default = True
        node.inputs.ports["y"].default = 2.0

        # Now reverse order by removing and re-adding y first so defaulted
        # comes before required in ports dict.
        y_port = node.inputs.ports.pop("y")
        node.inputs.ports["y"] = y_port  # re-insert at end
        # y is now first, x is second in dict — defaulted before required.

        stub = _stub_source_from_node(node)
        try:
            compile(stub, "<stub>", "exec")
        except SyntaxError as e:
            self.fail(f"Stub source has SyntaxError: {e}\n\n{stub}")


# =========================================================================== #
#  PortList persistence through .py save/load                                  #
# =========================================================================== #


class TestPortListPersistence(unittest.TestCase):
    """Variable-arity ports must survive Workflow.save → Workflow.load."""

    def _reloaded(self, wf: Workflow) -> Workflow:
        ns: dict = {}
        exec(compile(graph_to_workflow_code(wf._graph), "<generated>", "exec"), ns)
        return ns["wf"]

    def test_labels_and_values_reload(self):
        for name, build in {
            "declared": lambda j: None,
            "added": lambda j: j.inputs.add_port_list_port("items"),
        }.items():
            with self.subTest(name):
                wf = Workflow("pl")
                wf.j = JoinValues(items={"a": 1, "b": 2})
                build(wf.j)

                wf2 = self._reloaded(wf)

                self.assertEqual(graph_to_dict(wf2._graph), graph_to_dict(wf._graph))

    def test_a_child_takes_an_edge_and_the_declaration_none(self):
        wf = Workflow("pl_edge")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a"], a=wf.up)

        wf2 = self._reloaded(wf)

        self.assertEqual(
            {(e.source, e.target, e.targetHandle) for e in wf2._graph.edges},
            {("up", "down", "a")},
        )
        self.assertEqual(wf2.run(), wf.run())

    def test_mixed_signature_roundtrips_through_exec(self):
        wf = Workflow("pl_mixed")
        wf.up = JoinValues(items={"x": 1})
        wf.comb = Combine(c="head", inputs_list=["a", "b"], a=wf.up, b=5, d="tail")
        wf.comb.inputs.add_port_list_port("inputs_list")
        wf.comb.inputs["inputs_list_1"].value = 2.5

        wf2 = self._reloaded(wf)

        self.assertEqual(
            list(wf2.comb.inputs.ports),
            ["c", "inputs_list", "a", "b", "inputs_list_1", "d"],
        )
        wf2.run()
        self.assertEqual(wf2.comb.outputs.result.value, [["x=1"], 5, 2.5])

    def test_renamed_label_roundtrips(self):
        wf = Workflow("pl_renamed")
        wf.j = JoinValues(items=["a", "b"])
        wf._graph.rename_port("j", "b", "beta")
        wf.j.inputs["a"].value = 1
        wf.j.inputs["beta"].value = 2

        wf2 = self._reloaded(wf)

        self.assertEqual(list(wf2.j.inputs.ports), ["items", "a", "beta"])
        wf2.run()
        self.assertEqual(wf2.j.outputs.result.value, ["a=1", "beta=2"])

    def test_roundtrip_py_file(self):
        wf = Workflow("pl_file")
        wf.j = JoinValues(items={"first": 1, "second": 2})
        wf.j.inputs.add_port_list_port("items")
        wf.j.inputs["items_1"].value = 3

        with tempfile.TemporaryDirectory() as td:
            wf2 = Workflow.load(wf.save(td))

        node = wf2._graph.nodes["j"]
        self.assertEqual(
            list(node.inputs.ports), ["items", "first", "second", "items_1"]
        )
        self.assertEqual(node.run(), ["first=1", "second=2", "items_1=3"])

    def test_stub_source_reconstructs_the_declaration(self):
        from aiflow.core.node_source import _stub_source_from_node

        node = JoinValues(items=["a", "b"])
        stub = _stub_source_from_node(node)

        self.assertIn("items=PortList(['a', 'b'])", stub)
        # The children must not also appear as parameters — they would collide
        # with the labels the declaration recreates.
        self.assertNotIn("a=", stub)
        try:
            compile(stub, "<stub>", "exec")
        except SyntaxError as e:  # pragma: no cover
            self.fail(f"Stub source has SyntaxError: {e}\n\n{stub}")


class TestPortListItemTypeCodegen(unittest.TestCase):
    """``item_type`` decides whether a port has an editor, so it must round-trip.

    Item types are emitted inline for builtins and as a resolvable string for
    everything else, which keeps the generated file free of extra imports.
    """

    def _format(self, item_type):
        from aiflow.core.node_source import format_port_list

        return format_port_list(PortList(["a"], item_type=item_type))

    def test_builtin_item_types_are_emitted_inline(self):
        self.assertEqual(self._format(str), "PortList(['a'], item_type=str)")
        self.assertEqual(self._format(int), "PortList(['a'], item_type=int)")

    def test_other_item_types_are_emitted_as_a_string_spec(self):
        from typing import Literal

        self.assertEqual(
            self._format(Literal["x", "y"]),
            "PortList(['a'], item_type=\"Literal['x', 'y']\")",
        )

    def test_an_untyped_declaration_emits_no_item_type(self):
        self.assertEqual(self._format(None), "PortList(['a'])")

    def test_the_emitted_source_reconstructs_the_type(self):
        from typing import Literal

        for item_type in (str, int, float, bool, Literal["x", "y"]):
            with self.subTest(item_type=item_type):
                ns = {
                    "PortList": PortList,
                    "str": str,
                    "int": int,
                    "float": float,
                    "bool": bool,
                }
                rebuilt = eval(self._format(item_type), ns)
                self.assertEqual(rebuilt.item_type, item_type)

    def test_stub_source_keeps_the_item_type(self):
        from aiflow.core.node_source import _stub_source_from_node

        stub = _stub_source_from_node(SumInts(a=1, b=2))

        self.assertIn("values=PortList(['a', 'b'], item_type=int)", stub)

    def test_a_printed_group_keeps_the_item_type(self):
        wf = Workflow("pl_typed_group")
        wf.g = _local(SumIntsGroup(a=1, b=2))
        wf._graph.add_port_list_port("g", "values")
        wf.g.inputs["values_1"].value = 3

        _, ns = regenerate(wf._graph)
        rebuilt = ns["wf"]

        children = get_port_list(rebuilt.g.inputs.ports["values"]).labels
        self.assertEqual(
            [rebuilt.g.inputs.ports[label].type for label in children], [int] * 3
        )
        self.assertEqual(rebuilt.run()["g"], {"result": 6})


class TestExplicitNoneSurvivesExport(unittest.TestCase):
    """``wf.g = G(b=None)`` for a parameter without a signature default must
    reload as None, not as an unset (required) port."""

    def test_none_reloads_as_none(self):
        from aiflow.core import group_node

        @group_node("out")
        def G(a, b):
            from aiflow.core import Workflow
            from fixtures.nodes import Echo

            inner = Workflow("G")
            inner.echo = Echo(value=b, k=a)
            return inner.echo

        wf = Workflow("n")
        wf.g = _local(G(a=1.0, b=None))

        _, ns = regenerate(wf._graph)

        port = ns["wf"].g.inputs.b
        self.assertIsNone(port.value)
        self.assertTrue(port.ready)


@pytest.mark.parametrize("value", [np.arange(3), np.zeros((2, 2)), 5, 0])
def test_an_input_reloads_without_taking_its_truth_value(value, tmp_path):
    """Printing a node whose input is an array does not raise, and the input
    reloads with its value, also at its default."""
    wf = Workflow("w")
    wf.n = HoldNumber(x=value)
    reloaded = Graph.load_from_code(wf._graph.save_as_code(tmp_path / "w.py"))
    assert np.array_equal(reloaded.nodes["n"].inputs["x"].value, value)
