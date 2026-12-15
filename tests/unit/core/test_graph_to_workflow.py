"""
tests/unit/core/test_graph_to_workflow.py
─────────────────────────────────────────
Tests for ``aiflow.core.graph_to_workflow.graph_to_workflow_code``.

Covers:
- Generated code compiles and executes.
- Workflow → Graph → source → exec round-trips preserve node values.
- ``group_style="decorator"`` places each group's leaf-node imports
  inside the function body (recent change).
- File-level imports in decorator mode are non-recursive (recent change).
- File header uses ``from aiflow.core import group_node`` (recent change).
- ``group_style="list"`` retains its prior behavior.
- A ``@group_node`` function body extracted from generated decorator-mode
  output executes standalone.
- Local ``@as_function_node`` source placement (top-level vs. in-group)
  follows the documented split.
"""

from __future__ import annotations

import tempfile
import unittest

import numpy as np
import pytest

from aiflow.core import PortList, Workflow, as_function_node
from aiflow.core.graph_to_workflow import graph_to_workflow_code
from aiflow.core.ports import get_port_list
from fixtures.nodes import (
    Add,
    AddGroup,
    BroadcastGroup,
    Combine,
    HoldNumber,
    JoinValues,
    Mul,
    MulAddGroup,
    SumInts,
    SumIntsGroup,
    UpperBoundGroup,
)

# =========================================================================== #
#  Shared helpers                                                               #
# =========================================================================== #


def regenerate(graph, **kwargs):
    """Generate source from *graph*, exec it, return (code, namespace)."""
    code = graph_to_workflow_code(graph, **kwargs)
    ns: dict = {}
    exec(compile(code, "<generated>", "exec"), ns)
    return code, ns


def _local(group):
    """Make *group* look notebook-defined, so the exporter writes it out inline.

    The fixture groups live in an importable module, so on their own they are
    exported as ``from fixtures.nodes import ...`` rather than as a function.
    """
    group._factory_module = "__main__"
    return group


# =========================================================================== #
#  1. Compile + exec sanity                                                     #
# =========================================================================== #


class TestCompileAndExec(unittest.TestCase):
    def _build_simple(self):
        wf = Workflow("simple")
        wf.add = Add(x=1.0, y=2.0)
        wf.mul = Mul(x=wf.add, y=3.0)
        return wf

    def test_list_mode_parses_and_runs(self):
        wf = self._build_simple()
        code, ns = regenerate(wf._graph, workflow_name="simple", group_style="list")
        self.assertIn("wf", ns)
        regenerated = ns["wf"]
        self.assertEqual(
            set(regenerated._graph.nodes.keys()),
            set(wf._graph.nodes.keys()),
        )
        self.assertEqual(len(regenerated._graph.edges), len(wf._graph.edges))

    def test_decorator_mode_parses_and_runs(self):
        wf = self._build_simple()
        code, ns = regenerate(
            wf._graph, workflow_name="simple", group_style="decorator"
        )
        self.assertIn("wf", ns)
        self.assertEqual(
            set(ns["wf"]._graph.nodes.keys()),
            set(wf._graph.nodes.keys()),
        )


# =========================================================================== #
#  2. Round-trip equivalence (run → compare output values)                      #
# =========================================================================== #


class TestRoundtripEquivalence(unittest.TestCase):
    def test_no_group_roundtrip_preserves_outputs(self):
        wf = Workflow("compute")
        wf.add = Add(x=1.0, y=2.0)
        wf.mul = Mul(x=wf.add, y=4.0)
        wf.run()
        original_mul = wf.mul.outputs["result"].value

        _, ns = regenerate(wf._graph, workflow_name="compute", group_style="list")
        regenerated = ns["wf"]
        regenerated.run()
        self.assertEqual(regenerated.mul.outputs["result"].value, original_mul)

    def test_group_roundtrip_decorator_mode(self):
        wf = Workflow("grp_demo")
        wf.grp = AddGroup(x=3.0, y=4.0)
        wf.run()
        original_sum = wf.grp.outputs["sum"].value

        _, ns = regenerate(wf._graph, workflow_name="grp_demo", group_style="decorator")
        regenerated = ns["wf"]
        regenerated.run()
        self.assertEqual(regenerated.grp.outputs["sum"].value, original_sum)

    def test_alias_off_a_multi_output_node_keeps_its_port(self):
        """``@group_node`` refuses a bare node with more than one output, so an
        unqualified ``return inner_wf.node`` makes the regenerated code
        unloadable for any group whose alias names one port of several."""
        wf = Workflow("bound_demo")
        wf.grp = _local(UpperBoundGroup(x=10.0, width=2.0))
        wf.run()

        code, ns = regenerate(
            wf._graph, workflow_name="bound_demo", group_style="decorator"
        )
        self.assertIn("return inner_wf.span.outputs.high", code)

        regenerated = ns["wf"]
        regenerated.run()
        self.assertEqual(
            regenerated.grp.outputs["upper"].value, wf.grp.outputs["upper"].value
        )


# =========================================================================== #
#  3. Decorator-mode import placement (core of the recent change)               #
# =========================================================================== #


def _split_file_header(code: str) -> tuple[str, str]:
    """
    Split *code* at the line ``wf = Workflow(...)``. Returns ``(header, rest)``.
    The header contains everything above that line (file-level imports plus
    all @group_node function definitions); the rest contains the top-level
    workflow assembly.
    """
    marker_idx = None
    for i, line in enumerate(code.splitlines()):
        if line.startswith("wf = Workflow("):
            marker_idx = i
            break
    if marker_idx is None:
        raise AssertionError("Could not find 'wf = Workflow(' in generated code")
    lines = code.splitlines()
    return "\n".join(lines[:marker_idx]), "\n".join(lines[marker_idx:])


def _extract_group_function_block(code: str, group_label: str) -> str:
    """
    Return the source of the @group_node decorator + ``def {group_label}(...)``
    function body, where group_label is the factory class name (e.g. "AddGroup").
    Stops at the first blank line *after* the function ends
    (heuristic: first line that is not indented and not ``@group_node`` /
    ``def {group_label}``).
    """
    lines = code.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"def {group_label}("):
            # back up to find the @group_node decorator line above
            j = i - 1
            while j >= 0 and lines[j].startswith("@group_node"):
                start = j
                j -= 1
            if start is None:
                start = i
            break
    if start is None:
        raise AssertionError(f"Could not find def {group_label}( in code")
    end = start + 1
    while end < len(lines):
        ln = lines[end]
        if (
            ln == ""
            or ln.startswith(" ")
            or ln.startswith("@group_node")
            or ln.startswith(f"def {group_label}")
        ):
            end += 1
            continue
        break
    return "\n".join(lines[start:end])


class TestDecoratorModeImports(unittest.TestCase):
    def test_group_only_leaf_import_lives_inside_function_body(self):
        # Add is used only inside AddGroup. It must NOT appear at file level
        # and MUST appear inside the AddGroup function body.
        wf = Workflow("grp_only")
        wf.grp = _local(AddGroup(x=1.0, y=2.0))

        code = graph_to_workflow_code(
            wf._graph, workflow_name="grp_only", group_style="decorator"
        )
        header, _ = _split_file_header(code)
        # Find just the file-level imports (top of header up to first blank line)
        file_imports = []
        for line in header.splitlines():
            if line.startswith("from ") or line.startswith("import "):
                file_imports.append(line)
            elif line.strip() == "":
                # stop after first blank line (end of file-level import block)
                if file_imports:
                    break
        file_import_text = "\n".join(file_imports)

        self.assertNotIn("import Add", file_import_text)

        body = _extract_group_function_block(code, "AddGroup")
        self.assertIn("import Add", body)
        self.assertIn("from aiflow.core import Workflow", body)

    def test_file_header_uses_core_import_for_group_node(self):
        wf = Workflow("hdr")
        wf.grp = _local(AddGroup(x=1.0, y=2.0))
        code = graph_to_workflow_code(
            wf._graph, workflow_name="hdr", group_style="decorator"
        )
        self.assertIn("from aiflow.core import group_node", code)
        self.assertNotIn("from aiflow.core.groups import group_node", code)

    def test_importable_group_is_imported_not_inlined(self):
        wf = Workflow("imp")
        wf.grp = AddGroup(x=3.0, y=4.0)
        wf.run()

        code, ns = regenerate(wf._graph, workflow_name="imp", group_style="decorator")
        self.assertIn("from fixtures.nodes import AddGroup", code)
        self.assertNotIn("def AddGroup(", code)

        regenerated = ns["wf"]
        regenerated.run()
        self.assertEqual(
            regenerated.grp.outputs["sum"].value, wf.grp.outputs["sum"].value
        )

    def test_group_defined_in_a_function_is_inlined(self):
        # Its module is importable, but the factory itself is not.
        from aiflow.core import group_node

        @group_node("result")
        def nested_group(x: float = 1.0, y: float = 2.0):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("nested")
        # Both set: an unset parameter is exported with the inner node's
        # default rather than the factory's (a separate, known issue).
        wf.grp = nested_group(x=3.0, y=4.0)
        code, ns = regenerate(
            wf._graph, workflow_name="nested", group_style="decorator"
        )
        self.assertIn("def nested_group(", code)
        self.assertNotIn("import nested_group", code)
        ns["wf"].run()
        self.assertEqual(ns["wf"].grp.outputs["result"].value, 7.0)

    def test_leaf_used_both_top_level_and_in_group_appears_in_both(self):
        # Add is used at top level AND inside AddGroup → expect imports
        # at both scopes (intentional duplication for portability).
        wf = Workflow("dual")
        wf.top_add = Add(x=10.0, y=20.0)
        wf.grp = _local(AddGroup(x=1.0, y=2.0))

        code = graph_to_workflow_code(
            wf._graph, workflow_name="dual", group_style="decorator"
        )

        # Top-level: Add should appear in the file-level header
        header, _ = _split_file_header(code)
        first_block = []
        for line in header.splitlines():
            if line.startswith("from ") or line.startswith("import "):
                first_block.append(line)
            elif line.strip() == "":
                if first_block:
                    break
        self.assertTrue(
            any("import Add" in ln for ln in first_block),
            "Expected 'import Add' in file-level imports when used at top level",
        )

        # And in-group: Add should also appear in the group body
        body = _extract_group_function_block(code, "AddGroup")
        self.assertIn("import Add", body)

    def test_multi_output_group_emits_body_imports(self):
        wf = Workflow("multi")
        wf.grp = _local(MulAddGroup(x=2.0, y=3.0, z=1.0))
        code = graph_to_workflow_code(
            wf._graph, workflow_name="multi", group_style="decorator"
        )
        body = _extract_group_function_block(code, "MulAddGroup")
        # Both Add and Mul live in the same fixtures.nodes module, so the
        # generator emits them on a single combined import line. Use regex
        # to tolerate either ordering and the combined form.
        self.assertRegex(body, r"from \S+ import [^\n]*\bAdd\b")
        self.assertRegex(body, r"from \S+ import [^\n]*\bMul\b")
        self.assertIn("from aiflow.core import Workflow", body)


# =========================================================================== #
#  4. List-mode regression guard                                                #
# =========================================================================== #


class TestListModeUnchanged(unittest.TestCase):
    def test_list_mode_imports_at_file_level_and_no_function_def(self):
        wf = Workflow("lst")
        wf.grp = AddGroup(x=1.0, y=2.0)
        code = graph_to_workflow_code(
            wf._graph, workflow_name="lst", group_style="list"
        )
        self.assertIn("import Add", code)
        # No @group_node factory function in list mode
        self.assertNotIn("@group_node", code)
        self.assertNotIn("def grp(", code)
        # List-mode does not import group_node at all
        self.assertNotIn("from aiflow.core import group_node", code)


# =========================================================================== #
#  5. Portability — extracted group block executes standalone                   #
# =========================================================================== #


class TestPortabilityOfGroupBody(unittest.TestCase):
    def test_extracted_group_function_runs_in_empty_namespace(self):
        wf = Workflow("portable")
        wf.grp = _local(AddGroup(x=5.0, y=6.0))

        code = graph_to_workflow_code(
            wf._graph, workflow_name="portable", group_style="decorator"
        )
        block = _extract_group_function_block(code, "AddGroup")

        # Sanity: the extracted block is non-trivial and self-imports
        self.assertIn("import Add", block)
        self.assertIn("from aiflow.core import Workflow", block)

        # Exec the block in a fresh namespace that knows only `group_node`
        # (the decorator name itself must be resolvable — that's the only
        # name the extracted block references but does not import).
        from aiflow.core import group_node

        ns: dict = {"group_node": group_node}
        exec(compile(block, "<extracted>", "exec"), ns)
        self.assertIn("AddGroup", ns)
        factory = ns["AddGroup"]
        # Invoke the factory standalone and confirm it produces a usable group
        produced = factory(x=7.0, y=8.0)
        # The factory returns a WorkflowGroup-like object; structural check:
        self.assertTrue(hasattr(produced, "outputs"))


# =========================================================================== #
#  6. Local @as_function_node source placement                                  #
# =========================================================================== #


class TestLocalNodeSourcesPlacement(unittest.TestCase):
    """
    Pytest imports test modules under their dotted name (not ``__main__``),
    so any ``@as_function_node`` defined here would be importable rather than
    treated as a local source. To exercise the local-node code path we force
    the instance's ``_module_path`` to ``__main__.<class_name>`` after
    construction — this is exactly the shape a notebook-defined node has.
    """

    def test_top_level_local_source_at_file_scope(self):
        from aiflow.core.node import as_function_node

        @as_function_node("doubled")
        def _Doubler(x: float = 0.0) -> float:
            doubled = x * 2.0
            return doubled

        wf = Workflow("local_top")
        wf.dbl = _Doubler(x=3.0)
        # Mark the node as having been defined in __main__ so the generator
        # treats it as local-source rather than importable.
        wf.dbl._module_path = "__main__._Doubler"

        code = graph_to_workflow_code(
            wf._graph, workflow_name="local_top", group_style="decorator"
        )
        # The function source for _Doubler should be present at file scope
        self.assertIn("def _Doubler(", code)
        # It should appear under the local node definitions header
        self.assertIn("Local node definitions", code)
        # And no `from <module> import _Doubler` for the faked __main__
        self.assertNotIn("import _Doubler", code)

    def test_only_free_names_of_a_local_node_become_imports(self):
        """Names a node binds itself are never imported, even when the
        defining namespace has a same-named global (a notebook's ``_``, ``i``
        …); globals the node really reads still are."""
        import importlib.util
        import pathlib
        import sys
        import tempfile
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
                code = graph_to_workflow_code(
                    wf._graph, workflow_name="free_names", group_style="decorator"
                )
            finally:
                del sys.modules[path.stem]

        self.assertNotIn("OrderedDict", code)
        self.assertIn("from math import sqrt", code)
        ns: dict = {"__file__": __file__}
        exec(compile(code, "<generated>", "exec"), ns)
        self.assertEqual(ns["wf"].local.pull(), 2.0 + 1.0 + 2 + 1)


# =========================================================================== #
#  7. Workflow.save / Workflow.load / Graph.save_as_code / Graph.load_from_code #
# =========================================================================== #


def _halves(x: float = 1.0):
    return x / 2, x / 2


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

    def test_save_creates_py_file(self, tmp_path=None):
        import pathlib
        import tempfile

        wf = Workflow("save_test")
        wf.add = Add(x=1.0, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            py_file = pathlib.Path(saved)
            self.assertEqual(py_file.suffix, ".py")
            self.assertTrue(py_file.is_file())
            code = py_file.read_text()
            self.assertIn('wf = Workflow("save_test")', code)
            self.assertIn("import Add", code)

    def test_roundtrip_py_preserves_nodes_and_edges(self):
        import tempfile

        wf = Workflow("rt_test")
        wf.add = Add(x=3.0, y=4.0)
        wf.mul = Mul(x=wf.add, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            self.assertEqual(set(wf2._graph.nodes.keys()), set(wf._graph.nodes.keys()))
            self.assertEqual(len(wf2._graph.edges), len(wf._graph.edges))

    def test_roundtrip_py_run_output_matches(self):
        import tempfile

        wf = Workflow("rt_run")
        wf.add = Add(x=5.0, y=6.0)
        wf.run()
        original = wf.add.outputs["result"].value

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            wf2.run()
            self.assertEqual(wf2.add.outputs["result"].value, original)

    def test_save_format_json_creates_json_file(self):
        import pathlib
        import tempfile

        wf = Workflow("json_test")
        wf.add = Add(x=1.0, y=2.0)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td, format="json")
            json_file = pathlib.Path(saved)
            self.assertEqual(json_file.suffix, ".json")
            self.assertTrue(json_file.is_file())

    def test_load_json_extension_dispatches_to_json(self):
        import tempfile

        wf = Workflow("json_load")
        wf.add = Add(x=7.0, y=3.0)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td, format="json")
            wf2 = Workflow.load(saved)
            self.assertEqual(set(wf2._graph.nodes.keys()), set(wf._graph.nodes.keys()))

    def test_graph_save_as_code_and_load_from_code(self):
        import pathlib
        import tempfile

        from aiflow.core.graph import Graph

        wf = Workflow("graph_code")
        wf.add = Add(x=10.0, y=20.0)

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "graph_code.py"
            wf._graph.save_as_code(p)
            self.assertTrue(p.is_file())
            g2 = Graph.load_from_code(p)
            self.assertEqual(set(g2.nodes.keys()), set(wf._graph.nodes.keys()))

    def test_save_with_group_roundtrip(self):
        import tempfile

        wf = Workflow("group_rt")
        wf.grp = AddGroup(x=3.0, y=4.0)
        wf.run()
        original = wf.grp.outputs["sum"].value

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            wf2.run()
            self.assertEqual(wf2.grp.outputs["sum"].value, original)

    def test_boundary_input_fanout_roundtrip(self):
        """A boundary param that connects to multiple inner nodes must appear in
        all of them in the generated factory code, not just the first one.

        Regression for a bug where _add_param returned early on the second sink
        and left boundary_inputs without an entry for the later nodes, causing
        those ports to be emitted as literals rather than parameters.
        """
        import tempfile

        # x=7: shifted = 7+1 = 8, scaled = 7*2 = 14, combined = 8+14 = 22
        wf = Workflow("fanout_rt")
        wf.grp = _local(BroadcastGroup(x=7.0))
        wf.run()
        original = wf.grp.outputs["result"].value
        self.assertAlmostEqual(original, 22.0)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            # Check the factory body: x=x must appear for both inner nodes.
            import pathlib

            code = pathlib.Path(saved).read_text()
            # Extract just the factory function body (after the def line, before
            # the outer wf = Workflow(...) call that follows it).
            factory_body = code.split("def BroadcastGroup")[1].split("\nwf = Workflow")[
                0
            ]
            # Both shifted and scaled must reference x as a parameter, not as 7.0
            self.assertNotIn("x=7.0", factory_body)
            # Round-trip must produce the same answer
            wf2 = Workflow.load(saved)
            wf2.run()
            self.assertAlmostEqual(wf2.grp.outputs["result"].value, original)

    def test_list_mode_default_input_alias_survives_roundtrip(self):
        """Exposed group inputs still at their default value must survive a
        group_style="list" round-trip.  Regression for the bug where the
        codegen emitted ``wf.grp.inputs.alias = ...`` which hit
        PortCollection.__setattr__ and silently no-op'd the alias binding
        instead of routing to GroupNode._bind_input_alias via
        GroupPortRegistry.__setattr__.
        """
        wf = Workflow("grp_alias_rt")
        # x is changed away from default; y stays at default 0.0
        wf.grp = AddGroup(x=3.0)

        code, ns = regenerate(
            wf._graph, workflow_name="grp_alias_rt", group_style="list"
        )
        grp = ns["wf"].grp

        # Both aliases must appear — y is the one that was silently lost before
        self.assertIn(
            "x", grp.input_aliases._aliases, "x alias missing after first round-trip"
        )
        self.assertIn(
            "y",
            grp.input_aliases._aliases,
            "y alias (default value) missing after first round-trip",
        )
        self.assertIn(
            "sum",
            grp.output_aliases._aliases,
            "sum output alias missing after first round-trip",
        )

        # Second round-trip: alias maps must be non-empty so next codegen can re-emit them
        code2, ns2 = regenerate(
            ns["wf"]._graph, workflow_name="grp_alias_rt", group_style="list"
        )
        grp2 = ns2["wf"].grp
        self.assertIn(
            "x", grp2.input_aliases._aliases, "x alias missing after second round-trip"
        )
        self.assertIn(
            "y",
            grp2.input_aliases._aliases,
            "y alias (default value) missing after second round-trip",
        )
        self.assertIn(
            "sum",
            grp2.output_aliases._aliases,
            "sum output alias missing after second round-trip",
        )

        # The generated code must use input_aliases / output_aliases (not bare .inputs.)
        self.assertIn(".input_aliases.", code)
        self.assertIn(".output_aliases.", code)


# =========================================================================== #
#  8. Reserved port persistence through .py save/load                          #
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

    def test_reserved_port_inline_in_constructor(self):
        """store=True is emitted inline in the constructor, not via inputs.add."""
        wf = Workflow("rp_no_arg")
        wf.add = Add(x=1.0, y=2.0)
        self._add_store_port(wf.add, True)

        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        code = graph_to_workflow_code(
            wf._graph, workflow_name="rp_no_arg", group_style="decorator"
        )
        # store=True must appear inline in the constructor call
        self.assertIn("store=True", code)
        # No fallback inputs.add for leaf nodes
        self.assertNotIn('inputs.add("store"', code)

    def test_reserved_port_default_value_inline(self):
        """store=False is emitted inline even though it equals the default."""
        wf = Workflow("rp_default")
        wf.add = Add(x=1.0, y=2.0)
        self._add_store_port(wf.add, False)

        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        code = graph_to_workflow_code(
            wf._graph, workflow_name="rp_default", group_style="decorator"
        )
        self.assertIn("store=False", code)
        self.assertNotIn('inputs.add("store"', code)

    def test_roundtrip_py_preserves_reserved_port_true(self):
        """Save .py → load → reserved port with value=True survives."""
        import tempfile

        wf = Workflow("rp_rt_true")
        wf.add = Add(x=1.0, y=2.0)
        self._add_store_port(wf.add, True)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            self.assertIn("add", wf2._graph.nodes)
            add_node = wf2._graph.nodes["add"]
            self.assertIn("store", add_node.inputs.ports)
            self.assertEqual(add_node.inputs["store"].value, True)

    def test_roundtrip_py_preserves_reserved_port_false(self):
        """Save .py → load → reserved port with value=False survives."""
        import tempfile

        wf = Workflow("rp_rt_false")
        wf.add = Add(x=1.0, y=2.0)
        self._add_store_port(wf.add, False)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            add_node = wf2._graph.nodes["add"]
            self.assertIn("store", add_node.inputs.ports)
            self.assertEqual(add_node.inputs["store"].value, False)

    def test_roundtrip_py_reserved_port_in_group_child(self):
        """Reserved port on a node inside a group survives .py round-trip."""
        import tempfile

        wf = Workflow("rp_group")
        wf.grp = _local(AddGroup(x=3.0, y=4.0))
        # Add store to the 'add' child inside the group's subgraph
        child = wf.grp.subgraph.nodes.get("add")
        if child is None:
            child = list(wf.grp.subgraph.nodes.values())[0]
        self._add_store_port(child, True)

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)
            grp2 = wf2._graph.nodes.get("grp")
            self.assertIsNotNone(grp2)
            child2 = list(grp2.subgraph.nodes.values())[0]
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

    def test_group_factory_store_kwarg_inline_in_generated_code(self):
        """Decorator-mode code generation emits store=True inline for GroupNode."""
        from aiflow.core import group_node as _group_node
        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        @_group_node("result")
        def my_group(x=1.0, y=2.0):
            wf = Workflow("my_group")
            wf.add = Add(x=x, y=y)
            return wf.add

        outer = Workflow("outer")
        outer.grp = my_group(x=3.0, store=True)
        code = graph_to_workflow_code(
            outer._graph, workflow_name="outer", group_style="decorator"
        )
        self.assertIn("store=True", code)
        self.assertNotIn('inputs.add("store"', code)

    def test_group_factory_store_kwarg_roundtrip(self):
        """store=True on GroupNode survives save → load round-trip."""
        import tempfile

        from aiflow.core import group_node as _group_node

        @_group_node("result")
        def my_group(x=1.0, y=2.0):
            wf = Workflow("my_group")
            wf.add = Add(x=x, y=y)
            return wf.add

        outer = Workflow("rt_grp_store")
        outer.grp = my_group(x=3.0, store=True)

        with tempfile.TemporaryDirectory() as td:
            saved = outer.save(td)
            outer2 = Workflow.load(saved)
            grp2 = outer2._graph.nodes.get("grp")
            self.assertIsNotNone(grp2)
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


class TestGeneratedCodeSyntax(unittest.TestCase):
    """Generated source must be syntactically valid Python."""

    def test_group_node_required_before_defaulted_params(self):
        """Decorator-mode group function must not put defaulted params before required ones."""
        from aiflow.core import group_node as _group_node
        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        # x has a default; y does not — insertion order puts defaulted first,
        # which would produce `def grp(x=1.0, y):` — a SyntaxError.
        @_group_node("result")
        def grp(x=1.0, y=2.0):
            wf = Workflow("grp")
            wf.add = Add(x=x, y=y)
            return wf.add

        outer = Workflow("outer")
        # Manually add a boundary input without a default after one with a default.
        outer.grp = grp(x=3.0)
        # Simulate a required port by adding one without a default.
        if "x" in outer.grp.inputs.ports:
            outer.grp.inputs.ports["x"]._has_explicit_default = False
            outer.grp.inputs.ports["x"].default = None

        code = graph_to_workflow_code(
            outer._graph, workflow_name="outer", group_style="decorator"
        )
        # Must compile without SyntaxError
        try:
            compile(code, "<generated>", "exec")
        except SyntaxError as e:
            self.fail(f"Generated code has SyntaxError: {e}\n\n{code}")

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

    def _exec(self, code: str) -> Workflow:
        ns: dict = {}
        exec(compile(code, "<generated>", "exec"), ns)
        return ns["wf"]

    def test_declared_labels_omitted_when_unchanged(self):
        """The decorator recreates the declared labels, so don't restate them."""
        wf = Workflow("pl_declared")
        wf.j = JoinValues(items={"a": 1, "b": 2})

        code = graph_to_workflow_code(wf._graph, workflow_name="pl_declared")

        self.assertNotIn("items=['a', 'b']", code)
        self.assertIn("a=1", code)
        self.assertIn("b=2", code)

    def test_added_label_emitted_inline(self):
        wf = Workflow("pl_added")
        wf.j = JoinValues(items=["a"])
        wf.j.inputs.add_port_list_port("items")

        code = graph_to_workflow_code(wf._graph, workflow_name="pl_added")

        self.assertIn("items=['a', 'items_1']", code)

    def test_declaration_is_never_emitted_as_an_edge(self):
        wf = Workflow("pl_edge")
        wf.up = JoinValues(items={"x": 1})
        wf.down = JoinValues(items=["a"], a=wf.up)

        code = graph_to_workflow_code(wf._graph, workflow_name="pl_edge")

        self.assertIn("a=wf.up", code)
        self.assertNotIn("items=wf.up", code)

    def test_mixed_signature_roundtrips_through_exec(self):
        wf = Workflow("pl_mixed")
        wf.up = JoinValues(items={"x": 1})
        wf.comb = Combine(c="head", inputs_list=["a", "b"], a=wf.up, b=5, d="tail")
        wf.comb.inputs.add_port_list_port("inputs_list")
        wf.comb.inputs["inputs_list_1"].value = 2.5

        code = graph_to_workflow_code(wf._graph, workflow_name="pl_mixed")
        wf2 = self._exec(code)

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

        wf2 = self._exec(graph_to_workflow_code(wf._graph, workflow_name="pl_renamed"))

        self.assertEqual(list(wf2.j.inputs.ports), ["items", "a", "beta"])
        wf2.run()
        self.assertEqual(wf2.j.outputs.result.value, ["a=1", "beta=2"])

    def test_roundtrip_py_file(self):
        import tempfile

        wf = Workflow("pl_file")
        wf.j = JoinValues(items={"first": 1, "second": 2})
        wf.j.inputs.add_port_list_port("items")
        wf.j.inputs["items_1"].value = 3

        with tempfile.TemporaryDirectory() as td:
            saved = wf.save(td)
            wf2 = Workflow.load(saved)

        node = wf2._graph.nodes["j"]
        self.assertEqual(
            list(node.inputs.ports), ["items", "first", "second", "items_1"]
        )
        self.assertEqual(node.run(), ["first=1", "second=2", "items_1=3"])

    def test_portlist_import_only_when_needed(self):
        wf = Workflow("pl_no_import")
        wf.j = JoinValues(items=["a", "b"])

        code = graph_to_workflow_code(wf._graph, workflow_name="pl_no_import")

        # Labels are emitted as plain lists, so no PortList reference and
        # therefore no import.
        self.assertNotIn("from aiflow.core import PortList", code)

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

    def test_group_decorator_style_keeps_the_item_type(self):
        wf = Workflow("pl_typed_group")
        wf.g = _local(SumIntsGroup(a=1, b=2))
        wf._graph.add_port_list_port("g", "values")
        wf.g.inputs["values_1"].value = 3

        code = graph_to_workflow_code(
            wf._graph, workflow_name="pl_typed_group", group_style="decorator"
        )
        self.assertIn("item_type=int", code)

        ns: dict = {}
        exec(compile(code, "<generated>", "exec"), ns)
        rebuilt = ns["wf"]

        children = get_port_list(rebuilt.g.inputs.ports["values"]).labels
        self.assertEqual(
            [rebuilt.g.inputs.ports[label].type for label in children], [int] * 3
        )
        self.assertEqual(rebuilt.run()["g"], {"result": 6})


@pytest.mark.parametrize(
    ("value", "exported"),
    [(np.arange(3), True), (np.zeros((2, 2)), True), (5, True), (0, False)],
)
def test_code_export_does_not_take_the_truth_value_of_an_input(value, exported):
    """Exporting a node whose input is an array does not raise, and an input is
    written exactly when it differs from its default."""
    wf = Workflow("w")
    wf.n = HoldNumber(x=value)
    code = graph_to_workflow_code(wf.graph)
    assert "HoldNumber" in code
    assert ("x=" in code) is exported


if __name__ == "__main__":
    unittest.main()


# =========================================================================== #
#  Factory signature defaults                                                   #
# =========================================================================== #


class TestFactoryDefaultsSurviveExport(unittest.TestCase):
    """A @group_node signature's defaults must reappear in the generated code.

    ``GroupFactory.__call__`` clears ``_has_explicit_default`` on ports still at
    their default (to keep node hashes independent of the signature), so the
    exporter cannot read the defaults from that flag.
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

        return _local(Scaled(x=1.0))

    def _export(self, group):
        wf = Workflow("fd")
        wf.group = group
        return regenerate(wf._graph, workflow_name="fd", group_style="decorator")

    def test_defaults_appear_in_exported_signature(self):
        code, _ = self._export(self._group())
        self.assertIn("def Scaled(x, factor=2.0, name='a', offset=None):", code)

    def test_regenerated_group_has_same_defaults(self):
        _, ns = self._export(self._group())
        rebuilt = ns["wf"].group
        values = {k: p._value for k, p in rebuilt.inputs.items()}
        self.assertEqual(values["factor"], 2.0)
        self.assertEqual(values["name"], "a")
        self.assertIsNone(values["offset"])

    def test_defaults_survive_save_and_transport(self):
        import json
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
        self.assertFalse(group.inputs.ports["factor"]._has_explicit_default)


class TestExplicitNoneSurvivesExport(unittest.TestCase):
    """``wf.g = G(opt=None)`` for a parameter without a signature default.

    The call used to be exported without ``opt=None``, so the reloaded group had
    an unset (required) port instead of None.
    """

    @staticmethod
    def _group():
        from aiflow.core import as_function_node, group_node

        @as_function_node
        def Opt(a, b=None):
            out = a
            return out

        @group_node("out")
        def G(a, b):
            from aiflow.core import Workflow

            inner = Workflow("G")
            inner.opt = Opt(a=a, b=b)
            return inner.opt

        return _local(G(a=1.0, b=None))

    def test_none_is_written_to_the_call(self):
        wf = Workflow("n")
        wf.g = self._group()
        code = graph_to_workflow_code(
            wf._graph, workflow_name="n", group_style="decorator"
        )
        self.assertIn("b=None", code)

    def test_signature_default_none_is_not_repeated(self):
        from aiflow.core import as_function_node, group_node

        @as_function_node
        def Opt2(a, b=None):
            out = a
            return out

        @group_node("out")
        def H(a, b=None):
            from aiflow.core import Workflow

            inner = Workflow("H")
            inner.opt = Opt2(a=a, b=b)
            return inner.opt

        wf = Workflow("n2")
        wf.h = _local(H(a=1.0))
        code = graph_to_workflow_code(
            wf._graph, workflow_name="n2", group_style="decorator"
        )
        self.assertNotIn("b=None)", code.split("wf.h = ")[1])
