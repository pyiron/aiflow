"""
Unit tests for the group node boundary port proxy visualisation features.

Covers
------
- _make_boundary_proxy_nodes  : proxy node generation for expanded groups
- _make_boundary_proxy_edges  : proxy-to-child edge generation
- _make_exposed_port_edges    : parent-proxy-to-child-proxy edge generation
- _nodes_to_gui               : proxy nodes injected when group is expanded,
                                absent when collapsed
- _edges_to_gui               : correct edge routing for single and nested
                                expanded groups, no duplicates
- BoundaryPortNode integration: proxy node type present in node list
- Nested group expansion      : two levels of GroupNode expanded simultaneously
"""

from __future__ import annotations

import pytest

from aiflow.core import Graph, Node, Edge
from aiflow.core.graph import GroupNode, BoundaryPort
from aiflow.core.ports import PortCollection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_function_node(label: str, inputs: list[str], outputs: list[str]) -> Node:
    """Create a plain Node with named input and output ports."""
    node = Node(label)
    node.inputs = PortCollection(node)
    node.outputs = PortCollection(node)
    for inp in inputs:
        node.inputs.add(inp)
    for out in outputs:
        node.outputs.add(out)
    return node


def _make_group_node(
    label: str,
    input_boundaries: dict[str, tuple[str, str]],
    output_boundaries: dict[str, tuple[str, str]],
    subgraph: Graph | None = None,
) -> GroupNode:
    """
    Create a GroupNode with pre-populated _input_boundaries and
    _output_boundaries from simple (internal_node, internal_port) tuples.
    """
    if subgraph is None:
        subgraph = Graph()

    grp = GroupNode(label, subgraph)
    grp._input_boundaries = {
        gport: BoundaryPort(gport, node_lbl, port_lbl, is_input=True)
        for gport, (node_lbl, port_lbl) in input_boundaries.items()
    }
    grp._output_boundaries = {
        gport: BoundaryPort(gport, node_lbl, port_lbl, is_input=False)
        for gport, (node_lbl, port_lbl) in output_boundaries.items()
    }
    grp._exposed_input_map = {}
    grp._exposed_output_map = {}
    return grp


def _node_ids(nodes_list: list[dict]) -> list[str]:
    return [n["id"] for n in nodes_list]


def _edge_tuples(edges_list: list[dict]) -> list[tuple]:
    return [
        (e["source"], e["sourceHandle"], e["target"], e["targetHandle"])
        for e in edges_list
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def simple_graph() -> Graph:
    """
    Graph:  load ──data──► sqrt ──result──► mean
    All three nodes later grouped into 'preprocessing'.
    """
    g = Graph()

    load = _make_function_node("load", ["path"], ["data"])
    sqrt = _make_function_node("sqrt", ["data"], ["result"])
    mean = _make_function_node("mean", ["data"], ["mean"])

    g.add_node(load)
    g.add_node(sqrt)
    g.add_node(mean)
    g.add_edge(Edge("load", "data", "sqrt", "data"))
    g.add_edge(Edge("sqrt", "result", "mean", "data"))
    return g


@pytest.fixture()
def grouped_graph(simple_graph: Graph) -> Graph:
    """
    Groups load/sqrt/mean into 'preprocessing' with:
      input  boundary: path  → load.path
      output boundary: mean  → mean.mean
    """
    simple_graph.group_nodes(["load", "sqrt", "mean"], group_name="preprocessing")
    return simple_graph


@pytest.fixture()
def expanded_graph(grouped_graph: Graph) -> Graph:
    """Expand 'preprocessing'."""
    grouped_graph.expand("preprocessing")
    return grouped_graph


# ---------------------------------------------------------------------------
# _make_boundary_proxy_nodes
# ---------------------------------------------------------------------------


class TestMakeBoundaryProxyNodes:
    def test_input_proxy_generated(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node(
            "grp",
            input_boundaries={"path": ("load", "path")},
            output_boundaries={},
        )
        proxies = _make_boundary_proxy_nodes(grp, "grp")

        assert len(proxies) == 1
        p = proxies[0]
        assert p["id"] == "grp::input::path"
        assert p["type"] == "boundaryPortNode"
        assert p["parentId"] == "grp"
        assert p["extent"] == "parent"
        assert p["data"]["is_input"] is True
        assert p["data"]["label"] == "path"
        assert p["data"]["internal_node"] == "load"
        assert p["data"]["internal_port"] == "path"

    def test_output_proxy_generated(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node(
            "grp",
            input_boundaries={},
            output_boundaries={"mean": ("mean_node", "mean")},
        )
        proxies = _make_boundary_proxy_nodes(grp, "grp")

        assert len(proxies) == 1
        p = proxies[0]
        assert p["id"] == "grp::output::mean"
        assert p["data"]["is_input"] is False
        assert p["data"]["label"] == "mean"

    def test_multiple_boundaries(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node(
            "grp",
            input_boundaries={
                "path": ("load", "path"),
                "n_steps": ("calc", "n"),
            },
            output_boundaries={
                "result": ("calc", "result"),
            },
        )
        proxies = _make_boundary_proxy_nodes(grp, "grp")
        ids = [p["id"] for p in proxies]

        assert "grp::input::path" in ids
        assert "grp::input::n_steps" in ids
        assert "grp::output::result" in ids
        assert len(proxies) == 3

    def test_proxy_has_correct_handle_labels(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node(
            "grp",
            input_boundaries={"x": ("node_a", "x")},
            output_boundaries={},
        )
        proxies = _make_boundary_proxy_nodes(grp, "grp")
        p = proxies[0]

        assert p["data"]["source_labels"] == ["out"]
        assert p["data"]["target_labels"] == ["in"]

    def test_no_proxies_for_empty_boundaries(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node("grp", {}, {})
        proxies = _make_boundary_proxy_nodes(grp, "grp")
        assert proxies == []

    def test_proxy_width_configurable(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_nodes

        grp = _make_group_node(
            "grp",
            input_boundaries={"p": ("n", "p")},
            output_boundaries={},
        )
        proxies = _make_boundary_proxy_nodes(grp, "grp", node_width=200)
        assert proxies[0]["width"] == 200
        assert proxies[0]["style"]["width"] == 200


# ---------------------------------------------------------------------------
# _make_boundary_proxy_edges  (leaf child nodes)
# ---------------------------------------------------------------------------


class TestMakeBoundaryProxyEdges:
    def test_input_proxy_edge(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_edges

        grp = _make_group_node(
            "grp",
            input_boundaries={"path": ("load", "path")},
            output_boundaries={},
        )
        # Ensure the child is a plain Node (not expanded GroupNode)
        grp.subgraph.nodes["load"] = _make_function_node("load", ["path"], ["data"])

        syn = _make_boundary_proxy_edges(grp, "grp", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        assert e["source"] == "grp::input::path"
        assert e["sourceHandle"] == "out"
        assert e["target"] == "load"
        assert e["targetHandle"] == "path"

    def test_output_proxy_edge(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_edges

        grp = _make_group_node(
            "grp",
            input_boundaries={},
            output_boundaries={"mean": ("mean_node", "mean")},
        )
        grp.subgraph.nodes["mean_node"] = _make_function_node(
            "mean_node", ["data"], ["mean"]
        )

        syn = _make_boundary_proxy_edges(grp, "grp", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        assert e["source"] == "mean_node"
        assert e["sourceHandle"] == "mean"
        assert e["target"] == "grp::output::mean"
        assert e["targetHandle"] == "in"

    def test_base_id_applied(self):
        from aiflow.gui.gui_utilities import _make_boundary_proxy_edges

        grp = _make_group_node(
            "grp",
            input_boundaries={"p": ("n", "p")},
            output_boundaries={},
        )
        grp.subgraph.nodes["n"] = _make_function_node("n", ["p"], ["q"])

        syn = _make_boundary_proxy_edges(grp, "grp", base_id=42)
        assert syn[0]["id"] == "42"

    def test_expanded_child_redirects_to_proxy(self):
        """
        When the internal child is itself an expanded GroupNode, the proxy
        edge must target the child's input proxy, not the child node directly.
        """
        from aiflow.gui.gui_utilities import _make_boundary_proxy_edges

        # Create an inner GroupNode that is expanded
        inner_subgraph = Graph()
        inner_subgraph.nodes["load"] = _make_function_node("load", ["path"], ["data"])

        inner_grp = _make_group_node(
            "inner",
            input_boundaries={"path": ("load", "path")},
            output_boundaries={},
            subgraph=inner_subgraph,
        )
        inner_grp.expanded = True

        outer_subgraph = Graph()
        outer_subgraph.nodes["inner"] = inner_grp

        outer_grp = _make_group_node(
            "outer",
            input_boundaries={"path": ("inner", "path")},
            output_boundaries={},
            subgraph=outer_subgraph,
        )

        syn = _make_boundary_proxy_edges(outer_grp, "outer", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        # Target must be the child group's input proxy, not "inner" directly
        assert e["target"] == "inner::input::path"
        assert e["targetHandle"] == "in"

    def test_expanded_child_output_redirects_to_proxy(self):
        """
        Output boundary: when child is expanded, source must be the child's
        output proxy, not the child node.
        """
        from aiflow.gui.gui_utilities import _make_boundary_proxy_edges

        inner_subgraph = Graph()
        inner_subgraph.nodes["calc"] = _make_function_node("calc", ["x"], ["result"])

        inner_grp = _make_group_node(
            "inner",
            input_boundaries={},
            output_boundaries={"result": ("calc", "result")},
            subgraph=inner_subgraph,
        )
        inner_grp.expanded = True

        outer_subgraph = Graph()
        outer_subgraph.nodes["inner"] = inner_grp

        outer_grp = _make_group_node(
            "outer",
            input_boundaries={},
            output_boundaries={"result": ("inner", "result")},
            subgraph=outer_subgraph,
        )

        syn = _make_boundary_proxy_edges(outer_grp, "outer", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        assert e["source"] == "inner::output::result"
        assert e["sourceHandle"] == "out"


# ---------------------------------------------------------------------------
# _make_exposed_port_edges
# ---------------------------------------------------------------------------


class TestMakeExposedPortEdges:
    def test_no_exposed_edges_for_plain_child(self):
        """Plain (non-GroupNode) children produce no exposed edges."""
        from aiflow.gui.gui_utilities import _make_exposed_port_edges

        subgraph = Graph()
        subgraph.nodes["load"] = _make_function_node("load", ["path"], ["data"])

        grp = _make_group_node("grp", {}, {}, subgraph=subgraph)
        grp._exposed_input_map = {"path": ("load", "path")}

        syn = _make_exposed_port_edges(grp, "grp", base_id=0)
        # load is a plain Node, not an expanded GroupNode → no exposed edges
        assert syn == []

    def test_exposed_input_edge_for_expanded_child_group(self):
        """Exposed input generates parent-proxy → child-proxy edge."""
        from aiflow.gui.gui_utilities import _make_exposed_port_edges

        inner_subgraph = Graph()
        inner_subgraph.nodes["load"] = _make_function_node("load", ["path"], ["data"])

        inner_grp = _make_group_node(
            "inner",
            input_boundaries={"path": ("load", "path")},
            output_boundaries={},
            subgraph=inner_subgraph,
        )
        inner_grp.expanded = True

        subgraph = Graph()
        subgraph.nodes["inner"] = inner_grp

        grp = _make_group_node("outer", {}, {}, subgraph=subgraph)
        grp._exposed_input_map = {"path": ("inner", "path")}

        syn = _make_exposed_port_edges(grp, "outer", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        assert e["source"] == "outer::input::path"
        assert e["sourceHandle"] == "out"
        assert e["target"] == "inner::input::path"
        assert e["targetHandle"] == "in"

    def test_exposed_output_edge_for_expanded_child_group(self):
        """Exposed output generates child-proxy → parent-proxy edge."""
        from aiflow.gui.gui_utilities import _make_exposed_port_edges

        inner_subgraph = Graph()
        inner_subgraph.nodes["calc"] = _make_function_node("calc", ["x"], ["y"])

        inner_grp = _make_group_node(
            "inner",
            input_boundaries={},
            output_boundaries={"y": ("calc", "y")},
            subgraph=inner_subgraph,
        )
        inner_grp.expanded = True

        subgraph = Graph()
        subgraph.nodes["inner"] = inner_grp

        grp = _make_group_node("outer", {}, {}, subgraph=subgraph)
        grp._exposed_output_map = {"y": ("inner", "y")}

        syn = _make_exposed_port_edges(grp, "outer", base_id=0)

        assert len(syn) == 1
        e = syn[0]
        assert e["source"] == "inner::output::y"
        assert e["sourceHandle"] == "out"
        assert e["target"] == "outer::output::y"
        assert e["targetHandle"] == "in"


# ---------------------------------------------------------------------------
# _nodes_to_gui — proxy node presence/absence
# ---------------------------------------------------------------------------


class TestNodesGuiProxyNodes:
    def test_no_proxy_nodes_when_collapsed(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(grouped_graph)
        ids = _node_ids(nodes)

        # Collapsed: no proxy nodes
        proxy_ids = [i for i in ids if "::" in i]
        assert proxy_ids == [], f"Unexpected proxy nodes: {proxy_ids}"

    def test_proxy_nodes_injected_when_expanded(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(expanded_graph)
        ids = _node_ids(nodes)

        assert "preprocessing::input::path" in ids
        assert "preprocessing::output::mean" in ids

    def test_proxy_nodes_have_correct_type(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(expanded_graph)
        node_map = {n["id"]: n for n in nodes}

        for proxy_id in ["preprocessing::input::path", "preprocessing::output::mean"]:
            assert node_map[proxy_id]["type"] == "boundaryPortNode"

    def test_proxy_nodes_parented_to_group(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(expanded_graph)
        node_map = {n["id"]: n for n in nodes}

        for proxy_id in ["preprocessing::input::path", "preprocessing::output::mean"]:
            assert node_map[proxy_id]["parentId"] == "preprocessing"
            assert node_map[proxy_id]["extent"] == "parent"

    def test_group_node_has_no_boundary_handles_when_expanded(
        self, expanded_graph: Graph
    ):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(expanded_graph)
        node_map = {n["id"]: n for n in nodes}

        grp_data = node_map["preprocessing"]["data"]
        # Expanded group: only "self" source, no target handles
        assert grp_data["source_labels"] == ["self"]
        assert grp_data["target_labels"] == []

    def test_child_nodes_visible_when_expanded(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(expanded_graph)
        ids = _node_ids(nodes)

        assert "load" in ids
        assert "sqrt" in ids
        assert "mean" in ids

    def test_child_nodes_hidden_when_collapsed(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        nodes = _nodes_to_gui(grouped_graph)
        ids = _node_ids(nodes)

        assert "load" not in ids
        assert "sqrt" not in ids
        assert "mean" not in ids

    def test_proxy_nodes_absent_after_collapse(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui

        expanded_graph.collapse("preprocessing")
        nodes = _nodes_to_gui(expanded_graph)
        ids = _node_ids(nodes)

        proxy_ids = [i for i in ids if "::" in i]
        assert proxy_ids == []


# ---------------------------------------------------------------------------
# _edges_to_gui — routing and deduplication
# ---------------------------------------------------------------------------


class TestEdgesGuiRouting:
    def test_no_proxy_edges_when_collapsed(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import _edges_to_gui

        edges = _edges_to_gui(grouped_graph)
        for e in edges:
            assert "::" not in e["source"], (
                f"Unexpected proxy source in collapsed graph: {e}"
            )
            assert "::" not in e["target"], (
                f"Unexpected proxy target in collapsed graph: {e}"
            )

    def test_proxy_edges_present_when_expanded(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _edges_to_gui

        edges = _edges_to_gui(expanded_graph)
        tuples = _edge_tuples(edges)

        # Proxy-to-child: input proxy → load.path
        assert ("preprocessing::input::path", "out", "load", "path") in tuples

        # Child-to-proxy: mean.mean → output proxy
        assert ("mean", "mean", "preprocessing::output::mean", "in") in tuples

    def test_internal_edges_present_when_expanded(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _edges_to_gui

        edges = _edges_to_gui(expanded_graph)
        tuples = _edge_tuples(edges)

        assert ("load", "data", "sqrt", "data") in tuples
        assert ("sqrt", "result", "mean", "data") in tuples

    def test_no_duplicate_edges(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import _edges_to_gui

        edges = _edges_to_gui(expanded_graph)
        tuples = _edge_tuples(edges)

        assert len(tuples) == len(set(tuples)), (
            f"Duplicate edges found: {[t for t in tuples if tuples.count(t) > 1]}"
        )

    def test_external_edge_rerouted_to_output_proxy(self, expanded_graph: Graph):
        """
        External edge downstream of 'preprocessing' should originate from the
        output proxy, not from the group node's boundary port.
        """
        from aiflow.gui.gui_utilities import _edges_to_gui

        # Add a downstream node connected to preprocessing's output
        report = _make_function_node("report", ["value"], ["msg"])
        expanded_graph.add_node(report)
        expanded_graph.add_edge(Edge("preprocessing", "mean", "report", "value"))

        edges = _edges_to_gui(expanded_graph)
        tuples = _edge_tuples(edges)

        # The rerouted external edge must use the proxy as source
        assert ("preprocessing::output::mean", "out", "report", "value") in tuples
        # The raw group-node edge must NOT appear
        assert ("preprocessing", "mean", "report", "value") not in tuples

    def test_edges_after_collapse_restore(self, expanded_graph: Graph):
        """Collapse then re-expand: edge list must remain consistent."""
        from aiflow.gui.gui_utilities import _edges_to_gui

        expanded_graph.collapse("preprocessing")
        edges_collapsed = _edges_to_gui(expanded_graph)
        proxy_after_collapse = [
            e for e in edges_collapsed if "::" in e["source"] or "::" in e["target"]
        ]
        assert proxy_after_collapse == []

        expanded_graph.expand("preprocessing")
        edges_expanded = _edges_to_gui(expanded_graph)
        tuples = _edge_tuples(edges_expanded)
        assert ("preprocessing::input::path", "out", "load", "path") in tuples


# ---------------------------------------------------------------------------
# Nested group expansion
# ---------------------------------------------------------------------------


class TestNestedGroupExpansion:
    @pytest.fixture()
    def nested_graph(self) -> Graph:
        """
        Build: outer_group contains inner_group (preprocessing) and report.
        inner_group contains load, sqrt, mean.

        Topology:
          outer::input::path ──► inner_group(preprocessing)
            inner::input::path ──► load ──► sqrt ──► mean ──► inner::output::mean
          inner::output::mean ──► report
          report::msg ──► outer::output::msg
        """
        g = Graph()

        load = _make_function_node("load", ["path"], ["data"])
        sqrt = _make_function_node("sqrt", ["data"], ["result"])
        mean = _make_function_node("mean", ["data"], ["mean"])
        report = _make_function_node("report", ["value", "report_label"], ["msg"])

        g.add_node(load)
        g.add_node(sqrt)
        g.add_node(mean)
        g.add_node(report)

        g.add_edge(Edge("load", "data", "sqrt", "data"))
        g.add_edge(Edge("sqrt", "result", "mean", "data"))
        g.add_edge(Edge("mean", "mean", "report", "value"))

        g.group_nodes(["load", "sqrt", "mean"], group_name="preprocessing")
        g.group_nodes(
            ["preprocessing", "report"], group_name="group_preprocessing_report"
        )
        return g

    def test_outer_expanded_inner_collapsed(self, nested_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui, _edges_to_gui

        nested_graph.expand("group_preprocessing_report")

        nodes = _nodes_to_gui(nested_graph)
        ids = _node_ids(nodes)

        # Outer proxy nodes present
        assert any("group_preprocessing_report::input::" in i for i in ids)
        assert any("group_preprocessing_report::output::" in i for i in ids)

        # Inner group visible but collapsed — no inner proxy nodes
        assert "preprocessing" in ids
        inner_proxies = [i for i in ids if i.startswith("preprocessing::")]
        assert inner_proxies == []

        # Child nodes of inner group NOT visible
        assert "load" not in ids

        # No duplicate edges
        edges = _edges_to_gui(nested_graph)
        tuples = _edge_tuples(edges)
        assert len(tuples) == len(set(tuples))

    def test_both_groups_expanded(self, nested_graph: Graph):
        from aiflow.gui.gui_utilities import _nodes_to_gui, _edges_to_gui

        nested_graph.expand("group_preprocessing_report")
        nested_graph.expand("preprocessing")

        nodes = _nodes_to_gui(nested_graph)
        ids = _node_ids(nodes)

        # Outer proxy nodes
        assert any("group_preprocessing_report::input::" in i for i in ids)
        assert any("group_preprocessing_report::output::" in i for i in ids)

        # Inner proxy nodes
        assert "preprocessing::input::path" in ids
        assert "preprocessing::output::mean" in ids

        # Leaf nodes visible
        assert "load" in ids
        assert "sqrt" in ids
        assert "mean" in ids
        assert "report" in ids

        # No duplicates in edges
        edges = _edges_to_gui(nested_graph)
        tuples = _edge_tuples(edges)
        assert len(tuples) == len(set(tuples)), (
            f"Duplicate edges: {[t for t in tuples if tuples.count(t) > 1]}"
        )

    def test_inner_proxy_connected_to_outer_proxy(self, nested_graph: Graph):
        """
        When both groups are expanded, the outer group's input proxy must
        connect to the inner group's input proxy (not to the inner group node
        directly, which has no port handles).
        """
        from aiflow.gui.gui_utilities import _edges_to_gui

        nested_graph.expand("group_preprocessing_report")
        nested_graph.expand("preprocessing")

        edges = _edges_to_gui(nested_graph)
        tuples = _edge_tuples(edges)

        # Outer input proxy must NOT connect directly to "preprocessing"
        bad = [
            t
            for t in tuples
            if t[0].startswith("group_preprocessing_report::input::")
            and t[2] == "preprocessing"
        ]
        assert bad == [], f"Outer proxy connects directly to inner group node: {bad}"

        # Outer input proxy MUST connect to inner input proxy
        ok = [
            t
            for t in tuples
            if t[0].startswith("group_preprocessing_report::input::")
            and t[2].startswith("preprocessing::input::")
        ]
        assert len(ok) >= 1, "No outer-proxy → inner-proxy edge found"

    def test_no_elk_invalid_edges(self, nested_graph: Graph):
        """
        Verify no edge references a plain GroupNode's port when that group
        is expanded (which would cause the ELK 'shape does not exist' error).
        """
        from aiflow.gui.gui_utilities import _edges_to_gui, _nodes_to_gui

        nested_graph.expand("group_preprocessing_report")
        nested_graph.expand("preprocessing")

        nodes = _nodes_to_gui(nested_graph)
        edges = _edges_to_gui(nested_graph)
        node_map = {n["id"]: n for n in nodes}

        for e in edges:
            src, sh = e["source"], e["sourceHandle"]
            tgt, th = e["target"], e["targetHandle"]

            src_node = node_map.get(src)
            tgt_node = node_map.get(tgt)

            if src_node is not None:
                src_labels = src_node["data"].get("source_labels", [])
                # Only check if source_labels is non-empty (expanded groups
                # have only ["self"], proxies have ["out"])
                if src_labels:
                    assert sh in src_labels, (
                        f"Edge {src}[{sh}]→{tgt}[{th}]: "
                        f"'{sh}' not in source_labels {src_labels}"
                    )

            if tgt_node is not None:
                tgt_labels = tgt_node["data"].get("target_labels", [])
                if tgt_labels:
                    assert th in tgt_labels, (
                        f"Edge {src}[{sh}]→{tgt}[{th}]: "
                        f"'{th}' not in target_labels {tgt_labels}"
                    )


# ---------------------------------------------------------------------------
# validate_gui_consistency — proxy edges are skipped during validation
# ---------------------------------------------------------------------------


class TestValidateGuiConsistencyWithProxies:
    def test_expanded_graph_is_consistent(self, expanded_graph: Graph):
        from aiflow.gui.gui_utilities import validate_gui_consistency

        errors = validate_gui_consistency(expanded_graph)
        assert errors == [], f"Validation errors: {errors}"

    def test_collapsed_graph_is_consistent(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import validate_gui_consistency

        errors = validate_gui_consistency(grouped_graph)
        assert errors == [], f"Validation errors: {errors}"

    def test_proxy_edges_do_not_cause_false_errors(self, expanded_graph: Graph):
        """
        Proxy node ids contain '::' and use non-standard handles ('in'/'out').
        validate_gui_consistency must skip them, not report them as missing.
        """
        from aiflow.gui.gui_utilities import validate_gui_consistency, _edges_to_gui

        edges = _edges_to_gui(expanded_graph)
        proxy_edges = [
            e
            for e in edges
            if "::" in e.get("source", "") or "::" in e.get("target", "")
        ]
        assert len(proxy_edges) > 0, "No proxy edges found — test precondition failed"

        errors = validate_gui_consistency(expanded_graph)
        assert errors == [], f"Proxy edges triggered false errors: {errors}"


# ---------------------------------------------------------------------------
# gui_data_expanded_group
# ---------------------------------------------------------------------------


class TestGuiDataExpandedGroup:
    def test_no_boundary_handles_on_expanded_group(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import gui_data_expanded_group

        grp = grouped_graph.nodes["preprocessing"]
        data = gui_data_expanded_group(grp, key="preprocessing")

        assert data.target_labels == []
        assert data.source_labels == ["self"]
        assert data.expanded is True
        assert data.is_group is True

    def test_self_handle_present(self, grouped_graph: Graph):
        from aiflow.gui.gui_utilities import gui_data_expanded_group

        grp = grouped_graph.nodes["preprocessing"]
        data = gui_data_expanded_group(grp, key="preprocessing")

        assert "self" in data.source_labels
        assert len(data.source_values) == 1


# ---------------------------------------------------------------------------
# _is_primitive_type
# ---------------------------------------------------------------------------


class TestIsPrimitiveType:
    @pytest.mark.parametrize(
        "type_str",
        [
            "str",
            "int",
            "float",
            "bool",
            "STR",
            "INT",
            "FLOAT",
            "BOOL",
        ],
    )
    def test_direct_primitives(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is True

    @pytest.mark.parametrize(
        "type_str",
        [
            "Optional[str]",
            "Optional[int]",
            "Optional[float]",
        ],
    )
    def test_optional_primitives(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is True

    @pytest.mark.parametrize(
        "type_str",
        [
            "Union[str, int]",
            "Union[float, bool]",
            "Union[str, None]",
        ],
    )
    def test_union_primitives(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is True

    @pytest.mark.parametrize(
        "type_str",
        [
            "str | int",
            "str | int | float",
            "str | None",
            "int | None",
        ],
    )
    def test_pipe_syntax_primitives(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is True

    @pytest.mark.parametrize(
        "type_str",
        [
            'Literal["a", "b"]',
            "Literal[1, 2, 3]",
            'literal["volume", "full"]',
        ],
    )
    def test_literal_types(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is True

    @pytest.mark.parametrize(
        "type_str",
        [
            "list",
            "dict",
            "np.ndarray",
            "Node",
            "Optional[list]",
            "Union[str, list]",
        ],
    )
    def test_non_primitive_types(self, type_str: str):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type(type_str) is False

    def test_empty_string(self):
        from aiflow.gui.gui_utilities import _is_primitive_type

        assert _is_primitive_type("") is False
