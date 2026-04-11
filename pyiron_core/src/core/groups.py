"""
groups.py
─────────
Group abstractions for the workflow system.

Public API
----------
    NodeGroup               Metadata annotation over a subset of workflow nodes
    WorkflowGroup           A copied / instantiated group ready for embedding
    WorkflowGroupFactory    Callable factory produced by @group_node
    group_node              Decorator: function → WorkflowGroupFactory
"""

from __future__ import annotations

import copy as _copy
import inspect
import logging
from functools import wraps
from typing import Any, Optional, Union

from .node import Node, Port
from .ports import NotData

__all__ = [
    "NodeGroup",
    "WorkflowGroup",
    "WorkflowGroupFactory",
    "group_node",
]


# =========================================================================== #
#  GroupPortRegistry                                                            #
# =========================================================================== #


class GroupPortRegistry:
    """
    Named alias store for group boundary ports.

    Accessed via ``wf.grp.inputs`` and ``wf.grp.outputs``.

    Assignment::

        wf.grp.inputs.my_label  = wf.child.inputs.port_name
        wf.grp.outputs.my_label = wf.child.outputs.port_name

    Read-back::

        port = wf.grp.outputs.features    # → Port object

    Deletion::

        del wf.grp.inputs.my_label        # removes alias only
    """

    def __init__(self, kind: str, group: "NodeGroup | WorkflowGroup"):
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_aliases", {})

    # ── Assignment ────────────────────────────────────────────────────── #

    def __setattr__(self, alias: str, port: Any) -> None:
        if alias.startswith("_"):
            object.__setattr__(self, alias, port)
            return
        self._validate(alias, port)
        self._aliases[alias] = port
        logging.info(
            "Group '%s' %s alias '%s' → %s/%s",
            self._group.label,
            self._kind,
            alias,
            port.node.label,
            port.label,
        )

    def _validate(self, alias: str, port: Any) -> None:
        if not isinstance(port, Port):
            raise TypeError(
                f"Expected a Port instance, got {type(port).__name__}. "
                f"Usage: wf.grp.{self._kind}.{alias} = "
                f"wf.<node>.{self._kind}.<port_name>"
            )
        node_label = port.node.label
        if node_label not in self._group.node_labels:
            raise ValueError(
                f"Port '{port.label}' belongs to node '{node_label}', "
                f"which is not a member of group '{self._group.label}'. "
                f"Members: {self._group.node_labels}"
            )
        port_kind = self._resolve_kind(port)
        if port_kind != self._kind:
            raise ValueError(
                f"Port '{port.label}' is an {port_kind} port but was "
                f"assigned to group.{self._kind}. "
                f"Use: wf.grp.{port_kind}.{alias} = ..."
            )
        if alias in self._aliases:
            old = self._aliases[alias]
            logging.warning(
                "Group '%s': alias '%s' reassigned from %s/%s to %s/%s",
                self._group.label,
                alias,
                old.node.label,
                old.label,
                port.node.label,
                port.label,
            )

    def _resolve_kind(self, port: Port) -> str:
        node = port.node
        if port.label in node.inputs.ports:
            return "inputs"
        if port.label in node.outputs.ports:
            return "outputs"
        raise ValueError(
            f"Port '{port.label}' not found in inputs or outputs "
            f"of node '{node.label}'"
        )

    # ── Read-back ─────────────────────────────────────────────────────── #

    def __getattr__(self, alias: str) -> Port:
        aliases = object.__getattribute__(self, "_aliases")
        if alias in aliases:
            return aliases[alias]
        raise AttributeError(
            f"Group '{self._group.label}' has no {self._kind} alias "
            f"'{alias}'. Available: {list(aliases)}"
        )

    # ── Deletion ──────────────────────────────────────────────────────── #

    def __delattr__(self, alias: str) -> None:
        if alias in self._aliases:
            del self._aliases[alias]
            logging.info(
                "Group '%s': removed %s alias '%s'",
                self._group.label,
                self._kind,
                alias,
            )
        else:
            raise AttributeError(
                f"No {self._kind} alias '{alias}' in " f"group '{self._group.label}'"
            )

    # ── Inspection ────────────────────────────────────────────────────── #

    def __iter__(self):
        return iter(self._aliases.items())

    def __len__(self) -> int:
        return len(self._aliases)

    def __repr__(self) -> str:
        lines = [
            f"  {alias:20s} → {p.node.label}/{p.label}"
            for alias, p in self._aliases.items()
        ]
        header = f"Group '{self._group.label}' {self._kind}:"
        return "\n".join([header] + lines) if lines else f"{header} (none)"


# =========================================================================== #
#  NodeGroup                                                                    #
# =========================================================================== #


class NodeGroup:
    """
    Metadata-only annotation over a subset of workflow nodes.

    Does not affect execution order or graph topology.
    Ungrouping via ``del wf.grp`` removes only the annotation.

    Parameters
    ----------
    label : str
        Attribute name on the parent workflow (e.g. ``'preprocessing'``).
    nodes : list[Node]
        Ordered list of Node instances already registered in *graph*.
    graph : Graph
        The parent workflow's graph (live reference, not copied).
    """

    def __init__(self, label: str, nodes: list[Node], graph):
        self.label = label
        self._graph = graph
        self.node_labels: list[str] = []
        self.inputs = GroupPortRegistry("inputs", self)
        self.outputs = GroupPortRegistry("outputs", self)

        for i, node in enumerate(nodes):
            if not isinstance(node, Node):
                raise TypeError(
                    f"All group members must be Node instances. "
                    f"Item at index {i} is {type(node).__name__}."
                )
            if node.label not in self._graph.nodes:
                raise ValueError(
                    f"Node '{node.label}' is not registered in the "
                    f"workflow. Add nodes before grouping them."
                )
            self.node_labels.append(node.label)

    # ── Edge inspection ───────────────────────────────────────────────── #

    def _edge_nodes(self, edge) -> tuple[str, str]:
        src = getattr(edge, "source", getattr(edge, "src", None))
        tgt = getattr(edge, "target", getattr(edge, "tgt", None))
        return src, tgt

    @property
    def internal_edges(self) -> list:
        members = set(self.node_labels)
        return [
            e
            for e in self._graph.edges
            if all(n in members for n in self._edge_nodes(e))
        ]

    @property
    def incoming_edges(self) -> list:
        members = set(self.node_labels)
        return [
            e
            for e in self._graph.edges
            if self._edge_nodes(e)[1] in members
            and self._edge_nodes(e)[0] not in members
        ]

    @property
    def outgoing_edges(self) -> list:
        members = set(self.node_labels)
        return [
            e
            for e in self._graph.edges
            if self._edge_nodes(e)[0] in members
            and self._edge_nodes(e)[1] not in members
        ]

    @property
    def boundary_edges(self) -> dict[str, list]:
        return {
            "incoming": self.incoming_edges,
            "outgoing": self.outgoing_edges,
        }

    # ── Interface summary ─────────────────────────────────────────────── #

    @property
    def interface(self) -> dict:
        return {
            "inputs": {a: (p.node.label, p.label) for a, p in self.inputs},
            "outputs": {a: (p.node.label, p.label) for a, p in self.outputs},
        }

    # ── Subgraph extraction ───────────────────────────────────────────── #

    def as_subgraph(self):
        from .graph import Graph

        sub = Graph(label=self.label)
        for lbl in self.node_labels:
            sub.add_node(self._graph.nodes[lbl])
        for edge in self.internal_edges:
            sub.add_edge(edge)
        return sub

    # ── copy → WorkflowGroup ─────────────────────────────────────────── #

    def copy(self, name: Optional[str] = None) -> "WorkflowGroup":
        """
        Deep-copy this group into a standalone WorkflowGroup.

        Steps
        -----
        1. Deep-copy each member node individually.
        2. Explicitly rebind Port.node back-references (broken by deepcopy).
        3. Deep-copy internal edges.
        4. Build WorkflowGroup with the new graph.
        5. Re-bind port aliases to the copied ports.
        """
        from .graph import Graph

        wg_name = name or self.label
        new_graph = Graph(label=wg_name)
        node_map: dict[str, Node] = {}

        # ── 1 & 2. Deep-copy nodes; fix back-references ────────────────
        for label in self.node_labels:
            original = self._graph.nodes[label]
            new_node = _copy.deepcopy(original)

            new_node.label = label
            new_node._workflow = None

            # deepcopy Port objects but Port.node still references the
            # original (or an unrelated copy) — rebind explicitly.
            new_node.inputs.node = new_node
            new_node.outputs.node = new_node
            for port in new_node.inputs.ports.values():
                port.node = new_node
            for port in new_node.outputs.ports.values():
                port.node = new_node

            new_graph.add_node(new_node)
            node_map[label] = new_node

        # ── 3. Deep-copy internal edges ────────────────────────────────
        for edge in self.internal_edges:
            new_graph.add_edge(_copy.deepcopy(edge))

        # ── 4. Build WorkflowGroup ─────────────────────────────────────
        wg = WorkflowGroup(
            name=wg_name,
            graph=new_graph,
            node_map=node_map,
        )

        # ── 5. Re-bind aliases ─────────────────────────────────────────
        for alias, original_port in self.inputs:
            node_label = original_port.node.label
            port_label = original_port.label
            if node_label not in node_map:
                raise KeyError(
                    f"Input alias '{alias}': node '{node_label}' not "
                    f"found in copied group '{wg_name}'. "
                    f"Available: {list(node_map)}"
                )
            copied_node = node_map[node_label]
            if port_label not in copied_node.inputs.ports:
                raise KeyError(
                    f"Input alias '{alias}': port '{port_label}' not "
                    f"found on node '{node_label}'. "
                    f"Available: {list(copied_node.inputs.ports)}"
                )
            wg.inputs._aliases[alias] = copied_node.inputs.ports[port_label]

        for alias, original_port in self.outputs:
            node_label = original_port.node.label
            port_label = original_port.label
            if node_label not in node_map:
                raise KeyError(
                    f"Output alias '{alias}': node '{node_label}' not "
                    f"found in copied group '{wg_name}'. "
                    f"Available: {list(node_map)}"
                )
            copied_node = node_map[node_label]
            if port_label not in copied_node.outputs.ports:
                raise KeyError(
                    f"Output alias '{alias}': port '{port_label}' not "
                    f"found on node '{node_label}'. "
                    f"Available: {list(copied_node.outputs.ports)}"
                )
            wg.outputs._aliases[alias] = copied_node.outputs.ports[port_label]

        logging.info(
            "NodeGroup '%s' copied → WorkflowGroup '%s' "
            "(%d nodes, %d inputs, %d outputs)",
            self.label,
            wg_name,
            len(node_map),
            len(wg.inputs),
            len(wg.outputs),
        )
        return wg

    # ── Python data model ─────────────────────────────────────────────── #

    def __contains__(self, item: Union[str, Node]) -> bool:
        label = item if isinstance(item, str) else item.label
        return label in self.node_labels

    def __iter__(self):
        for lbl in self.node_labels:
            yield self._graph.nodes[lbl]

    def __len__(self) -> int:
        return len(self.node_labels)

    def __repr__(self) -> str:
        members = ", ".join(self.node_labels)
        return (
            f"NodeGroup('{self.label}', [{members}], "
            f"inputs={len(self.inputs)}, outputs={len(self.outputs)})"
        )


# =========================================================================== #
#  WorkflowGroup                                                                #
# =========================================================================== #


class WorkflowGroup:
    """
    A self-contained workflow fragment produced by NodeGroup.copy()
    or WorkflowGroupFactory.

    Does NOT inherit from Workflow — it is a plain container that
    Workflow.__setattr__ detects and embeds via _embed_workflow_group.

    Attributes
    ----------
    name : str
        Human-readable name (used as namespace prefix on embedding).
    label : str
        Alias for name; required by GroupPortRegistry.
    _graph : Graph
        Internal graph containing the copied nodes and edges.
    node_labels : list[str]
        Node labels in this group (required by GroupPortRegistry.validate).
    inputs : GroupPortRegistry
        Boundary input port aliases.
    outputs : GroupPortRegistry
        Boundary output port aliases.
    """

    def __init__(self, name: str, graph, node_map: dict[str, Node]):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "label", name)
        object.__setattr__(self, "_graph", graph)
        object.__setattr__(self, "node_labels", list(node_map.keys()))
        object.__setattr__(self, "inputs", GroupPortRegistry("inputs", self))
        object.__setattr__(self, "outputs", GroupPortRegistry("outputs", self))
        object.__setattr__(self, "_node_map", node_map)

    @property
    def interface(self) -> dict:
        return {
            "inputs": {a: (p.node.label, p.label) for a, p in self.inputs},
            "outputs": {a: (p.node.label, p.label) for a, p in self.outputs},
        }

    def __repr__(self) -> str:
        return (
            f"WorkflowGroup('{self.name}', "
            f"nodes={self.node_labels}, "
            f"inputs={list(self.inputs._aliases)}, "
            f"outputs={list(self.outputs._aliases)})"
        )


# =========================================================================== #
#  _SentinelPort                                                                #
# =========================================================================== #


class _SentinelPort:
    """
    Placeholder for undeclared inputs inside a @group_node function body.

    Used ONLY for alias discovery — never for actual execution.
    After WorkflowGroupFactory.__call__ finishes alias discovery,
    all ports whose value is a _SentinelPort are reset to their
    default / NotData so execution is never affected.

    The ``is_sentinel = True`` class attribute allows fast detection
    without isinstance() calls in hot paths.
    """

    is_sentinel: bool = True

    def __init__(self, alias: str):
        self.alias = alias
        self.label = alias
        self.node: Optional[Node] = None

    def __repr__(self) -> str:
        return f"_SentinelPort('{self.alias}')"


def _is_sentinel(value: Any) -> bool:
    """Return True when *value* is a _SentinelPort placeholder."""
    return getattr(value, "is_sentinel", False) is True


# =========================================================================== #
#  WorkflowGroupFactory                                                         #
# =========================================================================== #


class WorkflowGroupFactory:
    """
    Callable factory produced by @group_node.

    Each call returns a fresh, independent WorkflowGroup.
    Input aliases may optionally be pre-wired at call time.

    Parameters
    ----------
    fn : callable
        The original decorated function.
    group_name : str
        Base name for produced instances.
    input_aliases : list[str]
        Port alias names (from function parameter names).
    output_aliases : list[str]
        Port alias names (from @group_node arguments).
    """

    def __init__(
        self,
        fn,
        group_name: str,
        input_aliases: list[str],
        output_aliases: list[str],
    ):
        self._fn            = fn
        self.group_name     = group_name
        self.input_aliases  = input_aliases
        self.output_aliases = output_aliases
        # Initialise sentinel map so it always exists even before __call__
        self._sentinel_port_map: dict[str, "Port"] = {}
        wraps(fn)(self)

    # ================================================================== #
    #  __call__                                                            #
    # ================================================================== #

    def __call__(self, **input_values: Any) -> "WorkflowGroup":
        """
        Instantiate a new WorkflowGroup.

        Sentinel lifecycle
        ------------------
        1. _SentinelPort placeholders injected for missing inputs.
        2. fn(**effective) runs — sentinels flow into node input ports
           so alias discovery can map alias → internal port.
        3. _clear_sentinels() replaces every sentinel with the best
           available default (fn signature default → port default →
           NotData/ready=False for genuinely required inputs).
        4. WorkflowGroup is built; aliases are bound; group returned.

        Parameters
        ----------
        **input_values : Port, Node, or scalar
            Optional pre-wiring of boundary input ports.
            Keys must match declared input_aliases.
        """
        # ── Validate keyword arguments ─────────────────────────────────
        unknown = set(input_values) - set(self.input_aliases)
        if unknown:
            raise ValueError(
                f"Unknown input alias(es) {unknown} for group "
                f"'{self.group_name}'. Declared: {self.input_aliases}"
            )

        # ── Step 1: build effective inputs with sentinels ──────────────
        effective: dict[str, Any] = {
            alias: _SentinelPort(alias)
            for alias in self.input_aliases
            if alias not in input_values
        }
        effective.update(input_values)

        # ── Step 2: execute the decorated function ─────────────────────
        return_value = self._fn(**effective)

        # Normalise return value to list
        if not isinstance(return_value, (list, tuple)):
            return_value = [return_value]

        if len(return_value) != len(self.output_aliases):
            raise ValueError(
                f"@group_node declared {len(self.output_aliases)} output "
                f"alias(es) {self.output_aliases} but function returned "
                f"{len(return_value)} value(s)."
            )

        # ── Step 3: recover internal workflow ──────────────────────────
        local_wf = self._extract_workflow(return_value)
        if local_wf is None:
            raise RuntimeError(
                f"Could not resolve internal Workflow from return value "
                f"of '{self.group_name}'. Ensure the function returns a "
                f"Node or Port belonging to a Workflow."
            )

        # ── Step 4: clear sentinels; record alias→port mapping ─────────
        self._clear_sentinels(local_wf)

        # ── Step 5: build WorkflowGroup ────────────────────────────────
        node_map = dict(local_wf._graph.nodes)

        wg = WorkflowGroup(
            name=self.group_name,
            graph=local_wf._graph,
            node_map=node_map,
        )

        # ── Step 6: bind output aliases ────────────────────────────────
        for alias, retval in zip(self.output_aliases, return_value):
            wg.outputs._aliases[alias] = self._resolve_port(retval)

        # ── Step 7: bind input aliases ─────────────────────────────────
        for alias in self.input_aliases:
            raw = effective[alias]
            if _is_sentinel(raw):
                # Alias was a placeholder — port recorded by _clear_sentinels
                port = self._sentinel_port_map.get(alias)
            else:
                # Alias was pre-wired — find via edge traversal
                port = self._find_wired_port(wg, raw)
            if port is not None:
                wg.inputs._aliases[alias] = port

        logging.info(
            "WorkflowGroupFactory '%s' instantiated: "
            "inputs=%s outputs=%s",
            self.group_name,
            list(wg.inputs._aliases),
            list(wg.outputs._aliases),
        )
        return wg

    # ================================================================== #
    #  Sentinel management                                                 #
    # ================================================================== #

    def _clear_sentinels(self, local_wf) -> None:
        """
        Scan every input port in the internal workflow graph.

        For each port whose ``_value`` is a ``_SentinelPort``:

        1. Record ``alias → port`` in ``self._sentinel_port_map`` so
           that input alias binding (step 7 of ``__call__``) can still
           locate the correct port after the sentinel is removed.
        2. Reset the port to the best available value:

           a. Port's own declared default  (``port._has_explicit_default``)
           b. Default from ``@group_node`` function signature
           c. ``NotData / ready=False``    (genuinely required — no default)

        Parameters
        ----------
        local_wf : Workflow
            The internal workflow built by the decorated function.
        """
        from .ports import NotData as _NotData

        # Reset map on each call so repeated factory calls don't accumulate
        self._sentinel_port_map = {}

        # Collect defaults declared in the @group_node function signature
        sig = inspect.signature(self._fn)
        fn_defaults: dict[str, Any] = {
            pname: param.default
            for pname, param in sig.parameters.items()
            if param.default is not inspect.Parameter.empty
        }

        for node in local_wf._graph.nodes.values():
            for port in node.inputs.ports.values():
                if not _is_sentinel(port._value):
                    continue

                sentinel = port._value
                alias    = sentinel.alias

                # Record before clearing
                self._sentinel_port_map[alias] = port

                # Determine best reset value (priority order)
                if port._has_explicit_default and port.default is not None:
                    # a. Port has its own declared default
                    port._value = port.default
                    port.ready  = True

                elif alias in fn_defaults:
                    # b. @group_node function parameter carries a default
                    fn_default              = fn_defaults[alias]
                    port._value             = fn_default
                    port.default            = fn_default
                    port._has_explicit_default = True
                    port.ready              = True

                else:
                    # c. No default anywhere → genuinely required input
                    port._value = _NotData
                    port.ready  = False

    # ================================================================== #
    #  Private helpers                                                     #
    # ================================================================== #

    def _extract_workflow(self, return_values: list) -> Any:
        """
        Walk return values to recover the internal Workflow instance.

        Checks both Node objects (via ``node._workflow``) and Port
        objects (via ``port.node._workflow``).

        Parameters
        ----------
        return_values : list
            The normalised list of values returned by the decorated fn.

        Returns
        -------
        Workflow or None
        """
        for rv in return_values:
            # Direct Node return
            if isinstance(rv, Node):
                wf = getattr(rv, "_workflow", None)
                if wf is not None:
                    return wf
            # Port return — go via port.node
            node = getattr(rv, "node", None)
            if node is not None:
                wf = getattr(node, "_workflow", None)
                if wf is not None:
                    return wf
        return None

    def _resolve_port(self, retval: Union["Node", "Port"]) -> "Port":
        """
        Resolve a function return value to a single output Port.

        Parameters
        ----------
        retval : Node or Port

        Returns
        -------
        Port

        Raises
        ------
        ValueError
            If *retval* is a Node with more than one output port.
        TypeError
            If *retval* is neither a Node nor a Port.
        """
        if isinstance(retval, Port):
            return retval
        if isinstance(retval, Node):
            outputs = retval.outputs.ports
            if len(outputs) == 1:
                return list(outputs.values())[0]
            raise ValueError(
                f"Node '{retval.label}' has {len(outputs)} output ports. "
                f"Return a specific port explicitly: "
                f"return wf.node.outputs.port_name"
            )
        raise TypeError(
            f"Return value must be a Node or Port, "
            f"got {type(retval).__name__}"
        )

    def _find_wired_port(
        self,
        wg: "WorkflowGroup",
        source: Union["Port", "Node"],
    ) -> Optional["Port"]:
        """
        Find the internal port that is wired from an external *source*.

        Used when an input alias was pre-wired (not a sentinel) to locate
        the corresponding internal target port via edge traversal.

        Parameters
        ----------
        wg : WorkflowGroup
        source : Port or Node

        Returns
        -------
        Port or None
        """
        source_label = (
            source.node.label if isinstance(source, Port) else source.label
        )
        for edge in wg._graph.edges:
            if getattr(edge, "source", None) == source_label:
                target_node = wg._graph.nodes.get(
                    getattr(edge, "target", None)
                )
                if target_node is not None:
                    return target_node.inputs.ports.get(
                        getattr(edge, "targetHandle", None)
                    )
        return None

    # ================================================================== #
    #  Dunder                                                              #
    # ================================================================== #

    def __repr__(self) -> str:
        return (
            f"WorkflowGroupFactory('{self.group_name}', "
            f"inputs={self.input_aliases}, "
            f"outputs={self.output_aliases})"
        )


# =========================================================================== #
#  group_node decorator                                                         #
# =========================================================================== #


def group_node(*output_aliases: str, name: Optional[str] = None):
    """
    Decorator: transform a workflow-building function into a
    reusable WorkflowGroupFactory.

    Required vs optional boundary inputs
    -------------------------------------
    Function parameters that map to node ports **without a default value**
    are *required boundary inputs*. They must be supplied before
    ``wf.run()`` is called, either:

    * At instantiation time::

        wf.prep = preprocessing(file_path="data.csv")

    * After embedding via the alias::

        wf.prep = preprocessing()
        wf.prep.inputs.file_path.value = "data.csv"

    * After embedding via the namespaced node directly::

        wf.prep__load.inputs.path.value = "data.csv"

    Function parameters that map to ports **with a default value** are
    optional — omitting them simply uses the declared default.

    If a required boundary input is never supplied, ``wf.run()`` will
    raise ``ValueError: unready input port``.

    Parameters
    ----------
    *output_aliases : str
        Names for the output boundary ports.
    name : str, optional
        Override the factory's group name (defaults to function name).

    Examples
    --------
    ::

        @group_node("mean_value")
        def preprocessing(file_path):        # required: no default
            wf = Workflow("preprocessing")
            wf.load = LoadNode(path=file_path)
            wf.sqrt = SqrtNode(data=wf.load.outputs.data)
            wf.mean = MeanNode(data=wf.sqrt.outputs.result)
            return wf.mean

        # Must supply file_path before run():
        wf2.prep = preprocessing()
        wf2.prep.inputs.file_path.value = "data.csv"   # ← required
        wf2.run()

        # Or supply at instantiation:
        wf2.prep = preprocessing(file_path="data.csv")
        wf2.run()

        @group_node("result")
        def scale_pipeline(data, factor=2.0):   # factor has a default
            wf = Workflow("scale")
            wf.scaler = ScaleNode(x=data, factor=factor)
            return wf.scaler

        wf3.stage = scale_pipeline()     # factor uses default 2.0
        wf3.stage.inputs.data.value = some_port
        wf3.run()
    """

    def decorator(fn) -> WorkflowGroupFactory:
        sig = inspect.signature(fn)
        input_aliases = list(sig.parameters.keys())
        group_name = name or fn.__name__
        return WorkflowGroupFactory(
            fn=fn,
            group_name=group_name,
            input_aliases=input_aliases,
            output_aliases=list(output_aliases),
        )

    return decorator
