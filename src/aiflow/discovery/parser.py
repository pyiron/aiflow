"""aiflow's sim-atlas parser: an aiflow node as a sim-atlas record.

:class:`AiflowParser` is a sim-atlas-toolkit parser plugin, registered under the
``sim_atlas_toolkit.parsers`` entry point as ``aiflow``.  It identifies the
three kinds of node definition a module holds (a function node, a dataclass
node, a ``@group_node`` factory) and describes each as one sim-atlas function
record.  The record's id is the sha256 of the node's source, its
``python_import`` the node's import path, and its ``keywords`` name its kind
(``function_node``, ``inp_dataclass_node``, ``out_dataclass_node``,
``group_node``).

Describing a node instantiates it to read its ports, so parsing a module runs
its import.
"""

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sim_atlas_models import Annotation, ArtifactType, NodeRequest
from sim_atlas_toolkit.plugin import (
    Description,
    Enrichment,
    Identity,
    NodeDraft,
    ResolvedChild,
    apply_provenance,
    content_hash,
    type_to_str,
)

from aiflow.core import GroupNode, Node
from aiflow.core.graph_to_workflow import graph_to_workflow_code
from aiflow.core.groups import WorkflowGroupFactory

__all__ = ["AiflowParser"]

#: ``Node.node_type`` of the node classes this parser describes.
_CLASS_KINDS = ("function_node", "inp_dataclass_node", "out_dataclass_node")


@dataclass(frozen=True)
class _Parsed:
    """What :meth:`AiflowParser.identify` learned, handed on to ``describe``."""

    node: Node
    kind: str
    source: str
    python_import: str
    module: str
    name: str
    docstring: str


def _parse(obj: Any) -> _Parsed | None:
    if isinstance(obj, WorkflowGroupFactory):
        node = obj()
        if not isinstance(node, GroupNode):
            return None
        python_import = node.module_path
        # The group's inner workflow as the code export writes it, imports
        # included: what sim-atlas has always stored, and hashed, for a group.
        return _Parsed(
            node=node,
            kind="group_node",
            source=graph_to_workflow_code(node.subgraph, node.label, "decorator", True),
            python_import=python_import,
            module=python_import.rpartition(".")[0],
            name=node.label,
            docstring=inspect.getdoc(obj.__wrapped__) or "",
        )
    if isinstance(obj, type) and issubclass(obj, Node):
        # Only the decorators' classes set ``node_type``: a hand-written
        # subclass is no node definition of this parser's, and is not built.
        if getattr(obj, "node_type", None) not in _CLASS_KINDS:
            return None
        node = obj()
        python_import = node.module_path
        return _Parsed(
            node=node,
            kind=node.node_type,
            source=node.source,
            python_import=python_import,
            module=python_import.rpartition(".")[0],
            name=python_import,
            # The class's own docstring: ``inspect.getdoc`` would fall back to
            # the base class's for a node function without one.
            docstring=(
                inspect.cleandoc(vars(obj).get("__doc__") or "")
                if node.node_type == "function_node"
                else ""
            ),
        )
    return None


def _ports(ports) -> list[Annotation]:
    return [Annotation(label=p.label, datatype=type_to_str(p.type)) for p in ports]


class AiflowParser:
    """The sim-atlas-toolkit parser for aiflow node definitions."""

    name = "aiflow"

    def identify(self, obj: Any) -> Identity | None:
        """The node *obj* defines, by the hash of its source; ``None`` if none."""
        parsed = _parse(obj)
        if parsed is None or not parsed.source:
            return None
        return Identity(node_id=content_hash(parsed.source), data=parsed)

    def describe(
        self, obj: Any, identity: Identity, children: Mapping[str, ResolvedChild]
    ) -> Description:
        """The sim-atlas record of the node *identity* names."""
        parsed: _Parsed = identity.data
        request = NodeRequest.model_construct(
            artifact_type=ArtifactType.FUNCTION,
            id=identity.node_id,
            hash=identity.node_id,
            source_code=parsed.source,
            name=parsed.name,
            python_import=parsed.python_import,
            category=parsed.module.replace(".", ">"),
            keywords=["aiflow", parsed.kind],
            docstring=parsed.docstring,
            inputs=_ports(parsed.node.inputs),
            outputs=_ports(parsed.node.outputs),
        )
        apply_provenance(request, parsed.module)
        return Description(
            node=NodeDraft(request=request, enrichment=Enrichment.FUNCTION)
        )
