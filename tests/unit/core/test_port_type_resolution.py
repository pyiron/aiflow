"""Port types are resolved against the defining function's globals.

A node's port types come from its annotations.  Under ``from __future__ import
annotations`` those are strings, and the rule is that this makes no
difference: every node gets the same port types as without the future import.
:func:`aiflow.core.ports.resolve_port_types` is the one place that resolves
them; a name it cannot resolve stays a string and warns, naming node and port.
"""

import importlib
import sys
import textwrap
import uuid
import warnings
from typing import Literal

import numpy as np
import pytest

from aiflow.core import Node
from aiflow.core.node import create_node_from_source
from aiflow.core.ports import get_port_list, resolve_port_types


def _define(source: str) -> dict:
    """Run *source* in a fresh namespace, as the workflow loader does."""
    namespace: dict = {}
    exec(textwrap.dedent(source), namespace)  # noqa: S102
    return namespace


# ═══════════════════════════════════════════════════════════════════════
#  The contract of resolve_port_types
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("future", ["from __future__ import annotations", ""])
def test_annotations_resolve_against_the_function_globals(future):
    ns = _define(
        f"""
        {future}
        from typing import Literal

        class Structure:
            pass

        def f(a: int, s: Structure, mode: Literal["x", "y"], plain, *, k: float | None = None) -> Structure:
            pass
        """
    )
    assert resolve_port_types(ns["f"]) == {
        "a": int,
        "s": ns["Structure"],
        "mode": Literal["x", "y"],
        "k": float | None,
        "return": ns["Structure"],
    }


def test_an_annotation_that_is_not_a_string_passes_through():
    marker = object()

    def f(x: marker):  # type: ignore[valid-type]
        pass

    assert resolve_port_types(f) == {"x": marker}


@pytest.mark.parametrize(
    "annotation",
    [
        "Missing",  # a TYPE_CHECKING-only or misspelt name
        "np.NotThere",  # an attribute the module lacks
        "importlib.import_module('no_such_module_for_aiflow_tests')",
        "list[int",  # not an expression
    ],
)
def test_an_unresolvable_annotation_stays_a_string_and_warns(annotation):
    ns = _define(
        f"""
        from __future__ import annotations
        import importlib
        import numpy as np

        class Structure:
            pass

        def LoadData(path: str, data: {annotation!r}, s: Structure) -> np.ndarray:
            pass
        """
    )
    with pytest.warns(UserWarning) as record:
        types = resolve_port_types(ns["LoadData"])

    # The other parameters still resolve against the globals: one bad name
    # spoils nothing else.
    assert types == {
        "path": str,
        "data": annotation,
        "s": ns["Structure"],
        "return": np.ndarray,
    }
    assert len(record) == 1
    message = str(record[0].message)
    assert "LoadData" in message and "'data'" in message


def test_an_unresolvable_return_annotation_warns_naming_the_return():
    ns = _define(
        """
        def Make(x: int) -> "Missing":
            pass
        """
    )
    with pytest.warns(UserWarning, match="Make.*return"):
        assert resolve_port_types(ns["Make"]) == {"x": int, "return": "Missing"}


def test_an_unresolvable_dataclass_field_stays_a_string_and_warns():
    ns = _define(
        """
        from __future__ import annotations
        from dataclasses import dataclass

        @dataclass
        class Settings:
            steps: int
            data: Missing
        """
    )
    with pytest.warns(UserWarning, match="Settings.*'data'"):
        types = resolve_port_types(ns["Settings"])
    assert types == {"steps": int, "data": "Missing"}


# ═══════════════════════════════════════════════════════════════════════
#  Nodes: the future import makes no difference
# ═══════════════════════════════════════════════════════════════════════

_NODE_MODULE = """
{future}
from typing import Literal, Optional

from aiflow.core import (
    Node,
    PortList,
    Workflow,
    as_function_node,
    as_inp_dataclass_node,
    as_out_dataclass_node,
)
from aiflow.core.groups import group_node


class Structure:
    pass


@as_inp_dataclass_node
class Settings:
    structure: Structure
    mode: Literal["fast", "exact"] = "fast"
    cutoff: float | None = None


@as_out_dataclass_node
class Report:
    energy: float
    structure: Optional[Structure] = None


@as_function_node
def Relax(
    structure: Structure,
    steps: int = 10,
    mode: Literal["fast", "exact"] = "fast",
    fmax: Optional[float] = None,
    shift: float | None = None,
    settings: Settings = None,
) -> Structure:
    return structure


@as_function_node
def Evaluate(
    calc: Node,
    values: PortList[int] = PortList(["v0", "v1"]),
    structures: PortList[Structure] = PortList(["s0"]),
) -> float:
    energy = 0.0
    return energy


@group_node("result")
def Pipeline(values: PortList[int] = PortList(["v0", "v1"])):
    wf = Workflow("Pipeline")
    wf.evaluate = Evaluate(values=values)
    return wf.evaluate
"""

_NODE_CLASSES = ["Settings", "Report", "Relax", "Evaluate", "Pipeline"]


def _import_node_module(tmp_path, future: str):
    name = f"port_types_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(_NODE_MODULE.format(future=future))
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(tmp_path))


def _port_types(node, module_name: str) -> dict[str, str]:
    """Every port's type (a PortList's item type), comparable across modules."""
    described = {}
    for side in ("inputs", "outputs"):
        for label, port in getattr(node, side).ports.items():
            port_list = get_port_list(port)
            typ = port.type if port_list is None else ("PortList", port_list.item_type)
            assert not isinstance(typ, str), f"{node.label}.{label} stayed {typ!r}"
            described[f"{side}.{label}"] = repr(typ).replace(module_name, "<module>")
    return described


@pytest.fixture
def node_modules(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # every annotation resolves
        plain = _import_node_module(tmp_path, "")
        future = _import_node_module(tmp_path, "from __future__ import annotations")
        yield plain, future
    sys.modules.pop(plain.__name__)
    sys.modules.pop(future.__name__)


@pytest.mark.parametrize("node_class", _NODE_CLASSES)
def test_the_future_import_gives_every_node_the_same_port_types(
    node_modules, node_class
):
    plain, future = node_modules
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plain_node = getattr(plain, node_class)()
        future_node = getattr(future, node_class)()
    assert _port_types(future_node, future.__name__) == _port_types(
        plain_node, plain.__name__
    )


def test_future_import_strings_become_the_module_objects(node_modules):
    _, future = node_modules
    relax, evaluate = future.Relax(), future.Evaluate()
    assert relax.inputs["structure"].type is future.Structure
    assert relax.inputs["settings"].type is future.Settings
    assert relax.outputs["structure"].type is future.Structure
    assert evaluate.inputs["calc"].type is Node
    assert future.Settings().inputs["structure"].type is future.Structure
    assert get_port_list(evaluate.inputs["values"]).item_type is int
    assert get_port_list(evaluate.inputs["structures"]).item_type is future.Structure
    assert get_port_list(future.Pipeline().inputs["values"]).item_type is int


def test_an_unresolvable_port_type_warns_once_per_node_class():
    source = """
        from __future__ import annotations
        from typing import TYPE_CHECKING

        from aiflow.core import as_function_node

        if TYPE_CHECKING:
            from numpy import ndarray


        class Kernel:
            pass


        @as_function_node("result")
        def Smooth(width: int, data: ndarray, kernel: Kernel) -> float:
            result = 0.0
            return result
    """
    ns = _define(source)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        first, second = ns["Smooth"](), ns["Smooth"]()

    messages = [str(w.message) for w in record if w.category is UserWarning]
    assert len(messages) == 1
    assert "Smooth" in messages[0] and "'data'" in messages[0]
    for node in (first, second):
        assert node.inputs["data"].type == "ndarray"
        assert node.inputs["width"].type is int
        assert node.inputs["kernel"].type is ns["Kernel"]
        assert node.outputs["result"].type is float


def test_port_list_annotation_alone_declares_its_item_type():
    ns = _define(
        """
        from __future__ import annotations
        from aiflow.core import PortList, as_function_node

        @as_function_node("result")
        def Total(values: PortList[float]) -> float:
            result = sum(values.values())
            return result
        """
    )
    assert get_port_list(ns["Total"]().inputs["values"]).item_type is float


# ═══════════════════════════════════════════════════════════════════════
#  Nodes defined by code run with exec
# ═══════════════════════════════════════════════════════════════════════

_EXEC_SOURCE = """
{future}
from aiflow.core import as_function_node, as_inp_dataclass_node, as_out_dataclass_node


class Structure:
    pass


@as_inp_dataclass_node
class Settings:
    structure: Structure


@as_out_dataclass_node
class Report:
    structure: Structure


@as_function_node("relaxed")
def Relax(structure: Structure) -> Structure:
    return structure
"""


def _structure_port(node):
    side = node.outputs if node.label == "Report" else node.inputs
    return side["structure"]


@pytest.mark.parametrize("future", ["from __future__ import annotations", ""])
@pytest.mark.parametrize("node_class", ["Settings", "Report", "Relax"])
def test_nodes_from_exec_code_resolve_against_that_code(future, node_class):
    """The workflow loader runs a file in a namespace of its own, and a stored
    node is rebuilt from its source as ``__main__``; neither is the module the
    node's class names."""
    source = textwrap.dedent(_EXEC_SOURCE.format(future=future))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ns = _define(source)
        node = ns[node_class]()
        rebuilt, error = create_node_from_source(source, node_class)
    assert error is None
    assert _structure_port(node).type is ns["Structure"]
    rebuilt_type = _structure_port(rebuilt).type
    assert isinstance(rebuilt_type, type) and rebuilt_type.__name__ == "Structure"
