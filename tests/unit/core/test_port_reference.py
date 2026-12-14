"""Contract of ``port_reference``: any port label prints to an expression that
resolves to that port."""

from types import SimpleNamespace

import pytest

from aiflow.core.graph_to_workflow import port_reference
from fixtures.nodes import Add

LABELS = [
    "",
    "x",
    "energy_2",
    # keywords
    "or",
    "and",
    "not",
    "class",
    # soft keywords
    "match",
    "type",
    # names the port collection has itself
    "items",
    "keys",
    "values",
    "ports",
    "node",
    "add",
    # not identifiers
    "a-b",
    "1x",
    'say "hi"',
    "it's",
    "back\\slash",
    "new\nline",
    "lone \ud800",
    "a-\U0001f600",
    # identifiers that Python normalizes in source (PEP 3131)
    "\ufb01",
    "\u2115",
]


@pytest.mark.parametrize("direction", ["inputs", "outputs"])
@pytest.mark.parametrize("label", LABELS)
def test_port_reference_resolves_to_the_port(direction, label):
    node = Add()
    if label not in getattr(node, direction).ports:
        if direction == "inputs":
            node.add_input(label)
        else:
            node.add_output(label)
    expression = port_reference("wf.add", direction, label)
    wf = SimpleNamespace(add=node)
    # compiled from UTF-8 bytes, as from a saved file
    code = compile(expression.encode("utf-8"), "<saved>", "eval")
    assert eval(code, {"wf": wf}) is getattr(node, direction)[label]


def test_port_reference_uses_the_attribute_form_for_plain_names():
    assert port_reference("wf.add", "outputs", "result") == "wf.add.outputs.result"


def test_port_reference_uses_double_quotes_in_the_bracket_form():
    assert port_reference("n", "inputs", "items") == 'n.inputs["items"]'
