"""Decorated node classes report the module they were defined in.

The generated classes are built inside ``aiflow.core.node``; unless the decorators
say otherwise they claim to live there, and module scanners — the sim-atlas
collector behind the sidebar's Nodes section — skip them as foreign imports.
"""

import dataclasses

from aiflow.core.node import (
    as_function_node,
    as_inp_dataclass_node,
    as_out_dataclass_node,
)


@as_function_node
def Double(x: float = 1.0):
    doubled = 2 * x
    return doubled


@as_inp_dataclass_node
class InSettings:
    cutoff: float = 1.0


@dataclasses.dataclass
class _OutData:
    energy: float = 0.0


OutData = as_out_dataclass_node(_OutData)


def test_function_node_class_lives_in_its_defining_module():
    assert Double.__module__ == __name__


def test_dataclass_node_classes_live_in_their_defining_module():
    assert InSettings.__module__ == __name__
    assert OutData.__module__ == __name__


def test_out_dataclass_node_keeps_its_source():
    """``inspect.getsource`` cannot find the class once its ``__qualname__`` is
    mangled for pickling, so the source is read before that."""
    assert "energy: float = 0.0" in OutData()._source
