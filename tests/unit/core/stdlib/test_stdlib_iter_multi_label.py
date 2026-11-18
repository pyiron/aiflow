"""Sweeping several input ports at once with ``Map``.

``input_label`` may name several ports, comma-separated; every swept value is
then a tuple with one entry per label, or a dict keyed by label.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest

from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import Map
from aiflow.core.sweep import run_sweep


@as_function_node
def Affine(x: float = 0.0, a: float = 1.0, b: float = 0.0):
    y = a * x + b
    return y


@as_function_node
def Echo(v=None):
    out = v
    return out


def _sweep(input_label, values, executor=None):
    return Map(
        node=Affine(), input_label=input_label, values=values, executor=executor
    ).run()


CELLS = [(1.0, 2.0, 0.0), (2.0, 2.0, 1.0), (3.0, -1.0, 0.5)]


@pytest.mark.parametrize("parallel", [False, True])
def test_each_label_gets_its_entry_of_the_tuple(parallel):
    pool = ThreadPoolExecutor(max_workers=2) if parallel else None
    try:
        out = _sweep("x, a,b", CELLS, executor=pool)
    finally:
        if pool is not None:
            pool.shutdown()
    assert out == [2.0, 5.0, -2.5]


def test_a_single_label_still_takes_a_tuple_whole():
    # Only a comma in input_label unpacks; a tuple swept on one port arrives
    # as the tuple, as it always did.
    assert Map(node=Echo(), input_label="v", values=[(1, 2)]).run() == [(1, 2)]


@pytest.mark.parametrize("bad", [[(1.0, 2.0)], [1.0], ["xy"]])
def test_wrong_tuple_length_fails_before_the_first_iteration(bad):
    calls = []

    class Spy:
        def submit(self, *args, **kwargs):  # pragma: no cover - must not be reached
            calls.append(args)
            raise AssertionError("submitted despite a malformed sweep")

    with pytest.raises(ValueError, match="does not match input_label"):
        run_sweep(Affine(), "x,a,b", bad, executor=Spy())
    assert calls == []


# ---------------------------------------------------------------------------
# Dict cells, and the swept ports belonging to the sweep
# ---------------------------------------------------------------------------


def test_dict_cells_are_matched_by_label():
    cells = [{"b": 0.0, "x": 1.0, "a": 2.0}, {"a": -1.0, "b": 0.5, "x": 3.0}]
    assert _sweep("x,a,b", cells) == [2.0, -2.5]


@pytest.mark.parametrize(
    "cell", [{"x": 1.0, "a": 2.0}, {"x": 1.0, "a": 2.0, "b": 0.0, "c": 1}]
)
def test_dict_keys_must_match_input_label(cell):
    with pytest.raises(ValueError, match="missing|extra"):
        run_sweep(Affine(), "x,a,b", [cell])


@pytest.mark.parametrize("parallel", [False, True])
def test_swept_ports_are_restored_after_the_sweep(parallel):
    template = Affine(a=5.0)  # `a` is swept below; the user's value comes back
    pool = ThreadPoolExecutor(max_workers=2) if parallel else None
    try:
        run_sweep(template, "x,a", [(1.0, 2.0), (3.0, 4.0)], executor=pool)
    finally:
        if pool is not None:
            pool.shutdown()
    assert template.inputs.a.value == 5.0
    assert template.inputs.x.value == 0.0  # default, untouched by the last cell


def test_the_sweep_hash_does_not_depend_on_run_history():
    pdb = pytest.importorskip("aiflow.database")
    template = Affine(b=1.0)
    sweep = Map(node=template, input_label="x,a", values=[(1.0, 2.0), (3.0, 4.0)])
    before = pdb.get_hash(template)
    sweep.run()
    assert pdb.get_hash(template) == before


def test_a_set_swept_port_is_reported_as_ignored(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        run_sweep(Affine(a=5.0), "x,a", [(1.0, 2.0)])
    ignored = [r for r in caplog.records if "is ignored" in r.getMessage()]
    assert len(ignored) == 1
    assert "'Affine.a' = 5.0" in ignored[0].getMessage()


def test_unset_swept_ports_are_not_reported(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        run_sweep(Affine(b=1.0), "x,a", [(1.0, 2.0)])
    assert not [r for r in caplog.records if "is ignored" in r.getMessage()]
