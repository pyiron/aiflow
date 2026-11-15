"""A GroupNode pickled for a worker (e.g. as an iterate/IterToDataFrame sweep
template) must keep its non-scalar surface input values.

GroupNode pickles through its save format (__getstate__), whose _serialise_port
keeps only str/int/float/bool/None values; arrays, DataFrames, Atoms, ... came
back as None on the worker. __reduce__ now carries them separately, while the
save format stays unchanged.
"""

import pickle

import numpy as np
import pandas as pd

from aiflow.core import Workflow, as_function_node, group_node


@as_function_node("total")
def SumArray(arr, offset: float = 0.0):
    total = float(np.sum(np.asarray(arr))) + offset
    return total


@group_node("total")
def SumGroup(arr, offset=0.0):
    from aiflow.core import Workflow

    wf = Workflow("SumGroup")
    wf.Sum = SumArray(arr=arr, offset=offset)
    return wf.Sum


def _template(value):
    """A group as a sweep template: its non-scalar input set, `offset` not."""
    g = SumGroup()
    g.inputs["arr"]._value = value
    g.inputs["arr"].ready = True
    return g


def test_array_input_survives_pickle():
    g = pickle.loads(pickle.dumps(_template(np.arange(4.0))))
    np.testing.assert_array_equal(g.inputs["arr"]._value, np.arange(4.0))
    g.inputs["offset"]._value = 1.0
    g.inputs["offset"].ready = True
    assert g.run() == 7.0


def test_dataframe_input_survives_pickle():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    g = pickle.loads(pickle.dumps(_template(df)))
    pd.testing.assert_frame_equal(g.inputs["arr"]._value, df)


def test_port_reference_is_resolved():
    """add_edge stores a Port reference on the surface port; the concrete
    value is what must reach the worker."""
    wf = Workflow("outer")
    wf.Src = SumArray(arr=[1.0])  # any node with an output port
    src_port = wf.Src.outputs["total"]
    src_port._value = np.arange(3.0)
    g = SumGroup()
    g.inputs["arr"]._value = src_port
    g.inputs["arr"].ready = True
    g2 = pickle.loads(pickle.dumps(g))
    np.testing.assert_array_equal(g2.inputs["arr"]._value, np.arange(3.0))


def test_save_format_unchanged():
    g = _template(np.arange(4.0))
    assert "_pickle_live_inputs" not in g.__getstate__()


def test_scalar_and_reserved_ports_not_carried():
    from aiflow.core.node import _live_nonscalar_group_inputs

    g = _template(np.arange(4.0))
    g.inputs["offset"]._value = 2.0
    if "executor" in g.inputs.ports:
        g.inputs["executor"]._value = object()  # stands in for a live executor
    assert set(_live_nonscalar_group_inputs(g)) == {"arr"}
