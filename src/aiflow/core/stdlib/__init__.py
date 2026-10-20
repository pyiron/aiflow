"""aiflow's standard library: nodes every workflow can use, whatever node library is installed.

* :mod:`aiflow.core.stdlib.controls` — control flow and sweeps (``branch``,
  ``loop_until``, ``iterate``, ``IterToDataFrame``).
* :mod:`aiflow.core.stdlib.executors` — executors for a node's ``executor`` port,
  from thread pools to Slurm.
* :mod:`aiflow.core.stdlib.utilities` — lists, ranges and object access.

The nodes are re-exported here for convenience; a node keeps the path of its
module (``aiflow.core.stdlib.controls.IterToDataFrame``) however it was imported, and
that is the path workflows and stored results refer to.  Nothing here needs a
third-party package at import time; only ``IterToDataFrame`` needs pandas, when
it runs.
"""

from .controls import IterToDataFrame, branch, iterate, loop_until
from .executors import (
    FluxClusterExecutor,
    ForkExecutor,
    ProcessPoolExecutor,
    ProcessPoolExecutorNode,
    SingleNodeExecutor,
    SlurmAdvancedSettings,
    SlurmExecutor,
    SubgraphExecutorNode,
    ThreadPoolExecutor,
)
from .utilities import (
    Append,
    GetAttribute,
    GetItem,
    Index,
    Linspace,
    ListOf,
    ListOfBooleans,
    ListOfFloats,
    ListOfIntegers,
    ListOfStrings,
    Or,
    Prepend,
    Print,
    Range,
    SetAttribute,
    Sleep,
)
