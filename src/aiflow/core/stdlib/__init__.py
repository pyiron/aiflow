"""aiflow's standard library: nodes every workflow can use, whatever node library is installed.

* :mod:`aiflow.core.stdlib.controls` — control flow and sweeps (``Branch``,
  ``WhileLoop``, ``Map``, ``Sweep``, ``Reduce``).
* :mod:`aiflow.core.stdlib.executors` — executors for a node's ``executor`` port,
  from thread pools to Slurm.
* :mod:`aiflow.core.stdlib.utilities` — values, lists, object access and
  conditions.
* :mod:`aiflow.core.stdlib.files` — reading and writing text and JSON files.

The nodes are re-exported here for convenience; a node keeps the path of its
module (``aiflow.core.stdlib.controls.Map``) however it was imported, and
that is the path workflows and stored results refer to.  Nothing here needs a
third-party package at import time; the cluster executors import executorlib
and pysqa when they run.
"""

from .controls import Branch, Map, Reduce, Sweep, WhileLoop
from .executors import (
    FluxClusterExecutor,
    ForkExecutor,
    ProcessPoolExecutor,
    SingleNodeExecutor,
    SlurmAdvancedSettings,
    SlurmExecutor,
    ThreadPoolExecutor,
)
from .files import ReadJSON, ReadText, WriteJSON, WriteText
from .utilities import (
    And,
    Append,
    DictOf,
    Equal,
    GetAttribute,
    GetItem,
    Greater,
    Len,
    Less,
    Linspace,
    ListOf,
    ListOfBooleans,
    ListOfFloats,
    ListOfIntegers,
    ListOfStrings,
    Not,
    Or,
    Prepend,
    Print,
    Product,
    Range,
    Value,
    Zip,
)

__all__ = [
    "Branch",
    "Map",
    "Reduce",
    "Sweep",
    "WhileLoop",
    "FluxClusterExecutor",
    "ForkExecutor",
    "ProcessPoolExecutor",
    "SingleNodeExecutor",
    "SlurmAdvancedSettings",
    "SlurmExecutor",
    "ThreadPoolExecutor",
    "ReadJSON",
    "ReadText",
    "WriteJSON",
    "WriteText",
    "And",
    "Append",
    "DictOf",
    "Equal",
    "GetAttribute",
    "GetItem",
    "Greater",
    "Len",
    "Less",
    "Linspace",
    "ListOf",
    "ListOfBooleans",
    "ListOfFloats",
    "ListOfIntegers",
    "ListOfStrings",
    "Not",
    "Or",
    "Prepend",
    "Print",
    "Product",
    "Range",
    "Value",
    "Zip",
]
