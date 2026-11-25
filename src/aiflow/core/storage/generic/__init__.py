from .interface import StorageGroup
from .json_storage import (
    JSONGroup,
    JSONStorage,
)
from .pickle_storage import (
    PickleGroup,
    PickleStorage,
)


def __getattr__(name):
    # hdf5_storage imports h5py, which `import aiflow.core` must not load
    # (tests/unit/core/stdlib/test_stdlib_dependencies.py); load it on first use.
    if name in ("HDF5Group", "HDF5Storage"):
        from . import hdf5_storage

        return getattr(hdf5_storage, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StorageGroup",
    "HDF5Group",
    "HDF5Storage",
    "JSONGroup",
    "JSONStorage",
    "PickleGroup",
    "PickleStorage",
]
