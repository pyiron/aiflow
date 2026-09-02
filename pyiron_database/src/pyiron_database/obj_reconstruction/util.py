import codecs
import pickle
from typing import Any


def get_type(cls: Any) -> tuple[str, str, str]:
    if hasattr(cls, "_func"):  # pyiron function node
        module = cls._func.__module__
        qualname = cls._func.__qualname__
    else:
        module = cls.__class__.__module__
        qualname = cls.__class__.__qualname__

    # exec()'d classes have __module__=None; normalise to '__main__' so
    # callers don't crash on None.split(".") and get a consistent value.
    if not module:
        return "__main__", qualname, "not_defined"

    from importlib import import_module

    base_module = import_module(module.split(".")[0])
    version = (
        base_module.__version__
        if hasattr(base_module, "__version__")
        else "not_defined"
    )
    return module, qualname, version


def recreate_type(
    module_name: str, qualname: str, version: str, strict_version_check: bool = False
) -> Any:
    from importlib import import_module

    base_module = import_module(module_name.split(".")[0])
    if strict_version_check:
        actual_version = (
            base_module.__version__
            if hasattr(base_module, "__version__")
            else "not_defined"
        )
        if actual_version != version:
            raise ValueError(f"Version mismatch: {version} != {actual_version}")
    module = import_module(module_name)
    recreated_type = getattr(module, qualname)
    return recreated_type


def recreate_obj(
    module: str, qualname: str, version: str, init_args: dict[str, Any]
) -> Any:
    recreated_type = recreate_type(module, qualname, version)
    obj = recreated_type(**init_args)
    return obj


def serialize_obj(obj: Any) -> dict[str, Any]:
    from dataclasses import is_dataclass, fields

    # Handle dataclass instances: serialize each field recursively so that
    # nested dataclasses (e.g. OutputAtoms inside OutputCalcOpt) retain their
    # type information.  Using asdict() is avoided because it flattens nested
    # dataclasses to plain dicts, losing type info needed for reconstruction.
    # __ser_version__: 2 marks this newer recursive format so that restore
    # code can detect old asdict()-based files and treat them as cache misses.
    if is_dataclass(obj) and not isinstance(obj, type):
        module, qualname, version = get_type(obj)
        return {
            "__ser_version__": 2,
            "__import_path__": {
                "module": module,
                "qualname": qualname,
                "version": version,
            },
            "__dataclass__": {
                f.name: serialize_obj(getattr(obj, f.name))
                for f in fields(obj)
            },
        }

    # Handle objects with custom __getstate__
    module, qualname, version = get_type(obj)
    if hasattr(obj, "__getstate__") and obj.__getstate__() is not None:
        if isinstance(obj.__getstate__(), dict) and hasattr(obj, "__setstate__"):
            return {
                "__import_path__": {
                    "module": module,
                    "qualname": qualname,
                    "version": version,
                },
                "__getstate__": obj.__getstate__(),
            }
    return obj


def deserialize_obj(serialized_obj: dict[str, Any]) -> Any:
    """
    Deserialize an object from its serialized form.

    Parameters:
    serialized_obj (dict[str, Any]): The serialized representation of the object.

    Returns:
    Any: The deserialized object.
    """
    from dataclasses import is_dataclass
    from types import FunctionType as function

    if isinstance(serialized_obj, dict):
        if "__import_path__" not in serialized_obj:
            return serialized_obj
        import_path = serialized_obj["__import_path__"]
        module = import_path["module"]
        qualname = import_path["qualname"]
        version = import_path["version"]

        recreated_type = recreate_type(module, qualname, version)

        # as_out_dataclass_node wraps the original dataclass in a DataclassOutputNode.
        # The module-level name resolves to the wrapper, not the original dataclass.
        # Unwrap to get the actual dataclass for reconstruction.
        if hasattr(recreated_type, "_original_dataclass"):
            recreated_type = recreated_type._original_dataclass

        # Handle dataclass deserialization.
        # Old files (written with asdict()) lack __ser_version__ and have
        # nested dataclasses flattened to plain dicts with no __import_path__.
        # They cannot be reliably reconstructed, so return None to signal a
        # cache miss — the node re-executes and overwrites with the new format.
        if "__dataclass__" in serialized_obj:
            if serialized_obj.get("__ser_version__", 1) < 2:
                return None
            if is_dataclass(recreated_type):
                field_data = {
                    k: deserialize_obj(v) if isinstance(v, dict) else v
                    for k, v in serialized_obj["__dataclass__"].items()
                }
                return recreated_type(**field_data)

        # Handle function node deserialization
        if isinstance(recreated_type, function):
            obj = recreated_type()
            if hasattr(obj, "dataclass"):
                return obj.dataclass(**serialized_obj["__getstate__"])
            return recreated_type(**serialized_obj["__getstate__"])

        # Handle objects with __getstate__; not all have a matching __setstate__
        # (e.g. ASE Atoms), so fall back to __dict__.update and return None on failure.
        if "__getstate__" in serialized_obj:
            new_obj = recreated_type()
            state = serialized_obj["__getstate__"]
            if hasattr(new_obj, "__setstate__"):
                new_obj.__setstate__(state)
            elif isinstance(state, dict):
                try:
                    new_obj.__dict__.update(state)
                except Exception:
                    return None
            else:
                return None
            return new_obj

    else:
        return serialized_obj


def pickle_dump(obj):
    return codecs.encode(pickle.dumps(obj), "base64").decode()


def pickle_load(buf):
    return pickle.loads(codecs.decode(buf.encode(), "base64"))
