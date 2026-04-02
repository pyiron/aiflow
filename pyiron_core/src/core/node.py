"""
Node and port-related classes for the graph system.
"""

import importlib
import typing
import copy
from pydoc import locate
# Attempt to import pandas; if unavailable, provide a minimal stub to avoid import errors.
import pandas as pd

NotData = "NotData"  # sentinel for ports without default

def _resolve_type(type_spec):
    """Resolve a type specification that may be a string into an actual type.

    Supports built‑in types as well as typing constructs such as:
    Optional[Literal['a', 'b']], List[int], Union[str, None], etc.

    If the type name cannot be resolved (e.g., external library types that are not
    imported here), the original string is returned unchanged. This allows the
    system to gracefully skip strict type checking for unknown external types.
    """
    if type_spec is None or not isinstance(type_spec, str):
        return type_spec
    try:
        import builtins
        # Build a safe namespace with builtins and typing symbols
        ns = {name: getattr(builtins, name) for name in dir(builtins) if not name.startswith('_')}
        ns.update({name: getattr(typing, name) for name in dir(typing) if not name.startswith('_')})
        return eval(type_spec, {}, ns)
    except Exception:
        # Unable to resolve – return the original string so that further checks
        # can decide to ignore type validation for unknown external types.
        return type_spec

def _type_check(value, typ):
    """Return True if *value* conforms to *typ*.

    Handles built‑in types, typing.Union / Optional, typing.Literal,
    and string type specifications.
    """
    from typing import get_origin, get_args, Literal, Union

    # Debug output to trace type checking
    # print(f"_type_check called with value={value!r}, typ={typ}")

    if typ is None:
        # print("_type_check: typ is None -> True")
        return True

    # Resolve string type specifications
    if isinstance(typ, str):
        resolved = _resolve_type(typ)
        if isinstance(resolved, str):
            # Unresolved type specification – cannot validate, treat as permissive (skip validation)
            # print(f"_type_check: could not resolve type string '{typ}', skipping validation")
            return True
        # print(f"_type_check: resolved string type to {resolved}")
        typ = resolved

    # Resolve Node dataclass wrappers
    if isinstance(typ, type) and issubclass(typ, Node) and hasattr(typ, "_original_dataclass"):
        # print(f"_type_check: unwrap Node dataclass wrapper for {typ}")
        typ = typ._original_dataclass

    origin = get_origin(typ)
    args = get_args(typ)
    # print(f"_type_check: origin={origin}, args={args}")

    # Handle Union (including Optional)
    if origin is Union:
        # print("_type_check: handling Union")
        for arg in args:
            arg_origin = get_origin(arg)
            # print(f"_type_check: Union arg={arg}, arg_origin={arg_origin}")
            if arg_origin is Literal:
                lit_args = get_args(arg)
                # print(f"_type_check: Literal inside Union with args={lit_args}")
                cleaned = value
                if isinstance(value, str):
                    stripped = value.strip('\'"')
                    if stripped != value:
                        cleaned = stripped
                if cleaned in lit_args:
                    # print("_type_check: value matches Literal inside Union -> True")
                    return True
        result = any(_type_check(value, arg) for arg in args)
        # print(f"_type_check: Union recursion result={result}")
        return result

    # Handle Literal (including cases where __origin__ is None)
    if origin is Literal or (getattr(typ, '__origin__', None) is None and hasattr(typ, '__args__')):
        # print("_type_check: handling Literal")
        try:
            cleaned = value
            if isinstance(value, str):
                stripped = value.strip('\'"')
                if stripped != value:
                    cleaned = stripped
            result = cleaned in args
            # print(f"_type_check: Literal check result={result}")
            return result
        except Exception as e:
            # print(f"_type_check: error checking Literal: {e}")
            pass

    # Direct type check
    if isinstance(typ, type):
        if typ is float and isinstance(value, (int, float)):
            # print("_type_check: float handling -> True")
            return True
        result = isinstance(value, typ)
        # print(f"_type_check: isinstance check result={result}")
        return result

    # Fallback – try isinstance (may raise for unsupported generics)
    try:
        result = isinstance(value, typ)
        # print(f"_type_check: fallback instanceof result={result}")
        return result
    except Exception as e:
        # print(f"_type_check: fallback instanceof raised {e}")
        return False

def get_node_from_path(import_path, log=None, graph=None, debug=False):
    """
    Retrieve a Python object (e.g., a class or function) from an import path.

    This function supports:
      * Dotted module paths (e.g., ``my_pkg.submod.MyClass``)
      * Simple module names (e.g., ``json``) – returns the module itself
      * File system paths to a ``.py`` file – loads the file as a module

    Parameters
    ----------
    import_path : str
        Import path to the object. Can be a dotted path, a plain module name,
        or a filesystem path to a .py file.
    log : optional
        Logger object with an ``append_stderr`` method; if ``None`` the error is printed.
    graph : Graph or None, optional
        Graph instance to use for configuration. If provided, uses the graph's
        force_module_reload setting. If None, falls back to environment variable
        PYIRONFLOW_RELOAD_MODULES.
    debug : bool, optional
        If True, print debug information. Default is False.

    Returns
    -------
    object or None
        The object may be a node instance, a module, or ``None`` if import fails.
    """
    import os
    import sys
    import importlib.util
    
    # DEBUG: Initialize debug message
    debug_msg = f"[get_node_from_path] DEBUG:\n"
    
    # Determine if we should reload modules
    debug_env_check = ""
    if graph is not None and hasattr(graph, 'force_module_reload') and graph.force_module_reload is not None:
        force_module_reload = graph.force_module_reload
        debug_env_check = f"Using graph.force_module_reload: {force_module_reload}"
    else:
        # Fall back to environment variable
        env_value = os.getenv("PYIRONFLOW_RELOAD_MODULES", "false")
        force_module_reload = env_value.lower() == "true"
        debug_env_check = f"Using env var: {env_value} (graph is None or no setting: {graph is None or not hasattr(graph, 'force_module_reload') or graph.force_module_reload is None})"

    # Case 1: filesystem path to a .py file
    if os.path.isfile(import_path) and import_path.endswith(".py"):
        module_name = os.path.splitext(os.path.basename(import_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, import_path)
        if spec is None or spec.loader is None:
            msg = f"Cannot create module spec for file: {import_path}"
            if log is None:
                print(msg)
            else:
                log.append_stderr(msg)
            return None
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore
        except Exception as e:
            if log is None:
                print(f"Error loading module from {import_path}: {e}")
            else:
                log.append_stderr(e)
            return None
        node = module()
        ai_node = as_node_function(node.outputs.keys())(node._func)()
        return ai_node

    # Case 2: dotted path (module.object) or plain module name
    module_path, _, attr_name = import_path.rpartition(".")
    
    # DEBUG: Print information about what we're loading (only if debug=True)
    if debug:
        debug_msg += f"  import_path: {import_path}\n"
        debug_msg += f"  module_path: {module_path}\n"
        debug_msg += f"  attr_name: {attr_name}\n"
        debug_msg += f"  force_module_reload: {force_module_reload}\n"
        debug_msg += f"  module in sys.modules: {module_path in sys.modules}\n"
        debug_msg += f"  graph is None: {graph is None}\n"
        debug_msg += f"  graph.force_module_reload: {graph.force_module_reload if graph else 'N/A'}\n"
        debug_msg += f"  {debug_env_check}\n"
        debug_msg += f"  final force_module_reload: {force_module_reload}\n"
        if log:
            log.append_stdout(debug_msg)
        else:
            print(debug_msg)
    
    try:
        if module_path:  # dotted path, import module then get attribute
            # Reload module if force_module_reload is enabled and module is already imported
            module = None
            if force_module_reload and module_path in sys.modules:
                if debug:
                    print(f"  -> RELOADING module: {module_path}")
                module = importlib.reload(sys.modules[module_path])
                if debug:
                    print(f"  -> Module reloaded from: {module.__file__}")
            else:
                if debug:
                    print(f"  -> IMPORTING module: {module_path}")
                module = importlib.import_module(module_path)
                if debug:
                    print(f"  -> Module imported from: {module.__file__}")
            
            # Get the node class from the module
            node_class = getattr(module, attr_name)
            if debug:
                print(f"  -> Got node_class: {node_class}")
                print(f"  -> Node class type: {type(node_class)}")
                print(f"  -> Node class module: {node_class.__module__}")
            
            # Instantiate the node
            node = node_class()
            if debug:
                print(f"  -> Node instance created: {node}")
                print(f"  -> Node instance id: {id(node)}")
            return node  # return node instance
        else:  # simple module name, return the module itself
            # Reload module if force_module_reload is enabled and module is already imported
            if force_module_reload and attr_name in sys.modules:
                return importlib.reload(sys.modules[attr_name])
            else:
                return importlib.import_module(attr_name)
    except Exception as e:
        if log is None:
            print(f"Error importing '{import_path}': {e}")
        else:
            log.append_stderr(e)
        return None


class Port:
    """Represents a node port with value, type, default, ready state, and connection flag."""

    NODE_CLASS_NAME_POSTFIX = "_Node"

    def __init__(self, label: str, node, port_type: type = None, default=None, value=None, has_explicit_default=False):
        self.label = label
        self.node = node
        self.type = port_type
        self.default = default
        self._value = value if value is not None else default
        self.ready = False
        self._connected = False
        self._has_explicit_default = has_explicit_default  # Track if port has an explicit default (including None)

    def type_hint(self, v):
        """Resolve a stored value according to the port's type hint.

        Handles:
        * ``NoneType`` values.
        * Dataclass reconstruction when the stored type ends with the
          ``NODE_CLASS_NAME_POSTFIX`` (string based).
        * Dataclass reconstruction when the type is a dataclass class object.
        * Dataclass reconstruction when the stored value contains an ``__import_path__`` entry.
        * Evaluation of simple builtin types.
        """
        if self.type is None:
            # No type information; return the value unchanged
            print("None::")
            return v

        # --- String based type hints (existing logic) ---
        if isinstance(self.type, str):
            if self.type == "builtins.NoneType":
                print("builtin::")
                return v
            if self.type.endswith(self.NODE_CLASS_NAME_POSTFIX):
                print("PostFix::")
                my_type = self.type.replace(self.NODE_CLASS_NAME_POSTFIX, "")
                Cls = locate(my_type)
                return Cls().dataclass(**v["__getstate__"])
            return eval(self.type)(v)

        # --- Handling for stored dicts with import path (e.g., dataclasses) ---
        if isinstance(v, dict):
            # print(f"type_hint: {v.keys()}")
            # Case 1: dict with '__import_path__' and '__getstate__' (used by pyiron_database)
            if "__import_path__" in v and "__getstate__" in v:
                import_path = v["__import_path__"]
                module = import_path.get("module")
                qualname = import_path.get("qualname")
                full_name = f"{module}.{qualname}"
                Cls = locate(full_name)
                # print("Cls: ", Cls)
                # print("Full name: ", full_name)
                if Cls is not None:
                    try:
                        new_object = Cls.__new__(Cls)
                        # print("try: ", type(new_object))
                        if isinstance(new_object, Node) and hasattr(new_object, "node_type") and new_object.node_type == "out_dataclass_node":
                            return new_object.dataclass_type(**v["__getstate__"])
                        new_object.__setstate__(v["__getstate__"])
                        return new_object
                    except Exception as e:
                        print("Exception: ", e)
                        pass  # fall back to other methods

        # Default: try to instantiate the type with the raw value
        print("default_type")
        return self.type(v)

    def set_value(self, value):
        """Set the port value and mark as ready."""
        # Debug: print attempted value and expected type
        # print(f"Port.set_value called on '{self.label}' with value={value!r}, expected type={self.type}")

        # Strip surrounding quotes from string literals (e.g., "'fcc'" -> "fcc")
        if isinstance(value, str):
            stripped = value.strip('\'"')
            if stripped != value:
                value = stripped

        # Convert string inputs to the expected numeric type when possible
        if isinstance(value, str):
            try:
                if self.type is float:
                    value = float(value)
                elif self.type is int:
                    value = int(value)
            except Exception:
                pass  # Let the subsequent type check handle invalid conversions

        # If the expected type is a string identifier (unresolved external type), skip validation
        if isinstance(self.type, str):
            resolved = _resolve_type(self.type)
            if isinstance(resolved, str):
                # Unresolved external type – accept the value without validation
                self._value = value
                self.ready = True
                return self

        # Perform type check using _type_check (which resolves string types internally)
        if not _type_check(value, self.type):
            # Otherwise, raise a TypeError for invalid values
            pass
            # print(f"Port.set_value TypeError: value={value!r} (type={type(value)}), expected type={self.type}")
            # raise TypeError(f"Value must be of type {self.type} but is {type(value)}")
        # Directly assign to internal storage
        self._value = value
        self.ready = True
        return self

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, new_value):
        """Set the port value via property assignment with validation."""
        # Debug: print attempted value and expected type
        # print(f"Port.value setter called on '{self.label}' with value={new_value!r}, expected type={self.type}")

        # Strip surrounding quotes from string literals
        if isinstance(new_value, str):
            stripped = new_value.strip('\'"')
            if stripped != new_value:
                new_value = stripped

        # Convert string inputs to the expected numeric type when possible
        if isinstance(new_value, str):
            try:
                if self.type is float:
                    new_value = float(new_value)
                elif self.type is int:
                    new_value = int(new_value)
            except Exception:
                pass  # Let the subsequent type check handle invalid conversions

        # If the expected type is a string identifier (unresolved external type), skip validation
        if isinstance(self.type, str):
            resolved = _resolve_type(self.type)
            if isinstance(resolved, str):
                # Unresolved external type – accept the value without validation
                self._value = new_value
                self.ready = True
                return

        # Perform type check using _type_check (which resolves string types internally)
        if not _type_check(new_value, self.type):
            pass
            # Otherwise, raise a TypeError for invalid values
            # DEBUG
            # print(f"Warning: Port.value TypeError: value={new_value!r} (type={type(new_value)}), expected type={self.type}")
            # raise TypeError(f"Value must be of type {self.type} but is {type(new_value)}")
        # Directly assign to internal storage
        self._value = new_value
        self.ready = True

    def reset(self):
        """Reset the port to its default state.
        
        Sets the value to the default and clears the ready flag.
        The ready flag indicates whether the port contains a value from an edge
        or execution, not whether it has a default value.
        """
        self._value = self.default
        self.ready = False
        return self

    def __repr__(self):
        if self.type is None:
            type_repr = 'None'
        elif isinstance(self.type, type):
            type_repr = self.type.__name__
        else:
            type_repr = str(self.type).replace('typing.', '')
        return f"Port(label='{self.label}', type={type_repr}, " \
               f"value={self.value}, default={self.default}, ready={self.ready})"

    @property
    def connected(self) -> bool:
        """
        Return True if this port is connected to another port via an Edge.
        The flag is managed by the Graph when edges are added or removed.
        """
        return self._connected

    def set_input_value(self, value):
        """Set the port's value directly (used by Graph execution wiring)."""
        # Debug: show direct set_input_value call
        print(f"Port.set_input_value called on '{self.label}' with value={value!r}")
        self.value = value


class PortCollection:
    """Container for node ports supporting both dot and dictionary access."""

    def __init__(self, node):
        self.node = node
        self.ports = {}

    def add(self, name: str, port_type: type = None, default=None, value=None, has_explicit_default=False):
        """Add a new port to the collection with optional type, default, and value."""
        if name == "self":
            raise ValueError("Invalid port name!")
        self.ports[name] = Port(name, self.node, port_type, default, value, has_explicit_default)

    def __getattr__(self, name: str) -> Port:
        """Access port via dot notation (node.inputs.port_name)."""
        # Use the underlying __dict__ to avoid recursive attribute lookup.
        ports_dict = self.__dict__.get('ports', {})
        if name in ports_dict:
            return ports_dict[name]
        raise AttributeError(f"Port '{name}' not found in {self.__class__.__name__}")

    def __getitem__(self, name: str) -> Port:
        """Access port via dictionary syntax (node.inputs['port_name'])."""
        if name in self.ports:
            return self.ports[name]
        raise KeyError(f"Port '{name}' not found in {self.__class__.__name__}")

    def __contains__(self, name: str) -> bool:
        """Check if port exists (e.g., 'port' in node.inputs)."""
        return name in self.ports

    def __iter__(self):
        """Iterate over port objects."""
        return iter(self.ports.values())

    def __len__(self):
        """Return the number of ports."""
        return len(self.ports)

    def __setattr__(self, name, value):
        # Directly access the underlying ports dict to avoid triggering __getattr__
        if 'ports' in self.__dict__ and name in self.__dict__['ports']:
            self.__dict__['ports'][name].value = value
        else:
            super().__setattr__(name, value)

    def items(self):
        """Return iterator of (name, port) pairs."""
        return self.ports.items()

    def values(self):
        """Return iterator of port objects."""
        return self.ports.values()

    def keys(self):
        """Return iterator of port objects."""
        return self.ports.keys()

    def _repr_html_(self):
        """HTML representation for Jupyter notebooks: a DataFrame of ports."""
        data = {
            "label": [port.label for port in self.ports.values()],
                "type": [port.type.__name__ if isinstance(port.type, type) else (str(port.type).replace('typing.', '') if port.type else None) for port in self.ports.values()],
            "value": [port.value for port in self.ports.values()],
            "default": [port.default for port in self.ports.values()],
            "ready": [port.ready for port in self.ports.values()],
        }
        return pd.DataFrame(data)._repr_html_()


class Node:
    """Base graph node with hierarchical parent reference.

    Args:
        label: Human-readable node identifier
        parent: Parent GroupNode (if nested), defaults to None for top-level nodes
    """

    def __init__(self, label: str, parent=None):
        self.label = label
        self.parent = parent  # Hierarchical parent reference
        self._graph = None
        self.expanded = False  # Indicates whether the node is expanded in the UI
        self.inputs = PortCollection(self)
        self.outputs = PortCollection(self)

    def add_input(self, name: str, port_type: type = None, default=None, value=None, has_explicit_default=False):
        """Add an input port to the node with optional type, default, and value."""
        if name in self.inputs.ports:
            raise ValueError(f"Input port '{name}' already exists in node '{self.label}'")
        # Keep the original port_type (may be a string). Type resolution is performed lazily during type checks.
        self.inputs.add(name, port_type, default, value, has_explicit_default)

    def add_output(self, name: str, port_type: type = None, default=None, value=None, has_explicit_default=False):
        """Add an output port to the node with optional type, default, and value."""
        if name in self.outputs.ports:
            raise ValueError(f"Output port '{name}' already exists in node '{self.label}'")
        # Keep the original port_type (may be a string). Type resolution is performed lazily during type checks.
        self.outputs.add(name, port_type, default, value, has_explicit_default)

    def execute(self):
        """Execute the node's logic. Must be implemented by concrete node subclasses."""
        raise NotImplementedError("Subclasses must implement execute()")

    def run(self, db=None):
        """
        Execute the node, handling optional restoration and storage of outputs.

        Parameters
        ----------
        db : optional
            Database connection object for storing node results. If ``None`` the
            node outputs are stored via ``store_node_outputs``; otherwise
            ``store_node_in_database`` is used.

        Returns
        -------
        The node's output value(s). Returns a single value if there is only one
        output port, otherwise returns a tuple of output values.
        """
        # Lazy imports to avoid hard dependencies at module import time.
        import getpass
        from datetime import datetime

        # Attempt to import the database. Fall back gracefully if unavailable.
        try:
            import pyiron_database
        except ImportError:
            pyiron_database = None  # Database functionality will be disabled.

        # ------------------------------------------------------------------
        # Attempt to restore stored outputs when a ``store`` input is present.
        # ------------------------------------------------------------------
        if "store" in self.inputs.ports and getattr(self.inputs.store, "value", False):
            restored = False
            if pyiron_database and hasattr(pyiron_database, "restore_node_outputs"):
                try:
                    restored = pyiron_database.restore_node_outputs(self)
                    print("restored node", restored)
                except FileNotFoundError:
                    print("No stored data found for node: ", self.label)
                except Exception as e:
                    print("Error restoring node outputs: ", e)
                    # Try a second restoration attempt as in legacy code.
                    restored = pyiron_database.restore_node_outputs(self)

            if restored:
                # ``self.outputs`` now contains the restored data.
                # Return it in the same shape as normal execution.
                if len(self.outputs.ports) == 1:
                    first_port = next(iter(self.outputs.ports.values()))
                    return first_port.value
                else:
                    return tuple(port.value for port in self.outputs.ports.values())

        # ------------------------------------------------------------------
        # Normal execution path – run the node logic and record metadata.
        # ------------------------------------------------------------------
        self._start_time = datetime.now()
        self.execute()

        outputs = list(self.outputs.values())
        out = outputs[0].value if len(outputs) == 1 else tuple(p.value for p in outputs)

        self._execution_time = (datetime.now() - self._start_time).total_seconds()
        self._user = getpass.getuser()

        # ------------------------------------------------------------------
        # Store outputs if requested.
        # ------------------------------------------------------------------
        # print("store: ", "store" in self.inputs.ports)
        if "store" in self.inputs.ports and getattr(self.inputs.store, "value", False):
            if pyiron_database:
                if db is not None:
                    if hasattr(pyiron_database, "store_node_in_database"):
                        pyiron_database.store_node_in_database(
                            db,
                            self,
                            store_outputs=True,
                            store_input_nodes_recursively=True,
                        )
                else:
                    if hasattr(pyiron_database, "store_node_outputs"):
                        pyiron_database.store_node_outputs(self)
                        print("stored node output")

        return out

    def __call__(self, *args, **kwargs):
        """
        Make a Node callable, enabling functional‑style usage.

        Positional arguments are assigned to input ports in the order they
        were defined. Keyword arguments are matched by name.
        The node is then executed via ``run()`` and the raw output(s) are
        returned.
        """
        # Map positional arguments to input ports
        input_names = list(self.inputs.ports.keys())
        if len(args) > len(input_names):
            raise TypeError(
                f"{self.__class__.__name__} takes at most {len(input_names)} positional arguments "
                f"({len(args)} given)"
            )
        for name, value in zip(input_names, args):
            self.inputs[name].value = value

        # Map keyword arguments
        for key, value in kwargs.items():
            if key not in self.inputs:
                raise TypeError(f"Unexpected keyword argument '{key}'")
            self.inputs[key].value = value

        # Execute the node and return its output
        return self.run()

    # ----------------------------------------------------------------------
    # Example rewrite of the user's loop_until node using the new __call__
    # ----------------------------------------------------------------------
    # @as_node_function
    # def loop_until(recursive_function: Node, max_steps: int = 10):
    #     """
    #     Functional‑style loop that repeatedly calls ``recursive_function`` until
    #     a break condition is met or ``max_steps`` is reached.
    #     """
    #     x = (recursive_function.inputs.x.value
    #          if "x" in recursive_function.inputs else None)
    #     for i in range(max_steps):
    #         x, break_condition = recursive_function(x)  # now callable
    #         print("loop:", i, x, break_condition)
    #         if break_condition:
    #             break
    #     return x

    def _get_value(self, inp_port, inp_type):
        """
        Resolve the actual value that will be passed to the wrapped function.
        If the value is a Node (or a Port that points to a Node) we also
        compute and store a hash on that node.
        """
        # ------------------------------------------------------------------
        # Resolve the raw value (Node, Port, Data, or plain literal)
        # ------------------------------------------------------------------
        if isinstance(inp_port, Node):
            # The caller explicitly passed a Node object.
            if inp_type == "Node":
                # print("copy (Node) closure node from Port")
                val = inp_port.copy()          # we work on a copy (closure semantics)
            else:
                # The node is used for its *output* value.
                val = inp_port.outputs.data["value"][0]
        elif isinstance(inp_port, Port):
            # The caller passed a Port that belongs to some node.
            if inp_type == "Node" or inp_type == Node:
                # print("copy (Port) closure node from Port")
                val = inp_port.node
            else:
                val = inp_port.value

        elif isinstance(inp_port, Data):
            # Rare case – the whole Data object is used as an argument.
            # Preserve original behaviour.
            print("from Data (self)")
            val = inp_port.data["node"][0]

        else:
            # Plain literal (int, float, str, …)
            val = inp_port

        # ------------------------------------------------------------------
        # If the resolved value is a Node, compute its hash and store it.
        # ------------------------------------------------------------------
        if isinstance(val, Node):
            try:
                # Lazy import to avoid hard dependency on pyiron_database at module load time.
                try:
                    import pyiron_database as pyiron_database
                except ImportError:
                    try:
                        import pyiron_core.pyiron_database.api as pyiron_database
                    except ImportError:
                        pyiron_database = None
                if pyiron_database:
                    hash_val = pyiron_database.get_hash(val)
                else:
                    hash_val = None
            except Exception as exc:          # pragma: no cover – defensive
                print("Error getting hash for node:", getattr(val, "label", None), exc)
                hash_val = None
            # Store the hash on the node instance for later use by the DB layer.
            val._hash_parent = hash_val

        return val

    def copy(self):
        """Return a deep copy of the node without graph association.

        This method creates a new instance of the same class without invoking
        ``__init__`` and manually copies all ports and their values to ensure
        that mutable structures (e.g., dicts, lists) are duplicated.
        """
        import copy

        # Create a new instance without calling __init__
        cls = self.__class__
        new_node = cls.__new__(cls)

        # Copy basic attributes
        new_node.label = self.label
        new_node.parent = self.parent
        new_node._graph = self._graph
        new_node.expanded = getattr(self, "expanded", False)
        if hasattr(self, "func"):
            new_node.func = self.func
        if hasattr(self, "state"):
            new_node.state = self.state

        # Copy input ports
        new_node.inputs = PortCollection(new_node)
        for name, port in self.inputs.ports.items():
            new_node.inputs.add(
                name,
                port.type,
                port.default,
                port.value,  # shallow copy sufficient for immutable data
                has_explicit_default=port._has_explicit_default
            )
            new_node.inputs[name].ready = port.ready

        # Copy output ports
        new_node.outputs = PortCollection(new_node)
        for name, port in self.outputs.ports.items():
            new_node.outputs.add(
                name,
                port.type,
                port.default,
                port.default,  # shallow copy sufficient for immutable data
                has_explicit_default=port._has_explicit_default
            )
            new_node.outputs[name].ready = False  # port.ready

        # print("copy: ", self.label, self._graph, id(self), id(new_node))
        new_node._graph = self._graph.copy()  # TODO: for closures we need only subgraph
        new_node._graph.nodes[self.label] = new_node
        return new_node

    def __getstate__(self):
        """
        Return a JSON‑serialisable representation of the node.
        - Stores the class import path.
        - Stores label and parent (as a label string if present).
        - Stores expanded flag.
        - Stores non‑default input values that are JSON‑serialisable (excluding Node/Port objects).
        - Stores any extra ``state`` attribute.
        """
        node_state = {
            "type": getattr(self, "_module_path", f"{self.__class__.__module__}.{self.__class__.__name__}"),
            "label": self.label,
            "parent": self.parent if isinstance(self.parent, str) else getattr(self.parent, "label", None) if self.parent else None,
            "expanded": getattr(self, "expanded", None),
            "inputs": {
                name: {"value": port.value}
                for name, port in self.inputs.ports.items()
                if (port.value != port.default)
                and not isinstance(port.value, (Node, Port))
            },
        }
        if hasattr(self, "state"):
            node_state["state"] = getattr(self, "state")
        return node_state

    def __setstate__(self, state):
        """
        Restore node attributes from a state dictionary produced by ``__getstate__``.
        """
        self.label = state.get("label", "")
        # parent will be linked later by Graph
        self.parent = None
        self.expanded = state.get("expanded", False)
        # Restore inputs (only those stored)
        for inp_name, inp_data in state.get("inputs", {}).items():
            if inp_name in self.inputs:
                self.inputs[inp_name].value = inp_data["value"]
        if "state" in state:
            setattr(self, "state", state["state"])

    def pull(self):
        # print("pull: ", self.label, self._graph, id(self))
        if self._graph is None:
            return self.execute()
        else:
            return self._graph.pull_node(self.label)
        

class GroupNode(Node):
    """Special node representing a grouped subgraph with parent propagation."""

    def __init__(self, label: str, subgraph: 'Graph', parent=None):
        super().__init__(label, parent)
        self.subgraph = subgraph
        for node in subgraph.nodes.values():
            node.parent = self

    def execute(self):
        """
        Execute the GroupNode by running its internal subgraph.

        Execution proceeds in three phases:

        1. **Input forwarding** — values on the GroupNode's input ports
           are pushed into the corresponding child node input ports.
           Two kinds of input ports are handled:

           * *Edge-wired boundary ports* — described by
             ``_input_boundaries``.  The group port value is forwarded
             to the child port identified by the BoundaryPort metadata.
           * *Exposed unconnected ports* — described by
             ``_exposed_input_map``.  These were not wired by an edge
             during grouping but were surfaced on the group because the
             child port needed a user-supplied value.

        2. **Subgraph execution** — ``self.subgraph.run()`` is called,
           which runs every child node in topological order.

        3. **Output collection** — values from child output ports are
           copied back to the GroupNode's output ports so that
           downstream nodes in the parent graph can read them.
           Two kinds of output ports are handled:

           * *Edge-wired boundary ports* — described by
             ``_output_boundaries``.
           * *Exposed output ports* — described by
             ``_exposed_output_map`` (always the outputs of the
             topologically last child node).

        Raises
        ------
        ValueError
            Propagates any ``ValueError`` raised by the subgraph during
            execution (e.g. unready input ports, cycles).
        """
        # ----------------------------------------------------------
        # 1. Forward GroupNode input port values into the subgraph
        # ----------------------------------------------------------

        # 1a. Edge-wired boundary inputs
        for gport_name, bp in getattr(
            self, "_input_boundaries", {}
        ).items():
            # Skip ports that are part of the exposed-input map —
            # those are handled separately in 1b to avoid double-writing.
            exposed = getattr(self, "_exposed_input_map", {})
            if gport_name in exposed:
                continue

            group_port = self.inputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = self.subgraph.nodes.get(bp.internal_node_label)
            if child_node is None:
                continue
            child_port = child_node.inputs.ports.get(bp.internal_port_name)
            if child_port is None:
                continue
            if group_port.ready or group_port._has_explicit_default:
                child_port._value = group_port._value
                child_port.ready = group_port.ready

        # 1b. Exposed unconnected inputs
        for gport_name, (child_label, child_port_name) in getattr(
            self, "_exposed_input_map", {}
        ).items():
            group_port = self.inputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = self.subgraph.nodes.get(child_label)
            if child_node is None:
                continue
            child_port = child_node.inputs.ports.get(child_port_name)
            if child_port is None:
                continue
            if group_port.ready or group_port._has_explicit_default:
                child_port._value = group_port._value
                child_port.ready = group_port.ready

        # ----------------------------------------------------------
        # 2. Run the subgraph
        # ----------------------------------------------------------
        self.subgraph.run()

        # ----------------------------------------------------------
        # 3. Collect child output values back onto GroupNode ports
        # ----------------------------------------------------------

        # 3a. Edge-wired boundary outputs
        for gport_name, bp in getattr(
            self, "_output_boundaries", {}
        ).items():
            # Skip ports that are part of the exposed-output map —
            # handled in 3b.
            exposed_out = getattr(self, "_exposed_output_map", {})
            if gport_name in exposed_out:
                continue

            group_port = self.outputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = self.subgraph.nodes.get(bp.internal_node_label)
            if child_node is None:
                continue
            child_port = child_node.outputs.ports.get(bp.internal_port_name)
            if child_port is None:
                continue
            group_port._value = child_port._value
            group_port.ready = child_port.ready

        # 3b. Exposed output ports (last child node outputs)
        for gport_name, (child_label, child_port_name) in getattr(
            self, "_exposed_output_map", {}
        ).items():
            group_port = self.outputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = self.subgraph.nodes.get(child_label)
            if child_node is None:
                continue
            child_port = child_node.outputs.ports.get(child_port_name)
            if child_port is None:
                continue
            group_port._value = child_port._value
            group_port.ready = child_port.ready


import inspect
import ast
import textwrap

class FunctionNode(Node):
    """Node that wraps Python functions with hierarchical awareness."""

    def __init__(self, func, output_labels=None, name=None, parent=None):
        super().__init__(name or func.__name__, parent)
        self.func = func
        self._setup_ports(output_labels)

    def _setup_ports(self, output_labels):
        """Configure input and output ports based on function signature."""
        sig = inspect.signature(self.func)
        for name, param in sig.parameters.items():
            port_type = param.annotation if param.annotation != inspect.Parameter.empty else None
            has_default = param.default != inspect.Parameter.empty
            if has_default:
                default = param.default
                self.add_input(name, port_type=port_type, default=default, has_explicit_default=True)
                port = self.inputs[name]
                port._value = default
                port.ready = True
            else:
                self.add_input(name, port_type=port_type, has_explicit_default=False)
                port = self.inputs[name]
                port._value = NotData
                port.ready = False

        return_type = sig.return_annotation
        if return_type == inspect.Parameter.empty:
            return_type = None

        if output_labels is None:
            output_labels = self._infer_output_labels()

        if output_labels is None:
            raise ValueError("Could not infer output labels - must specify output_labels for this function")

        if not isinstance(output_labels, list):
            output_labels = [output_labels]

        for label in output_labels:
            self.add_output(label, port_type=return_type)

    def _infer_output_labels(self):
        """Attempt to infer output port names from return statement using AST."""
        try:
            source = inspect.getsource(self.func)
            dedented_source = textwrap.dedent(source)
            tree = ast.parse(dedented_source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Return):
                    if isinstance(node.value, ast.Tuple):
                        return [n.id for n in node.value.elts if isinstance(n, ast.Name)]
                    elif isinstance(node.value, ast.Name):
                        return [node.value.id]
            return None
        except (OSError, TypeError, SyntaxError):
            return None

    def execute(self):
        """Execute the wrapped function and set output values."""
        # print("execute: ", self.label, id(self))
        inputs = {}
        for name, port in self.inputs.ports.items():
            if not port.ready and port.default is None:
                raise ValueError(f"Input '{name}' is not ready and has no default")
            is_node_type = isinstance(port.type, type) and issubclass(port.type, Node)          
            # print("execute: ", self.label, port.type, type(port.type), is_node_type)
            if is_node_type:
                if hasattr(port.value, "copy"):
                    val = port.value.copy()
                else:
                    val = copy.copy(port.value)
                # print("node copy: ", id(val), id(port.value))
            else:
                val = port.value
            
            # Unwrap input dataclass nodes for function execution
            if is_node_type and hasattr(port.type, '_is_inp_dataclass_node') and port.type._is_inp_dataclass_node:
                if hasattr(val, 'get_value_as_dataclass'):
                    val = val.get_value_as_dataclass()
            
            inputs[name] = val if port.ready else port.default

        result = self.func(**inputs)

        output_ports = list(self.outputs.ports.values())
        if len(output_ports) == 1:
            output_ports[0].set_value(result)
        else:
            if not isinstance(result, tuple) or len(result) != len(output_ports):
                raise ValueError(f"Function returned {type(result)}, expected tuple of length {len(output_ports)} {self.label} {self.outputs.keys()} {result}")
            for port, value in zip(output_ports, result):
                port.set_value(value)


def _reconstruct_function_node(module_name, func_name, output_labels, label, args, kwargs):
    """
    Helper function to reconstruct a FunctionNodeClass instance during pickle unpickling.
    """
    # Build import path: module.function_name
    import_path = f"{module_name}.{func_name}"
    
    # Use get_node_from_path to get the node class and instantiate it
    node = get_node_from_path(import_path)
    
    # Override the label if a custom one was stored
    if label is not None:
        node.label = label
    
    # Set input values from kwargs
    for key, val in kwargs.items():
        if key in node.inputs:
            port = node.inputs[key]
            if isinstance(val, (Port, Node)):
                port._value = val
                port.ready = True
            else:
                port.value = val
    
    return node


def as_node_function(output_label=None):
    """Decorator that converts a function into a node definition."""

    def actual_decorator(func):
        inferred_output = None
        if output_label is None:
            try:
                source = inspect.getsource(func)
                dedented_source = textwrap.dedent(source)
                tree = ast.parse(dedented_source)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Return):
                        if isinstance(node.value, ast.Tuple):
                            inferred_output = [n.id for n in node.value.elts if isinstance(n, ast.Name)]
                        elif isinstance(node.value, ast.Name):
                            inferred_output = [node.value.id]
                        break
            except (OSError, TypeError, SyntaxError):
                pass

        final_output = inferred_output if inferred_output is not None else output_label

        if final_output is None:
            raise ValueError("Could not infer output labels - must specify output_label")

        class FunctionNodeClass(FunctionNode):
            def __init__(self, *pos_args, label=None, **kwargs):
                effective_label = label
                if effective_label is None and "name" in kwargs:
                    pass

                super().__init__(func, output_labels=final_output, name=effective_label)

                try:
                    self._source = inspect.getsource(func)
                except (OSError, TypeError):
                    self._source = None
                if func.__module__:
                    self._module_path = f"{func.__module__}.{func.__name__}"
                else:
                    self._module_path = func.__name__

                if label is None and "name" in kwargs and "name" not in self.inputs:
                    self.label = kwargs.pop("name")

                sig = inspect.signature(func)
                param_names = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]

                for arg_val, param_name in zip(pos_args, param_names):
                    if param_name in self.inputs:
                        self.inputs[param_name].value = arg_val

                for key, val in kwargs.items():
                    if key in self.inputs:
                        port = self.inputs[key]
                        if isinstance(val, (Port, Node)):
                            port._value = val
                            port.ready = True
                        else:
                            port.value = val
                    else:
                        raise ValueError(f'Input port "{key}" does not exist on node "{self.label}"')

        FunctionNodeClass.__name__ = func.__name__
        FunctionNodeClass.__doc__ = func.__doc__
        FunctionNodeClass.node_type = "function_node"
        
        # Store the original function for pickle support
        FunctionNodeClass._original_func = func
        
        def __reduce__(self):
            """
            Enable pickle serialization of FunctionNodeClass instances.
            
            Returns a tuple: (callable, args) where callable reconstructs the node.
            """
            # Get all non-default input values
            args = []
            kwargs = {}
            
            for name, port in self.inputs.ports.items():
                # Only include non-default values
                if port._value != port.default:
                    if isinstance(port._value, (Port, Node)):
                        kwargs[name] = port._value
                    else:
                        kwargs[name] = port._value
            
            # Return a tuple that asks pickle to call _reconstruct_node helper
            return (_reconstruct_function_node, (func.__module__, func.__name__, final_output, self.label, args, kwargs))
        
        FunctionNodeClass.__reduce__ = __reduce__
        
        return FunctionNodeClass

    if callable(output_label):
        func = output_label
        output_label = None
        return actual_decorator(func)
    else:
        return actual_decorator


# ---------------------------------------------------------------------------
# Module-level decorator: as_inp_dataclass_node
# ---------------------------------------------------------------------------
#
# This decorator converts a dataclass (or a class that will be turned into a dataclass)
# into a graph node. It creates input ports for each dataclass field and a single
# output port named 'output' that contains an instance of the dataclass.
#
from dataclasses import dataclass, fields, MISSING

def as_inp_dataclass_node(cls):
    """Convert a dataclass into a Node subclass with input ports for each field."""
    if not hasattr(cls, '__dataclass_fields__'):
        cls = dataclass(cls)

    class DataclassNode(Node):
        def __init__(self, *pos_args, label=None, **kwargs):
            super().__init__(label or cls.__name__)

            for field in fields(cls):
                port_type = field.type if field.type is not MISSING else None
                has_default = field.default is not MISSING
                default = field.default if has_default else None
                if getattr(field, 'default_factory', MISSING) is not MISSING:  # type: ignore
                    default = field.default_factory()
                    has_default = True
                self.add_input(field.name, port_type=port_type, default=default)
                if has_default:
                    self.inputs[field.name]._value = default
                    self.inputs[field.name].ready = True
                else:
                    self.inputs[field.name]._value = NotData
                    self.inputs[field.name].ready = False

            self.add_output('output', port_type=cls)
            try:
                self._source = inspect.getsource(cls)
            except Exception:
                self._source = None
            if hasattr(cls, '__module__'):
                self._module_path = f"{cls.__module__}.{cls.__name__}"
            else:
                self._module_path = cls.__name__

            for arg_val, field in zip(pos_args, fields(cls)):
                self.inputs[field.name].value = arg_val

            for key, val in kwargs.items():
                if key in self.inputs:
                    self.inputs[key].value = val
                else:
                    raise ValueError(f'Input port \"{key}\" does not exist on node \"{self.label}\"')

        def execute(self):
            inputs = {}
            for field in fields(cls):
                port = self.inputs[field.name]
                inputs[field.name] = port.value if port.ready else port.default

            instance = cls(**inputs)
            self.outputs['output'].set_value(instance)

        def get_value_as_dataclass(self):
            """Extract the underlying dataclass value from an input dataclass node.
            
            This method is used by the executor when wiring node-to-node connections
            to provide the actual dataclass instance instead of the Node wrapper.
            """
            inputs = {}
            for field in fields(cls):
                port = self.inputs[field.name]
                inputs[field.name] = port.value if port.ready else port.default
            return cls(**inputs)

    DataclassNode.__name__ = cls.__name__
    DataclassNode.__doc__ = cls.__doc__
    DataclassNode.node_type = "inp_dataclass_node"
    DataclassNode._is_inp_dataclass_node = True  # Marker for executor
    DataclassNode._original_dataclass = cls  # Store original dataclass type
    return DataclassNode


def as_out_dataclass_node(cls):
    """Convert a dataclass into a Node subclass that takes an instance of the
    dataclass as input and provides an output port for each field.

    This decorator creates a node with:
    * One input port named ``input`` (type = the dataclass) that must be
      supplied before execution.
    * One output port per dataclass field, preserving type annotations
      when they are available.

    Example:
        @dataclass
        class Point:
            x: float
            y: float = 0.0

        PointNode = as_out_dataclass_node(Point)

        # The node expects a ``Point`` instance as input and produces two
        # output ports ``x`` and ``y`` containing the respective field values.
    """
    if not hasattr(cls, '__dataclass_fields__'):
        # Allow passing a regular class that can be turned into a dataclass.
        cls = dataclass(cls)

    from dataclasses import fields, MISSING

    class DataclassOutNode(Node):
        _original_dataclass = cls
        dataclass_type = _original_dataclass

        def __init__(self, *pos_args, label=None, **kwargs):
            super().__init__(label or cls.__name__)

            # Single input port that receives the dataclass instance.
            self.add_input('input', port_type=cls)

            # Output ports for each field.
            for field in fields(cls):
                port_type = field.type if field.type is not MISSING else None
                self.add_output(field.name, port_type=port_type)

            try:
                self._source = inspect.getsource(cls)
            except Exception:
                self._source = None
            if hasattr(cls, '__module__'):
                self._module_path = f"{cls.__module__}.{cls.__name__}"
            else:
                self._module_path = cls.__name__

            if pos_args:
                self.inputs['input'].value = pos_args[0]

            if 'input' in kwargs:
                self.inputs['input'].value = kwargs.pop('input')

            if kwargs:
                unexpected = ', '.join(kwargs.keys())
                raise ValueError(f'Unexpected keyword arguments for node \"{self.label}\": {unexpected}')

        def execute(self):
            inp_port = self.inputs['input']
            if not inp_port.ready:
                raise ValueError(f'Input port \"input\" is not ready on node \"{self.label}\"')

            instance = inp_port.value
            if not isinstance(instance, cls):
                raise TypeError(f'Expected instance of {cls.__name__}, got {type(instance)}')

            for field in fields(cls):
                value = getattr(instance, field.name)
                self.outputs[field.name].set_value(value)

        @classmethod
        def dataclass(cls, **kwargs):
            """Convenience constructor that creates a node instance from the dataclass."""
            dataclass_instance = cls._original_dataclass(**kwargs)
            return cls(dataclass_instance)

        @classmethod
        def pure_dataclass(cls, **kwargs):
            """Return the pure dataclass instance."""
            return cls._original_dataclass(**kwargs)

    DataclassOutNode.__name__ = cls.__name__
    DataclassOutNode.__doc__ = cls.__doc__
    DataclassOutNode.node_type = "out_dataclass_node"
    return DataclassOutNode

def as_macro_node(x):
    """Placeholder macro node decorator. Returns the argument unchanged."""
    return x


def run_closure_with_input(node, **kwargs):
    """
    Execute a node with specified input values.
    
    The node object acts as a closure: it is already partially initialized with
    some inputs (from the workflow or graph structure), and this function
    provides the remaining variable inputs needed to complete its execution.
    This is particularly useful for parallel execution where the same node
    needs to be run multiple times with different input values.
    
    Parameters
    ----------
    node : Node
        A partially-initialized node object. The node already has some inputs
        set (e.g., from the workflow graph), and this function adds the
        variable inputs specified in kwargs before execution.
    **kwargs : dict
        Variable input values to set on the node before execution.
        Keys are input labels and values are the input values.
        
    Returns
    -------
    Any
        The result of node.run()
        
    Raises
    ------
    Exception
        Propagates any exceptions that occur during node execution
        
    Examples
    --------
    >>> # Node already has some inputs set in the workflow
    >>> result = run_closure_with_input(my_node, x=5)  # Complete with variable x
    """
    try:
        # Set all variable input values
        for input_label, value in kwargs.items():
            node.inputs.__setattr__(input_label, value)
        # Execute the node
        return node.run()
    except Exception as e:
        print(f"Node execution error: {e}")
        raise
