"""
Node and port-related classes for the graph system.
"""

import importlib
import typing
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

    Handles built‑in types, typing.Union / Optional and typing.Literal.
    If *typ* is a string (unresolved external type), the check is bypassed
    and the value is accepted.
    """
    if typ is None:
        return True
    # If typ is a string, try to resolve it. If it cannot be resolved (still a string), skip checking.
    if isinstance(typ, str):
        resolved = _resolve_type(typ)
        if isinstance(resolved, str):
            return True
        typ = resolved
    # Direct type
    if isinstance(typ, type):
        # Allow integers where float is expected
        if typ is float and isinstance(value, (int, float)):
            return True
        return isinstance(value, typ)
    # typing.Union (including Optional)
    origin = getattr(typ, '__origin__', None)
    if origin is typing.Union:
        return any(_type_check(value, arg) for arg in typ.__args__)
    # typing.Literal
    if origin is typing.Literal:
        return value in typ.__args__
    # Fallback – try isinstance (may raise for unsupported generics)
    try:
        return isinstance(value, typ)
    except Exception:
        return False

def get_node_from_path(import_path, log=None):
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

    Returns
    -------
    object or None
        The imported object, or ``None`` if the import fails.
    """
    import os
    import importlib.util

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
    try:
        if module_path:  # dotted path, import module then get attribute
            module = importlib.import_module(module_path)
            node = getattr(module, attr_name)()
            return node # return node instance
            # ai_node = as_node_function(node.outputs.keys())(node._func)()
            # return ai_node
            # return getattr(module, attr_name)
        else:  # simple module name, return the module itself
            return importlib.import_module(attr_name)
    except Exception as e:
        # handle import or attribute errors
        if log is None:
            print(f"Error importing '{import_path}': {e}")
        else:
            log.append_stderr(e)
        return None


class Port:
    """Represents a node port with value, type, default, and ready state."""

    def __init__(self, label: str, node, port_type: type = None, default=None, value=None):
        self.label = label
        self.node = node
        self.type = port_type
        self.default = default
        self._value = value if value is not None else default
        self.ready = False

    def set_value(self, value):
        """Set the port value and mark as ready."""
        # Convert string inputs to the expected numeric type when possible
        if self.type is not None and isinstance(value, str):
            try:
                if self.type is float:
                    value = float(value)
                elif self.type is int:
                    value = int(value)
            except Exception:
                pass  # Let the subsequent type check handle invalid conversions
        if self.type is not None and not _type_check(value, self.type):
            raise TypeError(f"Value must be of type {self.type}")
        self.value = value
        self.ready = True
        return self

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, new_value):
        # Attempt to convert string inputs to a compatible numeric type before type checking
        if self.type is not None and isinstance(new_value, str):
            try:
                # Try converting to float first
                converted = float(new_value)
                if _type_check(converted, self.type):
                    new_value = converted
                else:
                    # If float not acceptable, try int conversion
                    converted_int = int(new_value)
                    if _type_check(converted_int, self.type):
                        new_value = converted_int
            except Exception:
                pass  # Keep original; type check will raise if invalid
        if self.type is not None and not _type_check(new_value, self.type):
            raise TypeError(f"Value must be of type {self.type}")
        self._value = new_value
        self.ready = True

    def reset(self):
        """Reset the port to its default state."""
        self.value = self.default
        self.ready = False
        return self

    def __repr__(self):
        return f"Port(label='{self.label}', type={self.type.__name__ if self.type else 'None'}, " \
               f"value={self.value}, default={self.default}, ready={self.ready})"


class PortCollection:
    """Container for node ports supporting both dot and dictionary access."""

    def __init__(self, node):
        self.node = node
        self.ports = {}

    def add(self, name: str, port_type: type = None, default=None, value=None):
        """Add a new port to the collection with optional type, default, and value."""
        self.ports[name] = Port(name, self.node, port_type, default, value)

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
        """Iterate over port names."""
        return iter(self.ports)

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
        self.expanded = False  # Indicates whether the node is expanded in the UI
        self.inputs = PortCollection(self)
        self.outputs = PortCollection(self)

    def add_input(self, name: str, port_type: type = None, default=None, value=None):
        """Add an input port to the node with optional type, default, and value."""
        if name in self.inputs.ports:
            raise ValueError(f"Input port '{name}' already exists in node '{self.label}'")
        # Keep the original port_type (may be a string). Type resolution is performed lazily during value checks.
        self.inputs.add(name, port_type, default, value)

    def add_output(self, name: str, port_type: type = None, default=None, value=None):
        """Add an output port to the node with optional type, default, and value."""
        if name in self.outputs.ports:
            raise ValueError(f"Output port '{name}' already exists in node '{self.label}'")
        # Keep the original port_type (may be a string). Type resolution is performed lazily during value checks.
        self.outputs.add(name, port_type, default, value)

    def execute(self):
        """Execute the node's logic. Must be implemented by concrete node subclasses."""
        raise NotImplementedError("Subclasses must implement execute()")

    def run(self):
        self.execute()
        outputs = list(self.outputs.values())
        return outputs[0].value if len(outputs) == 1 else tuple(p.value for p in outputs)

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

class GroupNode(Node):

    """Special node representing a grouped subgraph with parent propagation.

    Automatically sets parent reference for all contained nodes during initialization
    and restores grandparent reference during ungroup operations.
    """

    def __init__(self, label: str, subgraph: 'Graph', parent=None):
        super().__init__(label, parent)
        self.subgraph = subgraph
        for node in subgraph.nodes.values():
            # Store a direct reference to the parent GroupNode for proper hierarchy handling.
            node.parent = self  # Propagate parent reference to children


import inspect
import ast
import textwrap

class FunctionNode(Node):
    """Node that wraps Python functions with hierarchical awareness.

    Maintains parent reference through execution pipeline.
    """

    def __init__(self, func, output_labels=None, name=None, parent=None):
        super().__init__(name or func.__name__, parent)
        self.func = func
        self._setup_ports(output_labels)

    def _setup_ports(self, output_labels):
        """Configure input and output ports based on function signature and return statement."""
        # Setup input ports from function parameters
        sig = inspect.signature(self.func)
        for name, param in sig.parameters.items():
            port_type = param.annotation if param.annotation != inspect.Parameter.empty else None
            has_default = param.default != inspect.Parameter.empty
            if has_default:
                default = param.default
                self.add_input(name, port_type=port_type, default=default)
                port = self.inputs[name]
                port._value = default
                port.ready = True
            else:
                # No default value; use NotData sentinel and mark not ready
                self.add_input(name, port_type=port_type)
                port = self.inputs[name]
                port._value = NotData
                port.ready = False

        # Setup output ports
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
            # Source unavailable (e.g., dynamically created functions)
            return None

    def execute(self):
        """Execute the wrapped function and set output values."""
        # Gather input values
        inputs = {}
        for name, port in self.inputs.ports.items():
            if not port.ready and port.default is None:
                raise ValueError(f"Input '{name}' is not ready and has no default")
            inputs[name] = port.value if port.ready else port.default

        # Execute function
        result = self.func(**inputs)

        # Set output values
        output_ports = list(self.outputs.ports.values())
        if len(output_ports) == 1:
            output_ports[0].set_value(result)
        else:
            if not isinstance(result, tuple) or len(result) != len(output_ports):
                raise ValueError(f"Function returned {type(result)}, expected tuple of length {len(output_ports)}")
            for port, value in zip(output_ports, result):
                port.set_value(value)


def as_node_function(output_label=None):
    """Decorator that converts a function into a node definition.

    This decorator analyzes the function's signature and return statement to automatically
    configure input and output ports for the node.

    Args:
        output_label: Optional name(s) for output port(s). Required when:
                      - The return statement contains expressions (e.g., `return a + b`)
                      - Working with dynamically created functions (e.g., via `exec`)
                      - For multi-output functions where explicit naming is preferred

    Returns:
        A FunctionNode subclass that can be instantiated to create executable graph nodes.

    Example:
        # Basic usage with inferred output name from variable
        @as_node_function
        def square(x: float) -> float:
            result = x * x
            return result  # Creates output port named 'result'

        # Multi-output with automatic naming from return variables
        @as_node_function
        def calculate(a: int, b: int):
            sum_val = a + b
            prod = a * b
            return sum_val, prod  # Creates outputs 'sum_val' and 'prod'

        # Multi-output with explicit labels (required for expression returns)
        @as_node_function(output_label=["sum", "product"])
        def calc(a, b):
            return a + b, a * b  # Expressions require explicit labels

        # Dynamic function requires explicit output labels
        func_str = "def dynamic(x): return x**2, x**3"
        namespace = {}
        exec(func_str, namespace)
        DynamicNode = as_node_function(output_label=["square", "cube"])(namespace['dynamic'])
    """
    def actual_decorator(func):
        # Infer output labels if not provided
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
                pass  # Source unavailable (e.g., dynamic functions)

        final_output = inferred_output if inferred_output is not None else output_label

        if final_output is None:
            raise ValueError("Could not infer output labels - must specify output_label")

        class FunctionNodeClass(FunctionNode):
            def __init__(self, *pos_args, label=None, **kwargs):
                """
                * `*pos_args` – positional arguments that map to the function's
                  input parameters in declaration order.
                * `label` – optional node label. Use this to set a custom label for the node.
                * `**kwargs` – keyword arguments for the node's input ports.
                """

                # Initialise the node (creates ports). The node label defaults to the
                # function name unless a custom ``label`` is provided.
                # Determine effective label: if a ``label`` is given use it,
                # otherwise fall back to a ``name=`` keyword (for backward compatibility)
                # when the node does NOT have an input port called ``name``.
                effective_label = label
                if effective_label is None and "name" in kwargs:
                    # Defer check until after ports are created.
                    pass

                super().__init__(func, output_labels=final_output, name=effective_label)

                # Store the full source code of the original function, including its @as_node_function decorator
                try:
                    self._source = inspect.getsource(func)
                except (OSError, TypeError):
                    self._source = None
                # Store the module path for serialization.
                # For dynamically created functions (e.g., via exec), __module__ may be None.
                # In that case, store only the function name; reconstruction will rely on the function name.
                if func.__module__:
                    self._module_path = f"{func.__module__}.{func.__name__}"
                else:
                    self._module_path = func.__name__

                # After initialization, if the label is still not set and a ``name`` kwarg
                # was supplied (and there is no input port named ``name``), use it as the node label.
                if label is None and "name" in kwargs and "name" not in self.inputs:
                    self.label = kwargs.pop("name")

                # -----------------------------------------------------------------
                # 1️⃣  Positional‑argument handling
                # -----------------------------------------------------------------
                sig = inspect.signature(func)
                # Only consider parameters that can be supplied positionally.
                param_names = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]

                for arg_val, param_name in zip(pos_args, param_names):
                    if param_name in self.inputs:
                        # Assign the positional argument to the corresponding input port.
                        self.inputs[param_name].value = arg_val  # triggers type‑check & ready flag

                # -----------------------------------------------------------------
                # 2️⃣  Keyword‑argument handling for the *node label*
                # -----------------------------------------------------------------
                # No special handling needed – ``label`` is already used for the node label.
                # Any keyword argument that matches an input port name is assigned below.

                # -----------------------------------------------------------------
                # 3️⃣  Remaining keyword arguments map to input ports
                # -----------------------------------------------------------------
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
                # Determine if the dataclass field has a default value
                has_default = field.default is not MISSING
                default = field.default if has_default else None
                # Handle default_factory if present
                if getattr(field, 'default_factory', MISSING) is not MISSING:  # type: ignore
                    default = field.default_factory()
                    has_default = True
                self.add_input(field.name, port_type=port_type, default=default)
                # Set ready flag for inputs that have a default value (mirrors FunctionNode behavior)
                if has_default:
                    self.inputs[field.name]._value = default
                    self.inputs[field.name].ready = True
                else:
                    self.inputs[field.name]._value = NotData
                    self.inputs[field.name].ready = False

            self.add_output('output', port_type=cls)
            # Store source code and module path for the dataclass, mirroring FunctionNode behavior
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
                    raise ValueError(f'Input port "{key}" does not exist on node "{self.label}"')

        def execute(self):
            inputs = {}
            for field in fields(cls):
                port = self.inputs[field.name]
                inputs[field.name] = port.value if port.ready else port.default

            instance = cls(**inputs)
            self.outputs['output'].set_value(instance)

    DataclassNode.__name__ = cls.__name__
    DataclassNode.__doc__ = cls.__doc__
    DataclassNode.node_type = "inp_dataclass_node"
    return DataclassNode


# dummy, needs to be implemented
def as_macro_node(x):
    return x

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
        def __init__(self, *pos_args, label=None, **kwargs):
            super().__init__(label or cls.__name__)

            # Single input port that receives the dataclass instance.
            self.add_input('input', port_type=cls)

            # Output ports for each field.
            for field in fields(cls):
                port_type = field.type if field.type is not MISSING else None
                self.add_output(field.name, port_type=port_type)

            # Store source code and module path for serialization,
            # mirroring the behaviour of ``as_inp_dataclass_node``.
            try:
                self._source = inspect.getsource(cls)
            except Exception:
                self._source = None
            if hasattr(cls, '__module__'):
                self._module_path = f"{cls.__module__}.{cls.__name__}"
            else:
                self._module_path = cls.__name__

            # Handle optional positional / keyword arguments for the input.
            # ``pos_args`` – treat the first positional argument as the dataclass instance.
            if pos_args:
                self.inputs['input'].value = pos_args[0]

            # ``kwargs`` – allow an explicit ``input=`` keyword.
            if 'input' in kwargs:
                self.inputs['input'].value = kwargs.pop('input')

            # Any remaining kwargs are unexpected.
            if kwargs:
                unexpected = ', '.join(kwargs.keys())
                raise ValueError(f'Unexpected keyword arguments for node \"{self.label}\": {unexpected}')

        def execute(self):
            # Ensure the input is ready.
            inp_port = self.inputs['input']
            if not inp_port.ready:
                raise ValueError(f'Input port \"input\" is not ready on node \"{self.label}\"')

            instance = inp_port.value
            if not isinstance(instance, cls):
                raise TypeError(f'Expected instance of {cls.__name__}, got {type(instance)}')

            # Set each output port to the corresponding field value.
            for field in fields(cls):
                value = getattr(instance, field.name)
                self.outputs[field.name].set_value(value)

    DataclassOutNode.__name__ = cls.__name__
    DataclassOutNode.__doc__ = cls.__doc__
    DataclassOutNode.node_type = "out_dataclass_node"
    return DataclassOutNode
