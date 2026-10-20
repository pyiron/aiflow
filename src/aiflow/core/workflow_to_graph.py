"""
workflow_to_graph.py
--------------------
Convert Python workflow code back into a Graph by executing it.

Standard and scientific library imports are NOT injected — node functions
must import what they need inside the function body.
"""

import ast
import importlib
import inspect
import sys
import textwrap
import types


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _strip_run_calls(code: str) -> str:
    """
    Comment out bare ``<name>.run()`` expression statements so the
    workflow is not executed during exec() — the caller runs it.

    Preserves line numbers by replacing with a comment rather than
    deleting lines.
    """
    import re

    lines = code.splitlines()
    result = []
    # Pattern: optional whitespace, identifier, .run(), optional whitespace
    run_pattern = re.compile(r"^(\s*)(\w+)\.run\(\s*\)\s*$")
    for line in lines:
        if run_pattern.match(line):
            indent = len(line) - len(line.lstrip())
            result.append(line[:indent] + "# [stripped] " + line[indent:])
        else:
            result.append(line)
    return "\n".join(result)


def _imports_future_annotations(code: str) -> bool:
    """Whether *code* already has ``from __future__ import annotations``.

    A file that cannot be parsed is reported as not having it, so the caller
    goes on to ``compile`` and raises the real syntax error rather than one
    about the future import.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


def workflow_code_to_graph(
    code: str,
    force_module_reload: bool | None = None,
) -> "Graph":
    from aiflow.core.graph import Graph

    # Strip bare .run() calls — we run the graph ourselves if needed
    clean_code = _strip_run_calls(code)

    # Ask for PEP 563 lazy annotations so that type hints in locally-defined
    # @as_function_node functions (e.g. `structure: Atoms`) are not evaluated
    # eagerly at exec time.  The same approach is used by _recreate_node_from_source.
    #
    # Code that already asks for them is left as it is: prepending a second
    # `from __future__` line demotes whatever came first — a module docstring,
    # typically — to an ordinary statement, and the file's own future import is
    # then no longer at the top, which is a SyntaxError.
    clean_code = textwrap.dedent(clean_code)
    exec_code = (
        clean_code
        if _imports_future_annotations(clean_code)
        else "from __future__ import annotations\n" + clean_code
    )

    try:
        compile(exec_code, "<workflow>", "exec")
    except SyntaxError:
        raise

    namespace = _build_namespace(force_module_reload, workflow_source=clean_code)

    try:
        exec(exec_code, namespace)  # noqa: S102
    except Exception as exc:
        raise Exception(
            f"Workflow code raised an error during execution: {exc}"
        ) from exc

    graph = _extract_graph(namespace)
    if graph is not None:
        import ast as _ast
        _doc = _ast.get_docstring(_ast.parse(clean_code))
        if _doc:
            graph.description = _doc
        return graph

    raise ValueError(
        "The code executed successfully but no Workflow or Graph object "
        "was found in the resulting namespace.\n\n"
        "Make sure the code assigns a Workflow or Graph to a variable "
        "named 'wf', 'graph', 'workflow', or 'g'."
    )


def workflow_code_to_graph_and_run(
    code: str,
    force_module_reload: bool | None = None,
) -> "tuple[Graph, object, str]":
    """
    Execute *code*, extract the Graph, run it once, return
    (graph, run_result, stdout_output).
    """
    import io
    import contextlib
    from aiflow.core.graph import Graph

    # Strip bare .run() calls so the workflow is not executed during exec
    clean_code = _strip_run_calls(code)

    try:
        compile(textwrap.dedent(clean_code), "<workflow>", "exec")
    except SyntaxError:
        raise

    namespace = _build_namespace(force_module_reload, workflow_source=clean_code)

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(textwrap.dedent(clean_code), namespace)  # noqa: S102
    except Exception as exc:
        raise Exception(
            f"Workflow code raised an error during execution: {exc}"
        ) from exc

    graph = _extract_graph(namespace)
    if graph is None:
        raise ValueError("No Workflow or Graph found after execution.")

    # Run once and capture stdout
    run_result = None
    try:
        with contextlib.redirect_stdout(buf):
            run_result = graph.run()
    except Exception as exc:
        raise Exception(f"Graph execution failed: {exc}") from exc

    stdout_output = buf.getvalue()
    return graph, run_result, stdout_output


# ---------------------------------------------------------------------------
# Namespace preparation
# ---------------------------------------------------------------------------


def _build_namespace(
    force_module_reload: bool | None,
    workflow_source: str = "",
) -> dict:
    """Build exec namespace with source-aware exec-safe as_function_node."""

    exec_safe_anf = _make_exec_safe_as_function_node(workflow_source)

    _builtins_dict: dict = (
        dict(__builtins__) if isinstance(__builtins__, dict) else vars(__builtins__)
    )
    _real_import = _builtins_dict.get("__import__", __import__)

    def _patched_import(name, globals=None, locals=None, fromlist=(), level=0):
        legacy = level == 0 and (name == "core" or name.startswith("core."))
        if legacy:
            # Workflows saved before the move to aiflow say ``from core import``.
            # legacy core shim: drop once old workflow files are migrated.
            name = "aiflow." + name
        module = _real_import(name, globals, locals, fromlist, level)
        if legacy and not fromlist:
            module = module.core  # ``import core.x`` binds the name ``core``
        if name == "aiflow.core" and fromlist and "as_function_node" in fromlist:
            return _ModuleProxy(module, {"as_function_node": exec_safe_anf})
        if name == "aiflow.core" and not fromlist:
            core_proxy = _ModuleProxy(
                module if legacy else module.core,
                {"as_function_node": exec_safe_anf},
            )
            if legacy:
                return core_proxy
            # ``import aiflow.core`` binds the top-level package ``aiflow``.
            return _ModuleProxy(module, {"core": core_proxy})
        return module

    ns: dict = {
        "__builtins__": {
            **_builtins_dict,
            "__import__": _patched_import,
        },
        "as_function_node": exec_safe_anf,
    }

    def _safe_from_import(module_name: str, *names: str) -> None:
        try:
            if force_module_reload and module_name in sys.modules:
                mod = importlib.reload(sys.modules[module_name])
            else:
                mod = importlib.import_module(module_name)
            for name in names:
                if name == "as_function_node":
                    continue  # never overwrite exec-safe version
                obj = getattr(mod, name, None)
                if obj is not None:
                    ns[name] = obj
        except ImportError:
            pass

    def _safe_import(module_name: str, alias: str | None = None) -> None:
        key = alias or module_name.split(".")[-1]
        try:
            if force_module_reload and module_name in sys.modules:
                mod = importlib.reload(sys.modules[module_name])
            else:
                mod = importlib.import_module(module_name)
            ns[key] = mod
        except ImportError:
            pass

    _safe_from_import(
        "aiflow.core",
        "Graph",
        "Node",
        "Edge",
        "GroupNode",
        "Workflow",
        "as_inp_dataclass_node",
        "as_out_dataclass_node",
        "as_macro_node",
        "get_node_from_path",
    )

    try:
        from aiflow.core.graph_to_workflow import as_workflow

        ns["as_workflow"] = as_workflow
    except ImportError:
        ns["as_workflow"] = lambda fn: fn

    _safe_from_import("aiflow.core.groups", "group_node")
    _safe_import("aiflow.core.groups")

    return ns


# ---------------------------------------------------------------------------
# Module proxy — lets __import__ intercept return a patched module
# ---------------------------------------------------------------------------


class _ModuleProxy:
    """
    Thin wrapper around a real module that overrides specific attributes.

    Used so that ``from aiflow.core import as_function_node`` returns the
    exec-safe version without modifying the real ``aiflow.core`` module.
    """

    def __init__(self, real_module: types.ModuleType, overrides: dict):
        # Store directly in __dict__ to avoid triggering __setattr__
        object.__setattr__(self, "_real", real_module)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = object.__getattribute__(self, "_overrides")
        if name in overrides:
            return overrides[name]
        return getattr(object.__getattribute__(self, "_real"), name)

    def __setattr__(self, name: str, value):
        setattr(object.__getattribute__(self, "_real"), name, value)

    # Make ``from module import name`` work — Python calls __import__ then
    # reads the attribute; __getattr__ above handles this correctly.


# ---------------------------------------------------------------------------
# Exec-safe @as_function_node
# ---------------------------------------------------------------------------


def _reconstruct_exec_function_node(
    source: str, qualname: str, label: str, kwargs: dict
):
    """Rebuild a node whose class was defined by exec'ing a workflow file.

    Such a class cannot be reached by import — it exists only in the namespace
    the workflow ran in — so the node is rebuilt from the definition the
    decorator captured, the same way one restored from the database is.
    """
    from aiflow.core.node import create_node_from_source

    node, why = create_node_from_source(source or "", qualname)
    if node is None:
        raise RuntimeError(
            f"Could not rebuild '{qualname}' from its own definition: {why}. "
            "A node written inside a workflow file has to stand on its own — "
            "check that it does not reach for anything declared beside it."
        )
    node.label = label
    for key, value in kwargs.items():
        if key in node.inputs:
            node.inputs[key].value = value
    return node


def _make_exec_safe_as_function_node(workflow_source: str = ""):
    """
    Return a version of @as_function_node that infers output labels by
    parsing the original workflow source string rather than calling
    inspect.getsource (which always fails for exec'd functions).
    """
    from aiflow.core.node import FunctionNode, NotData, Port, _differs_from_default
    from aiflow.core.node import Node as _Node

    # Parse the full workflow source once and build maps:
    # function_name -> inferred output labels
    # function_name -> raw source text (including decorators)
    _label_cache: dict[str, list[str]] = {}
    _source_cache: dict[str, str] = {}
    if workflow_source:
        try:
            _src_lines = workflow_source.splitlines()
            tree = ast.parse(workflow_source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    labels = _infer_labels_from_funcdef(node)
                    if labels:
                        _label_cache[node.name] = labels
                    # Extract the full source text including any decorators.
                    start = node.lineno - 1  # 0-indexed
                    if node.decorator_list:
                        start = node.decorator_list[0].lineno - 1
                    end = node.end_lineno   # 1-indexed, inclusive
                    raw = "\n".join(_src_lines[start:end])
                    _source_cache[node.name] = textwrap.dedent(raw)
        except SyntaxError:
            pass

    def as_function_node_exec_safe(output_label=None):

        def actual_decorator(func):
            final_output: list[str]

            if output_label is not None:
                final_output = (
                    [output_label]
                    if isinstance(output_label, str)
                    else list(output_label)
                )
            else:
                # 1. Try the pre-parsed cache from the workflow source
                inferred = _label_cache.get(func.__name__)

                # 2. Try inspect.getsource (works for file-based functions)
                if inferred is None:
                    try:
                        source = textwrap.dedent(inspect.getsource(func))
                        inferred = _infer_labels_from_source(source)
                    except (OSError, TypeError, SyntaxError):
                        pass

                # 3. Last resort: derive from function name
                if inferred is None:
                    inferred = [f"{func.__name__}_output"]

                final_output = inferred

            # Capture source at decoration time (linecache still has it).
            # For exec'd code inspect.getsource always fails; fall back to
            # the source text extracted from the workflow source string above.
            _captured_source: str | None = None
            try:
                _captured_source = textwrap.dedent(inspect.getsource(func))
            except (OSError, TypeError):
                pass
            if _captured_source is None:
                _captured_source = _source_cache.get(func.__name__)

            # Build FunctionNode subclass
            class ExecFunctionNodeClass(FunctionNode):
                def __init__(
                    self,
                    *pos_args,
                    label: str | None = None,
                    **kwargs,
                ):
                    super().__init__(
                        func,
                        output_labels=final_output,
                        name=label or func.__name__,
                    )
                    self._source = _captured_source
                    # Always produce a dotted path so node_to_jsongroup can
                    # split on "." and mark the node as __main__ for source
                    # storage.  exec()'d functions have __module__=None;
                    # notebook-defined functions have __module__="__main__".
                    _mod = func.__module__ or "__main__"
                    self._module_path = f"{_mod}.{func.__name__}"

                    param_names = list(inspect.signature(func).parameters.keys())
                    for arg_val, param_name in zip(pos_args, param_names):
                        if param_name in self.inputs:
                            self.inputs[param_name].value = arg_val

                    for key, val in kwargs.items():
                        if key in self.inputs:
                            port = self.inputs[key]
                            if isinstance(val, (Port, _Node)):
                                port._value = val
                                port.ready = True
                            else:
                                port.value = val
                        else:
                            raise ValueError(
                                f'Input port "{key}" does not exist on '
                                f'"{self.label}"'
                            )

                def __reduce__(self):
                    # Without this, copy and pickle fall back to
                    # ``cls.__new__`` plus ``Node.__setstate__``, which can put
                    # port *values* back but cannot rebuild the port
                    # *structure* this ``__init__`` creates.  The copy then
                    # comes back with no ports at all, and the first thing to
                    # notice is ``GroupNode.copy`` refusing to build a group
                    # out of it — which is how a workflow that runs perfectly
                    # well fails the moment a group of it is passed to another
                    # node.  ``as_function_node`` carries its own ``__reduce__``
                    # for the same reason; this one cannot name the class,
                    # which no import can reach, so it carries the definition.
                    kwargs = {
                        name: port._value
                        for name, port in self.inputs.ports.items()
                        if port._value is not NotData
                        and not isinstance(port._value, (Port, _Node))
                        and _differs_from_default(port._value, port.default)
                    }
                    return (
                        _reconstruct_exec_function_node,
                        (_captured_source, func.__name__, self.label, kwargs),
                    )

            ExecFunctionNodeClass.__name__ = func.__name__
            ExecFunctionNodeClass.__qualname__ = func.__qualname__
            ExecFunctionNodeClass.__doc__ = func.__doc__
            ExecFunctionNodeClass.node_type = "function_node"
            return ExecFunctionNodeClass

        if callable(output_label):
            fn, output_label = output_label, None
            return actual_decorator(fn)

        return actual_decorator

    return as_function_node_exec_safe


def _infer_labels_from_funcdef(
    funcdef: "ast.FunctionDef | ast.AsyncFunctionDef",
) -> list[str] | None:
    """
    Infer output port labels from an already-parsed FunctionDef AST node.
    """
    for node in ast.walk(funcdef):
        if isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Tuple):
                labels = []
                for i, elt in enumerate(node.value.elts):
                    labels.append(
                        elt.id if isinstance(elt, ast.Name) else f"output_{i}"
                    )
                return labels if labels else None
            if isinstance(node.value, ast.Name):
                return [node.value.id]
            # Computed expression — return None so caller can decide
            return None
    return None


def _infer_labels_from_source(source: str) -> list[str] | None:
    """
    Infer output port labels by parsing a source string.
    """
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Return) and node.value is not None:
                if isinstance(node.value, ast.Tuple):
                    labels = []
                    for i, elt in enumerate(node.value.elts):
                        labels.append(
                            elt.id if isinstance(elt, ast.Name) else f"output_{i}"
                        )
                    return labels if labels else None
                if isinstance(node.value, ast.Name):
                    return [node.value.id]
                return None
    except (SyntaxError, TypeError):
        pass
    return None


# ---------------------------------------------------------------------------
# Graph extraction
# ---------------------------------------------------------------------------


def _extract_graph(namespace: dict) -> "Graph | None":
    """Search namespace for a Graph or Workflow and return the Graph."""
    from aiflow.core.graph import Graph

    for name in ("wf", "graph", "workflow", "g"):
        obj = namespace.get(name)
        if obj is None:
            continue
        result = _obj_to_graph(obj, Graph)
        if result is not None:
            return result

    for obj in namespace.values():
        if not callable(obj):
            continue
        if not getattr(obj, "_is_workflow", False):
            continue
        try:
            result = _obj_to_graph(obj(), Graph)
            if result is not None:
                if not result.label:
                    result.label = getattr(obj, "__name__", "workflow")
                return result
        except Exception:
            continue

    for name, obj in namespace.items():
        if name.startswith("_"):
            continue
        result = _obj_to_graph(obj, Graph)
        if result is not None:
            return result

    return None


def _obj_to_graph(obj: object, Graph: type) -> "Graph | None":
    """Extract a Graph from obj, handling Workflow wrappers."""
    if isinstance(obj, Graph):
        return obj

    inner = getattr(obj, "_graph", None)
    if isinstance(inner, Graph):
        return inner

    graph_attr = getattr(obj, "graph", None)
    if graph_attr is not None:
        if isinstance(graph_attr, Graph):
            return graph_attr
        if callable(graph_attr):
            try:
                result = graph_attr()
                if isinstance(result, Graph):
                    return result
            except Exception:
                pass

    return None


def workflow_code_to_graph_and_run(
    code: str,
    force_module_reload: bool | None = None,
) -> tuple["Graph", object, str]:
    """
    Execute code, extract the Graph, run it, and return
    (graph, run_result, stdout_output).
    """
    import io
    import contextlib

    from aiflow.core.graph import Graph

    try:
        compile(textwrap.dedent(code), "<workflow>", "exec")
    except SyntaxError:
        raise

    namespace = _build_namespace(force_module_reload, workflow_source=code)

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(textwrap.dedent(code), namespace)  # noqa: S102
    except Exception as exc:
        raise Exception(
            f"Workflow code raised an error during execution: {exc}"
        ) from exc

    stdout_output = buf.getvalue()

    graph = _extract_graph(namespace)
    if graph is None:
        raise ValueError("No Workflow or Graph found after execution.")

    # Run the graph and capture output
    run_result = None
    try:
        with contextlib.redirect_stdout(buf):
            run_result = graph.run()
    except Exception as exc:
        raise Exception(f"Graph execution failed: {exc}") from exc

    stdout_output = buf.getvalue()
    return graph, run_result, stdout_output
