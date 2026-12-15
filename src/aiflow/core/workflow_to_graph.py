"""
workflow_to_graph.py
--------------------
Convert Python workflow code back into a Graph by running it as a module.
"""

import ast
import importlib
import os
import re
import sys
import textwrap
from typing import TYPE_CHECKING

from aiflow.core.node import Node, reload_requested, run_as_module
from aiflow.core.paths import expand_user_path

if TYPE_CHECKING:
    from aiflow.core.graph import Graph


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _strip_run_calls(code: str) -> str:
    """
    Neutralise bare ``<name>.run()`` expression statements so the
    workflow is not executed while its code runs — the caller runs it.

    Preserves line numbers by replacing the call with ``pass`` and a comment
    rather than deleting the line: ``pass`` keeps a block that held nothing
    else, such as ``if __name__ == "__main__":``, valid Python.
    """
    lines = code.splitlines()
    result = []
    # Pattern: optional whitespace, identifier, .run(), optional whitespace
    run_pattern = re.compile(r"^(\s*)(\w+)\.run\(\s*\)\s*$")
    for line in lines:
        if run_pattern.match(line):
            indent = len(line) - len(line.lstrip())
            result.append(line[:indent] + "pass  # [stripped] " + line[indent:])
        else:
            result.append(line)
    return "\n".join(result)


def workflow_code_to_graph(
    code: str | os.PathLike,
    *,
    force_module_reload: bool | None = None,
) -> "Graph":
    """Run workflow *code* (or the file at a path) as a fresh module and return
    its one module-level ``Workflow`` or ``Graph``.

    The code runs with the real aiflow API, so a node it defines is the same
    kind of node as an imported one; its module path is ``__main__.<Name>``.
    Bare ``<name>.run()`` calls and ``if __name__ == "__main__":`` blocks don't
    run.  The module docstring becomes the graph's description.

    *force_module_reload* reloads the node modules the code imports, and is the
    returned graph's setting; ``None`` defers to ``PYIRONFLOW_RELOAD_MODULES``.

    Raises ``ValueError`` when the code has no module-level graph, or several.
    """
    if isinstance(code, os.PathLike):
        code = expand_user_path(code).read_text(encoding="utf-8")
    code = textwrap.dedent(_strip_run_calls(code))
    tree = ast.parse(code, "<workflow>")
    # A syntax error is raised as itself; some only the compiler finds.
    compile(tree, "<workflow>", "exec", dont_inherit=True)

    try:
        if reload_requested(force_module_reload):
            _reload_node_modules(tree)
        namespace = run_as_module(code)
    except Exception as exc:
        raise Exception(
            f"Workflow code raised an error during execution: {exc}"
        ) from exc

    graph = _the_graph(namespace)
    graph.force_module_reload = force_module_reload
    docstring = ast.get_docstring(tree)
    if docstring:
        graph.description = docstring
    return graph


def workflow_code_to_graph_and_run(
    code: str | os.PathLike,
    *,
    force_module_reload: bool | None = None,
) -> "tuple[Graph, object, str]":
    """
    Load *code* with :func:`workflow_code_to_graph`, run the graph once, return
    (graph, run_result, stdout_output).  *run_result* is what ``Graph.run()``
    returns: ``{label: {port: value}}`` for every node.
    """
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        graph = workflow_code_to_graph(code, force_module_reload=force_module_reload)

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
# Graph extraction
# ---------------------------------------------------------------------------


def _the_graph(namespace: dict) -> "Graph":
    """The one graph *namespace* holds; a graph with two names counts once, and
    so does a ``Workflow`` beside its own graph."""
    from aiflow.core.graph import Graph
    from aiflow.core.workflow import Workflow

    found = {
        name: value
        for name, value in namespace.items()
        if isinstance(value, Workflow | Graph)
    }
    graphs = {
        id(graph): graph
        for value in found.values()
        for graph in [value.graph if isinstance(value, Workflow) else value]
    }
    if len(graphs) == 1:
        return next(iter(graphs.values()))
    names = ", ".join(
        f"{name} ({type(value).__name__})" for name, value in found.items()
    )
    raise ValueError(
        "Workflow code must define exactly one Workflow or Graph at module level, "
        f"as in wf = Workflow('name'); found {names or 'none'}."
    )


# ---------------------------------------------------------------------------
# Reloading
# ---------------------------------------------------------------------------


def _reload_node_modules(tree: ast.Module) -> None:
    """Reload the already imported node modules that *tree* imports: those that
    define the nodes found in each imported module first, then that module.

    Other libraries are left alone (numpy can't be reloaded), and so is aiflow:
    the running engine compares against the classes it has.
    """
    imported = []
    for statement in ast.walk(tree):
        if isinstance(statement, ast.Import):
            imported += [alias.name for alias in statement.names]
        elif isinstance(statement, ast.ImportFrom) and statement.module:
            imported.append(statement.module)
            imported += [f"{statement.module}.{a.name}" for a in statement.names]

    visited = set()

    def reload(name: str) -> None:
        if name in visited or name.partition(".")[0] in ("aiflow", "__main__"):
            return
        visited.add(name)
        definers = _node_definers(name)
        for definer in sorted(definers):
            reload(definer)
        if definers and name in sys.modules:
            importlib.reload(sys.modules[name])

    for name in imported:
        reload(name)


def _node_definers(module_name: str) -> set[str]:
    """The modules that define the nodes found in the module *module_name*."""
    from aiflow.core.groups import WorkflowGroupFactory

    return {
        value.__module__
        for value in vars(sys.modules.get(module_name) or object).values()
        if isinstance(value, WorkflowGroupFactory)
        or (isinstance(value, type) and issubclass(value, Node))
    }
