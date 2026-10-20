"""
Backend API for PyironFlow

This module provides clean API functions for GUI operations, separating
business logic from UI code. These functions are pure Python with no
dependencies on ipywidgets or other UI frameworks.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import warnings
import importlib
from typing import Dict, List, Optional, Union, Any
from datetime import datetime

from aiflow.core import Graph, Workflow, Edge, Node, get_node_from_path


def get_file_tree(
    root_path: str | pathlib.Path,
    extensions: Optional[List[str]] = None,
    max_depth: Optional[int] = None,
    include_files: bool = True,
    include_directories: bool = True,
) -> List[Dict[str, Any]]:
    """
    Build a tree structure of files and directories.

    Parameters
    ----------
    root_path : str or pathlib.Path
        Root directory to scan
    extensions : list of str, optional
        File extensions to filter (e.g., [".py", ".json"]). If None, all files included.
    max_depth : int, optional
        Maximum recursion depth. If None, no limit.
    include_files : bool
        Whether to include files in the tree
    include_directories : bool
        Whether to include directories in the tree

    Returns
    -------
    list of dict
        Tree structure where each item is a dict with:
        - name: file/directory name
        - path: full path
        - type: "file" or "directory"
        - extension: file extension (for files)
        - children: list of child items (for directories)
    """
    root_path = pathlib.Path(root_path)
    if not root_path.exists():
        return []

    def _build_tree(path: pathlib.Path, depth: int) -> List[Dict[str, Any]]:
        result = []

        if include_directories:
            for dir_path in sorted(path.iterdir()):
                if dir_path.is_dir():
                    # Skip hidden directories and common cache directories
                    if dir_path.name.startswith(".") or dir_path.name in [
                        "__pycache__",
                        "node_modules",
                    ]:
                        continue

                    item = {
                        "name": dir_path.name,
                        "path": str(dir_path),
                        "type": "directory",
                        "children": [],
                    }

                    if max_depth is None or depth < max_depth:
                        item["children"] = _build_tree(dir_path, depth + 1)

                    result.append(item)

        if include_files:
            for file_path in sorted(path.iterdir()):
                if file_path.is_file():
                    # Skip hidden files and files starting with "_"
                    if file_path.name.startswith(".") or file_path.stem.startswith("_"):
                        continue

                    # Filter by extension if provided
                    if extensions is not None:
                        if file_path.suffix not in extensions:
                            continue

                    item = {
                        "name": file_path.stem,
                        "path": str(file_path),
                        "type": "file",
                        "extension": file_path.suffix,
                    }
                    result.append(item)

        return result

    try:
        return _build_tree(root_path, 0)
    except PermissionError:
        return []


def list_workflows(workflow_path: str | pathlib.Path) -> List[Dict[str, Any]]:
    """
    List all workflow files in the workflow directory.

    Parameters
    ----------
    workflow_path : str or pathlib.Path
        Path to workflow directory

    Returns
    -------
    list of dict
        List of workflow files with metadata
    """
    workflow_path = pathlib.Path(workflow_path)
    if not workflow_path.exists():
        return []

    import re

    def _label_from_code(code: str, fallback: str) -> str:
        m = re.search(r'wf\s*=\s*Workflow\(["\']([^"\']+)["\']\)', code)
        return m.group(1) if m else fallback

    workflows = []
    # .py files first (default format), then legacy .json files
    all_files = sorted(workflow_path.glob("*.py")) + sorted(
        workflow_path.glob("*.json")
    )
    for file_path in all_files:
        try:
            if file_path.suffix == ".py":
                label = _label_from_code(
                    file_path.read_text(encoding="utf-8"), file_path.stem
                )
            else:
                with open(file_path, "r") as f:
                    data = json.load(f)
                label = data.get("label", file_path.stem)
        except Exception:
            label = file_path.stem

        workflows.append(
            {
                "name": file_path.name,
                "path": str(file_path),
                "label": label,
                "modified": datetime.fromtimestamp(
                    file_path.stat().st_mtime
                ).isoformat(),
            }
        )

    return workflows


def load_workflow(
    workflow_path: str | pathlib.Path, force_module_reload: Optional[bool] = None
) -> Graph:
    """
    Load a workflow from a ``.py`` or ``.json`` file.

    The format is inferred from the file extension.

    Parameters
    ----------
    workflow_path : str or pathlib.Path
        Path to the workflow file (``.py`` or ``.json``).
    force_module_reload : bool, optional
        Whether to force reload modules when loading.

    Returns
    -------
    Graph
        Loaded workflow graph.
    """
    workflow_path = pathlib.Path(workflow_path)
    if workflow_path.suffix == ".py":
        return Graph.load_from_code(
            workflow_path, force_module_reload=force_module_reload
        )
    return Graph.load(str(workflow_path), force_module_reload=force_module_reload)


def save_workflow(
    graph: Graph,
    workflow_path: str | pathlib.Path,
    format: str = "code",
) -> str:
    """
    Save a workflow to a file.

    Parameters
    ----------
    graph : Graph
        Workflow graph to save.
    workflow_path : str or pathlib.Path
        Target path. When a directory is given the filename is derived from
        ``graph.label`` with the appropriate extension.
    format : {"code", "json"}
        "code" (default) saves a human-readable ``.py`` source file.
        "json" saves the full graph state as a ``.json`` file.

    Returns
    -------
    str
        Path where the workflow was saved.
    """
    workflow_path = pathlib.Path(workflow_path)
    workflow_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "code":
        if workflow_path.is_dir() or not workflow_path.suffix:
            workflow_path = workflow_path / f"{graph.label}.py"
        elif workflow_path.suffix != ".py":
            workflow_path = workflow_path.with_suffix(".py")
        graph.save_as_code(workflow_path)
    else:
        if workflow_path.is_dir() or not workflow_path.suffix:
            workflow_path = workflow_path / f"{graph.label}.json"
        elif workflow_path.suffix != ".json":
            workflow_path = workflow_path.with_suffix(".json")
        graph.save(str(workflow_path))

    return str(workflow_path)


def delete_workflow(workflow_path: str | pathlib.Path) -> bool:
    """
    Delete a workflow file.

    Parameters
    ----------
    workflow_path : str or pathlib.Path
        Path to the workflow JSON file

    Returns
    -------
    bool
        True if deleted successfully, False otherwise
    """
    workflow_path = pathlib.Path(workflow_path)
    if workflow_path.exists():
        workflow_path.unlink()
        return True
    return False


def load_node(
    node_path: str,
    label: Optional[str] = None,
    graph: Optional[Graph] = None,
    log_output: Optional[Any] = None,
    debug: bool = False,
) -> Node:
    """
    Load a node from the node library.

    Parameters
    ----------
    node_path : str
        Import path for the node (e.g., "my_module.MyNode")
    label : str, optional
        Label to assign to the node. If None, uses class name.
    graph : Graph, optional
        Graph instance for configuration
    log_output : Any, optional
        Output object for logging (e.g., ipywidgets.Output)
    debug : bool
        Enable debug logging

    Returns
    -------
    Node
        Loaded node instance

    Raises
    ------
    ImportError
        If the node cannot be loaded
    """

    def log(msg: str):
        if log_output:
            log_output.append_stdout(msg + "\n")
        elif debug:
            print(msg)

    # Try using the helper function from core
    try:
        node = get_node_from_path(node_path, log=log_output, graph=graph, debug=debug)
        if debug:
            log(f"  -> get_node_from_path returned: {node}")
            log(f"  -> Node id: {id(node)}")

        if node is not None and label is not None:
            node.label = label

        return node
    except Exception as e:
        msg = f"⚠ Failed to load node via get_node_from_path: {e}"
        log(msg)

    # Fallback: try importing directly
    try:
        import importlib

        # Determine if we should reload modules based on graph configuration
        force_reload = False
        if graph is not None and hasattr(graph, "force_module_reload"):
            force_reload = graph.force_module_reload
        elif force_reload is None:
            # Fall back to environment variable
            force_reload = (
                os.getenv("PYIRONFLOW_RELOAD_MODULES", "false").lower() == "true"
            )

        # Import the module specified by node_path
        module = None
        if force_reload and node_path in sys.modules:
            module = importlib.reload(sys.modules[node_path])
        else:
            module = importlib.import_module(node_path)

        # Determine the class/function name from the path
        if label is None:
            # If node_path contains a dot after the module, use that as the label
            if "." in node_path.split("/")[-1]:
                class_name = node_path.split(".")[-1]
            else:
                class_name = node_path.split("/")[-1]
        else:
            class_name = label

        # Attempt to get the attribute matching the class name
        candidate = getattr(module, class_name, None)
        if candidate is None:
            # Try capitalized version
            candidate = getattr(module, class_name.capitalize(), None)

        if candidate is None:
            raise ImportError(
                f"Attribute '{class_name}' not found in module '{node_path}'."
            )

        # Reload if needed and it's a class
        if (
            force_reload
            and isinstance(candidate, type)
            and hasattr(candidate, "__module__")
        ):
            candidate_module = candidate.__module__
            if candidate_module in sys.modules:
                importlib.reload(sys.modules[candidate_module])
                module = importlib.import_module(node_path)
                candidate = getattr(module, class_name, None) or getattr(
                    module, class_name.capitalize(), None
                )

        # Instantiate if it's a class
        node = candidate() if isinstance(candidate, type) else candidate

        if label is not None:
            node.label = label
        elif hasattr(node, "label"):
            label = node.label

        return node

    except Exception as e:
        err_msg = f"⚠ Error loading node from '{node_path}': {e}"
        log(err_msg)
        raise ImportError(err_msg) from e


def add_node_to_graph(graph: Graph, node: Node) -> None:
    """
    Add a node to a graph.

    Parameters
    ----------
    graph : Graph
        Graph to add the node to
    node : Node
        Node instance to add

    Raises
    ------
    ValueError
        If node cannot be added to the graph
    """
    graph.add_node(node)


def remove_node_from_graph(graph: Graph, node_label: str) -> None:
    """
    Remove a node from a graph.

    Parameters
    ----------
    graph : Graph
        Graph to remove the node from
    node_label : str
        Label of the node to remove
    """
    graph.remove_node(node_label)


def add_edge_to_graph(graph: Graph, edge: Edge) -> None:
    """
    Add an edge to a graph.

    Parameters
    ----------
    graph : Graph
        Graph to add the edge to
    edge : Edge
        Edge to add
    """
    graph.add_edge(edge)


def remove_edge_from_graph(graph: Graph, edge: Edge) -> None:
    """
    Remove an edge from a graph.

    Parameters
    ----------
    graph : Graph
        Graph to remove the edge from
    edge : Edge
        Edge to remove
    """
    graph.remove_edge(edge)


def change_node_input(
    graph: Graph, node_label: str, input_port_label: str, value: Any
) -> None:
    """
    Change the value of a node's input port.

    Parameters
    ----------
    graph : Graph
        Graph containing the node
    node_label : str
        Label of the node
    input_port_label : str
        Label of the input port
    value : Any
        New value for the input port
    """
    graph.change_node_input(node_label, input_port_label, value)


def rename_node_in_graph(graph: Graph, old_label: str, new_label: str) -> None:
    """
    Rename a node in a graph.

    Parameters
    ----------
    graph : Graph
        Graph containing the node
    old_label : str
        Current label of the node
    new_label : str
        New label for the node
    """
    graph.rename_node(old_label, new_label)


def execute_node(graph: Graph, node_label: str, db=None) -> Dict[str, Any]:
    """
    Execute a single node in the graph.

    Parameters
    ----------
    graph : Graph
        Graph containing the node
    node_label : str
        Label of the node to execute
    db : Database connection, optional
        Database for execution storage

    Returns
    -------
    dict
        Results from node execution
    """
    return graph.pull_node(node_label)


def convert_graph_to_code(graph: Graph, workflow_name: str) -> str:
    """
    Convert a graph to Python workflow code.

    Parameters
    ----------
    graph : Graph
        Graph to convert
    workflow_name : str
        Name for the workflow

    Returns
    -------
    str
        Python code representing the workflow
    """
    from aiflow.core.graph_to_workflow import graph_to_workflow_code

    code = graph_to_workflow_code(graph, workflow_name=workflow_name)
    try:
        import black

        code = black.format_str(code, mode=black.Mode())
    except ImportError:
        pass
    return code


def get_node_source_code(node: Node) -> str:
    """
    Get the source code for a node.

    Parameters
    ----------
    node : Node
        Node to get source code for

    Returns
    -------
    str
        Source code string
    """
    if hasattr(node, "subgraph"):
        module_path = getattr(node, "_module_path", None)
        header = f"# {module_path}\n" if module_path else ""
        factory_src = getattr(node, "_factory_source", None)
        if factory_src:
            return header + factory_src
        return header + "# Group node - source code not available"

    code = ""
    if hasattr(node, "_module_path"):
        code += f"# {node._module_path}\n"

    if hasattr(node, "_source"):
        code += node._source

    return code


def group_nodes(graph: Graph, node_labels: List[str]) -> None:
    """
    Group selected nodes into a GroupNode.

    Parameters
    ----------
    graph : Graph
        Graph containing the nodes
    node_labels : list of str
        Labels of nodes to group
    """
    graph.group_nodes(node_labels)


def ungroup_node(graph: Graph, node_label: str) -> None:
    """
    Ungroup a GroupNode.

    Parameters
    ----------
    graph : Graph
        Graph containing the group node
    node_label : str
        Label of the group node to ungroup
    """
    graph.ungroup_node(node_label)


def list_module_functions(
    file_path: str | pathlib.Path, nodes_path: str | pathlib.Path | None = None
) -> List[Dict[str, Any]]:
    """
    Parse a Python file and return decorated function/class info for node library.

    Uses AST to find functions and classes decorated with node decorators.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the Python file to parse
    nodes_path : str or pathlib.Path, optional
        Base path for the nodes library (e.g., pyiron_nodes directory).
        Used to build the relative import path.

    Returns
    -------
    list of dict
        List of function/class metadata with keys:
        - name: function/class name
        - type: "function" or "class"
        - decorator: decorator name found
        - import_path: full import path (module.function_name)
        - error: error message if parsing failed
    """
    import ast

    file_path = pathlib.Path(file_path)
    decorators = (
        "as_function_node",
        "as_macro_node",
        "as_inp_dataclass_node",
        "as_out_dataclass_node",
        "group_node",
    )

    # Try to parse the file
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source)
    except SyntaxError as e:
        return [
            {
                "name": file_path.stem,
                "type": "error",
                "decorator": None,
                "import_path": None,
                "error": f"Syntax error: {e}",
            }
        ]
    except Exception as e:
        return [
            {
                "name": file_path.stem,
                "type": "error",
                "decorator": None,
                "import_path": None,
                "error": str(e),
            }
        ]

    result = []

    # Helper: get relative path from last occurrence of a directory name
    def get_rel_path_for_last_occurrence(
        path: pathlib.Path, relpath_start: str
    ) -> pathlib.Path:
        """Return the relative path from the last occurrence of relpath_start in path."""
        if relpath_start in path.parts:
            reversed_parts = path.parts[::-1]
            last_occurrence = len(path.parts) - 1 - reversed_parts.index(relpath_start)
            rel_path = pathlib.Path(*path.parts[last_occurrence:])
            return rel_path.with_suffix("")
        return path.parent / path.stem  # Fallback: return parent/stem

    # Build the base import path
    # Try to find pyiron_nodes or aiflow in the path to build the relative import
    import_base = None
    if nodes_path:
        nodes_path = pathlib.Path(nodes_path)
        if nodes_path.name in file_path.parts:
            # Use the nodes_path name (e.g., "pyiron_nodes" or "src")
            import_base = nodes_path.name
    else:
        # Try common base names
        for base_name in ["pyiron_nodes", "aiflow", "src"]:
            if base_name in file_path.parts:
                import_base = base_name
                break

    # In list_module_functions, after finding a decorated function,
    # try to validate it by attempting a dry import:

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for deco in node.decorator_list:
                decorator_name = None
                if isinstance(deco, ast.Call) and hasattr(deco.func, "id"):
                    decorator_name = deco.func.id
                elif hasattr(deco, "id"):
                    decorator_name = deco.id

                if decorator_name in decorators:
                    if import_base:
                        rel = (
                            get_rel_path_for_last_occurrence(file_path, import_base)
                            / node.name
                        )
                        import_path = str(rel).replace("/", ".")
                    else:
                        import_path = f"{file_path.stem}.{node.name}"

                    # Check for reserved port names via AST —
                    # no need to import the module
                    reserved = {"label"}
                    bad_params = []
                    if isinstance(node, ast.FunctionDef):
                        for arg in node.args.args:
                            if arg.arg in reserved:
                                bad_params.append(arg.arg)

                    if bad_params:
                        result.append(
                            {
                                "name": node.name,
                                "type": "function",
                                "decorator": decorator_name,
                                "import_path": import_path,
                                "error": (
                                    f"Reserved parameter name(s): "
                                    f"{', '.join(bad_params)}. "
                                    f"Rename to avoid conflict with Node internals."
                                ),
                            }
                        )
                    else:
                        result.append(
                            {
                                "name": node.name,
                                "type": (
                                    "class"
                                    if isinstance(node, ast.ClassDef)
                                    else "function"
                                ),
                                "decorator": decorator_name,
                                "import_path": import_path,
                                "error": None,
                            }
                        )
                    break

    return result
