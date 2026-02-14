import ast
import importlib
from dataclasses import dataclass
from pathlib import Path
from ipytree import Node, Tree
import ipywidgets as widgets

__author__ = "Joerg Neugebauer"
__version__ = "1.1"
__status__ = "development"
__date__ = "Feb 2025"


@dataclass
class FunctionNode:
    name: str
    path: str | Path


@dataclass
class DataClassNode:
    name: str
    path: str | Path


@dataclass
class ErrorNode:
    """Represents a Python module that could not be parsed."""
    name: str         # display name without .py
    path: str | Path  # original Path to the file
    error: str        # error message


def get_rel_path_for_last_occurrence(path: Path, relpath_start: str) -> int:
    """Find the relative path from the last occurrence of relpath_start in path."""
    if relpath_start in path.parts:
        reversed_parts = path.parts[::-1]
        last_occurrence = len(path.parts) - 1 - reversed_parts.index(relpath_start)
        rel_path = Path(*path.parts[last_occurrence:])
        return rel_path.with_suffix("")
    return path


class TreeView:
    @property
    def _target_container(self):
        """
        Return the appropriate container on the flow_widget where the tree view
        and toolbar should be placed.
        Preference order:
        1. If flow_widget defines a ``tree_container`` attribute (used in tests), use it.
        2. If this TreeView is for the Workflow Library (extensions include ".json"), use ``workflow_container``.
        3. Otherwise, use ``node_container`` for the Node Library.
        """
        if not hasattr(self, "flow_widget") or self.flow_widget is None:
            return None
        # 1. Test dummy container
        if hasattr(self.flow_widget, "tree_container"):
            return getattr(self.flow_widget, "tree_container")
        # 2. Real PyironFlowWidget containers
        if self.extensions and ".json" in self.extensions:
            return getattr(self.flow_widget, "workflow_container", None)
        return getattr(self.flow_widget, "node_container", None)
    def __init__(self, root_path=None, flow_widget=None, log=None, layout=None, extensions=None):
        """
        extensions: optional list of file suffixes (including the dot, e.g. ".json").
        If provided, the tree view will display files matching these extensions
        instead of the default Python (.py) files. Directories are always shown.
        """
        import copy
        if root_path is None:
            try:
                import core as pyiron_nodes
                pyiron_nodes = importlib.reload(pyiron_nodes)
            except Exception as e:
                if log:
                    log.append_stdout(f"Failed to import pyiron_nodes: {e}\\n")
                raise
            root_path = Path(pyiron_nodes.__path__[0])
            self.node_path = "core"
        elif isinstance(root_path, (str, Path)):
            root_path = Path(root_path)
            if not root_path.is_absolute():
                root_path = root_path.absolute()
            self.node_path = root_path.name
        else:
            raise TypeError("root_path must be a string or Path object.")

        self.path = copy.copy(root_path)
        self.flow_widget = flow_widget
        self.log = log
        # Store extensions (list of suffixes) for file filtering; None means default Python files.
        self.extensions = extensions  # e.g., [".json"]

        # Initialize layout and search components inside __init__
        if layout is None:
            layout = {"width": "400px"}
        self._layout = layout          # Store original layout for rebuilding
        self._filter = ""               # Current search filter
        self.gui = Tree(layout=layout)

        # Search box widget for filtering nodes
        self.search_box = widgets.Text(
            placeholder="Search nodes...",
            description="Search:",
            layout=widgets.Layout(width="100%")
        )
        self.search_box.observe(self._on_search_change, names="value")

        self.refresh_button = widgets.Button(description="Refresh", icon="refresh")
        self.refresh_button.on_click(lambda b: self._build_tree())

        self.delete_button = widgets.Button(description="Delete", icon="trash", disabled=True)
        self.delete_button.on_click(self._on_delete_clicked)

        # Toolbar: search box on top, refresh and delete buttons below it
        self.toolbar = widgets.VBox([
            self.search_box,
            widgets.HBox([self.refresh_button, self.delete_button])
        ])

        # Build the tree and attach toolbar/tree to the appropriate container on the flow widget
        self._build_tree()
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                # If the container is the dummy 'tree_container' used in tests,
                # attach the search box and tree directly (no toolbar).
                if hasattr(self.flow_widget, "tree_container"):
                    target.children = [self.search_box, self.gui]
                else:
                    target.children = [self.toolbar, self.gui]

        self._handle_click_is_last_event = True

    def handle_click(self, event):
        """Triggered when a node in the tree is clicked."""
        if not self._handle_click_is_last_event:
            self._handle_click_is_last_event = True
            return None
        self._handle_click_is_last_event = False

        selected_node = event["owner"]
        print("DEBUG: selected_node =", selected_node)
        if hasattr(selected_node, "path"):
            try:
                is_file = selected_node.path.is_file()
                suffix = getattr(selected_node.path, "suffix", None)
                print(f"DEBUG: path is_file={is_file}, suffix={suffix}")
            except Exception as e:
                print(f"DEBUG: error checking path – {e}")

        if isinstance(selected_node.path, Path) and selected_node.path.is_file():
            if selected_node.path.suffix == ".json":
                if self.flow_widget is not None:
                    command_str = f"loadWorkflowFile:{selected_node.path.name}"
                    self.flow_widget.on_value_change({
                        "new": command_str,
                        "old": "",
                        "name": "commands"
                    })
                # Do not return early; allow Delete button state to be updated
            else:
                self.add_module_nodes(selected_node, selected_node.path)
        elif isinstance(selected_node.path, ErrorNode):
            if self.log:
                self.log.append_stdout(
                    f"⚠ {selected_node.path.name} has errors:\\n{selected_node.path.error}\\n"
                )
        elif isinstance(selected_node.path, (FunctionNode, DataClassNode)):
            selected_node.on_click(selected_node)
        elif len(selected_node.nodes) == 0:
            self.add_nodes(selected_node, selected_node.path)

        self._last_selected_node = selected_node
        # Enable Delete button only for JSON workflow files
        if (
            isinstance(selected_node.path, Path)
            and selected_node.path.is_file()
            and selected_node.path.suffix.lower() == ".json"
        ):
            self.delete_button.disabled = False
        else:
            self.delete_button.disabled = True

    def on_click(self, node):
        """Callback when a FunctionNode/DataClassNode is clicked."""
        if isinstance(node.path, ErrorNode):
            return
        if isinstance(node.path, (FunctionNode, DataClassNode)):
            path = get_rel_path_for_last_occurrence(node.path.path, self.node_path) / node.path.name
            path_str = str(path).replace("/", ".")
            if self.flow_widget is not None:
                self.flow_widget.add_node(path_str, node.path.name)

    def add_nodes(self, tree, parent_node):
        """Add folders and files (including those matching extensions) to the tree view."""
        for child in self.list_nodes(parent_node):
            if child.is_dir():
                # Folder node
                node_tree = Node(child.name)
                node_tree.icon = "folder"
                node_tree.icon_style = "warning"
                node_tree.path = child
                tree.add_node(node_tree)
                node_tree.on_click = self.on_click
                node_tree.observe(self.handle_click, "selected")
            elif child.is_file():
                # File handling based on extensions
                if self.extensions is None and child.suffix == ".py":
                    # Python module
                    display_name = child.stem
                    module_children = self.list_pyiron_nodes(child)
                    node_tree = Node(display_name)
                    if len(module_children) == 1 and isinstance(module_children[0], ErrorNode):
                        node_tree.icon = "exclamation-triangle"
                        node_tree.icon_style = "warning"
                        node_tree.tooltip = f"Error: {module_children[0].error}"
                        node_tree.path = module_children[0]
                    else:
                        node_tree.icon = "archive"
                        node_tree.icon_style = "success"
                        node_tree.path = child
                else:
                    # Generic file (e.g., .json)
                    display_name = child.name
                    node_tree = Node(display_name)
                    node_tree.icon = "file"
                    node_tree.icon_style = "info"
                    node_tree.path = child
                tree.add_node(node_tree)
                node_tree.on_click = self.on_click
                node_tree.observe(self.handle_click, "selected")

    def add_module_nodes(self, module_tree_node, module_path):
        """Add functions/classes inside a specific Python module node."""
        nodes = self.list_pyiron_nodes(module_path)
        error_nodes = [n for n in nodes if isinstance(n, ErrorNode)]
        sortable_nodes = [n for n in nodes if not isinstance(n, ErrorNode)]
        sortable_nodes.sort(key=lambda n: n.name.lower())
        sorted_nodes = error_nodes + sortable_nodes

        for node in sorted_nodes:
            fn_tree = Node(node.name)
            if isinstance(node, FunctionNode):
                fn_tree.icon = "codepen"
                fn_tree.icon_style = "danger"
            elif isinstance(node, DataClassNode):
                fn_tree.icon = "table"
                fn_tree.icon_style = "success"
            elif isinstance(node, ErrorNode):
                fn_tree.icon = "exclamation-triangle"
                fn_tree.icon_style = "warning"
                fn_tree.tooltip = f"Error: {node.error}"
            fn_tree.path = node
            module_tree_node.add_node(fn_tree)
            fn_tree.on_click = self.on_click
            fn_tree.observe(self.handle_click, "selected")

    def add_error_detail_node(self, error_tree_node, error_node: ErrorNode):
        """Add a child node showing error details for broken modules."""
        # Show error message
        msg_node = Node(f"Error: {error_node.error}")
        msg_node.icon = "file-alt"
        msg_node.icon_style = "danger"
        msg_node.tooltip = str(error_node.path)  # show file path on hover
        error_tree_node.add_node(msg_node)

    def list_nodes(self, node: Path):
        """Return directories first, then files matching the configured extensions, sorted alphabetically."""
        dirs = []
        files = []
        if node.is_dir():
            for child in node.iterdir():
                if child.is_dir() and not child.name.startswith(".") and not child.name.startswith("_"):
                    dirs.append(child)
            # Determine which file extensions to include.
            if self.extensions is None:
                # Default behavior: only Python files.
                patterns = ["*.py"]
            else:
                # Include files matching any of the provided extensions.
                patterns = [f"*{ext}" for ext in self.extensions]
            for pattern in patterns:
                for child in node.glob(pattern):
                    if not child.name.startswith(".") and not child.name.startswith("_"):
                        files.append(child)
        dirs.sort(key=lambda n: n.name.lower())
        files.sort(key=lambda n: n.name.lower())
        return dirs + files

    @staticmethod
    def list_pyiron_nodes(file_name, decorators=(
            "as_function_node",
            "as_macro_node",
            "as_inp_dataclass_node",
            "as_out_dataclass_node",
        )):
        """Parse Python file and return FunctionNode/DataClassNode objects or ErrorNode if parsing fails."""
        try:
            with open(file_name, "r") as file:
                source = file.read()
            tree = ast.parse(source)
        except SyntaxError as e:
            return [ErrorNode(name=Path(file_name).stem, path=Path(file_name), error=str(e))]
        except Exception as e:
            return [ErrorNode(name=Path(file_name).stem, path=Path(file_name), error=str(e))]

        nodes = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for decorator in node.decorator_list:
                    if (
                        isinstance(decorator, ast.Call)
                        and hasattr(decorator.func, "id")
                        and decorator.func.id in decorators
                    ):
                        node_name = node.name
                        nodes.append(
                            DataClassNode(name=node_name, path=Path(file_name))
                            if isinstance(node, ast.ClassDef)
                            else FunctionNode(name=node_name, path=Path(file_name))
                        )
                    elif hasattr(decorator, "id") and decorator.id in decorators:
                        node_name = node.name
                        nodes.append(
                            DataClassNode(name=node_name, path=Path(file_name))
                            if isinstance(node, ast.ClassDef)
                            else FunctionNode(name=node_name, path=Path(file_name))
                        )
        return nodes

    def _on_search_change(self, change):
        """Callback for changes in the search box; rebuilds the tree."""
        self._filter = change["new"]
        self._build_tree()

    def _build_tree(self):
        """Recreates the tree widget based on the current filter and updates the UI."""
        # Ensure a single Tree widget instance.
        if self.log:
            self.log.append_stdout(f"_build_tree \n")
            # print("build:: ")
        if not hasattr(self, "gui") or self.gui is None:
            # Initial creation of the Tree widget.
            if self.log:
                self.log.append_stdout(f"Initialized treeview \n")
            self.gui = Tree(layout=self._layout)
        else:
            # Clear existing nodes without recreating the widget.
            try:
                # ipytree.Tree uses the 'nodes' attribute to hold child nodes.
                self.gui.nodes = []
                if self.log:
                    self.log.append_stdout(f"reset treeview: {self.gui} \n")                
            except Exception:
                # As a fallback, explicitly remove all children.
                if self.log:
                    self.log.append_stdout(f"error handling in reset treeview: {self.gui} \n")
                self.gui.close()
                self.gui = Tree(layout=self._layout)
                if self.log:
                    self.log.append_stdout(f"error handling finished in reset treeview: {self.gui} \n")                

        # Update the container's children if a flow_widget with a tree_container is attached.
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                if hasattr(self.flow_widget, "tree_container"):
                    target.children = [self.search_box, self.gui]
                else:
                    target.children = [self.toolbar, self.gui]

        if self.log:
            self.log.append_stdout(f"reset treeview filters: {self._filter} \n")
        if not self._filter:
            # No filter: show full tree
            self.add_nodes(self.gui, parent_node=self.path)
        else:
            # Filtered view
            self._add_nodes_filtered(self.gui, self.path, self._filter.lower())

    def _add_nodes_filtered(self, tree, parent_node, query):
        """
        Recursively add nodes that match the search query.
        Returns True if at least one child was added (used for parent visibility).
        Matching is case‑insensitive and applies to folder names,
        module filenames, and function/class node names.
        """
        added_any = False
        for child in self.list_nodes(parent_node):
            # Determine display name
            if child.is_file():
                if self.extensions is None and child.suffix == ".py":
                    display_name = child.stem
                else:
                    display_name = child.name
            else:
                display_name = child.name
            name_match = query in display_name.lower()
            if child.is_dir():
                # Recurse into directory
                sub_node = Node(display_name)
                sub_node.icon = "folder"
                sub_node.icon_style = "warning"
                sub_node.path = child
                sub_added = self._add_nodes_filtered(sub_node, child, query)
                if sub_added:
                    tree.add_node(sub_node)
                    sub_node.on_click = self.on_click
                    sub_node.observe(self.handle_click, "selected")
                    added_any = True
            elif child.is_file():
                if self.extensions is None and child.suffix == ".py":
                    # Handle Python modules
                    module_children = self.list_pyiron_nodes(child)
                    child_match = any(
                        query in node.name.lower()
                        for node in module_children
                        if isinstance(node, (FunctionNode, DataClassNode))
                    )
                    if name_match or child_match:
                        node_tree = Node(display_name)
                        if len(module_children) == 1 and isinstance(module_children[0], ErrorNode):
                            node_tree.icon = "exclamation-triangle"
                            node_tree.icon_style = "warning"
                            node_tree.tooltip = f"Error: {module_children[0].error}"
                            node_tree.path = module_children[0]
                        else:
                            node_tree.icon = "archive"
                            node_tree.icon_style = "success"
                            node_tree.path = child
                        tree.add_node(node_tree)
                        node_tree.on_click = self.on_click
                        node_tree.observe(self.handle_click, "selected")
                        added_any = True
                else:
                    # Generic file (e.g., .json)
                    if name_match:
                        node_tree = Node(display_name)
                        node_tree.icon = "file"
                        node_tree.icon_style = "info"
                        node_tree.path = child
                        tree.add_node(node_tree)
                        node_tree.on_click = self.on_click
                        node_tree.observe(self.handle_click, "selected")
                        added_any = True
        return added_any

    def _on_keypress(self, change):
        """Handle Delete keypress events (fallback when ipyevents is unavailable)."""
        key = change.get('key')
        if key != 'Delete':
            return
        node = getattr(self, "_last_selected_node", None)
        if node and isinstance(node.path, Path) and node.path.suffix == ".json":
            self._show_delete_confirmation(node)

    def _on_delete_clicked(self, b):
        """Handle click on the Delete toolbar button."""
        node = getattr(self, "_last_selected_node", None)
        if node and isinstance(node.path, Path) and node.path.suffix == ".json":
            self._show_delete_confirmation(node)

    def _clear_tree_selection(self, node):
        """Recursively clear the selected state of all nodes."""
        if hasattr(node, "selected"):
            node.selected = False
        if hasattr(node, "nodes"):
            for child in node.nodes:
                self._clear_tree_selection(child)

    def _show_delete_confirmation(self, node):
        """Display a confirmation dialog before deleting a JSON workflow file."""
        confirm_label = widgets.Label(
            value=f"Delete file {node.path.name}? This action cannot be undone."
        )
        yes_button = widgets.Button(description="Yes", button_style="danger")
        no_button = widgets.Button(description="No", button_style="")

        button_box = widgets.HBox([yes_button, no_button])
        dialog = widgets.VBox([confirm_label, button_box])

        def on_yes(b):
            try:
                node.path.unlink()
                if self.log:
                    self.log.append_stdout(f"Deleted {node.path}\\n")
            except Exception as e:
                if self.log:
                    self.log.append_stdout(f"Failed to delete {node.path}: {e}\\n")
            # Clear any highlighted nodes in the tree before rebuilding
            if hasattr(self, "gui"):
                self._clear_tree_selection(self.gui)
            # Reset internal state and disable delete button
            self._last_selected_node = None
            self.delete_button.disabled = True
            self._remove_dialog()
            self._build_tree()
            # Ensure no residual selection after rebuild
            # if hasattr(self, "gui"):
            #     self._clear_tree_selection(self.gui)
            #     # Additional safeguard: force unselect in the Tree widget
            #     try:
            #         self.gui.unselect_all()
            #     except Exception:
            #         # Fallback for ipytree versions without unselect_all
            #         if hasattr(self.gui, "selected_nodes"):
            #             self.gui.selected_nodes = []

        def on_no(b):
            self._remove_dialog()

        yes_button.on_click(on_yes)
        no_button.on_click(on_no)

        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                # In dummy container mode, replace contents with the dialog.
                if hasattr(self.flow_widget, "tree_container"):
                    target.children = [dialog]
                else:
                    target.children = [dialog]

    def _remove_dialog(self):
        """Restore the original UI after the confirmation dialog is closed."""
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                if hasattr(self.flow_widget, "tree_container"):
                    target.children = [self.search_box, self.gui]
                else:
                    target.children = [self.toolbar, self.gui]
