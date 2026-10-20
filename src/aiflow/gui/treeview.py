import ast
import importlib
import copy
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from IPython.display import display
from ipytree import Node, Tree
import ipywidgets as widgets


__author__ = "Joerg Neugebauer"
__version__ = "1.1"
__status__ = "development"
__date__ = "Feb 2025"

_UNSET = object()  # sentinel: distinguish "not provided" from explicit None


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

    name: str  # display name without .py
    path: str | Path  # original Path to the file
    error: str  # error message


@dataclass
class RemoteNode:
    """
    Represents a function artifact retrieved from the remote node catalog.

    ``python_import`` is a fully qualified dotted Python path
    (e.g. ``pyiron_nodes.atomistics.relax.Relax``) and is passed verbatim
    to ``flow_widget.add_node()``.
    """

    name: str
    python_import: str
    artifact_id: str
    description: str = ""
    tags: list = field(default_factory=list)
    source: str = ""


def remote_artifact_to_node(artifact) -> Optional["RemoteNode"]:
    """
    Map a ``RemoteFunctionArtifact`` to an in-process ``RemoteNode``.

    Returns ``None`` when the artifact carries no usable ``python_import``.
    """
    if not artifact.python_import:
        return None
    return RemoteNode(
        name=artifact.name or artifact.python_import.rsplit(".", 1)[-1],
        python_import=artifact.python_import,
        artifact_id=artifact.artifact_id,
        description=artifact.description,
        tags=list(artifact.tags),
        source=getattr(artifact, "source", "") or "",
    )


def get_rel_path_for_last_occurrence(path: Path, relpath_start: str) -> Path:
    """Return the relative path from the last occurrence of ``relpath_start`` in ``path``."""
    if relpath_start in path.parts:
        reversed_parts = path.parts[::-1]
        last_occurrence = len(path.parts) - 1 - reversed_parts.index(relpath_start)
        rel_path = Path(*path.parts[last_occurrence:])
        return rel_path.with_suffix("")
    return path


class TreeView:
    """
    A tree view that can display either Python modules (default) or
    arbitrary files (e.g. workflow ``.json`` files).  The widget can
    optionally be wrapped in an ``ipywidgets.Output`` container – this
    is required to avoid orphaned tree views after a delete operation
    (Option C).
    """

    #: Debounce delay in seconds before a remote catalog search fires after
    #: the user stops typing.
    _DEBOUNCE_DELAY_SECONDS: float = 0.4

    @property
    def _target_container(self):
        """
        Choose the appropriate container on the parent ``flow_widget``:

        1. If ``flow_widget`` defines ``tree_container`` (used in tests) → use it.
        2. If this TreeView is for the workflow library (``extensions`` contains ``".json"``)
           → use ``workflow_container``.
        3. Otherwise → use ``node_container``.
        """
        if not hasattr(self, "flow_widget") or self.flow_widget is None:
            return None
        if hasattr(self.flow_widget, "tree_container"):
            return getattr(self.flow_widget, "tree_container")
        if self.extensions and ".json" in self.extensions:
            return getattr(self.flow_widget, "workflow_container", None)
        return getattr(self.flow_widget, "node_container", None)

    def __init__(
        self,
        root_path: Optional[Path] = None,
        flow_widget=None,
        log=None,
        layout: Optional[dict] = None,
        extensions: Optional[list] = None,
        output_widget: Optional[widgets.Output] = None,
        show_toolbar: bool = True,
        catalog_base_url=_UNSET,
    ):
        """
        Parameters
        ----------
        root_path: Path | str | None
            Directory that forms the root of the tree.  If ``None`` the
            default ``pyiron_nodes`` package directory is used.
        flow_widget
            Reference to the surrounding ``PyironFlowWidget`` – needed for
            callbacks (e.g. loading a workflow) and for locating the target
            container.
        log
            Optional ``ipywidgets.Output`` used for status messages.
        layout
            Dictionary passed to ``ipytree.Tree`` for sizing.
        extensions
            List of file suffixes (including the dot) that should be shown.
            ``None`` → only ``.py`` files are displayed (default behaviour).
        output_widget
            The ``ipywidgets.Output`` that wraps the tree view in ``gui.py``.
            Supplying this prevents orphaned trees after a delete.
        show_toolbar
            Whether to show the search/refresh/delete toolbar.
        catalog_base_url : str | None
            Base URL of the Simulation Atlas node catalog backend, e.g.
            ``"https://pyiron-susmat.seibl-dev.hpccloud.mpg.de"``.
            When ``None`` the value is read from the ``SIM_ATLAS_API_URL``
            environment variable.  Remote search is silently disabled when
            neither is set.
        """
        if root_path is None:
            try:
                import aiflow.core as pyiron_nodes

                pyiron_nodes = importlib.reload(pyiron_nodes)
            except Exception as e:
                if log:
                    log.append_stdout(f"Failed to import pyiron_nodes: {e}\\n")
                raise
            root_path = Path(pyiron_nodes.__path__[0])
            self.node_path = (
                "aiflow"  # import paths start at the package: aiflow.core.…
            )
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
        self.extensions = extensions  # e.g. [".json"]
        self.output_widget = output_widget  # may be None
        self.show_toolbar = show_toolbar

        # Remote catalog — resolve base URL (explicit arg > env variable).
        # An explicit None means "disable remote"; omitting the arg reads the env var.
        import os as _os

        if catalog_base_url is _UNSET:
            self._catalog_url: Optional[str] = (
                _os.environ.get("SIM_ATLAS_API_URL", "").strip().rstrip("/") or None
            )
        elif catalog_base_url:
            self._catalog_url = catalog_base_url.rstrip("/")
        else:
            self._catalog_url = None
        # Timer used for debouncing remote search requests
        self._search_timer: Optional[threading.Timer] = None

        # Layout / filter
        if layout is None:
            layout = {"width": "400px"}
        self._layout = layout
        self._filter = ""

        # Core widgets
        self.gui = Tree(layout=self._layout)

        self.search_box = widgets.Text(
            placeholder="Search nodes...",
            description="Search:",
            layout=widgets.Layout(width="100%"),
        )
        self.search_box.observe(self._on_search_change, names="value")

        self.refresh_button = widgets.Button(description="Refresh", icon="refresh")
        self.refresh_button.on_click(lambda b: self._build_tree())

        self.delete_button = widgets.Button(
            description="Delete", icon="trash", disabled=True
        )
        self.delete_button.on_click(self._on_delete_clicked)

        # New Folder button – creates a new folder in the workflow library.
        self.new_folder_button = widgets.Button(description="New Folder", icon="folder")
        self.new_folder_button.on_click(self._on_new_folder_clicked)

        if self.show_toolbar:
            # Include the New Folder button only for the workflow library (JSON extensions).
            buttons = [self.refresh_button, self.delete_button]
            if self.extensions and ".json" in self.extensions:
                buttons.append(self.new_folder_button)
            self.toolbar = widgets.VBox(
                [
                    self.search_box,
                    widgets.HBox(buttons),
                ]
            )
        else:
            self.toolbar = widgets.VBox([self.search_box])

        # State flags
        self._handle_click_is_last_event = True
        self._building = False

        # Initial build
        self._build_tree()

    @property
    def _is_workflow_tree(self) -> bool:
        """True when this TreeView is the workflow library (shows both .json and .py)."""
        return self.extensions is not None and ".json" in self.extensions

    @property
    def _remote_mode(self) -> bool:
        """True when a catalog URL is configured and a search query is active."""
        return bool(self._catalog_url) and bool(self._filter)

    # -----------------------------------------------------------------
    # Core interaction methods
    # -----------------------------------------------------------------
    def handle_click(self, event):
        """Called when a tree node is selected."""
        if not self._handle_click_is_last_event:
            self._handle_click_is_last_event = True
            return None
        self._handle_click_is_last_event = False

        selected_node = event["owner"]

        # Determine node type
        if isinstance(selected_node.path, Path) and selected_node.path.is_file():
            if selected_node.path.suffix in (".json", ".py") and self._is_workflow_tree:
                # Workflow file (.json or .py) – ask the parent widget to load it
                if self.flow_widget is not None:
                    cmd = f"loadWorkflowFile:{selected_node.path.name}"
                    self.flow_widget.on_value_change(
                        {"new": cmd, "old": "", "name": "commands"}
                    )
            else:
                # Regular Python module – expand to show functions / classes
                # Only expand if not in filtered mode (filtered mode already shows matching children)
                if not self._filter:
                    self.add_module_nodes(selected_node, selected_node.path)
        elif isinstance(selected_node.path, ErrorNode):
            if self.log:
                self.log.append_stdout(
                    f"⚠ {selected_node.path.name} has errors:\\n{selected_node.path.error}\\n"
                )
        elif isinstance(selected_node.path, RemoteNode):
            selected_node.on_click(selected_node)
        elif isinstance(selected_node.path, (FunctionNode, DataClassNode)):
            selected_node.on_click(selected_node)
        elif len(selected_node.nodes) == 0:
            self.add_nodes(selected_node, selected_node.path)

        self._last_selected_node = selected_node

        # Enable delete for any workflow file (.json or .py) in the workflow tree
        if (
            isinstance(selected_node.path, Path)
            and selected_node.path.is_file()
            and self._is_workflow_tree
        ):
            self.delete_button.disabled = False
        else:
            self.delete_button.disabled = True

    def on_click(self, node):
        """Callback for FunctionNode / DataClassNode / RemoteNode clicks."""
        if isinstance(node.path, RemoteNode):
            if self.flow_widget is not None:
                self.flow_widget.add_node(node.path.python_import, node.path.name)
        elif isinstance(node.path, (FunctionNode, DataClassNode)):
            rel = (
                get_rel_path_for_last_occurrence(node.path.path, self.node_path)
                / node.path.name
            )
            path_str = str(rel).replace("/", ".")
            if self.flow_widget is not None:
                self.flow_widget.add_node(path_str, node.path.name)

    # -----------------------------------------------------------------
    # Tree construction helpers
    # -----------------------------------------------------------------
    def add_nodes(self, tree, parent_node):
        """Add folders and files (including extensions) to the tree."""
        for child in self.list_nodes(parent_node):
            if child.is_dir():
                n = Node(child.name)
                n.icon = "folder"
                n.icon_style = "warning"
                n.path = child
                tree.add_node(n)
                n.on_click = self.on_click
                n.observe(self.handle_click, "selected")
            elif child.is_file():
                if self.extensions is None and child.suffix == ".py":
                    display_name = child.stem
                    module_children = self.list_pyiron_nodes(child)
                    n = Node(display_name)
                    if len(module_children) == 1 and isinstance(
                        module_children[0], ErrorNode
                    ):
                        n.icon = "exclamation-triangle"
                        n.icon_style = "warning"
                        n.tooltip = f"Error: {module_children[0].error}"
                        n.path = module_children[0]
                    else:
                        n.icon = "archive"
                        n.icon_style = "success"
                        n.path = child
                else:
                    display_name = child.name
                    n = Node(display_name)
                    n.icon = "file"
                    n.icon_style = "info"
                    n.path = child
                tree.add_node(n)
                n.on_click = self.on_click
                n.observe(self.handle_click, "selected")

    def add_module_nodes(self, module_tree_node, module_path):
        """Add functions / classes from a Python module node."""
        nodes = self.list_pyiron_nodes(module_path)
        error_nodes = [n for n in nodes if isinstance(n, ErrorNode)]
        good_nodes = [n for n in nodes if not isinstance(n, ErrorNode)]
        good_nodes.sort(key=lambda n: n.name.lower())
        ordered = error_nodes + good_nodes

        for node in ordered:
            fn = Node(node.name)
            if isinstance(node, FunctionNode):
                fn.icon = "codepen"
                fn.icon_style = "danger"
            elif isinstance(node, DataClassNode):
                fn.icon = "table"
                fn.icon_style = "success"
            else:  # ErrorNode
                fn.icon = "exclamation-triangle"
                fn.icon_style = "warning"
                fn.tooltip = f"Error: {node.error}"
            fn.path = node
            module_tree_node.add_node(fn)
            fn.on_click = self.on_click
            fn.observe(self.handle_click, "selected")

    def list_nodes(self, node: Path):
        """Return directories first, then matching files, sorted alphabetically."""
        dirs, files = [], []
        if node.is_dir():
            for child in node.iterdir():
                if child.is_dir() and not child.name.startswith((".", "_")):
                    dirs.append(child)
            patterns = (
                ["*.py"]
                if self.extensions is None
                else [f"*{ext}" for ext in self.extensions]
            )
            for pat in patterns:
                for child in node.glob(pat):
                    if not child.name.startswith((".", "_")):
                        files.append(child)
        dirs.sort(key=lambda p: p.name.lower())
        files.sort(key=lambda p: p.name.lower())
        return dirs + files

    @staticmethod
    def list_pyiron_nodes(
        file_name,
        decorators=(
            "as_function_node",
            "as_macro_node",
            "as_inp_dataclass_node",
            "as_out_dataclass_node",
        ),
    ):
        """Parse a Python file and return FunctionNode / DataClassNode objects."""
        try:
            with open(file_name, "r") as f:
                source = f.read()
            tree = ast.parse(source)
        except SyntaxError as e:
            return [
                ErrorNode(name=Path(file_name).stem, path=Path(file_name), error=str(e))
            ]
        except Exception as e:
            return [
                ErrorNode(name=Path(file_name).stem, path=Path(file_name), error=str(e))
            ]

        result = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for deco in node.decorator_list:
                    if (
                        isinstance(deco, ast.Call)
                        and hasattr(deco.func, "id")
                        and deco.func.id in decorators
                    ):
                        result.append(
                            DataClassNode(name=node.name, path=Path(file_name))
                            if isinstance(node, ast.ClassDef)
                            else FunctionNode(name=node.name, path=Path(file_name))
                        )
                    elif hasattr(deco, "id") and deco.id in decorators:
                        result.append(
                            DataClassNode(name=node.name, path=Path(file_name))
                            if isinstance(node, ast.ClassDef)
                            else FunctionNode(name=node.name, path=Path(file_name))
                        )
        return result

    # -----------------------------------------------------------------
    # Search handling
    # -----------------------------------------------------------------
    def _on_search_change(self, change):
        """Rebuild the tree when the search box changes."""
        self._filter = change["new"]
        if self._building:
            return

        # Reset UI state
        self._last_selected_node = None
        self.delete_button.disabled = True

        # Cancel any pending debounce timer
        if self._search_timer is not None:
            self._search_timer.cancel()
            self._search_timer = None

        if self._remote_mode:
            # Debounce remote requests — fire after the configured idle delay
            self._search_timer = threading.Timer(
                self._DEBOUNCE_DELAY_SECONDS, self._do_build_tree
            )
            self._search_timer.daemon = True
            self._search_timer.start()
        else:
            self._building = True
            self._build_tree()
            self._building = False

    def _do_build_tree(self):
        """Timer callback — wraps ``_build_tree`` with the ``_building`` guard."""
        self._building = True
        try:
            self._build_tree()
        finally:
            self._building = False

    def _build_tree(self):
        """Re‑create the tree widget (respecting filter) and attach it to the container."""
        # Ensure ``self.gui`` exists
        if not hasattr(self, "gui") or self.gui is None:
            self.gui = Tree(layout=self._layout)
        else:
            try:
                self.gui.nodes = []
            except Exception:
                self.gui.close()
                self.gui = Tree(layout=self._layout)

        # Populate tree
        if not self._filter:
            # Empty query → always use local filesystem tree
            self.add_nodes(self.gui, parent_node=self.path)
        elif self._remote_mode:
            # Non-empty query + catalog configured → remote search
            self._add_remote_results(self.gui, self._filter)
        else:
            # Non-empty query, no catalog → local filter
            self._add_nodes_filtered(self.gui, self.path, self._filter.lower())

        # Attach to appropriate container (using ``output_widget`` if provided)
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                if self.output_widget is not None:
                    self.output_widget.clear_output()
                    with self.output_widget:
                        display(self.gui)
                    if hasattr(self.flow_widget, "tree_container"):
                        target.children = [self.search_box, self.output_widget]
                    else:
                        target.children = [self.toolbar, self.output_widget]
                else:
                    if hasattr(self.flow_widget, "tree_container"):
                        target.children = [self.search_box, self.gui]
                    else:
                        target.children = [self.toolbar, self.gui]

    def _add_remote_results(self, tree, query: str) -> None:
        """
        Fetch matching function artifacts from the catalog and add them to
        ``tree`` under a labelled "🔍 Remote Results" group node.

        On ``CatalogError`` the error is logged and the tree falls back to the
        local filtered search instead.
        """
        from aiflow.gui import node_catalog_client

        try:
            artifacts = node_catalog_client.search(query, base_url=self._catalog_url)
        except node_catalog_client.CatalogError as exc:
            if self.log:
                self.log.append_stdout(
                    f"⚠ Remote catalog error: {exc}\\nFalling back to local search.\\n"
                )
            self._add_nodes_filtered(tree, self.path, query.lower())
            return

        if not artifacts:
            # Show local results when the remote catalog returns nothing
            self._add_nodes_filtered(tree, self.path, query.lower())
            return

        # Build the "Remote Results" group
        header = Node("🔍 Remote Results")
        header.icon = "search"
        header.icon_style = "info"
        header.path = None  # sentinel: not a filesystem path
        header.opened = True

        added = 0
        for artifact in artifacts:
            remote_node = remote_artifact_to_node(artifact)
            if remote_node is None:
                continue
            leaf = Node(remote_node.name)
            leaf.icon = "codepen"
            leaf.icon_style = "danger"
            leaf.path = remote_node
            if remote_node.description:
                leaf.tooltip = remote_node.description
            header.add_node(leaf)
            leaf.on_click = self.on_click
            leaf.observe(self.handle_click, "selected")
            added += 1

        if added:
            tree.add_node(header)

        # Also show local matches alongside remote results for convenience
        self._add_nodes_filtered(tree, self.path, query.lower())

    def _add_nodes_filtered(self, tree, parent_node, query):
        """Recursive filtered addition – returns ``True`` if any child was added."""
        added_any = False
        for child in self.list_nodes(parent_node):
            if child.is_dir():
                name = child.name
                sub_node = Node(name)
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
                    module_children = self.list_pyiron_nodes(child)
                    name_match = query in child.stem.lower()
                    # Find matching children (functions/dataclasses)
                    matching_children = [
                        n
                        for n in module_children
                        if isinstance(n, (FunctionNode, DataClassNode))
                        and query in n.name.lower()
                    ]
                    child_match = len(matching_children) > 0

                    if name_match or child_match:
                        node = Node(child.stem)
                        if len(module_children) == 1 and isinstance(
                            module_children[0], ErrorNode
                        ):
                            node.icon = "exclamation-triangle"
                            node.icon_style = "warning"
                            node.tooltip = f"Error: {module_children[0].error}"
                            node.path = module_children[0]
                        else:
                            node.icon = "archive"
                            node.icon_style = "success"
                            node.path = child

                        # Add matching children immediately to the module node
                        if child_match and not name_match:
                            # Only show matching children when we didn't match the module name
                            for child_node in matching_children:
                                fn = Node(child_node.name)
                                if isinstance(child_node, FunctionNode):
                                    fn.icon = "codepen"
                                    fn.icon_style = "danger"
                                elif isinstance(child_node, DataClassNode):
                                    fn.icon = "table"
                                    fn.icon_style = "success"
                                fn.path = child_node
                                node.add_node(fn)
                                fn.on_click = self.on_click
                                fn.observe(self.handle_click, "selected")

                        tree.add_node(node)
                        node.on_click = self.on_click
                        node.observe(self.handle_click, "selected")
                        added_any = True
                else:
                    if query in child.name.lower():
                        node = Node(child.name)
                        node.icon = "file"
                        node.icon_style = "info"
                        node.path = child
                        tree.add_node(node)
                        node.on_click = self.on_click
                        node.observe(self.handle_click, "selected")
                        added_any = True
        return added_any

    # -----------------------------------------------------------------
    # Delete handling
    # -----------------------------------------------------------------
    def _on_keypress(self, change):
        """Fallback delete handling for environments without ipyevents."""
        if change.get("key") != "Delete":
            return
        node = getattr(self, "_last_selected_node", None)
        if node and isinstance(node.path, Path) and self._is_workflow_tree:
            self._show_delete_confirmation(node)

    def _on_delete_clicked(self, b):
        """Toolbar delete button handler."""
        node = getattr(self, "_last_selected_node", None)
        if node and isinstance(node.path, Path) and self._is_workflow_tree:
            self._show_delete_confirmation(node)

    def _on_new_folder_clicked(self, b):
        """Toolbar New Folder button handler – creates a new folder in the workflow library."""
        # Prompt the user for a folder name.
        name_input = widgets.Text(
            description="Folder name:", placeholder="Enter folder name"
        )
        create_btn = widgets.Button(description="Create", button_style="success")
        cancel_btn = widgets.Button(description="Cancel")
        btn_box = widgets.HBox([create_btn, cancel_btn])
        dialog = widgets.VBox(
            [
                widgets.Label(value="Create new folder in workflow library"),
                name_input,
                btn_box,
            ]
        )

        def create_folder(_):
            folder_name = name_input.value.strip()
            if folder_name:
                new_path = self.path / folder_name
                try:
                    new_path.mkdir()
                    if self.log:
                        self.log.append_stdout(f"Created folder {new_path}\\n")
                except Exception as e:
                    if self.log:
                        self.log.append_stdout(
                            f"Failed to create folder {new_path}: {e}\\n"
                        )
            self._remove_dialog()
            self._build_tree()

        def cancel(_):
            self._remove_dialog()

        create_btn.on_click(create_folder)
        cancel_btn.on_click(cancel)

        # Display the dialog in the appropriate container.
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                target.children = [dialog]

    def _clear_tree_selection(self, node):
        """Recursively clear ``selected`` flags in the tree."""
        if hasattr(node, "selected"):
            node.selected = False
        if hasattr(node, "nodes"):
            for child in node.nodes:
                self._clear_tree_selection(child)

    def _show_delete_confirmation(self, node):
        """Display a modal confirmation dialog before deleting a workflow file."""
        label = widgets.Label(
            value=f"Delete file {node.path.name}? This action cannot be undone."
        )
        yes = widgets.Button(description="Yes", button_style="danger")
        no = widgets.Button(description="No")
        btn_box = widgets.HBox([yes, no])
        dialog = widgets.VBox([label, btn_box])

        def on_yes(_):
            try:
                node.path.unlink()
                if self.log:
                    self.log.append_stdout(f"Deleted {node.path}\\n")
            except Exception as e:
                if self.log:
                    self.log.append_stdout(f"Failed to delete {node.path}: {e}\\n")
            # Reset UI state
            self._clear_tree_selection(self.gui)
            self._last_selected_node = None
            self.delete_button.disabled = True
            # Re‑build tree and restore UI
            self._build_tree()
            self._remove_dialog()

        def on_no(_):
            self._remove_dialog()

        yes.on_click(on_yes)
        no.on_click(on_no)

        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                target.children = [dialog]

    def _remove_dialog(self):
        """Restore the original UI after the confirmation dialog is closed."""
        if hasattr(self, "flow_widget") and self.flow_widget is not None:
            target = self._target_container
            if target is not None:
                if self.output_widget is not None:
                    self.output_widget.clear_output()
                    with self.output_widget:
                        display(self.gui)
                    if hasattr(self.flow_widget, "tree_container"):
                        target.children = [self.search_box, self.output_widget]
                    else:
                        target.children = [self.toolbar, self.output_widget]
                else:
                    if hasattr(self.flow_widget, "tree_container"):
                        target.children = [self.search_box, self.gui]
                    else:
                        target.children = [self.toolbar, self.gui]
