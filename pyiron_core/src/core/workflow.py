from .graph import Graph, Node, Edge
from .node import Port
from pathlib import Path
from typing import Optional, Union
# from . import wf_graph_tools
import collections
import logging


class Workflow:
    """Proxy-free workflow implementation using direct node references and edge management."""
    
    def __init__(self, name: str):
        self.name = name
        self._graph = Graph(label=name)
        super().__setattr__("_protected_names", ["add_node", "name", "run", "remove_node"])
    
    def _add_node(self, label: str, node: Node):
        """Add a node to the workflow with automatic edge creation."""
        # Handle duplicate labels
        if label in self._graph.nodes:
            parts = label.rsplit("_", 1)
            if len(parts) > 1 and parts[-1].isdigit():
                base_label = parts[0]
                counter = int(parts[1])
            else:
                base_label = label
                counter = 1
            
            label = f"{base_label}_{counter}"
            while label in self._graph.nodes:
                counter += 1
                label = f"{base_label}_{counter}"
        
        node.label = label
        node._workflow = self
        self._graph.add_node(node)
        super().__setattr__(label, node)
        
        # Process node inputs to create edges
        for port_label, port in node.inputs.ports.items():
            value = port.value
            
            # Convert string references to Node objects for Node-typed ports
            if port.type == "Node" and isinstance(value, str):
                if value in self._graph.nodes:
                    value = self._graph.get_node(value)
                    port.value = value
                else:
                    raise ValueError(f"Node '{value}' not found in workflow")
            
            if isinstance(value, Port):
                edge = Edge(
                    source=value.node.label,
                    sourceHandle=value.label,
                    target=node.label,
                    targetHandle=port_label,
                )
                self._graph.add_edge(edge)
                logging.info(f"{value.node.label}/{value.label} -> {node.label}/{port_label}")
            
            elif isinstance(value, Node):
                if self._is_node_port(node, port_label):
                    sourceHandle = "self"
                elif len(value.outputs) == 1:
                    sourceHandle = list(value.outputs.values())[0].label
                else:
                    available_ports = ", ".join(p for p in value.outputs.ports)
                    raise ValueError(
                        f"Node '{value.label}' has {len(value.outputs)} outputs ({available_ports}). "
                        f"Specify port using: {value.label}.outputs.<port_name>"
                    )
                
                edge = Edge(
                    source=value.label,
                    sourceHandle=sourceHandle,
                    target=node.label,
                    targetHandle=port_label,
                )
                self._graph.add_edge(edge)
                logging.info(f"{value.label}/{sourceHandle} -> {node.label}/{port_label}")
    
    # def _remove_node(self, label: str):
    #     """Remove a node and all associated edges."""
    #     if label in self._graph.nodes:
    #         self._graph.remove_node(label)
    #         delattr(self, label)
    #     else:
    #         raise ValueError(f"Node with label {label} does not exist")
    
    def __setattr__(self, label: str, value: object):
        """Handle node assignments and automatically create edges."""
        if isinstance(value, Node) and not label.startswith("_") and label not in self._protected_names:
            if label in self._graph.nodes:
                raise ValueError(f"Node with label {label} already exists")
            self._add_node(label, value)
        else:
            super().__setattr__(label, value)
    
    def _is_node_port(self, node: Node, input_label: str) -> bool:
        """Determine if input expects a Node reference rather than value."""
        for port_label, port in node.inputs.ports.items():
            if port_label == input_label:
                # Accept both string hint "Node" and actual Node class (or subclass)
                if isinstance(port.type, str):
                    return port.type == "Node"
                if isinstance(port.type, type) and issubclass(port.type, Node):
                    return True
                return False
        raise ValueError(f"Input label '{input_label}' not found for node '{node.label}'")
    
    def run(
        self,
        db=None,
        executor=None,
        store_path: Optional[Union[str, Path]] = None,
        global_store: Optional[bool] = None,
        verbose: bool = False
    ):
        """
        Execute the workflow with optional executor features.
        
        This method provides basic workflow execution. For enhanced features
        like hash-based storage, parallel execution, and progress tracking,
        the method accepts executor parameters that delegate to GraphExecutor.
        
        Parameters
        ----------
        db : optional
            Database connection for node storage (passed through to executor)
        executor : concurrent.futures.Executor, optional
            Executor for parallel execution (ThreadPoolExecutor, ProcessPoolExecutor, etc.)
            If provided, uses GraphExecutor for enhanced execution features.
        store_path : pathlib.Path or str, optional
            Path to stored outputs (defaults to pyiron_database.DATA_STORAGE)
            Only used when executor is provided.
        global_store : bool, optional
            Global store flag that overrides individual node settings if provided
            Only used when executor is provided.
        verbose : bool
            Print execution progress and statistics
        
        Returns
        -------
        dict or output value
            If executor is provided: Dictionary mapping node labels to output values
            Otherwise: Output value from the last node (backward compatible)
        
        Examples
        --------
        >>> # Basic execution (backward compatible)
        >>> wf = Workflow("my_workflow")
        >>> # ... add nodes ...
        >>> result = wf.run()
        
        >>> # Execution with hash-based storage
        >>> result = wf.run(global_store=True, verbose=True)
        
        >>> # Parallel execution (manual)
        >>> from concurrent.futures import ThreadPoolExecutor
        >>> with ThreadPoolExecutor(max_workers=4) as executor:
        ...     result = wf.run(executor=executor, verbose=True)
        
        >>> # Parallel execution (using executor node - auto-detected)
        >>> wf.executor = ThreadPoolExecutorNode(max_workers=4)
        >>> result = wf.run(verbose=True)  # Automatically uses executor node
        """
        # Track executor node to exclude it from graph execution
        executor_node = None
        
        # Auto-detect executor node if no executor provided manually
        if executor is None and hasattr(self, 'executor'):
            executor_node = getattr(self, 'executor')
            if isinstance(executor_node, Node) and len(executor_node.outputs) > 0:
                # Execute the executor node first to get the actual executor instance
                if verbose:
                    print(f"Using executor node: {executor_node.label}")
                    print(f"Executor configuration: ", end="")
                try:
                    # Execute the executor node directly (it has no dependencies)
                    # This ensures the executor is created before graph execution
                    
                    # Wire executor node inputs
                    for _, port in executor_node.inputs.ports.items():
                        if not port.ready and port.default is not None:
                            port._value = port.default
                            port.ready = True
                    
                    # Execute executor node
                    executor_node.run(db=db)
                    
                    # Extract executor instance from output
                    executor = list(executor_node.outputs.values())[0].value
                    if verbose:
                        print(f"✓ Ready")
                except Exception as e:
                    if verbose:
                        print(f"✗ Failed: {e}")
                    executor = None
        
        # If executor features are requested, use GraphExecutor
        if executor is not None or store_path is not None or global_store is not None or verbose:
            from .executor import GraphExecutor
            # Pass executor_node to exclude it from parallel execution
            executor_obj = GraphExecutor(self._graph, exclude_nodes=[executor_node] if executor_node else [])
            return executor_obj.run(
                db=db,
                executor=executor,
                store_path=store_path,
                global_store=global_store,
                verbose=verbose
            )
        
        # Basic execution (backward compatible)
        # Also remove executor node from graph for basic execution if present
        if executor_node is not None:
            temp_graph = self._graph.copy()
            if executor_node.label in temp_graph.nodes:
                del temp_graph.nodes[executor_node.label]
            return temp_graph.run()
        
        return self._graph.run()
    
    def pull(self):
        return self._graph.pull()

    def copy(self):
        """Return a deep copy of the workflow."""
        new_wf = Workflow(self.name)
        new_wf._graph = self._graph.copy()
        # Re‑assign node attributes to the new workflow instance
        for label, node in new_wf._graph.nodes.items():
            super(Workflow, new_wf).__setattr__(label, node)
        return new_wf

    # def run(self, debug: bool = False):
    #     """Execute the workflow."""
    #     return wf_graph_tools.run_wf(self, debug=debug)
    
    # def __repr__(self):
    #     """String representation showing workflow structure."""
    #     return (
    #         "pyiron_core.pyiron_workflow instance: \n"
    #         + wf_graph_tools.get_code_from_wf(self)
    #     )
    
    # def save(self, filename: str, workflow_dir: str = None, overwrite: bool = False):
    #     """Save workflow to file."""
    #     graph = wf_graph_tools.get_graph_from_wf(self)
    #     return wf_graph_tools._save_graph(
    #         graph=graph,
    #         filename=filename,
    #         workflow_dir=workflow_dir,
    #         overwrite=overwrite,
    #     )
    
    # @staticmethod
    # def load(filename: str, workflow_dir: str = None):
    #     """Load workflow from file."""
    #     graph = wf_graph_tools._load_graph(filename=filename, workflow_dir=workflow_dir)
    #     return wf_graph_tools.get_wf_from_graph(graph)
