"""
Graph execution strategies with hash-based storage and executor support.

This module provides alternative execution methods for Graph objects that support:
- Hash-based storage for resumable workflows
- Parallel execution using concurrent.futures executors
- Automatic restoration of pre-computed node outputs
- Efficient executor usage by skipping already-completed work
"""

from concurrent.futures import as_completed
from pathlib import Path
from typing import Optional, Union
import logging
import time

from .graph import Graph, Edge
from .node import Node


# Import remote executors when available
try:
    from .subgraph_executor import SubgraphExecutor
    SUBGRAPH_EXECUTOR_AVAILABLE = True
except ImportError:
    SUBGRAPH_EXECUTOR_AVAILABLE = False

try:
    from .remote_graph_executor import RemoteGraphExecutor, _execute_graph_on_remote, _json_converter
    import json
    REMOTE_GRAPH_EXECUTOR_AVAILABLE = True
except ImportError:
    REMOTE_GRAPH_EXECUTOR_AVAILABLE = False


def _apply_remote_outputs(node: Node, result) -> None:
    """Write a remotely computed result back onto the local node's ports.

    ``Node.run`` returns its outputs — a single value, or a tuple in port order —
    and it runs in the *worker's* copy of the node.  Under a
    ``ThreadPoolExecutor`` that copy is this very object, so the ports are
    already filled and this is a harmless rewrite.  Under a process or cluster
    executor it is a pickled duplicate that dies with the task, and without this
    the local ports stay empty: ``_propagate_outputs`` then feeds ``NotData`` to
    every downstream node while the run reports success.

    A result that does not match the port layout is left alone rather than
    guessed at — the node's own ports are then the better source.
    """
    ports = list(node.outputs.values())
    if not ports or result is None:
        return
    values = (result,) if len(ports) == 1 else result
    if not isinstance(values, tuple) or len(values) != len(ports):
        return
    for port, value in zip(ports, values):
        port.set_value(value)


class execution_stats:
    """Container for execution statistics."""
    
    def __init__(self):
        self.nodes_executed: int = 0
        self.nodes_restored: int = 0
        self.nodes_total: int = 0
        self.execution_time: float = 0.0
    
    def __repr__(self):
        return (f"execution_stats(executed={self.nodes_executed}, "
                f"restored={self.nodes_restored}, "
                f"total={self.nodes_total}, "
                f"time={self.execution_time:.2f}s)")


class GraphExecutor:
    """
    Executor for Graph objects with hash-based storage and parallel execution support.
    
    This class provides two main execution strategies:
    1. Sequential execution with automatic hash-based restoration
    2. Parallel execution within dependency levels using concurrent.futures
    
    Key features:
    - Automatic restoration of pre-computed node outputs from hash-based storage
    - Resumable workflows - kill and resume without losing progress
    - Efficient executor usage - only submits actual work, not no-ops
    - Progress tracking and statistics
    """
    
    def __init__(self, graph: Graph, exclude_nodes: Optional[list] = None):
        """
        Initialize executor for a specific graph.
        
        Parameters
        ----------
        graph : Graph
            The graph object to execute
        exclude_nodes : list, optional
            List of nodes to exclude from execution (e.g., already-executed executor nodes)
        """
        self.graph = graph
        self.exclude_nodes = exclude_nodes or []
        self.stats = execution_stats()
        self.logger = logging.getLogger(__name__)
    
    def run(
        self,
        db=None,
        executor=None,
        store_path: Optional[Union[str, Path]] = None,
        global_store: Optional[bool] = None,
        verbose: bool = False
    ) -> dict:
        """
        Execute the graph with hash-based storage and optional parallel execution.
        
        This method provides a drop-in replacement for Graph.run() with enhanced
        features for storage-aware and parallel execution.
        
        Parameters
        ----------
        db : optional
            Database connection for node storage
        executor : concurrent.futures.Executor, optional
            Executor for parallel execution (ThreadPoolExecutor, ProcessPoolExecutor, etc.)
        store_path : pathlib.Path or str, optional
            Path to stored outputs (defaults to pyiron_database.DATA_STORAGE)
        global_store : bool, optional
            Global store flag that overrides individual node settings if provided
        verbose : bool
            Print execution progress and statistics
        
        Returns
        -------
        dict
            Dictionary mapping node labels to their output values (same as Graph.run())
        
        Examples
        --------
        >>> # Sequential execution with hash-based storage
        >>> executor = GraphExecutor(graph)
        >>> results = executor.run(verbose=True)
        
        >>> # Parallel execution with thread pool
        >>> from concurrent.futures import ThreadPoolExecutor
        >>> with ThreadPoolExecutor(max_workers=4) as executor:
        ...     results = GraphExecutor(graph).run(executor=executor)
        
        >>> # Resume workflow - automatically skips completed nodes
        >>> results = GraphExecutor(graph).run(executor=executor, verbose=True)
        """
        start_time = time.time()
        
        # Import pyiron_database lazily
        pyiron_database = self._get_pyiron_database()
        
        # Set default store path
        if store_path is None and pyiron_database is not None:
            store_path = pyiron_database.DATA_STORAGE
        elif isinstance(store_path, str):
            store_path = Path(store_path)
        
        # Step 1: Create execution plan
        execution_plan = self._create_execution_plan(
            pyiron_database, store_path, global_store, verbose
        )

        # Step 2: Execute according to plan
        from .remote_cache import collect_executors

        self.graph._last_submissions = []
        self.graph._last_job_failures = []
        with collect_executors():
            if executor is None:
                if verbose:
                    print("Executing sequentially...")
                self._execute_sequential(execution_plan, db, verbose)
            elif REMOTE_GRAPH_EXECUTOR_AVAILABLE and isinstance(executor, RemoteGraphExecutor):
                if verbose:
                    print(f"Executing with RemoteGraphExecutor (entire graph on remote process)...")
                self._execute_remote(executor, verbose)
            else:
                if verbose:
                    print(f"Executing with {type(executor).__name__}...")
                self._execute_parallel(execution_plan, executor, db, verbose)

        # Step 3: Finalize
        self.stats.execution_time = time.time() - start_time
        
        if verbose:
            print(f"\nExecution complete!")
            print(f"  Total nodes: {self.stats.nodes_total}")
            print(f"  Executed: {self.stats.nodes_executed}")
            print(f"  Restored from storage: {self.stats.nodes_restored}")
            print(f"  Time: {self.stats.execution_time:.2f}s")
        
        # Return outputs (same format as Graph.run())
        return self._collect_outputs()
    
    def _get_pyiron_database(self):
        """Import pyiron_database lazily with fallback."""
        try:
            import pyiron_database
            # Add DATA_STORAGE if not present
            if not hasattr(pyiron_database, 'DATA_STORAGE'):
                try:
                    from .config import paths
                    pyiron_database.DATA_STORAGE = paths.DATA_STORAGE
                except (ImportError, AttributeError):
                    pass
            return pyiron_database
        except ImportError:
            try:
                import pyiron_core.pyiron_database.api as pyiron_database
                # Add DATA_STORAGE if not present
                if not hasattr(pyiron_database, 'DATA_STORAGE'):
                    try:
                        from .config import paths
                        pyiron_database.DATA_STORAGE = paths.DATA_STORAGE
                    except (ImportError, AttributeError):
                        pass
                return pyiron_database
            except ImportError:
                return None
    
    def _create_execution_plan(
        self,
        pyiron_database,
        store_path: Optional[Path],
        global_store: Optional[bool],
        verbose: bool
    ) -> list:
        """
        Create execution plan determining which nodes need execution.
        
        Returns list of dictionaries with node execution metadata.
        """
        # Get topologically sorted nodes
        ordered_nodes = self.graph.topological_sort()
        
        # Group nodes by dependency level
        levels = self._get_execution_levels()
        
        execution_plan = []
        # Filter nodes: exclude nodes in exclude_nodes list
        filtered_nodes = [n for n in ordered_nodes if n not in self.exclude_nodes]
        self.stats.nodes_total = len(filtered_nodes)
        
        for level_idx, level_nodes in enumerate(levels):
            for node in level_nodes:
                # Skip excluded nodes
                if node in self.exclude_nodes:
                    continue
                
                # Determine if this node should be stored/restored
                should_store = global_store
                if should_store is None:
                    should_store = (
                        "store" in node.inputs.ports and
                        getattr(node.inputs.store, "value", False)
                    )
                
                should_execute = True
                
                if should_store and pyiron_database is not None:
                    # Check if outputs already exist
                    node_hash = pyiron_database.get_hash(node)
                    output_path = store_path / f"{node_hash}.hdf5"
                    
                    if output_path.exists():
                        # Restore outputs instead of executing
                        if verbose:
                            print(f"✓ Restoring: {node.label} (hash: {node_hash[:8]}...)")
                        pyiron_database.restore_node_outputs(node, store_path)
                        should_execute = False
                        self.stats.nodes_restored += 1
                    elif verbose:
                        print(f"→ Executing: {node.label} (hash: {node_hash[:8]}...)")
                elif verbose:
                    print(f"→ Executing: {node.label} (no storage)")
                
                if should_execute:
                    self.stats.nodes_executed += 1
                
                execution_plan.append({
                    "node": node,
                    "should_execute": should_execute,
                    "level": level_idx,
                    "store": should_store
                })
        
        if verbose and self.stats.nodes_restored > 0:
            print(f"\nPlan: {self.stats.nodes_executed} nodes to execute, "
                  f"{self.stats.nodes_restored} nodes restored from storage")
        
        return execution_plan
    
    def _execute_sequential(
        self,
        execution_plan: list,
        db,
        verbose: bool
    ):
        """Execute nodes sequentially following the execution plan."""
        from .remote_cache import NodeSubmitted, QueueJobFailed

        # Labels whose input is still in the queue — see Graph._run_work_list,
        # which does the same thing for the plain execution path.
        blocked: set = set()

        for plan in execution_plan:
            node = plan["node"]

            if node.label in blocked:
                continue

            if not plan["should_execute"]:
                # Node was already restored, just propagate outputs
                self._propagate_outputs(node)
                continue

            # Execute the node
            try:
                self._execute_node_with_wiring(node, db)
            except NodeSubmitted as submission:
                # Submitted without waiting: not a failure, so do not dress it
                # up as one.  Skip what needs its result and keep going.
                submission.blocked = sorted(
                    self.graph._collect_dependents(node.label) - {node.label}
                )
                blocked.update(submission.blocked)
                self.graph._last_submissions.append(submission)
                if verbose:
                    print(f"  [queue] {submission.describe()}")
                continue
            except QueueJobFailed as failure:
                # The node's last job died and was deliberately not re-submitted.
                # Ahead of the generic handler below, which would rewrap it as a
                # plain RuntimeError and lose the post-mortem with the type.
                if not failure.non_modal:
                    raise
                failure.blocked = sorted(
                    self.graph._collect_dependents(node.label) - {node.label}
                )
                blocked.update(failure.blocked)
                self.graph._last_job_failures.append(failure)
                if verbose:
                    print(f"  [queue] {failure.describe()}")
                continue
            except Exception as e:
                raise RuntimeError(f"Node {node.label} failed: {e}") from e

            # Store outputs if needed
            if plan["store"] and getattr(self.graph, "_recording_enabled", True):
                pyiron_database = self._get_pyiron_database()
                if pyiron_database is not None:
                    pyiron_database.store_node_outputs(node, verbose=verbose)

            # Store node metadata in database if provided
            if db is not None and getattr(self.graph, "_recording_enabled", True):
                pyiron_database = self._get_pyiron_database()
                if pyiron_database is not None:
                    try:
                        node_hash = pyiron_database.store_node_in_database(
                            db, node, 
                            store_outputs=plan["store"],
                            store_input_nodes_recursively=True
                        )
                        if verbose:
                            stored_outputs_text = "with outputs" if plan["store"] else "metadata only"
                            print(f"  [DB] Stored: {node.label} (hash: {node_hash[:8]}...) - {stored_outputs_text}")
                    except Exception as e:
                        if verbose:
                            print(f"  [DB] Warning: Failed to store {node.label} in database: {e}")
    
    def _execute_parallel(
        self,
        execution_plan: list,
        executor,
        db,
        verbose: bool
    ):
        """
        Execute nodes in parallel within each dependency level.
        
        Nodes at the same dependency level can be executed in parallel
        (they have no dependencies on each other). Different levels must
        execute sequentially (level N+1 depends on level N).
        """
        # Group by execution level
        levels = {}
        for plan in execution_plan:
            level = plan["level"]
            if level not in levels:
                levels[level] = []
            levels[level].append(plan)
        
        # Execute level by level
        for level_idx in sorted(levels.keys()):
            level_plans = levels[level_idx]
            
            # Filter to only nodes that need execution at this level
            execute_plans = [p for p in level_plans if p["should_execute"]]
            restored_plans = [p for p in level_plans if not p["should_execute"]]
            
            if verbose:
                print(f"Level {level_idx}: {len(execute_plans)} to execute, "
                      f"{len(restored_plans)} already restored")
            
            # Execute nodes that need it
            futures = {}
            for plan in execute_plans:
                node = plan["node"]
                self._wire_node_inputs(node)
                futures[executor.submit(node.run, db)] = plan
            
            # Wait for completion and handle errors
            for future in as_completed(futures):
                plan = futures[future]
                node = plan["node"]
                try:
                    _apply_remote_outputs(node, future.result())
                    if plan["store"] and getattr(self.graph, "_recording_enabled", True):
                        pyiron_database = self._get_pyiron_database()
                        if pyiron_database is not None:
                            pyiron_database.store_node_outputs(node, verbose=verbose)
                except Exception as e:
                    self.logger.error(f"Node {node.label} failed: {e}")
                    raise RuntimeError(
                        f"Node {node.label} failed: {e}"
                    ) from e
            
            # Wire outputs from all nodes at this level (executed + restored)
            for plan in level_plans:
                self._propagate_outputs(plan["node"])
                
                # Store node metadata in database if provided (for executed nodes only)
                if (
                    db is not None
                    and plan["should_execute"]
                    and getattr(self.graph, "_recording_enabled", True)
                ):
                    pyiron_database = self._get_pyiron_database()
                    if pyiron_database is not None:
                        try:
                            node = plan["node"]
                            node_hash = pyiron_database.store_node_in_database(
                                db, node, 
                                store_outputs=plan["store"],
                                store_input_nodes_recursively=True
                            )
                            if verbose:
                                stored_outputs_text = "with outputs" if plan["store"] else "metadata only"
                                print(f"  [DB] Stored: {node.label} (hash: {node_hash[:8]}...) - {stored_outputs_text}")
                        except Exception as e:
                            if verbose:
                                print(f"  [DB] Warning: Failed to store {plan['node'].label} in database: {e}")
    
    def _execute_remote(self, executor: RemoteGraphExecutor, verbose: bool):
        """
        Execute entire graph on remote process by serializing to JSON.
        
        This method bypasses node pickling issues by:
        1. Serializing entire graph to JSON
        2. Submitting to ProcessPoolExecutor (only pickles JSON string)
        3. Worker deserializes and executes graph
        4. Results are returned and restored to output ports
        
        Parameters
        ----------
        executor : RemoteGraphExecutor
            The remote graph executor to use
        verbose : bool
            Print execution progress
        """
        if not REMOTE_GRAPH_EXECUTOR_AVAILABLE:
            raise ImportError(
                "RemoteGraphExecutor support not available. "
                "Ensure pyiron_core.remote_graph_executor module is importable."
            )
        
        if verbose:
            print(f"Serializing graph for remote execution...")
        
        # Serialize entire graph to JSON
        graph_json = json.dumps(
            self.graph.__getstate__(),
            default=_json_converter
        )
        
        if verbose:
            print(f"Graph serialized ({len(graph_json)} bytes)")
            print(f"Submitting to remote process with {executor.max_workers} workers...")
        
        # Submit to remote executor
        future = executor.submit(_execute_graph_on_remote, graph_json)
        
        # Wait for results
        if verbose:
            print(f"Waiting for remote execution...")
        
        result = future.result()
        
        # Check for errors
        if not result['success']:
            error_msg = f"Remote execution failed: {result['error']['message']}"
            if verbose:
                print(f"Error traceback:\n{result['error']['traceback']}")
            raise RuntimeError(error_msg)
        
        if verbose:
            print(f"Remote execution successful, restoring outputs...")

        # Outside the verbose branch: what ran does not depend on who is watching.
        self.stats.nodes_executed = self.stats.nodes_total
        self.stats.nodes_restored = 0
        
        # Restore outputs to graph nodes
        outputs = result['outputs']
        for node_label, node_outputs in outputs.items():
            if node_label in self.graph.nodes:
                node = self.graph.nodes[node_label]
                for port_label, port_value in node_outputs.items():
                    if port_label in node.outputs.ports:
                        node.outputs.ports[port_label].value = port_value
    
    def _wire_node_inputs(self, node):
        """
        Wire node inputs from predecessor outputs.
        
        This method populates a node's input ports with values from
        output ports of nodes that it depends on (following edges).
        """
        for edge in self.graph.edges:
            if edge.target == node.label:
                src_node = self.graph.nodes.get(edge.source)
                tgt_port = node.inputs.ports.get(edge.targetHandle)
                
                if edge.sourceHandle == "self":
                    # self-edges always carry the source Node itself.
                    tgt_port.value = src_node
                    tgt_port.ready = True
                else:
                    src_port = src_node.outputs.ports.get(edge.sourceHandle)
                    if src_port is not None:
                        tgt_port.set_value(src_port.value)
    
    def _propagate_outputs(self, node):
        """
        Propagate node outputs to successor inputs.
        
        This method copies output values from a node to the input ports
        of nodes that depend on it (following edges).
        """
        for edge in self.graph.edges:
            if edge.source == node.label:
                target_node = self.graph.nodes[edge.target]
                target_port = target_node.inputs.ports[edge.targetHandle]
                
                if edge.sourceHandle == "self":
                    # self-edges always carry the source Node itself.
                    target_port.value = node
                    target_port.ready = True
                else:
                    source_port = node.outputs.ports.get(edge.sourceHandle)
                    if source_port is not None:
                        target_port.set_value(source_port.value)
    
    def _execute_node_with_wiring(self, node, db):
        """
        Execute a node with proper input wiring.
        
        Combines input wiring and execution into a single operation.
        """
        self._wire_node_inputs(node)
        node.run(db)
    
    def _get_execution_levels(self):
        """
        Group nodes by dependency level for parallel execution.
        
        Returns a list of node lists, where nodes at index i can be
        executed in parallel (they have no dependencies on each other),
        but nodes at index i+1 depend on nodes at index i.
        
        This is essentially the parallelization strategy from Kahn's algorithm.
        """
        # Determine in-degree for each node
        in_degree = {name: 0 for name in self.graph.nodes}
        for edge in self.graph.edges:
            if edge.target in in_degree:
                in_degree[edge.target] += 1
        
        # Initialize levels
        levels = {name: 0 for name in self.graph.nodes}
        queue = [name for name, degree in in_degree.items() if degree == 0]
        
        while queue:
            current = queue.pop(0)
            current_level = levels[current]
            
            for edge in self.graph.edges:
                if edge.source == current:
                    neighbor = edge.target
                    new_level = max(levels[neighbor], current_level + 1)
                    if new_level > levels[neighbor]:
                        levels[neighbor] = new_level
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        queue.append(neighbor)
        
        # Group by level
        level_groups = {}
        for name, level in levels.items():
            if level not in level_groups:
                level_groups[level] = []
            level_groups[level].append(self.graph.nodes[name])
        
        return [level_groups[i] for i in sorted(level_groups.keys())]
    
    def _collect_outputs(self) -> dict:
        """
        Collect final outputs from the graph.
        
        Returns a dictionary mapping node labels to their output values,
        in the same format as Graph.run().
        """
        outputs = {}
        for node in self.graph.nodes.values():
            node_outputs = {}
            for port in node.outputs.values():
                node_outputs[port.label] = port.value
            outputs[node.label] = node_outputs
        return outputs


def run_graph(
    graph: Graph,
    db=None,
    executor=None,
    store_path: Optional[Union[str, Path]] = None,
    global_store: Optional[bool] = None,
    verbose: bool = False
) -> dict:
    """
    Convenience function for graph execution with hash-based storage.
    
    This is a drop-in replacement for graph.run() with enhanced features.
    
    Parameters
    ----------
    graph : Graph
        The graph object to execute
    db : optional
        Database connection for node storage
    executor : concurrent.futures.Executor, optional
        Executor for parallel execution
    store_path : pathlib.Path or str, optional
        Path to stored outputs
    global_store : bool, optional
        Global store flag overriding individual node settings
    verbose : bool
        Print execution progress and statistics
    
    Returns
    -------
    dict
        Dictionary mapping node labels to their output values
    
    Examples
    --------
    >>> from core.executor import run_graph
    >>> 
    >>> # Sequential with hash-based storage
    >>> results = run_graph(graph, verbose=True)
    >>> 
    >>> # Parallel execution
    >>> from concurrent.futures import ThreadPoolExecutor
    >>> with ThreadPoolExecutor(max_workers=4) as executor:
    ...     results = run_graph(graph, executor=executor)
    """
    executor_obj = GraphExecutor(graph)
    return executor_obj.run(
        db=db,
        executor=executor,
        store_path=store_path,
        global_store=global_store,
        verbose=verbose
    )