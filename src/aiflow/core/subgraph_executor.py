"""
Subgraph executor for remote execution using executorlib backends.

This module provides remote execution capabilities for graph subgraphs using
executorlib's various backends (database, filesystem, HPC schedulers, etc.).
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from tempfile import NamedTemporaryFile

from .graph import Graph


try:
    from executorlib import Executor
except ImportError:
    raise ImportError(
        "executorlib not installed. Install with: pip install executorlib"
    )


class SubgraphExecutor(Executor):
    """
    Execute subgraphs remotely using executorlib backends.
    
    Extends executorlib.Executor to support serialized graph execution.
    Compatible with all executorlib backends:
    - Database-backed queues
    - SingleNodeExecutor (local)
    - File systems
    - WorkQueue system
    - HPC schedulers (via hsqs)
    
    Parameters
    ----------
    executor_type : str, default "database"
        Type of executorlib backend ("database", "singlenode", 
        "filesystem", "workqueue", "hsqs", etc.)
    working_directory : Path, optional
        Working directory for temporary files (defaults to paths.WORKING_DIRECTORY)
    data_directory : Path, optional
        Directory for permanent storage/shared results (defaults to paths.DATA_STORAGE)
    **kwargs
        Additional executorlib-specific configuration
    
    Examples
    --------
    >>> from pyiron_core.subgraph_executor import SubgraphExecutor
    >>> 
    >>> # Database queue for multi-machine execution
    >>> executor = SubgraphExecutor(executor_type="database")
    >>> job_id = executor.submit_subgraph(graph, ["calc_node"])
    >>> results = executor.get_subgraph_results(job_id)
    >>>
    >>> # File system queue for NFS/shared storage
    >>> executor = SubgraphExecutor(
    ...     executor_type="filesystem",
    ...     working_directory="/tmp/wf",
    ...     data_directory="/shared/storage"
    ... )
    """
    
    def __init__(
        self,
        executor_type: str = "database",
        working_directory: Optional[str] = None,
        data_directory: Optional[str] = None,
        **kwargs
    ):
        # Import paths configuration
        try:
            from .config import paths
            
            if working_directory is None:
                working_directory = str(paths.WORKING_DIRECTORY)
            if data_directory is None:
                data_directory = str(paths.DATA_STORAGE)
        except (ImportError, AttributeError):
            # Fallback to defaults
            if working_directory is None:
                working_directory = "."
            if data_directory is None:
                data_directory = "."
        
        # Convert to Path objects
        self.working_directory = Path(working_directory)
        self.data_directory = Path(data_directory)
        
        # Ensure directories exist
        self.working_directory.mkdir(parents=True, exist_ok=True)
        self.data_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize executorlib base
        super().__init__(
            executor_type=executor_type,
            working_directory=str(self.working_directory),
            data_directory=str(self.data_directory),
            **kwargs
        )
        
        # Track submitted subgraph jobs
        self.subgraph_jobs = {}
    
    def submit_subgraph(
        self,
        graph: Graph,
        target_nodes: List[str],
        inputs: Optional[Dict[str, dict]] = None,
        job_name: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Submit a subgraph for remote execution.
        
        Parameters
        ----------
        graph : Graph
            Full graph containing nodes to execute
        target_nodes : List[str]
            Target node labels (includes dependency resolution)
        inputs : Dict[str, dict], optional
            Pre-computed inputs for dependency nodes: {node_label: {port: value}}
        job_name : str, optional
            Job identifier
        
        Returns
        -------
        str
            Job/hash identifier from executorlib
        
        Examples
        --------
        >>> executor = SubgraphExecutor(executor_type="database")
        >>> job_id = executor.submit_subgraph(wf._graph, ["calc"])
        >>> results = executor.get_subgraph_results(job_id)
        """
        # Extract dependency subgraph
        dep_graph = self._extract_dependency_subgraph(graph, target_nodes)
        
        # Inject pre-computed inputs if provided
        if inputs:
            self._inject_inputs(dep_graph, inputs)
        
        # Serialize graph to JSON
        graph_state = dep_graph.__getstate__()
        
        # Create temporary file for graph transport
        with NamedTemporaryFile(
            mode='w', 
            suffix='.json', 
            dir=self.working_directory,
            delete=False
        ) as f:
            json.dump(graph_state, f, indent=2, default=self._json_converter)
            graph_file = f.name
        
        # Submit job to executorlib
        job_hash = self.submit(
            func=_execute_graph_file,
            graph_file=graph_file,
            output_dir=str(self.data_directory),
            job_name=job_name or "_".join(target_nodes),
            **kwargs
        )
        
        self.subgraph_jobs[job_hash] = graph_file
        return job_hash
    
    def get_subgraph_results(self, job_hash: str) -> dict:
        """
        Retrieve results from completed subgraph job.
        
        Parameters
        ----------
        job_hash : str
            Job identifier returned by submit_subgraph()
        
        Returns
        -------
        dict
            Results dictionary with structure:
            {
                'status': 'completed',
                'nodes': {label: label},
                'outputs': {node_label: {port_name: value, ...}, ...}
            }
        
        Raises
        ------
        FileNotFoundError
            If results file is not found
        """
        # Wait for job to complete
        self.wait(job_hash)
        
        # Load results from working directory
        result_file = self.working_directory / f"results_{job_hash}.json"
        
        if result_file.exists():
            with open(result_file, 'r') as f:
                results = json.load(f)
            
            # Clean up temporary graph file
            graph_file = self.subgraph_jobs.get(job_hash)
            if graph_file and Path(graph_file).exists():
                Path(graph_file).unlink()
            
            del self.subgraph_jobs[job_hash]
            return results
        else:
            raise FileNotFoundError(f"Results file not found: {result_file}")
    
    def _extract_dependency_subgraph(
        self, 
        graph: Graph, 
        target_nodes: List[str]
    ) -> Graph:
        """
        Extract minimal subgraph containing target nodes and dependencies.
        
        Parameters
        ----------
        graph : Graph
            Source graph
        target_nodes : List[str]
            Target node labels
        
        Returns
        -------
        Graph
            New graph containing only target nodes and their dependencies
        """
        deps = set()
        for node_label in target_nodes:
            if node_label in graph.nodes:
                deps.update(graph._get_dependency_subgraph(node_label))
        
        if not deps:
            raise ValueError(f"Invalid target nodes: {target_nodes}")
        
        # Create subgraph
        subgraph = Graph(label="_subgraph")
        
        # Add nodes
        for label in deps:
            subgraph.add_node(graph.nodes[label])
        
        # Add edges (only between nodes in subgraph)
        for edge in graph.edges:
            if edge.source in deps and edge.target in deps:
                subgraph.add_edge(edge)
        
        return subgraph
    
    def _inject_inputs(self, graph: Graph, inputs: Dict[str, dict]):
        """
        Inject pre-computed inputs into graph nodes.
        
        Parameters
        ----------
        graph : Graph
            Graph to inject inputs into
        inputs : Dict[str, dict]
            Input values: {node_label: {port_name: value}}
        """
        for node_label, port_values in inputs.items():
            if node_label in graph.nodes:
                node = graph.nodes[node_label]
                for port_name, value in port_values.items():
                    if port_name in node.inputs:
                        node.inputs[port_name].value = value
                        node.inputs[port_name].ready = True
    
    @staticmethod
    def _json_converter(obj):
        """
        JSON converter for numpy arrays and other objects.
        
        Parameters
        ----------
        obj : object
            Object to convert to JSON-serializable type
        
        Returns
        -------
        object
            JSON-serializable representation
        """
        # Handle basic types
        if isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        
        # Handle numpy arrays
        try:
            import numpy as np
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.number):
                return float(obj)
        except ImportError:
            pass
        
        # Handle paths
        if isinstance(obj, Path):
            return str(obj)
        
        # Fallback to string representation
        return str(obj)


def _execute_graph_file(graph_file: str, output_dir: str) -> str:
    """
    Worker function to execute a serialized graph.
    
    This function is executed on remote workers by executorlib.
    
    Parameters
    ----------
    graph_file : str
        Path to JSON file containing serialized graph
    output_dir : str
        Directory to save results
    
    Returns
    -------
    str
        Result file path
    
    Examples
    --------
    This function is called automatically by executorlib:
    >>> executor = SubgraphExecutor()
    >>> job_id = executor.submit_subgraph(graph, ["calc"])
    >>> # executorlib calls _execute_graph_file on worker
    >>> results = executor.get_subgraph_results(job_id)
    """
    import json
    from pathlib import Path
    
    # Load graph
    with open(graph_file, 'r') as f:
        graph_state = json.load(f)
    
    graph = Graph()
    graph.__setstate__(graph_state)
    
    # Execute graph
    outputs = graph.run()
    
    # Collect results
    results = {
        'status': 'completed',
        'nodes': {},
        'outputs': {}
    }
    
    for node_label, node in graph.nodes.items():
        results['nodes'][node_label] = node.label
        
        # Collect outputs
        node_outputs = {}
        for port in node.outputs.values():
            try:
                # Handle edge cases for serialization
                value = port.value
                if value is not None:
                    # Check if value is serializable
                    json.dumps(value, default=SubgraphExecutor._json_converter)
                node_outputs[port.label] = value
            except (TypeError, ValueError):
                # Store as string if not serializable
                node_outputs[port.label] = str(value)
        
        results['outputs'][node_label] = node_outputs
    
    # Save results - use working directory for output
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate job hash from graph file path
    job_hash = hashlib.md5(graph_file.encode()).hexdigest()[:8]
    result_file = output_path / f"results_{job_hash}.json"
    
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, default=SubgraphExecutor._json_converter)
    
    return str(result_file)