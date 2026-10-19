"""
Remote graph executor for executing entire workflow graphs on remote processes.

This module provides functionality to serialize entire workflow graphs to JSON
and execute them on remote processes, bypassing the pickling limitations of
standard ProcessPoolExecutor.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict
import traceback


def _json_converter(obj: Any) -> Any:
    """
    Convert non-JSON-serializable objects for serialization.
    
    Used by json.dumps() with default parameter.
    """
    if hasattr(obj, '__dict__'):
        # For objects with __dict__, serialize as dict
        try:
            return {'__class__': obj.__class__.__name__, '__dict__': obj.__dict__}
        except:
            return str(obj)
    
    if hasattr(obj, 'tolist'):
        # NumPy arrays
        return obj.tolist()
    
    if hasattr(obj, '__array__'):
        # Objects array-like
        return list(obj)
    
    # Fallback: convert to string
    return str(obj)


def _make_serializable(obj: Any) -> Any:
    """
    recursively convert objects to JSON-serializable format.
    
    Parameters
    ----------
    obj : Any
        Object to convert
        
    Returns
    -------
    Any
        JSON-serializable version of the object
    """
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    elif isinstance(obj, dict):
        return {key: _make_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        # Try to serialize objects with __dict__
        return {
            '__class__': obj.__class__.__name__,
            '__dict__': _make_serializable(obj.__dict__)
        }
    else:
        # Fallback to string representation
        return str(obj)


def _execute_graph_on_remote(graph_json: str) -> Dict[str, Any]:
    """
    Execute a serialized workflow graph on a remote worker process.
    
    This function is designed to be picklable and safe to run in ProcessPool.
    It deserializes the graph, executes it, and returns JSON-serializable results.
    
    Parameters
    ----------
    graph_json : str
        JSON-serialized workflow graph
        
    Returns
    -------
    dict
        Execution results mapping node labels to their output values
    """
    from .graph import Graph
    
    try:
        # Deserialize graph from JSON
        graph_state = json.loads(graph_json)
        graph = Graph()
        graph.__setstate__(graph_state)
        
        # Execute entire graph
        outputs = graph.run()
        
        # Make results JSON-serializable
        serializable_outputs = _make_serializable(outputs)
        
        return {
            'success': True,
            'outputs': serializable_outputs,
            'error': None
        }
    except Exception as e:
        # Return error information
        return {
            'success': False,
            'outputs': None,
            'error': {
                'type': str(type(e).__name__),
                'message': str(e),
                'traceback': traceback.format_exc()
            }
        }


class RemoteGraphExecutor:
    """
    Executor that runs entire workflow graphs on remote processes.
    
    This executor provides process-based parallelism by serializing the entire
    workflow graph to JSON and submitting it to a ProcessPoolExecutor. This
    bypasses the pickling limitations of direct node execution.
    
    Key features:
    - Entire graph serialized as JSON (no pickling of nodes/closures)
    - True process isolation for CPU-bound workloads
    - Compatible with standard ProcessPoolExecutor interface
    - Automatic error handling and reporting
    
    Examples
    --------
    >>> from remote_graph_executor import RemoteGraphExecutor
    >>> 
    >>> executor = RemoteGraphExecutor(max_workers=4)
    >>> with executor:
    ...     future = executor.submit(some_function, *args)
    ...     result = future.result()
    """
    
    def __init__(self, max_workers: int = 4):
        """
        Initialize remote graph executor.
        
        Parameters
        ----------
        max_workers : int
            Number of worker processes to use (default: 4)
        """
        self.process_executor = ProcessPoolExecutor(max_workers=max_workers)
        self.max_workers = max_workers
    
    def submit(self, fn, *args, **kwargs):
        """
        Submit work to the process pool.
        
        This method provides a passthrough to the underlying ProcessPoolExecutor
        for general use. When used with GraphExecutor, it will receive the
        _execute_graph_on_remote function.
        
        Parameters
        ----------
        fn : callable
            Function to execute
        *args
            Positional arguments for the function
        **kwargs
            Keyword arguments for the function
        
        Returns
        -------
        concurrent.futures.Future
            Future object for the submitted work
        """
        return self.process_executor.submit(fn, *args, **kwargs)
    
    def map(self, fn, *iterables, timeout=None, chunksize=1):
        """
        Map a function onto iterables (ProcessPoolExecutor interface).
        
        Parameters
        ----------
        fn : callable
            Function to apply
        *iterables
            Iterables to map over
        timeout : float or None, optional
            Maximum time per task
        chunksize : int, optional
            Number of items per chunk
        
        Returns
        -------
        iterator
            Iterator of results
        """
        return self.process_executor.map(
            fn, *iterables, timeout=timeout, chunksize=chunksize
        )
    
    def shutdown(self, wait=True):
        """
        Shutdown the executor.
        
        Parameters
        ----------
        wait : bool
            If True, wait for pending tasks to complete
        """
        self.process_executor.shutdown(wait=wait)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, *args):
        """Context manager exit."""
        self.process_executor.__exit__(*args)
    
    def __repr__(self):
        return f"RemoteGraphExecutor(max_workers={self.max_workers})"