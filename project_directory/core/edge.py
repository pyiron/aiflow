"""
Edge implementation for the graph system.
"""


class Edge:
    """Connection between specific ports of two nodes.

    Attributes:
        source: Name of source node
        sourceHandle: Output port on source node
        target: Name of target node
        targetHandle: Input port on target node
    """

    def __init__(self, source: str, sourceHandle: str, target: str, targetHandle: str):
        self.source = source
        self.sourceHandle = sourceHandle
        self.target = target
        self.targetHandle = targetHandle

    def asdict(self) -> dict:
        return {
            "source": self.source,
            "sourceHandle": self.sourceHandle,
            "target": self.target,
            "targetHandle": self.targetHandle,
        }
