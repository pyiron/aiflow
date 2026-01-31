import sys
sys.path.append('.')
from core.graph import Graph, Node, Edge

# Create nodes
bulk = Node("bulk")
bulk.add_output("out")
repeat_1 = Node("repeat_1")
repeat_1.add_input("in")
repeat_1.add_output("out")
repeat_2 = Node("repeat_2")
repeat_2.add_input("in")
repeat_2.add_output("out")
plot = Node("plot")
plot.add_input("in")

# Build graph
g = Graph()
for n in [bulk, repeat_1, repeat_2, plot]:
    g.add_node(n)

# Connect nodes: bulk -> repeat_1 -> repeat_2 -> plot
g.add_edge(Edge("bulk", "out", "repeat_1", "in"))
g.add_edge(Edge("repeat_1", "out", "repeat_2", "in"))
g.add_edge(Edge("repeat_2", "out", "plot", "in"))

# Group bulk and repeat_1
group = g.group_nodes(["bulk", "repeat_1"])

# Expand and collapse
g.expand(group.label)
g.collapse(group.label)

# After collapse, check for edge from group to repeat_2
edges = [(e.source, e.sourceHandle, e.target, e.targetHandle) for e in g.edges]
print("Edges after collapse:", edges)
print("Group label:", group.label)
print("Group exists:", group.label in g.nodes)
print("Edge from group to repeat_2 present:",
      any(e[0] == group.label and e[2] == "repeat_2" for e in edges))
