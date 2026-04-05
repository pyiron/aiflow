/* --------------------------------------------------------------
   Layout helper for React‑Flow using ELK (layered, right‑to‑left)
   -------------------------------------------------------------- */

import ELK from "elkjs/lib/elk.bundled.js";

const DEBUG_ELK = false;

function downloadJSON(data, filename) {
  if (!DEBUG_ELK) return;

  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();

  setTimeout(() => {
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, 0);
}

export async function getLayoutedNodes(nodes, edges, dbg) {
  /* --------------------------------------------------------------
     1️⃣  ELK configuration
     -------------------------------------------------------------- */
  const layoutOptions = {
    "elk.algorithm": "layered",
    "elk.direction": "RIGHT",
    "elk.layered.spacing.edgeNodeBetweenLayers": "40",
    "elk.spacing.nodeNode": "40",
    "elk.layered.nodePlacement.strategy": "SIMPLE",
    "elk.portConstraints": "FIXED_ORDER",
    "hierarchyHandling": "INCLUDE_CHILDREN",
  };

  const elk = new ELK();

  /* --------------------------------------------------------------
     2️⃣  Helper maps
     -------------------------------------------------------------- */
  const nodeById = Object.fromEntries(nodes.map((n) => [n.id, n]));

  const childrenMap = {};
  nodes.forEach((n) => {
    if (n.parentId) {
      childrenMap[n.parentId] = childrenMap[n.parentId] || [];
      childrenMap[n.parentId].push(n.id);
    }
  });

  /* --------------------------------------------------------------
     3️⃣  Connected component detection
     -------------------------------------------------------------- */
  const connectedIds = new Set(edges.flatMap((e) => [e.source, e.target]));
  Object.keys(childrenMap).forEach((pid) => connectedIds.add(pid));

  const expandConnected = (id) => {
    let cur = nodeById[id];
    while (cur?.parentId) {
      connectedIds.add(cur.parentId);
      cur = nodeById[cur.parentId];
    }
    const walkChildren = (parentId) => {
      (childrenMap[parentId] || []).forEach((childId) => {
        connectedIds.add(childId);
        walkChildren(childId);
      });
    };
    walkChildren(id);
  };

  [...connectedIds].forEach(expandConnected);

  const connectedNodes = nodes.filter((n) => connectedIds.has(n.id));
  const isolatedNodes = nodes.filter((n) => !connectedIds.has(n.id));

  /* --------------------------------------------------------------
     4️⃣  Recursive ELK child builder
     -------------------------------------------------------------- */
  const buildElkChildren = (parentId) => {
    const children = childrenMap[parentId] || [];
    if (children.length === 0) return undefined;

    return children.map((cid) => {
      const cNode = nodeById[cid];
      const hasChildren = (childrenMap[cNode.id] || []).length > 0;

      const elkNode = {
        id: cNode.id,
        properties: {
          "org.eclipse.elk.portConstraints": "FIXED_ORDER",
        },
        ports: [
          ...(cNode.data?.target_labels ?? [])
            .slice()
            .reverse()
            .map((p) => ({
              id: `${cNode.id}_t_${p}`,
              layoutOptions: { side: "WEST" },
            })),
          ...(cNode.data?.source_labels ?? []).map((p) => ({
            id: `${cNode.id}_s_${p}`,
            layoutOptions: { side: "EAST" },
          })),
        ],
      };

      if (hasChildren) {
        elkNode.layoutOptions = {
          "elk.nodeSize.constraints": "COMPUTE_PADDING",
          "elk.padding": "[top=40.0,left=20.0,bottom=20.0,right=20.0]",
        };
        const nestedChildren = buildElkChildren(cNode.id);
        if (nestedChildren) elkNode.children = nestedChildren;
      } else {
        elkNode.width = cNode.style?.width ?? 150;
        elkNode.height = cNode.style?.height ?? 50;
      }

      return elkNode;
    });
  };

  /* --------------------------------------------------------------
     5️⃣  Assemble ELK graph
     -------------------------------------------------------------- */
  const topLevelNodes = (connectedNodes.length > 0 ? connectedNodes : nodes)
    .filter((n) => !n.parentId);

  const elkGraph = {
    id: "root",
    layoutOptions,
    children: topLevelNodes.map((n) => {
      const hasChildren = (childrenMap[n.id] || []).length > 0;

      const elkNode = {
        id: n.id,
        properties: {
          "org.eclipse.elk.portConstraints": "FIXED_ORDER",
        },
        ports: [
          ...(n.data?.target_labels ?? [])
            .slice()
            .reverse()
            .map((p) => ({
              id: `${n.id}_t_${p}`,
              layoutOptions: { side: "WEST" },
            })),
          ...(n.data?.source_labels ?? []).map((p) => ({
            id: `${n.id}_s_${p}`,
            layoutOptions: { side: "EAST" },
          })),
        ],
      };

      if (hasChildren) {
        elkNode.layoutOptions = {
          "elk.nodeSize.constraints": "COMPUTE_PADDING",
          "elk.padding": "[top=40.0,left=20.0,bottom=20.0,right=20.0]",
        };
        const nestedChildren = buildElkChildren(n.id);
        if (nestedChildren) elkNode.children = nestedChildren;
      } else {
        elkNode.width = n.style?.width ?? 150;
        elkNode.height = n.style?.height ?? 50;
      }

      return elkNode;
    }),

    edges: edges.map((e) => ({
      id: `e_${e.id}`,
      sources: [`${e.source}_s_${e.sourceHandle ?? ""}`.replace(/_s_$/, "_s_")],
      targets: [`${e.target}_t_${e.targetHandle ?? ""}`.replace(/_t_$/, "_t_")],
    })),
  };

  /* --------------------------------------------------------------
     6️⃣  Debug dump – before layout
     -------------------------------------------------------------- */
  downloadJSON(elkGraph, "elkGraph_input.json");

  /* --------------------------------------------------------------
     7️⃣  Run ELK layout
     -------------------------------------------------------------- */
  const layoutedGraph =
    connectedNodes.length > 0 ? await elk.layout(elkGraph) : elkGraph;

  /* --------------------------------------------------------------
     8️⃣  Debug dump – after layout
     -------------------------------------------------------------- */
  downloadJSON(layoutedGraph, "elkGraph_output.json");

  /* --------------------------------------------------------------
     9️⃣  Flatten ELK result
     -------------------------------------------------------------- */
  const flattenGraph = (graph) => {
    const result = [];
    const walk = (node) => {
      if (node.id !== "root") result.push(node);
      if (node.children) node.children.forEach(walk);
    };
    walk(graph);
    return result;
  };

  const layoutedConnected = flattenGraph(layoutedGraph);

  dbg.log("info", "ELK layouted nodes (raw from ELK):");
  layoutedConnected.forEach((n) => {
    dbg.log(
      "info",
      `  elk raw: id="${n.id}" x=${n.x} y=${n.y} w=${n.width} h=${n.height}`
    );
  });

  /* --------------------------------------------------------------
     🔟  Bounding box for isolated node placement
     -------------------------------------------------------------- */
  const maxX =
    layoutedConnected.length > 0
      ? Math.max(...layoutedConnected.map((n) => (n.x ?? 0) + (n.width ?? 150)))
      : 0;

  const EXTRA_SPACING = 200;

  /* --------------------------------------------------------------
     1️⃣1️⃣  Build final React‑Flow node array
     -------------------------------------------------------------- */
  const finalNodes = nodes.map((node) => {
    if (connectedIds.has(node.id)) {
      const elkNode = layoutedConnected.find((lg) => lg.id === node.id) ?? {};
      const hasChildren = (childrenMap[node.id] || []).length > 0;

      const baseWidth = elkNode.width ?? node.style?.width ?? 150;
      const baseHeight = elkNode.height ?? node.style?.height ?? 50;

      // Only apply the "expanded" bonus height to leaf nodes –
      // parent nodes are already correctly sized by ELK.
      const height =
        !hasChildren && node.data?.expanded ? baseHeight + 30 : baseHeight;

      // Children inside a group need a Y offset for the group header.
      const yOffset = node.parentId ? 30 : 0;

      return {
        ...node,
        // ✅ Write to BOTH top-level fields (used by React Flow for
        //    group/parent sizing) AND style (used by custom node
        //    renderers and CSS).
        width: baseWidth,
        height,
        style: {
          ...node.style,
          width: baseWidth,
          height,
        },
        position: {
          x: elkNode.x ?? 0,
          y: (elkNode.y ?? 0) + yOffset,
        },
      };
    }

    // Isolated node
    const isoIndex = isolatedNodes.findIndex((n) => n.id === node.id);
    const isoWidth = node.style?.width ?? 150;
    const isoHeight = node.style?.height ?? 50;

    return {
      ...node,
      // ✅ Same dual-write for isolated nodes.
      width: isoWidth,
      height: isoHeight,
      style: {
        ...node.style,
        width: isoWidth,
        height: isoHeight,
      },
      position: {
        x: maxX + EXTRA_SPACING,
        y: isoIndex * 100,
      },
    };
  });

  /* --------------------------------------------------------------
     Debug logging – read from node.style (source of truth)
     -------------------------------------------------------------- */
  dbg.log("info", `ELK finalNodes: ${finalNodes.length} nodes`);
  finalNodes.forEach((node, i) => {
    const name = node.data?.label ?? node.id ?? "(unnamed)";
    const pos = node.position ?? { x: 0, y: 0 };
    // ✅ Read from top-level width/height which we now always populate
    const width = node.width ?? 0;
    const height = node.height ?? 0;
    dbg.log(
      "info",
      `  finalNode[${i}]: name="${name}" pos=(${pos.x}, ${pos.y}) size=${width}x${height}`
    );
  });

  return finalNodes;
}