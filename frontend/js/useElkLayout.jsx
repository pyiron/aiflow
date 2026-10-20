/* --------------------------------------------------------------
   Layout helper for React-Flow using ELK (layered, right-to-left)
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

// ---------------------------------------------------------------------------
// Safe id encoding — ELK treats ":" as a hierarchy separator.
// Encode "::" in node/port ids to avoid mis-parsing.
// ---------------------------------------------------------------------------
function safeId(id) {
  return (id ?? "").replace(/::/g, "__CC__");
}

function safePortId(nodeId, side, handle) {
  return `${safeId(nodeId)}_${side}_${safeId(handle ?? "")}`;
}

export async function getLayoutedNodes(nodes, edges, dbg) {

  // ── ENTRY DEBUG ──────────────────────────────────────────────────────────
  dbg.log("info", `[ELK] getLayoutedNodes called: ${nodes.length} nodes, ${edges.length} edges`);

  // Log all nodes
  nodes.forEach((n, i) => {
    const isProxy = n.id.includes("::");
    dbg.log("info",
      `[ELK] node[${i}]: id="${n.id}" type="${n.type ?? "?"}" ` +
      `parentId="${n.parentId ?? "-"}" isProxy=${isProxy} ` +
      `w=${n.width ?? n.style?.width ?? "?"} h=${n.height ?? n.style?.height ?? "?"} ` +
      `src_labels=${JSON.stringify(n.data?.source_labels ?? [])} ` +
      `tgt_labels=${JSON.stringify(n.data?.target_labels ?? [])}`
    );
  });

  // Log all edges
  edges.forEach((e, i) => {
    const srcIsProxy = (e.source ?? "").includes("::");
    const tgtIsProxy = (e.target ?? "").includes("::");
    dbg.log("info",
      `[ELK] edge[${i}]: id="${e.id}" ` +
      `${e.source}[${e.sourceHandle}] → ${e.target}[${e.targetHandle}] ` +
      `srcIsProxy=${srcIsProxy} tgtIsProxy=${tgtIsProxy}`
    );
  });

  /* --------------------------------------------------------------
     1️⃣  ELK configuration
     -------------------------------------------------------------- */
  const layoutOptions = {
    "elk.algorithm":                             "layered",
    "elk.direction":                             "RIGHT",
    "elk.layered.spacing.edgeNodeBetweenLayers": "40",
    "elk.spacing.nodeNode":                      "40",
    "elk.layered.nodePlacement.strategy":        "SIMPLE",
    "elk.portConstraints":                       "FIXED_ORDER",
    "hierarchyHandling":                         "INCLUDE_CHILDREN",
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

  dbg.log("info", `[ELK] childrenMap keys: ${JSON.stringify(Object.keys(childrenMap))}`);
  Object.entries(childrenMap).forEach(([pid, kids]) => {
    dbg.log("info", `[ELK]   parent="${pid}" children=${JSON.stringify(kids)}`);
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
  const isolatedNodes  = nodes.filter((n) => !connectedIds.has(n.id));

  dbg.log("info", `[ELK] connectedNodes: ${connectedNodes.length}, isolatedNodes: ${isolatedNodes.length}`);
  dbg.log("info", `[ELK] connectedIds: ${JSON.stringify([...connectedIds])}`);

  /* --------------------------------------------------------------
     4️⃣  Port builder
     -------------------------------------------------------------- */
  function buildPorts(n) {
    const isProxy = n.id.includes("::");

    if (isProxy) {
      const ports = [
        { id: safePortId(n.id, "t", "in"),  layoutOptions: { side: "WEST" } },
        { id: safePortId(n.id, "s", "out"), layoutOptions: { side: "EAST" } },
      ];
      dbg.log("info",
        `[ELK] buildPorts PROXY "${n.id}" → ` +
        `[${ports.map((p) => p.id).join(", ")}]`
      );
      return ports;
    }

    const tgtPorts = (n.data?.target_labels ?? [])
      .slice()
      .reverse()
      .map((p) => ({
        id:            safePortId(n.id, "t", p),
        layoutOptions: { side: "WEST" },
      }));

    const srcPorts = (n.data?.source_labels ?? []).map((p) => ({
      id:            safePortId(n.id, "s", p),
      layoutOptions: { side: "EAST" },
    }));

    const allPorts = [...tgtPorts, ...srcPorts];
    dbg.log("info",
      `[ELK] buildPorts "${n.id}" → [${allPorts.map((p) => p.id).join(", ")}]`
    );
    return allPorts;
  }

  /* --------------------------------------------------------------
     5️⃣  ELK node builder
     -------------------------------------------------------------- */
  function buildElkNode(n) {
    const hasChildren = (childrenMap[n.id] || []).length > 0;
    const isProxy     = n.id.includes("::");

    const elkNode = {
      id:         safeId(n.id),
      properties: { "org.eclipse.elk.portConstraints": "FIXED_ORDER" },
      ports:      buildPorts(n),
    };

    if (hasChildren) {
      elkNode.layoutOptions = {
        "elk.nodeSize.constraints": "COMPUTE_PADDING",
        "elk.padding":              "[top=40.0,left=20.0,bottom=20.0,right=20.0]",
      };
      const nested = buildElkChildren(n.id);
      if (nested) elkNode.children = nested;
      dbg.log("info",
        `[ELK] buildElkNode GROUP "${n.id}" → safeId="${safeId(n.id)}" ` +
        `children=${nested?.length ?? 0}`
      );
    } else {
      elkNode.width  = n.style?.width  ?? n.width  ?? (isProxy ? 120 : 150);
      elkNode.height = n.style?.height ?? n.height ?? (isProxy ?  30 :  50);
      dbg.log("info",
        `[ELK] buildElkNode LEAF "${n.id}" → safeId="${safeId(n.id)}" ` +
        `isProxy=${isProxy} w=${elkNode.width} h=${elkNode.height}`
      );
    }

    return elkNode;
  }

  function buildElkChildren(parentId) {
    const children = childrenMap[parentId] || [];
    if (children.length === 0) return undefined;
    dbg.log("info", `[ELK] buildElkChildren for "${parentId}": ${JSON.stringify(children)}`);
    return children.map((cid) => buildElkNode(nodeById[cid]));
  }

  /* --------------------------------------------------------------
     6️⃣  Assemble ELK graph
     -------------------------------------------------------------- */
  const topLevelNodes = (connectedNodes.length > 0 ? connectedNodes : nodes)
    .filter((n) => !n.parentId);

  dbg.log("info", `[ELK] topLevelNodes: ${topLevelNodes.map((n) => n.id).join(", ")}`);

  // Build edge list with full debug
  const elkEdges = edges.map((e, i) => {
    const srcIsProxy = (e.source ?? "").includes("::");
    const tgtIsProxy = (e.target ?? "").includes("::");

    const srcHandle = srcIsProxy ? "out" : (e.sourceHandle ?? "");
    const tgtHandle = tgtIsProxy ? "in"  : (e.targetHandle ?? "");

    const srcPortId = safePortId(e.source, "s", srcHandle);
    const tgtPortId = safePortId(e.target, "t", tgtHandle);

    dbg.log("info",
      `[ELK] elkEdge[${i}]: "${e.source}"[${e.sourceHandle}] → "${e.target}"[${e.targetHandle}]`
    );
    dbg.log("info",
      `[ELK]   srcIsProxy=${srcIsProxy} tgtIsProxy=${tgtIsProxy}`
    );
    dbg.log("info",
      `[ELK]   srcPortId="${srcPortId}" tgtPortId="${tgtPortId}"`
    );

    return {
      id:      `e_${e.id}`,
      sources: [srcPortId],
      targets: [tgtPortId],
    };
  });

  const elkGraph = {
    id: "root",
    layoutOptions,
    children: topLevelNodes.map(buildElkNode),
    edges:    elkEdges,
  };

  // Log the full ELK graph structure
  dbg.log("info", `[ELK] elkGraph children (top-level): ${elkGraph.children.map((c) => c.id).join(", ")}`);
  elkGraph.children.forEach((c) => {
    dbg.log("info", `[ELK]   child "${c.id}" ports: [${(c.ports ?? []).map((p) => p.id).join(", ")}]`);
    if (c.children) {
      c.children.forEach((cc) => {
        dbg.log("info",
          `[ELK]     grandchild "${cc.id}" ports: [${(cc.ports ?? []).map((p) => p.id).join(", ")}]`
        );
      });
    }
  });
  dbg.log("info", `[ELK] elkGraph edges: ${elkEdges.length}`);
  elkEdges.forEach((e, i) => {
    dbg.log("info", `[ELK]   elkEdge[${i}]: sources=${JSON.stringify(e.sources)} targets=${JSON.stringify(e.targets)}`);
  });

  downloadJSON(elkGraph, "elkGraph_input.json");

  /* --------------------------------------------------------------
     7️⃣  Run ELK layout
     -------------------------------------------------------------- */
  let layoutedGraph = elkGraph;
  if (connectedNodes.length > 0) {
    try {
      dbg.log("info", "[ELK] Calling elk.layout()...");
      layoutedGraph = await elk.layout(elkGraph);
      dbg.log("info", "[ELK] elk.layout() completed successfully");
    } catch (err) {
      const msg   = err instanceof Error ? err.message : String(err);
      const stack = err instanceof Error ? (err.stack ?? "") : "";
      dbg.log("error", `[ELK] elk.layout() FAILED: ${msg}`);
      dbg.log("error", `[ELK] stack: ${stack.split("\n").slice(0, 8).join(" | ")}`);
      // Fall back to unpositioned nodes
    }
  }

  downloadJSON(layoutedGraph, "elkGraph_output.json");

  /* --------------------------------------------------------------
     8️⃣  Flatten ELK result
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

  dbg.log("info", `[ELK] flattenGraph: ${layoutedConnected.length} nodes`);
  layoutedConnected.forEach((n) => {
    dbg.log("info",
      `[ELK]   flat: safeId="${n.id}" x=${n.x ?? "?"} y=${n.y ?? "?"} ` +
      `w=${n.width ?? "?"} h=${n.height ?? "?"}`
    );
  });

  // Build reverse map: safeId → original id
  const safeToOriginal = Object.fromEntries(
    nodes.map((n) => [safeId(n.id), n.id])
  );
  dbg.log("info", `[ELK] safeToOriginal map: ${JSON.stringify(safeToOriginal)}`);

  // Index layouted by safe id
  const layoutedBySafeId = Object.fromEntries(
    layoutedConnected.map((n) => [n.id, n])
  );
  dbg.log("info", `[ELK] layoutedBySafeId keys: ${JSON.stringify(Object.keys(layoutedBySafeId))}`);

  /* --------------------------------------------------------------
     9️⃣  Bounding box for isolated nodes
     -------------------------------------------------------------- */
  const maxX =
    layoutedConnected.length > 0
      ? Math.max(...layoutedConnected.map((n) => (n.x ?? 0) + (n.width ?? 150)))
      : 0;

  const EXTRA_SPACING = 200;

  /* --------------------------------------------------------------
     🔟  Build final React-Flow node array
     -------------------------------------------------------------- */
  const finalNodes = nodes.map((node) => {
    if (connectedIds.has(node.id)) {
      const safe    = safeId(node.id);
      const elkNode = layoutedBySafeId[safe];

      if (!elkNode) {
        dbg.log("warn", `[ELK] no ELK result for "${node.id}" (safe="${safe}")`);
      }

      const hasChildren = (childrenMap[node.id] || []).length > 0;
      const isProxy     = node.id.includes("::");
      const isInputProxy = node.id.includes("::input::");

      const baseWidth  = elkNode?.width  ?? node.style?.width  ?? (isProxy ? 120 : 150);
      const baseHeight = elkNode?.height ?? node.style?.height ?? (isProxy ?  30 :  50);

      const height =
        !hasChildren && !isProxy && node.data?.expanded
          ? baseHeight + 30
          : baseHeight;

      // Proxy nodes: no yOffset (they sit at group-relative coordinates)
      // Child nodes: yOffset=30 for the group header
      const yOffset = (node.parentId && !isProxy) ? 30 : 0;

      if (isProxy) {
        // Force proxy nodes flush with the group left/right border.
        // Find parent group width from ELK output.
        const parentElk = node.parentId
          ? layoutedBySafeId[safeId(node.parentId)]
          : null;
        const groupWidth = parentElk?.width ?? 1200;

        const forcedX = isInputProxy ? 0 : (groupWidth - baseWidth);
        const forcedY = (elkNode?.y ?? 0);

        dbg.log("info",
          `[ELK] proxy "${node.id}" forcedX=${forcedX} forcedY=${forcedY} ` +
          `groupWidth=${groupWidth} baseWidth=${baseWidth}`
        );

        return {
          ...node,
          width:  baseWidth,
          height,
          style: {
            ...node.style,
            width:  baseWidth,
            height,
          },
          position: {
            x: forcedX,
            y: forcedY,
          },
        };
      }

      return {
        ...node,
        width:  baseWidth,
        height,
        style: {
          ...node.style,
          width:  baseWidth,
          height,
        },
        position: {
          x: elkNode?.x ?? 0,
          y: (elkNode?.y ?? 0) + yOffset,
        },
      };
    }

    // Isolated node
    const isoIndex  = isolatedNodes.findIndex((n) => n.id === node.id);
    const isoWidth  = node.style?.width  ?? 150;
    const isoHeight = node.style?.height ?? 50;

    return {
      ...node,
      width:  isoWidth,
      height: isoHeight,
      style: {
        ...node.style,
        width:  isoWidth,
        height: isoHeight,
      },
      position: {
        x: maxX + EXTRA_SPACING,
        y: isoIndex * 100,
      },
    };
  });

  dbg.log("info", `[ELK] finalNodes complete: ${finalNodes.length} nodes`);
  finalNodes.forEach((node, i) => {
    const name   = node.data?.label ?? node.id ?? "(unnamed)";
    const pos    = node.position ?? { x: 0, y: 0 };
    dbg.log("info",
      `[ELK]   final[${i}]: id="${node.id}" label="${name}" ` +
      `pos=(${pos.x},${pos.y}) size=${node.width}x${node.height}`
    );
  });

  return finalNodes;
}