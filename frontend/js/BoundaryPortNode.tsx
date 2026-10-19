/**
 * BoundaryPortNode.tsx
 *
 * Renders a group boundary port as a visual proxy node inside an expanded
 * GroupNode.  The node shows the port label and provides connection handles
 * on both sides so that:
 *
 *   Input proxy:
 *     LEFT  handle (target)  ← receives the external incoming edge
 *     RIGHT handle (source)  → connects via synthetic edge to the child node
 *
 *   Output proxy:
 *     LEFT  handle (target)  ← receives the synthetic edge from the child node
 *     RIGHT handle (source)  → connects to the external outgoing edge
 *
 * Both handles are non-connectable (isConnectable=false) because their edges
 * are managed exclusively by the Python backend.
 */

import React, { memo, useEffect } from "react";
import { Handle, Position, useUpdateNodeInternals, type NodeProps } from "@xyflow/react";

interface BoundaryPortData {
  label:         string;
  is_input:      boolean;
  group_label:   string;
  internal_node: string;
  internal_port: string;
}

const PROXY_HANDLE: React.CSSProperties = {
  width:        8,
  height:       8,
  background:   "#6366f1",
  border:       "1.5px solid #818cf8",
  borderRadius: "50%",
};

const BoundaryPortNode: React.FC<NodeProps> = memo(({ data, id }) => {
  const d = data as unknown as BoundaryPortData;
  const isInput = d.is_input;
  const updateNodeInternals = useUpdateNodeInternals();

  // Register handles with React Flow after mount and on id change.
  // Without this, React Flow cannot route edges to/from these handles.
  useEffect(() => {
    updateNodeInternals(id);
  }, [id, updateNodeInternals]);

  return (
    <div
      style={{
        display:        "flex",
        alignItems:     "center",
        justifyContent: isInput ? "flex-start" : "flex-end",
        width:          "100%",
        height:         "100%",
        padding:        "0 10px",
        boxSizing:      "border-box",
        position:       "relative",
        userSelect:     "none",
      }}
    >
      {/* Left handle — target for both input and output proxies */}
      <Handle
        type="target"
        position={Position.Left}
        id="in"
        isConnectable={false}
        style={{ ...PROXY_HANDLE, position: "absolute", left: -4 }}
      />

      {/* Port label */}
      <span
        style={{
          fontSize:      "11px",
          fontWeight:    600,
          fontStyle:     "italic",
          color:         "#6366f1",
          flex:          1,
          textAlign:     isInput ? "left" : "right",
          overflow:      "hidden",
          whiteSpace:    "nowrap",
          textOverflow:  "ellipsis",
          pointerEvents: "none",
        }}
        title={
          `${isInput ? "Input" : "Output"} boundary: ${d.label}\n` +
          `→ ${d.internal_node}.${d.internal_port}`
        }
      >
        {d.label}
      </span>

      {/* Right handle — source for both input and output proxies */}
      <Handle
        type="source"
        position={Position.Right}
        id="out"
        isConnectable={false}
        style={{ ...PROXY_HANDLE, position: "absolute", right: -4 }}
      />
    </div>
  );
});

BoundaryPortNode.displayName = "BoundaryPortNode";
export default BoundaryPortNode;