import React, { memo, useEffect, useState, useContext } from "react";
import {
  Handle,
  useUpdateNodeInternals,
  NodeToolbar,
  Position,
} from "@xyflow/react";
import {
  UpdateDataContext,
  SendCommandContext,
} from "./contexts";                      // ✅ no longer imports from App.tsx
import {
  OptionalLiteralSelect,
  STYLE_VARS as OLS_STYLE_VARS,
} from "./OptionalLiteralSelect";
import { parseLiteralType } from "./utils";
import { Checkbox }          from "./Checkbox";

import "./CustomNode.css";

// ---------------------------------------------------------------------------
// Style constants
// ---------------------------------------------------------------------------
export const STYLE_VARS = {
  inputHeight:        OLS_STYLE_VARS.inputHeight,
  inputFontSize:      OLS_STYLE_VARS.inputFontSize,
  inputWidth:         OLS_STYLE_VARS.inputWidth,
  labelFontSize:      10,
  labelNodeFontSize:  "bold" as const,
  labelMarginBottom:  "0.3em",
  labelTextAlign:     "center" as const,
  inputMarginLeft:    5,
  verticalRowSpacing: 20,
  customHandleTop:    30,
  highlightColor:     OLS_STYLE_VARS.highlightColor,
};

export const SELF_OFFSET = { top: 9, right: 9 };

// ---------------------------------------------------------------------------
// Node state colours
// ---------------------------------------------------------------------------
const STATE_COLORS: Record<string, string> = {
  NotRun:          "lightgray",
  Success:         "green",
  Failed:          "red",
  LoadedFromCache: "yellow",
};

// ---------------------------------------------------------------------------
// NodeData — mirrors Python GuiData dataclass
// ---------------------------------------------------------------------------
interface NodeData {
  label:              string;
  source_labels:      string[];
  target_labels:      string[];
  target_values:      (string | number | boolean | null)[];
  target_types:       string[];
  source_values:      (string | number | boolean | null)[];
  source_types:       string[];
  expanded:           boolean;
  is_group:           boolean;
  target_connected:   boolean[];
  forceToolbarVisible?: boolean;
  toolbarPosition?:    Position;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// CustomHandle
// ---------------------------------------------------------------------------
interface CustomHandleProps {
  position:     Position;
  type:         "source" | "target";
  index:        number;
  label:        string;
  highlighted:  boolean;
  isNodeType:   boolean;
  customStyle?: React.CSSProperties;
}

const CustomHandle = ({
  position,
  type,
  index,
  label,
  highlighted,
  isNodeType,
  customStyle,
}: CustomHandleProps) => {
  const offsetStyle: React.CSSProperties =
    position === Position.Left ? { left: -6 } : { right: -6 };

  return (
    <Handle
      key={`${position}-${index}-${label}`}
      type={type}
      position={position}
      id={label}
      className={isNodeType ? "node-type-handle" : undefined}
      {...(isNodeType ? { "data-nodetype": "true" } : {})}
      style={{
        top:
          index >= 0
            ? STYLE_VARS.customHandleTop + STYLE_VARS.verticalRowSpacing * index
            : undefined,
        backgroundColor: highlighted ? STYLE_VARS.highlightColor : undefined,
        ...offsetStyle,
        ...customStyle,
      }}
    />
  );
};

// ---------------------------------------------------------------------------
// NodeLabel — double-click to rename
// ---------------------------------------------------------------------------
interface NodeLabelProps {
  text:     string;
  onRename: (name: string) => void;
}

const NodeLabel = ({ text, onRename }: NodeLabelProps) => {
  const [editing, setEditing] = useState(false);
  const [value,   setValue]   = useState(text);

  useEffect(() => { setValue(text); }, [text]);

  const commit = () => {
    setEditing(false);
    if (value.trim() && value.trim() !== text) onRename(value.trim());
  };

  return (
    <div
      style={{
        fontWeight:   STYLE_VARS.labelNodeFontSize,
        marginBottom: STYLE_VARS.labelMarginBottom,
        textAlign:    STYLE_VARS.labelTextAlign,
        cursor:       "pointer",
      }}
      onDoubleClick={() => setEditing(true)}
    >
      {editing ? (
        <input
          type="text"
          value={value}
          autoFocus
          onChange={(e) => setValue(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => { if (e.key === "Enter") commit(); }}
          style={{
            width:     "100%",
            fontSize:  STYLE_VARS.inputFontSize,
            boxSizing: "border-box",
          }}
        />
      ) : (
        text
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// InputHandle
// ---------------------------------------------------------------------------
interface InputHandleProps {
  label:         string;
  type:          string;
  value:         string | number | boolean | null;
  index:         number;
  context:       NonNullable<React.ContextType<typeof UpdateDataContext>>;
  data:          NodeData;
  onHoverChange: (idx: number, state: boolean, side: string) => void;
  highlighted:   boolean;
}

const InputHandle = ({
  label,
  type,
  value,
  index,
  context,
  data,
  onHoverChange,
  highlighted = false,
}: InputHandleProps) => {
  const { optional, options, mode, baseType } = parseLiteralType(type);
  const isLiteral      = options.length > 0;
  const isNodeType     = type === "Node";
  const isConnected    = data.target_connected?.[index] ?? false;
  const isNonPrimitive = baseType === "nonprimitive" || type === "NonPrimitive";
  const isMandatory    = !isConnected && value === "NotData";
  const displayValue   = isMandatory ? "" : (value ?? "");

  const [editValue, setEditValue] = useState(String(displayValue));
  useEffect(() => { setEditValue(String(displayValue)); }, [displayValue]);

  const pushValue = (raw: unknown) => {
    const conv = convertInput(raw, type);
    context(data.label, index, conv.error ? raw : conv.value);
  };

  return (
    <div
      style={{
        height:         STYLE_VARS.inputHeight,
        fontSize:       STYLE_VARS.inputFontSize,
        display:        "flex",
        alignItems:     "center",
        flexDirection:  "row-reverse",
        justifyContent: "flex-end",
        marginBottom:   STYLE_VARS.verticalRowSpacing - STYLE_VARS.inputHeight,
      }}
      onMouseEnter={() => onHoverChange(index, true,  "left")}
      onMouseLeave={() => onHoverChange(index, false, "left")}
    >
      <span
        style={{
          marginLeft: STYLE_VARS.inputMarginLeft,
          opacity:    isConnected || isNonPrimitive ? 0.6 : 1,
          fontStyle:  isConnected || isNonPrimitive ? "italic" : "normal",
          color:      isNonPrimitive ? "gray" : "inherit",
          cursor:     isNonPrimitive ? "not-allowed" : "default",
        }}
        title={isNonPrimitive
          ? "Not editable — connect to a node with a matching output type."
          : ""}
      >
        {label}
        {isMandatory  && <span style={{ color: "red",   marginLeft: 2 }}> *</span>}
        {isConnected  && <span style={{ color: "green" }}> (connected)</span>}
      </span>

      <CustomHandle
        position={Position.Left}
        type="target"
        index={index}
        label={label}
        highlighted={highlighted}
        isNodeType={isNodeType}
      />

      {!isConnected && !isNonPrimitive && (
        optional || isLiteral ? (
          <OptionalLiteralSelect
            value={editValue || null}
            options={isLiteral ? (options as string[]) : []}
            onChange={(newVal, commit = false) => {
              setEditValue(newVal ?? "");
              if (commit) pushValue(newVal ?? "");
            }}
            highlighted={highlighted}
            showCheckbox={optional}
            mode={mode || (isLiteral ? "select" : "input")}
            inputType={
              baseType === "int" || baseType === "float" ? "number" : "text"
            }
            style={{
              width:           STYLE_VARS.inputWidth,
              boxSizing:       "border-box",
              border:          isMandatory ? "1px solid red"  : "1px solid #ccc",
              color:           isMandatory ? "gray"           : "black",
              backgroundColor: isMandatory ? "#fff8c4"        : "white",
            }}
            placeholder={isMandatory ? "required" : ""}
          />
        ) : type === "bool" ? (
          <div
            className="nodrag"
            draggable={false}
            style={{
              width:           STYLE_VARS.inputWidth,
              height:          STYLE_VARS.inputHeight,
              display:         "flex",
              alignItems:      "center",
              justifyContent:  "space-between",
              border:          isMandatory ? "1px solid red"  : "1px solid #ccc",
              backgroundColor: isMandatory ? "#fffacd"        : "white",
              cursor:          "pointer",
              paddingLeft:     "4px",
              boxSizing:       "border-box",
            }}
            onClick={() => pushValue(!value)}
          >
            <span style={{
              color:    isMandatory ? "gray" : "#888",
              fontSize: STYLE_VARS.inputFontSize,
            }}>
              {isMandatory ? "mandatory" : value ? "True" : "False"}
            </span>
            <Checkbox
              checked={!!value}
              inputHeight={STYLE_VARS.inputHeight}
              onToggle={() => pushValue(!value)}
            />
          </div>
        ) : (
          <input
            type={baseType === "int" || baseType === "float" ? "number" : "text"}
            step={baseType === "float" ? "any" : undefined}
            value={String(displayValue)}
            placeholder={isMandatory ? "mandatory" : ""}
            onChange={(e) => context(data.label, index, e.target.value)}
            onBlur={(e)   => pushValue(e.target.value.trim())}
            style={{
              width:           STYLE_VARS.inputWidth,
              height:          STYLE_VARS.inputHeight,
              fontSize:        STYLE_VARS.inputFontSize,
              border:          isMandatory ? "1px solid red"  : "1px solid #ccc",
              boxSizing:       "border-box",
              padding:         "0 4px",
              color:           isMandatory ? "gray"           : "black",
              backgroundColor: isMandatory ? "#fffacd"        : "white",
            }}
          />
        )
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// OutputHandle
// ---------------------------------------------------------------------------
interface OutputHandleProps {
  label:         string;
  index:         number;
  onHoverChange: (idx: number, state: boolean, side: string) => void;
  highlighted:   boolean;
  type:          string;
}

const OutputHandle = ({
  label,
  index,
  onHoverChange,
  highlighted,
  type,
}: OutputHandleProps) => (
  <div
    style={{
      height:       STYLE_VARS.inputHeight,
      fontSize:     STYLE_VARS.inputFontSize,
      textAlign:    "right",
      marginBottom: STYLE_VARS.verticalRowSpacing - STYLE_VARS.inputHeight,
    }}
    onMouseEnter={() => onHoverChange(index, true,  "right")}
    onMouseLeave={() => onHoverChange(index, false, "right")}
  >
    {label}
    <CustomHandle
      position={Position.Right}
      type="source"
      index={index}
      label={label}
      highlighted={highlighted}
      isNodeType={type === "Node"}
    />
  </div>
);

// ---------------------------------------------------------------------------
// NodeComponent
//
// CRITICAL: useModel() from @anywidget/react has been removed.
// It called useContext(AnyWidgetContext) which is not available inside
// ReactFlow's node renderer, causing "RenderContext not found".
//
// sendCommand is now read from SendCommandContext (provided by App.tsx).
// updateData is read from UpdateDataContext (also provided by App.tsx).
// Both contexts are defined in contexts.ts to avoid circular imports.
// ---------------------------------------------------------------------------
const NodeComponent: React.FC<{ data: NodeData }> = memo(({ data }) => {
  const updateNodeInternals = useUpdateNodeInternals();
  const sendCommand         = useContext(SendCommandContext);
  const context             = useContext(UpdateDataContext);

  const numHandles = Math.max(
    data.source_labels.length,
    data.target_labels.length,
  );
  const [hoverState, setHoverState] = useState<Record<string, boolean>>({});

  const handleHoverChange = (idx: number, state: boolean, side: string) =>
    setHoverState((prev) => ({ ...prev, [`${side}-${idx}`]: state }));

  useEffect(() => {
    for (let i = 0; i < numHandles; i++) {
      updateNodeInternals(`handle-${i}`);
    }
  }, [numHandles, updateNodeInternals]);

  // Guard: contexts must be provided
  if (!sendCommand) {
    return (
      <div style={errorCardStyle}>
        <strong>⚠ SendCommandContext missing</strong>
        <div style={{ color: "#8b92a5", fontSize: "10px" }}>
          Wrap &lt;ReactFlow&gt; in &lt;SendCommandContext.Provider&gt;
        </div>
      </div>
    );
  }
  if (!context) {
    return (
      <div style={errorCardStyle}>
        <strong>⚠ UpdateDataContext missing</strong>
        <div style={{ color: "#8b92a5", fontSize: "10px" }}>
          Wrap &lt;ReactFlow&gt; in &lt;UpdateDataContext.Provider&gt;
        </div>
      </div>
    );
  }

  const sendNodeCommand = (cmd: string) => sendCommand(cmd, data.label);

  const sendRenameCommand = (newName: string) =>
    sendCommand(
      "renameNode",
      JSON.stringify({ oldLabel: data.label, newLabel: newName }),
    );

  const selfIndex = data.source_labels.findIndex((l) => l === "self");

  return (
    <div style={{
      height:   STYLE_VARS.customHandleTop + numHandles * STYLE_VARS.verticalRowSpacing,
      position: "relative",
    }}>
      <NodeLabel text={data.label} onRename={sendRenameCommand} />

      {/* Self / run-status handle */}
      {selfIndex !== -1 && (
        <Handle
          type="source"
          position={Position.Right}
          id="self"
          style={{
            position:        "absolute",
            top:             SELF_OFFSET.top,
            right:           SELF_OFFSET.right,
            width:           16,
            height:          16,
            borderRadius:    "50%",
            border:          "2px solid black",
            backgroundColor: "white",
            display:         "flex",
            alignItems:      "center",
            justifyContent:  "center",
          }}
        >
          <div style={{
            width:           8,
            height:          8,
            borderRadius:    "50%",
            backgroundColor:
              STATE_COLORS[String(data.source_values[selfIndex])] ?? "white",
          }} />
        </Handle>
      )}

      {/* Port rows */}
      <div>
        {Array.from({ length: numHandles }).map((_, index) => (
          <div
            key={index}
            style={{
              display:        "flex",
              justifyContent: "space-between",
              alignItems:     "center",
            }}
          >
            {index < data.target_labels.length ? (
              <InputHandle
                label={data.target_labels[index]}
                type={data.target_types[index]}
                value={data.target_values[index]}
                index={index}
                context={context}
                data={data}
                onHoverChange={handleHoverChange}
                highlighted={hoverState[`left-${index}`] ?? false}
              />
            ) : <div />}

            {index < data.source_labels.length &&
             data.source_labels[index] !== "self" ? (
              <OutputHandle
                label={data.source_labels[index]}
                index={index}
                onHoverChange={handleHoverChange}
                highlighted={hoverState[`right-${index}`] ?? false}
                type={data.source_types[index]}
              />
            ) : <div />}
          </div>
        ))}
      </div>

      {/* Toolbar */}
      <NodeToolbar
        isVisible={data.forceToolbarVisible || undefined}
        position={data.toolbarPosition}
      >
        <button onClick={() => sendNodeCommand("run")}>Run</button>
        <button onClick={() => sendNodeCommand("source")}>Source</button>
        {data.is_group && (
          <>
            <button onClick={() =>
              sendNodeCommand(data.expanded ? "collapse" : "expand")
            }>
              {data.expanded ? "Collapse" : "Expand"}
            </button>
            <button onClick={() => sendNodeCommand("ungroup")}>Ungroup</button>
          </>
        )}
      </NodeToolbar>
    </div>
  );
});

NodeComponent.displayName = "CustomNode";

export default NodeComponent;

// ---------------------------------------------------------------------------
// Shared error card style
// ---------------------------------------------------------------------------
const errorCardStyle: React.CSSProperties = {
  padding:      "8px 10px",
  background:   "rgba(248,113,113,0.12)",
  border:       "1px solid rgba(248,113,113,0.35)",
  borderRadius: "6px",
  color:        "#f87171",
  fontFamily:   "monospace",
  fontSize:     "11px",
  minWidth:     "160px",
};

// ---------------------------------------------------------------------------
// Utility exports
// ---------------------------------------------------------------------------

export function unwrapOptionalType(typeStr: string): string {
  let cleaned = typeStr.replace(/['"]/g, "").trim();
  if (cleaned.toLowerCase().startsWith("optional[")) {
    cleaned = cleaned.substring("optional[".length, cleaned.length - 1).trim();
  }
  return cleaned.toLowerCase();
}

export function convertInput(
  value: unknown,
  inpType: string,
): { value: unknown; error?: boolean } {
  const base = unwrapOptionalType(inpType);
  switch (base) {
    case "int": {
      const i = parseInt(String(value), 10);
      return isNaN(i) ? { value, error: true } : { value: i };
    }
    case "float": {
      const f = parseFloat(String(value));
      return isNaN(f) ? { value, error: true } : { value: f };
    }
    default:
      return { value };
  }
}