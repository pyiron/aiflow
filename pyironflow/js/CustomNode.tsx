import React, { memo, useEffect, useState, useContext } from "react";
import {
  Handle,
  useUpdateNodeInternals,
  NodeToolbar,
  Position,
} from "@xyflow/react";
import { UpdateDataContext, SendCommandContext } from "./contexts";
import {
  OptionalLiteralSelect,
  STYLE_VARS as OLS_STYLE_VARS,
} from "./OptionalLiteralSelect";
import { parseLiteralType } from "./utils";
import { Checkbox } from "./Checkbox";
import {
  COLOR,
  FIELD,
  FONT,
  HANDLE,
  NODE_LAYOUT,
  NODE_STATE_COLOR,
  ERROR_CARD_STYLE,
} from "./theme";

import "./CustomNode.css";

// ---------------------------------------------------------------------------
// NodeData — mirrors Python GuiData dataclass
// ---------------------------------------------------------------------------
interface NodeData {
  label:               string;
  source_labels:       string[];
  target_labels:       string[];
  target_values:       (string | number | boolean | null)[];
  target_types:        string[];
  source_values:       (string | number | boolean | null)[];
  source_types:        string[];
  expanded:            boolean;
  is_group:            boolean;
  target_connected:    boolean[];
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
        top: index >= 0
          ? NODE_LAYOUT.handleTop + NODE_LAYOUT.verticalRowSpacing * index
          : undefined,
        backgroundColor: highlighted ? HANDLE.highlightColor : undefined,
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
        fontWeight:   FONT.labelWeight,
        marginBottom: FONT.labelMarginBottom,
        textAlign:    FONT.labelAlign,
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
            fontSize:  FONT.inputSize,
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

  // Derive input border/color/background from field state
  const fieldBorder = isMandatory ? FIELD.mandatoryBorder : FIELD.normalBorder;
  const fieldColor  = isMandatory ? FIELD.mandatoryColor  : FIELD.normalColor;
  const fieldBg     = isMandatory ? FIELD.mandatoryBackground : FIELD.normalBackground;

  return (
    <div
      style={{
        height:         NODE_LAYOUT.inputHeight,
        fontSize:       FONT.inputSize,
        display:        "flex",
        alignItems:     "center",
        flexDirection:  "row-reverse",
        justifyContent: "flex-end",
        marginBottom:   NODE_LAYOUT.verticalRowSpacing - NODE_LAYOUT.inputHeight,
      }}
      onMouseEnter={() => onHoverChange(index, true,  "left")}
      onMouseLeave={() => onHoverChange(index, false, "left")}
    >
      {/* Port label */}
      <span
        style={{
          marginLeft: NODE_LAYOUT.inputMarginLeft,
          opacity:    isConnected || isNonPrimitive ? FIELD.connectedOpacity : 1,
          fontStyle:  isConnected || isNonPrimitive ? FIELD.connectedFontStyle : "normal",
          color:      isNonPrimitive ? FIELD.nonPrimitiveColor : "inherit",
          cursor:     isNonPrimitive ? "not-allowed" : "default",
        }}
        title={
          isNonPrimitive
            ? "Not editable — connect to a node with a matching output type."
            : ""
        }
      >
        {label}
        {isMandatory && (
          <span style={{ color: COLOR.error, marginLeft: 2 }}> *</span>
        )}
        {isConnected && (
          <span style={{ color: COLOR.successLight }}> (connected)</span>
        )}
      </span>

      {/* Handle dot */}
      <CustomHandle
        position={Position.Left}
        type="target"
        index={index}
        label={label}
        highlighted={highlighted}
        isNodeType={isNodeType}
      />

      {/* Input widget — only shown when not connected and not non-primitive */}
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
              width:           NODE_LAYOUT.inputWidth,
              boxSizing:       "border-box",
              border:          fieldBorder,
              color:           fieldColor,
              backgroundColor: fieldBg,
            }}
            placeholder={isMandatory ? "required" : ""}
          />
        ) : type === "bool" ? (
          <div
            className="nodrag"
            draggable={false}
            style={{
              width:           NODE_LAYOUT.inputWidth,
              height:          NODE_LAYOUT.inputHeight,
              display:         "flex",
              alignItems:      "center",
              justifyContent:  "space-between",
              border:          fieldBorder,
              backgroundColor: fieldBg,
              cursor:          "pointer",
              paddingLeft:     "4px",
              boxSizing:       "border-box",
            }}
            onClick={() => pushValue(!value)}
          >
            <span style={{ color: isMandatory ? FIELD.mandatoryColor : COLOR.gray500, fontSize: FONT.inputSize }}>
              {isMandatory ? "mandatory" : value ? "True" : "False"}
            </span>
            <Checkbox
              checked={!!value}
              inputHeight={NODE_LAYOUT.inputHeight}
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
              width:           NODE_LAYOUT.inputWidth,
              height:          NODE_LAYOUT.inputHeight,
              fontSize:        FONT.inputSize,
              border:          fieldBorder,
              boxSizing:       "border-box",
              padding:         "0 4px",
              color:           fieldColor,
              backgroundColor: fieldBg,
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
      height:       NODE_LAYOUT.inputHeight,
      fontSize:     FONT.inputSize,
      textAlign:    "right",
      marginBottom: NODE_LAYOUT.verticalRowSpacing - NODE_LAYOUT.inputHeight,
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

  if (!sendCommand) {
    return (
      <div style={ERROR_CARD_STYLE}>
        <strong>⚠ SendCommandContext missing</strong>
        <div style={{ color: COLOR.darkTextSub, fontSize: `${FONT.inputSize}px` }}>
          Wrap &lt;ReactFlow&gt; in &lt;SendCommandContext.Provider&gt;
        </div>
      </div>
    );
  }
  if (!context) {
    return (
      <div style={ERROR_CARD_STYLE}>
        <strong>⚠ UpdateDataContext missing</strong>
        <div style={{ color: COLOR.darkTextSub, fontSize: `${FONT.inputSize}px` }}>
          Wrap &lt;ReactFlow&gt; in &lt;UpdateDataContext.Provider&gt;
        </div>
      </div>
    );
  }

  const sendNodeCommand  = (cmd: string) => sendCommand(cmd, data.label);
  const sendRenameCommand = (newName: string) =>
    sendCommand(
      "renameNode",
      JSON.stringify({ oldLabel: data.label, newLabel: newName }),
    );

  const selfIndex = data.source_labels.findIndex((l) => l === "self");

  return (
    <div
      style={{
        height:   NODE_LAYOUT.handleTop + numHandles * NODE_LAYOUT.verticalRowSpacing,
        position: "relative",
      }}
    >
      <NodeLabel text={data.label} onRename={sendRenameCommand} />

      {/* Self / run-status handle */}
      {selfIndex !== -1 && (
        <Handle
          type="source"
          position={Position.Right}
          id="self"
          style={{
            position:        "absolute",
            top:             NODE_LAYOUT.selfHandleOffset.top,
            right:           NODE_LAYOUT.selfHandleOffset.right,
            width:           16,
            height:          16,
            borderRadius:    "50%",
            border:          `2px solid ${COLOR.gray900}`,
            backgroundColor: COLOR.white,
            display:         "flex",
            alignItems:      "center",
            justifyContent:  "center",
          }}
        >
          <div
            style={{
              width:           8,
              height:          8,
              borderRadius:    "50%",
              backgroundColor:
                NODE_STATE_COLOR[String(data.source_values[selfIndex])] ?? COLOR.white,
            }}
          />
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
            ) : (
              <div />
            )}

            {index < data.source_labels.length &&
             data.source_labels[index] !== "self" ? (
              <OutputHandle
                label={data.source_labels[index]}
                index={index}
                onHoverChange={handleHoverChange}
                highlighted={hoverState[`right-${index}`] ?? false}
                type={data.source_types[index]}
              />
            ) : (
              <div />
            )}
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
            <button
              onClick={() =>
                sendNodeCommand(data.expanded ? "collapse" : "expand")
              }
            >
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