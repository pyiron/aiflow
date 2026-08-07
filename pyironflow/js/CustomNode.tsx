import React, { memo, useEffect, useState, useContext } from "react";
import {
  Handle,
  useUpdateNodeInternals,
  NodeToolbar,
  Position,
} from "@xyflow/react";
import { UpdateDataContext, SendCommandContext } from "./contexts";
import { OptionalLiteralSelect } from "./OptionalLiteralSelect";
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
// NodeData
// ---------------------------------------------------------------------------
interface NodeData {
  label: string;
  source_labels: string[];
  target_labels: string[];
  target_values: (string | number | boolean | null)[];
  target_types: string[];
  source_values: (string | number | boolean | null)[];
  source_types: string[];
  expanded: boolean;
  is_group: boolean;
  target_connected: boolean[];
  forceToolbarVisible?: boolean;
  toolbarPosition?: Position;
  reserved_ports_active?: string[];
  /**
   * Parallel to target_labels: the PortList declaration a row belongs to, or
   * null for an ordinary static port.  Rows with a parent can be renamed and
   * removed; static rows cannot.
   */
  target_portlist?: (string | null)[];
  /** PortList declaration names on this node — drives the "+" button. */
  portlist_names?: string[];
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Reserved ports
// ---------------------------------------------------------------------------

const ALL_RESERVED_PORTS = ["store", "executor", "debug"] as const;

interface ReservedPortsMenuProps {
  active: string[];
  onToggle: (port: string) => void;
}

function ReservedPortsMenu({ active, onToggle }: ReservedPortsMenuProps) {
  const [open, setOpen] = React.useState(false);
  return (
    <div style={{ position: "relative", display: "inline-block" }}>
      <button
        onClick={() => setOpen((v) => !v)}
        title="Toggle reserved ports (store / executor / debug)"
      >
        Ports ▾
      </button>
      {open && (
        <div
          style={{
            position: "absolute",
            top: "100%",
            left: 0,
            background: "#fff",
            border: "1px solid #cbd5e1",
            borderRadius: 6,
            padding: "6px 10px",
            zIndex: 9999,
            minWidth: 130,
            boxShadow: "0 4px 12px rgba(0,0,0,0.15)",
          }}
        >
          {ALL_RESERVED_PORTS.map((port) => (
            <label
              key={port}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                fontSize: 13,
                cursor: "pointer",
                padding: "2px 0",
              }}
            >
              <input
                type="checkbox"
                checked={active.includes(port)}
                onChange={() => onToggle(port)}
              />
              {port}
            </label>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Variable-arity (PortList) ports
// ---------------------------------------------------------------------------

interface PortListMenuProps {
  /** Ordered PortList declaration names on the node */
  names: string[];
  onAdd: (parent: string) => void;
}

/**
 * "+" affordance for appending a dynamic input port.
 *
 * Lives in the NodeToolbar rather than as an extra row so the node height
 * formula (and its Python counterpart in _get_node_height) needs no new term.
 * With a single declaration it is a plain button; with several it becomes a
 * dropdown, since the click has to say *which* list to grow.
 */
function PortListMenu({ names, onAdd }: PortListMenuProps) {
  const [open, setOpen] = React.useState(false);

  if (names.length === 0) return null;

  if (names.length === 1) {
    return (
      <button
        onClick={() => onAdd(names[0])}
        title={`Add an input port to "${names[0]}"`}
      >
        {`+ ${names[0]}`}
      </button>
    );
  }

  return (
    <div style={{ position: "relative", display: "inline-block" }}>
      <button
        onClick={() => setOpen((v) => !v)}
        title="Add an input port"
      >
        + Port ▾
      </button>
      {open && (
        <div
          style={{
            position: "absolute",
            top: "100%",
            left: 0,
            background: "#fff",
            border: "1px solid #cbd5e1",
            borderRadius: 6,
            padding: "6px 10px",
            zIndex: 9999,
            minWidth: 130,
            boxShadow: "0 4px 12px rgba(0,0,0,0.15)",
          }}
        >
          {names.map((name) => (
            <div
              key={name}
              style={{
                fontSize: 13,
                cursor: "pointer",
                padding: "2px 0",
              }}
              onClick={() => {
                setOpen(false);
                onAdd(name);
              }}
            >
              {`+ ${name}`}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Layout constants — must match gui_utilities.py _get_node_height()
//   height = HEADER_H + n_ports * ROW_H + BOTTOM_P
// ---------------------------------------------------------------------------
const HEADER_H = 32; // header stripe height px
const ROW_H = 24; // height of each port row px
const BOTTOM_P = 8; // bottom padding px
const SELF_R = 9; // self handle radius  (18 px diameter)
const REG_R = 5; // regular handle radius (10 px diameter)
const NODE_R = 8; // node-type handle radius (16 px diameter)

// Distance from top border to self handle circle edge.
// = distance from right border to self handle circle edge (equidistant).
const SELF_INSET = Math.round((HEADER_H - SELF_R * 2) + 2); 

// ---------------------------------------------------------------------------
// Handle position helpers
// ---------------------------------------------------------------------------

// ── handleTopEdge ─────────────────────────────────────────────────────
function handleTopEdge(index: number, r: number): number {
  // Centre the handle circle vertically within its row.
  // Returns the TOP EDGE position (not centre) since transform is inactive.
  // top_edge = row_start + (ROW_H - diameter) / 2
  return HEADER_H + index * ROW_H + Math.round((ROW_H - r * 2) / 2 + 5);
}

// ---------------------------------------------------------------------------
// isNodeTypePort
// ---------------------------------------------------------------------------
function isNodeTypePort(t: string): boolean {
  if (!t) return false;
  const s = t.toLowerCase();
  return (
    s === "node" ||
    s.includes("core.node.node") ||
    s.includes("'node'") ||
    s.includes("node.node")
  );
}

// ---------------------------------------------------------------------------
// NodeLabel
// ---------------------------------------------------------------------------
interface NodeLabelProps {
  text: string;
  isGroup: boolean;
  onRename: (s: string) => void;
}

interface EditableLabelProps {
  text: string;
  /** Called with the trimmed new value; not called for no-op edits */
  onRename: (s: string) => void;
  /** When false the label is plain text and double-click does nothing */
  editable?: boolean;
  textStyle?: React.CSSProperties;
  inputStyle?: React.CSSProperties;
  title?: string;
}

/**
 * Double-click-to-rename text.
 *
 * Shared by the node header and by dynamic port rows so the two cannot drift
 * apart; both commit on blur and on Enter, and both discard empty input.
 */
const EditableLabel: React.FC<EditableLabelProps> = ({
  text,
  onRename,
  editable = true,
  textStyle,
  inputStyle,
  title,
}) => {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(text);
  useEffect(() => {
    setValue(text);
  }, [text]);

  const commit = () => {
    setEditing(false);
    if (value.trim() && value.trim() !== text) onRename(value.trim());
  };

  if (editing) {
    return (
      <input
        className="nodrag"
        autoFocus
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          if (e.key === "Escape") {
            setValue(text);
            setEditing(false);
          }
        }}
        style={{
          boxSizing: "border-box",
          border: "1px solid #6366f1",
          outline: "none",
          borderRadius: "3px",
          ...inputStyle,
        }}
      />
    );
  }

  return (
    <span
      title={title}
      onDoubleClick={editable ? () => setEditing(true) : undefined}
      style={{
        userSelect: "none",
        cursor: editable ? "text" : "inherit",
        ...textStyle,
      }}
    >
      {text}
    </span>
  );
};

const NodeLabel: React.FC<NodeLabelProps> = ({ text, isGroup, onRename }) => (
  <div
    style={{
      height: HEADER_H,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      // Right padding reserves visual space for the self handle
      padding: `0 ${SELF_R * 2 + SELF_INSET + 4}px 0 8px`,
      background: isGroup ? "rgba(251,191,36,0.14)" : "rgba(99,102,241,0.07)",
      borderBottom: isGroup
        ? "1px solid rgba(251,191,36,0.25)"
        : "1px solid rgba(99,102,241,0.12)",
      borderRadius: "6px 6px 0 0",
      cursor: "pointer",
    }}
  >
    <EditableLabel
      text={text}
      onRename={onRename}
      textStyle={{
        fontWeight: 600,
        fontSize: "12px",
        letterSpacing: "0.01em",
        color: "#1e293b",
      }}
      inputStyle={{
        width: "100%",
        fontSize: "12px",
        fontWeight: 600,
        textAlign: "center",
      }}
    />
  </div>
);

// ---------------------------------------------------------------------------
// PortRow — visual only, no Handle components
// ---------------------------------------------------------------------------
interface PortRowProps {
  rowIndex: number;
  inputLabel?: string;
  inputType?: string;
  inputValue?: string | number | boolean | null;
  inputConnected?: boolean;
  inputHighlighted?: boolean;
  onInputHover?: (s: boolean) => void;
  onInputChange?: (v: unknown) => void;
  data: NodeData;
  context: NonNullable<React.ContextType<typeof UpdateDataContext>>;
  outputLabel?: string;
  outputHighlighted?: boolean;
  onOutputHover?: (s: boolean) => void;
  /** PortList declaration this row belongs to; undefined for static ports */
  portlistParent?: string | null;
  onRemove?: () => void;
  onRename?: (newName: string) => void;
}

const PortRow: React.FC<PortRowProps> = ({
  rowIndex,
  inputLabel,
  inputType = "",
  inputValue = null,
  inputConnected = false,
  inputHighlighted = false,
  onInputHover,
  onInputChange,
  data,
  context,
  outputLabel,
  outputHighlighted = false,
  onOutputHover,
  portlistParent,
  onRemove,
  onRename,
}) => {
  const isDynamic = !!portlistParent;
  const { optional, options, mode, baseType } = parseLiteralType(inputType);
  const isLiteral = options.length > 0;
  const isNodeInput = isNodeTypePort(inputType);
  const isNonPrimitive =
    !isNodeInput &&
    (baseType === "nonprimitive" || inputType === "NonPrimitive");
  const isMandatory = !inputConnected && inputValue === "NotData";
  const displayValue = isMandatory ? "" : (inputValue ?? "");

  const [editValue, setEditValue] = useState(String(displayValue));
  useEffect(() => {
    setEditValue(String(displayValue));
  }, [displayValue]);

  const push = (raw: unknown) => {
    if (!onInputChange) return;
    const c = convertInput(raw, inputType);
    onInputChange(c.error ? raw : c.value);
  };

  const fb = isMandatory ? FIELD.mandatoryBorder : FIELD.normalBorder;
  const fc = isMandatory ? FIELD.mandatoryColor : FIELD.normalColor;
  const fbg = isMandatory ? FIELD.mandatoryBackground : FIELD.normalBackground;

  // Left padding clears the handle that protrudes inside the node.
  // Half the handle diameter protrudes inside (handle centre is on border).
  const inputR = isNodeInput ? NODE_R : REG_R;
  const leftPad = inputR + 4;
  const rightPad = REG_R + 4;

  return (
    <div
      style={{
        height: ROW_H,
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        paddingLeft: leftPad,
        paddingRight: rightPad,
        boxSizing: "border-box",
      }}
    >
      {/* INPUT side */}
      {inputLabel !== undefined ? (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            flex: 1,
            minWidth: 0,
          }}
          onMouseEnter={() => onInputHover?.(true)}
          onMouseLeave={() => onInputHover?.(false)}
        >
          {/* Input widget */}
          {!inputConnected && !isNonPrimitive && (
            <div style={{ flexShrink: 0 }}>
              {optional || isLiteral ? (
                <OptionalLiteralSelect
                  value={editValue || null}
                  options={isLiteral ? (options as string[]) : []}
                  onChange={(v, commit = false) => {
                    // Convert null to empty string for display, but keep null for value
                    setEditValue(v ?? "");
                    if (commit) push(v);  // Don't convert null to empty string
                  }}
                  highlighted={inputHighlighted}
                  showCheckbox={optional}
                  mode={mode || (isLiteral ? "select" : "input")}
                  inputType={
                    baseType === "int" || baseType === "float"
                      ? "number"
                      : "text"
                  }
                  style={{
                    width: NODE_LAYOUT.inputWidth,
                    height: ROW_H - 6,
                    boxSizing: "border-box",
                    border: fb,
                    color: fc,
                    backgroundColor: fbg,
                  }}
                  placeholder={isMandatory ? "required" : ""}
                />
              ) : inputType === "bool" ? (
                <div
                  className="nodrag"
                  draggable={false}
                  style={{
                    width: NODE_LAYOUT.inputWidth,
                    height: ROW_H - 6,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    border: fb,
                    backgroundColor: fbg,
                    cursor: "pointer",
                    paddingLeft: "4px",
                    boxSizing: "border-box",
                  }}
                  onClick={() => push(!inputValue)}
                >
                  <span
                    style={{
                      color: isMandatory ? FIELD.mandatoryColor : COLOR.gray500,
                      fontSize: FONT.inputSize,
                    }}
                  >
                    {isMandatory ? "mandatory" : inputValue ? "True" : "False"}
                  </span>
                  <Checkbox
                    checked={!!inputValue}
                    inputHeight={ROW_H - 6}
                    onToggle={() => push(!inputValue)}
                  />
                </div>
              ) : (
                <input
                  type={
                    baseType === "int" || baseType === "float"
                      ? "number"
                      : "text"
                  }
                  step={baseType === "float" ? "any" : undefined}
                  value={String(displayValue)}
                  placeholder={isMandatory ? "mandatory" : ""}
                  onChange={(e) =>
                    context(data.label, rowIndex, e.target.value, inputLabel)
                  }
                  onBlur={(e) => push(e.target.value.trim())}
                  style={{
                    width: NODE_LAYOUT.inputWidth,
                    height: ROW_H - 6,
                    fontSize: FONT.inputSize,
                    border: fb,
                    boxSizing: "border-box",
                    padding: "0 4px",
                    color: fc,
                    backgroundColor: fbg,
                  }}
                />
              )}
            </div>
          )}

          {/* Port label */}
          <span
            style={{
              marginLeft: 4,
              fontSize: FONT.inputSize,
              opacity:
                inputConnected || isNonPrimitive ? FIELD.connectedOpacity : 1,
              fontStyle:
                inputConnected || isNonPrimitive
                  ? FIELD.connectedFontStyle
                  : "normal",
              color: isNonPrimitive ? FIELD.nonPrimitiveColor : "inherit",
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
              flexShrink: 1,
            }}
          >
            <EditableLabel
              text={inputLabel}
              editable={isDynamic && !!onRename}
              onRename={(n) => onRename?.(n)}
              title={
                isDynamic ? "Double-click to rename this port" : undefined
              }
              textStyle={{ fontSize: FONT.inputSize }}
              inputStyle={{
                width: Math.max(48, inputLabel.length * 7 + 12),
                fontSize: FONT.inputSize,
                height: ROW_H - 8,
              }}
            />
            {isMandatory && (
              <span style={{ color: COLOR.error, marginLeft: 2 }}> *</span>
            )}
            {inputConnected && (
              <span style={{ color: COLOR.successLight }}>
                {" (connected)"}
              </span>
            )}
          </span>

          {/* Remove button — dynamic ports only */}
          {isDynamic && onRemove && (
            <button
              className="nodrag"
              title={`Remove port "${inputLabel}"`}
              onClick={onRemove}
              style={{
                marginLeft: 4,
                flexShrink: 0,
                width: 12,
                height: 12,
                lineHeight: "10px",
                padding: 0,
                fontSize: 9,
                border: "none",
                background: "transparent",
                color: COLOR.gray500,
                cursor: "pointer",
              }}
            >
              ✕
            </button>
          )}
        </div>
      ) : (
        <div style={{ flex: 1 }} />
      )}

      {/* OUTPUT side */}
      {outputLabel !== undefined && outputLabel !== "self" ? (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "flex-end",
            flexShrink: 0,
            marginLeft: 8,
          }}
          onMouseEnter={() => onOutputHover?.(true)}
          onMouseLeave={() => onOutputHover?.(false)}
        >
          <span style={{ fontSize: FONT.inputSize, whiteSpace: "nowrap" }}>
            {outputLabel}
          </span>
        </div>
      ) : (
        <div />
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// NodeComponent
// ---------------------------------------------------------------------------
const NodeComponent: React.FC<{ data: NodeData }> = memo(({ data }) => {
  const updateNodeInternals = useUpdateNodeInternals();
  const sendCommand = useContext(SendCommandContext);
  const context = useContext(UpdateDataContext);

  const numHandles = Math.max(
    data.source_labels.length,
    data.target_labels.length,
  );

  const [hoverState, setHoverState] = useState<Record<string, boolean>>({});

  useEffect(() => {
    updateNodeInternals(data.label);
  }, [numHandles, data.label, updateNodeInternals]);

  if (!sendCommand || !context) {
    return (
      <div style={ERROR_CARD_STYLE}>
        <strong>⚠ Context missing</strong>
      </div>
    );
  }

  const sendCmd = (cmd: string) => sendCommand(cmd, data.label);
  const sendRename = (n: string) =>
    sendCommand(
      "renameNode",
      JSON.stringify({ oldLabel: data.label, newLabel: n }),
    );

  const selfIdx = data.source_labels.findIndex((l) => l === "self");
  const selfStatus =
    selfIdx !== -1 ? String(data.source_values[selfIdx]) : "NotRun";

  // Total node height — must match gui_utilities.py _get_node_height()
  const totalH = HEADER_H + numHandles * ROW_H + BOTTOM_P;

  return (
    <div style={{ position: "relative", width: "100%", height: totalH }}>
      {/* ── Header ──────────────────────────────────────────────── */}
      <NodeLabel
        text={data.label}
        isGroup={data.is_group}
        onRename={sendRename}
      />

      {/* ── Self handle ─────────────────────────────────────────────
          Target visual result:
            • centre-y = HEADER_H/2  (vertical centre of header)
            • centre is SELF_INSET px inside the right border

          Without transform: translate(-50%,-50%):
            top  of handle = centre_y - SELF_R = HEADER_H/2 - SELF_R
            right of handle = SELF_INSET - SELF_R
              (right CSS = distance from right border to RIGHT EDGE of element;
               right edge = SELF_INSET - SELF_R means
               centre     = SELF_INSET - SELF_R + SELF_R = SELF_INSET ✓)        */}
      {selfIdx !== -1 && (
        <Handle
          type="source"
          position={Position.Right}
          id="self"
          style={{
            top:    SELF_INSET,   // top edge = SELF_INSET from node top
            right:  SELF_INSET,   // right edge = SELF_INSET from node right
            width:  SELF_R * 2,
            height: SELF_R * 2,
            borderRadius:    "50%",
            border:          `2px solid ${COLOR.gray900}`,
            background:      COLOR.white,
            boxShadow:       "0 1px 4px rgba(0,0,0,0.15)",
            display:         "flex",
            alignItems:      "center",
            justifyContent:  "center",
          }}
        >
          <div
            style={{
              width: SELF_R,
              height: SELF_R,
              borderRadius: "50%",
              backgroundColor: NODE_STATE_COLOR[selfStatus] ?? COLOR.white,
              pointerEvents: "none",
            }}
          />
        </Handle>
      )}

      {/* ── Input handles ───────────────────────────────────────────
          Target: centre on the LEFT border, vertically centred in row.

          Without transform: translate(-50%,-50%):
            top  = row_centre - r  (top edge so centre is at row_centre)
            left = -r              (left edge at -r so centre at x=0 = border)  */}
      {data.target_labels.map((label, index) => {
        if (!label) return null;
        const isNode = isNodeTypePort(data.target_types[index] ?? "");
        const r = isNode ? NODE_R : REG_R;
        const hl = hoverState[`left-${index}`] ?? false;

        return isNode ? (
          <Handle
            key={`in-${index}`}
            type="target"
            position={Position.Left}
            id={label}
            data-nodetype="true"
            className="node-type-handle"
            style={{
              top: handleTopEdge(index, r),
              left: -r,
              width: r * 2,
              height: r * 2,
              borderRadius: "50%",
              border: `2px solid ${hl ? "#6366f1" : "#64748b"}`,
              background: hl ? "#6366f1" : "#475569",
              boxShadow: hl
                ? "0 0 0 4px rgba(99,102,241,0.28)"
                : "0 1px 4px rgba(0,0,0,0.22)",
              transition: "all 0.15s",
            }}
          />
        ) : (
          <Handle
            key={`in-${index}`}
            type="target"
            position={Position.Left}
            id={label}
            style={{
              top: handleTopEdge(index, r),
              left: -r -1,
              width: r * 2,
              height: r * 2,
              borderRadius: "50%",
              border: `2px solid ${hl ? HANDLE.highlightColor : "#94a3b8"}`,
              background: hl ? HANDLE.highlightColor : "#ffffff",
              boxShadow: hl
                ? "0 0 0 3px rgba(99,102,241,0.25)"
                : "0 1px 3px rgba(0,0,0,0.15)",
              transition: "all 0.15s",
            }}
          />
        );
      })}

      {/* ── Output handles ──────────────────────────────────────────
          Target: centre on the RIGHT border, vertically centred in row.

          Without transform: translate(-50%,-50%):
            top   = row_centre - r
            right = -r  (right edge at -r so centre at x=nodeWidth = border)  */}
      {data.source_labels.map((label, index) => {
        if (!label || label === "self") return null;
        const r = REG_R;
        const hl = hoverState[`right-${index}`] ?? false;
        return (
          <Handle
            key={`out-${index}`}
            type="source"
            position={Position.Right}
            id={label}
            style={{
              top: handleTopEdge(index, r),
              right: -r,
              width: r * 2,
              height: r * 2,
              borderRadius: "50%",
              border: `2px solid ${hl ? HANDLE.highlightColor : "#94a3b8"}`,
              background: hl ? HANDLE.highlightColor : "#ffffff",
              boxShadow: hl
                ? "0 0 0 3px rgba(99,102,241,0.25)"
                : "0 1px 3px rgba(0,0,0,0.15)",
              transition: "all 0.15s",
            }}
          />
        );
      })}

      {/* ── Port rows (visual only — no Handle components) ──────── */}
      <div>
        {Array.from({ length: numHandles }).map((_, index) => (
          <PortRow
            key={index}
            rowIndex={index}
            inputLabel={data.target_labels[index]}
            inputType={data.target_types[index]}
            inputValue={data.target_values[index]}
            inputConnected={data.target_connected?.[index] ?? false}
            inputHighlighted={hoverState[`left-${index}`] ?? false}
            onInputHover={(s) =>
              setHoverState((p) => ({ ...p, [`left-${index}`]: s }))
            }
            onInputChange={(val) =>
              context(data.label, index, val, data.target_labels[index])
            }
            data={data}
            context={context}
            outputLabel={data.source_labels[index]}
            outputHighlighted={hoverState[`right-${index}`] ?? false}
            onOutputHover={(s) =>
              setHoverState((p) => ({ ...p, [`right-${index}`]: s }))
            }
            portlistParent={data.target_portlist?.[index] ?? null}
            onRemove={() =>
              sendCmd(`remove_portlist_port:${data.target_labels[index]}`)
            }
            onRename={(newName) =>
              sendCommand(
                "renamePort",
                // JSON, not the ":"-delimited form: port names are
                // user-supplied and may contain anything.
                JSON.stringify({
                  label: data.label,
                  oldPort: data.target_labels[index],
                  newPort: newName,
                }),
              )
            }
          />
        ))}
      </div>

      {/* ── Toolbar ──────────────────────────────────────────────── */}
      <NodeToolbar
        isVisible={data.forceToolbarVisible || undefined}
        position={data.toolbarPosition}
      >
        <button onClick={() => sendCmd("run")}>Run</button>
        <button onClick={() => sendCmd("source")}>Source</button>
        {data.is_group && (
          <>
            <button
              onClick={() => sendCmd(data.expanded ? "collapse" : "expand")}
            >
              {data.expanded ? "Collapse" : "Expand"}
            </button>
            <button onClick={() => sendCmd("ungroup")}>Ungroup</button>
          </>
        )}
        <ReservedPortsMenu
          active={(data.reserved_ports_active as string[]) ?? []}
          onToggle={(port) => sendCmd(`toggle_reserved_port:${port}`)}
        />
        <PortListMenu
          names={(data.portlist_names as string[]) ?? []}
          onAdd={(parent) => sendCmd(`add_portlist_port:${parent}`)}
        />
      </NodeToolbar>
    </div>
  );
});

NodeComponent.displayName = "CustomNode";
export default NodeComponent;

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  export function unwrapOptionalType(typeStr: string): string {
    let c = typeStr.replace(/['"]/g, "").trim();
    
    // Handle Optional[…]
    if (c.toLowerCase().startsWith("optional["))
      c = c.substring("optional[".length, c.length - 1).trim();
    
    // Handle pipe syntax unions - return the preferred type
    if (c.includes("|")) {
      const parts = c.split("|").map((s) => s.trim().replace(/^['"]|['"]$/g, ""));
      const nonNone = parts.filter((p) => {
        const pLower = p.toLowerCase();
        return pLower !== "none" && !pLower.includes("nonetype");
      });
      if (nonNone.length > 0) {
        // Convert all types to lowercase for comparison
        const types = nonNone.map(t => t.toLowerCase());
        // Prefer "float" if it's in the union (to handle int | float correctly)
        return types.includes("float") ? "float" : types[0];
      }
      return "none";
    }
    
    return c.toLowerCase();
  }

  export function convertInput(
    value: unknown,
    inpType: string,
  ): { value: unknown; error?: boolean } {
    const base = unwrapOptionalType(inpType);
    
    // Handle int | float unions - prefer float to handle both cases
    if (base === "int") {
      const i = parseInt(String(value), 10);
      return isNaN(i) ? { value, error: true } : { value: i };
    }
    if (base === "float") {
      const f = parseFloat(String(value));
      return isNaN(f) ? { value, error: true } : { value: f };
    }
    return { value };
  }
