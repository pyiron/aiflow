import React, { useState, useMemo } from "react";
import { COLOR, BORDER, SURFACE, TEXT, FONT } from "./theme";
import TreeView from "./TreeView";
import type { TreeNode } from "./types";

// ── Types ─────────────────────────────────────────────────────────────────────

export type MigrationKind = "node_type" | "port";

export interface NodeTypeMigrationSpec {
  kind: "node_type";
  old_path: string;
  new_path: string;
  targets: string[] | null;
  dry_run: boolean;
}

export interface PortMigrationSpec {
  kind: "port";
  node_path: string;
  old_port: string;
  new_port: string;
  is_input: boolean;
  targets: string[] | null;
  dry_run: boolean;
}

export type MigrationSpec = NodeTypeMigrationSpec | PortMigrationSpec;

interface MigrationPanelProps {
  onRunMigration: (spec: MigrationSpec) => void;
  onShowLog: () => void;
  treeData: TreeNode[];
  onLoadFunctions: (filePath: string) => void;
  maxHeight?: string;
}

// ── Styles ────────────────────────────────────────────────────────────────────

const LABEL: React.CSSProperties = {
  fontSize: `${FONT.smallUI}px`,
  color: TEXT.secondary,
  fontWeight: 600,
  marginBottom: "3px",
  display: "block",
  letterSpacing: "0.03em",
  textTransform: "uppercase",
};

const INPUT: React.CSSProperties = {
  width: "100%",
  boxSizing: "border-box",
  padding: "5px 8px",
  fontSize: `${FONT.baseUI}px`,
  background: SURFACE.panelContent,
  border: `1px solid ${BORDER.light}`,
  borderRadius: "4px",
  color: TEXT.primary,
  outline: "none",
  fontFamily: "monospace",
};

const FIELD: React.CSSProperties = {
  display: "flex",
  flexDirection: "column",
  gap: "3px",
  marginBottom: "10px",
};

const HINT: React.CSSProperties = {
  fontSize: `${FONT.smallUI - 1}px`,
  color: TEXT.secondary,
  fontStyle: "italic",
};

// ── Sub-components ───────────────────────────────────────────────────────────

function BrowseButton({ active, onClick }: { active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      title={active ? "Close browser" : "Browse node library"}
      style={{
        padding: "4px 8px",
        fontSize: `${FONT.smallUI}px`,
        background: active ? COLOR.accentGlow : "transparent",
        border: `1px solid ${active ? COLOR.accent : BORDER.light}`,
        borderRadius: "4px",
        color: active ? COLOR.accentText : TEXT.secondary,
        cursor: "pointer",
        whiteSpace: "nowrap",
        flexShrink: 0,
      }}
    >
      {active ? "▴ close" : "▾ browse"}
    </button>
  );
}

interface PathFieldProps {
  label: string;
  hint: string;
  value: string;
  onChange: (v: string) => void;
  onBrowse: () => void;
  browseActive: boolean;
  placeholder: string;
}

function PathField({ label, hint, value, onChange, onBrowse, browseActive, placeholder }: PathFieldProps) {
  return (
    <div style={FIELD}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <span style={LABEL}>{label}</span>
        <BrowseButton active={browseActive} onClick={onBrowse} />
      </div>
      <input
        style={INPUT}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
      />
      {hint && <span style={HINT}>{hint}</span>}
    </div>
  );
}

interface NodePickerProps {
  treeData: TreeNode[];
  onNodeSelect: (importPath: string) => void;
  onFileClick: (node: TreeNode) => void;
}

function NodePicker({ treeData, onNodeSelect, onFileClick }: NodePickerProps) {
  return (
    <div
      style={{
        border: `1px solid ${COLOR.accent}`,
        borderRadius: "5px",
        marginBottom: "10px",
        height: "240px",
        flexShrink: 0,
        overflow: "auto",
        background: SURFACE.sidebar ?? SURFACE.panelContent,
      }}
    >
      <TreeView
        treeData={treeData}
        onFileClick={onFileClick}
        onNodeSelect={onNodeSelect}
        title=""
      />
    </div>
  );
}

// ── Component ─────────────────────────────────────────────────────────────────

// Which form field is currently being filled via the node picker:
// null = picker closed, "old_path"/"new_path"/"node_path" = open for that field.
type PickerTarget = null | "old_path" | "new_path" | "node_path";

export default function MigrationPanel({
  onRunMigration,
  onShowLog,
  treeData,
  onLoadFunctions,
  maxHeight,
}: MigrationPanelProps) {
  const [kind, setKind] = useState<MigrationKind>("node_type");

  // node_type fields
  const [oldPath, setOldPath] = useState("");
  const [newPath, setNewPath] = useState("");

  // port fields
  const [nodePath, setNodePath] = useState("");
  const [oldPort, setOldPort] = useState("");
  const [newPort, setNewPort] = useState("");
  const [isInput, setIsInput] = useState(true);

  // shared fields
  const [targetDir, setTargetDir] = useState("");
  const [dryRun, setDryRun] = useState(true);

  // node picker
  const [pickerTarget, setPickerTarget] = useState<PickerTarget>(null);

  // Extract the "Nodes" subtree from treeData for the picker
  const nodesSubtree = useMemo(
    () => treeData.find((n) => n.name === "Nodes")
      ? [treeData.find((n) => n.name === "Nodes")!]
      : treeData,
    [treeData],
  );

  function handleNodeSelected(importPath: string) {
    if (pickerTarget === "old_path") setOldPath(importPath);
    else if (pickerTarget === "new_path") setNewPath(importPath);
    else if (pickerTarget === "node_path") setNodePath(importPath);
    setPickerTarget(null);
  }

  function handlePickerFileClick(node: TreeNode) {
    // For .py files: trigger lazy function loading; for others: ignore
    if (node.type === "file" && node.path.endsWith(".py"))
      onLoadFunctions(node.path);
  }

  function handleRun() {
    const targets = targetDir.trim() ? [targetDir.trim()] : null;
    if (kind === "node_type") {
      if (!oldPath.trim() || !newPath.trim()) return;
      onRunMigration({
        kind: "node_type",
        old_path: oldPath.trim(),
        new_path: newPath.trim(),
        targets,
        dry_run: dryRun,
      });
    } else {
      if (!nodePath.trim() || !oldPort.trim() || !newPort.trim()) return;
      onRunMigration({
        kind: "port",
        node_path: nodePath.trim(),
        old_port: oldPort.trim(),
        new_port: newPort.trim(),
        is_input: isInput,
        targets,
        dry_run: dryRun,
      });
    }
    onShowLog();
  }

  const canRun =
    kind === "node_type"
      ? oldPath.trim().length > 0 && newPath.trim().length > 0
      : nodePath.trim().length > 0 &&
        oldPort.trim().length > 0 &&
        newPort.trim().length > 0;

  return (
    <div
      style={{
        height: maxHeight,
        overflowY: "auto",
        padding: "12px 14px",
        display: "flex",
        flexDirection: "column",
        gap: "4px",
        background: SURFACE.panelContent,
        color: TEXT.primary,
        fontSize: `${FONT.baseUI}px`,
      }}
    >
      <div style={{ fontWeight: 700, marginBottom: "10px", color: TEXT.primary }}>
        Workflow Migration
      </div>

      {/* Kind selector */}
      <div style={FIELD}>
        <span style={LABEL}>Rename type</span>
        <div style={{ display: "flex", gap: "8px" }}>
          {(["node_type", "port"] as const).map((k) => (
            <label
              key={k}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "4px",
                cursor: "pointer",
                fontSize: `${FONT.baseUI}px`,
                color: kind === k ? TEXT.primary : TEXT.secondary,
              }}
            >
              <input
                type="radio"
                name="migration_kind"
                value={k}
                checked={kind === k}
                onChange={() => setKind(k)}
              />
              {k === "node_type" ? "Node class" : "Port name"}
            </label>
          ))}
        </div>
      </div>

      {/* Node-type fields */}
      {kind === "node_type" && (
        <>
          <PathField
            label="Old class path"
            hint="Fully-qualified dotted path before rename"
            value={oldPath}
            onChange={setOldPath}
            onBrowse={() => setPickerTarget(pickerTarget === "old_path" ? null : "old_path")}
            browseActive={pickerTarget === "old_path"}
            placeholder="pyiron_nodes.foo.StaticEnergy"
          />
          {pickerTarget === "old_path" && (
            <NodePicker
              treeData={nodesSubtree}
              onNodeSelect={handleNodeSelected}
              onFileClick={handlePickerFileClick}
            />
          )}
          <PathField
            label="New class path"
            hint="Fully-qualified dotted path after rename"
            value={newPath}
            onChange={setNewPath}
            onBrowse={() => setPickerTarget(pickerTarget === "new_path" ? null : "new_path")}
            browseActive={pickerTarget === "new_path"}
            placeholder="pyiron_nodes.bar.AseStatic"
          />
          {pickerTarget === "new_path" && (
            <NodePicker
              treeData={nodesSubtree}
              onNodeSelect={handleNodeSelected}
              onFileClick={handlePickerFileClick}
            />
          )}
        </>
      )}

      {/* Port fields */}
      {kind === "port" && (
        <>
          <PathField
            label="Node class path"
            hint=""
            value={nodePath}
            onChange={setNodePath}
            onBrowse={() => setPickerTarget(pickerTarget === "node_path" ? null : "node_path")}
            browseActive={pickerTarget === "node_path"}
            placeholder="pyiron_nodes.foo.StaticEnergy"
          />
          {pickerTarget === "node_path" && (
            <NodePicker
              treeData={nodesSubtree}
              onNodeSelect={handleNodeSelected}
              onFileClick={handlePickerFileClick}
            />
          )}
          <div style={FIELD}>
            <span style={LABEL}>Old port name</span>
            <input
              style={INPUT}
              value={oldPort}
              onChange={(e) => setOldPort(e.target.value)}
              placeholder="structure"
            />
          </div>
          <div style={FIELD}>
            <span style={LABEL}>New port name</span>
            <input
              style={INPUT}
              value={newPort}
              onChange={(e) => setNewPort(e.target.value)}
              placeholder="atoms"
            />
          </div>
          <div style={{ ...FIELD, marginBottom: "6px" }}>
            <span style={LABEL}>Port direction</span>
            <div style={{ display: "flex", gap: "8px" }}>
              {([true, false] as const).map((inp) => (
                <label
                  key={String(inp)}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "4px",
                    cursor: "pointer",
                    fontSize: `${FONT.baseUI}px`,
                    color: isInput === inp ? TEXT.primary : TEXT.secondary,
                  }}
                >
                  <input
                    type="radio"
                    name="port_direction"
                    checked={isInput === inp}
                    onChange={() => setIsInput(inp)}
                  />
                  {inp ? "Input" : "Output"}
                </label>
              ))}
            </div>
          </div>
        </>
      )}

      {/* Target directory */}
      <div style={FIELD}>
        <span style={LABEL}>Target directory (optional)</span>
        <input
          style={INPUT}
          value={targetDir}
          onChange={(e) => setTargetDir(e.target.value)}
          placeholder="Leave blank to scan all paths shown in the tree view"
        />
      </div>

      {/* Dry run toggle */}
      <label
        style={{
          display: "flex",
          alignItems: "center",
          gap: "6px",
          cursor: "pointer",
          marginBottom: "12px",
          fontSize: `${FONT.baseUI}px`,
        }}
      >
        <input
          type="checkbox"
          checked={dryRun}
          onChange={(e) => setDryRun(e.target.checked)}
        />
        <span>Dry run (preview changes in Log, do not write files)</span>
      </label>

      {/* Run button */}
      <button
        onClick={handleRun}
        disabled={!canRun}
        style={{
          padding: "7px 16px",
          background: canRun ? COLOR.accent : COLOR.gray300,
          color: canRun ? "#fff" : TEXT.secondary,
          border: "none",
          borderRadius: "5px",
          cursor: canRun ? "pointer" : "not-allowed",
          fontWeight: 600,
          fontSize: `${FONT.baseUI}px`,
          alignSelf: "flex-start",
          transition: "background 0.15s",
        }}
      >
        {dryRun ? "Preview migration" : "Run migration"}
      </button>

      <p style={{ ...HINT, marginTop: "10px" }}>
        Results appear in the Log panel. Run with Dry run checked first to
        preview all changes before committing.
      </p>
    </div>
  );
}
