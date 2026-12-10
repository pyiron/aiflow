import React from "react";
import CodeBlock from "./CodeBlock";
import { COLOR } from "./theme";

/** A node a sim-atlas server holds that is not installed here: what the
 *  search row of it carries (`_cmd_search_nodes`). */
export interface RemoteNode {
  name: string;
  importPath: string;
  atlasId: string;
  server: string;
  /** `pip install …` / `conda install …`; "" when the record names no package. */
  installHint: string;
  /** Whether a `custom_nodes` package is set up to take the node. */
  canUseLocally: boolean;
  /** The source the server returned with the hit; "" when it sent none. */
  source: string;
  /** sha256 of `source`, naming the exact code the user consents to. */
  sourceSha256: string;
}

/** The node a sidebar row offers through the dialog: one of a server that is
 *  not installed.  `null` for every other row. */
export function remoteNodeOf(row: {
  name: string;
  importPath?: string;
  atlasId?: string;
  installed?: boolean;
  server?: string;
  installHint?: string;
  canUseLocally?: boolean;
  source?: string;
  sourceSha256?: string;
}): RemoteNode | null {
  if (row.installed !== false) return null;
  return {
    name: row.name,
    importPath: row.importPath ?? "",
    atlasId: row.atlasId ?? "",
    server: row.server ?? "",
    installHint: row.installHint ?? "",
    canUseLocally: row.canUseLocally ?? false,
    source: row.source ?? "",
    sourceSha256: row.sourceSha256 ?? "",
  };
}

/** The `useNodeLocally` command's payload for *node*, dropped at (x, y) if
 *  it was dropped: which node the dialog showed, never its source. */
export function localUsePayload(node: RemoteNode, x?: number, y?: number): string {
  return JSON.stringify({
    import_path: node.importPath,
    name: node.name,
    atlas_id: node.atlasId,
    server: node.server,
    source_sha256: node.sourceSha256,
    install_hint: node.installHint,
    ...(x === undefined ? {} : { x, y }),
  });
}

/** What dropping a sidebar row does: a node not installed only opens the
 *  dialog (its consent is the dialog's to ask); any other node is added by
 *  its import path. */
export function dropAction(data: {
  import_path?: string;
  name: string;
  remote?: RemoteNode | null;
}): { ask: RemoteNode } | { add: string } {
  return data.remote ? { ask: data.remote } : { add: data.import_path ?? "" };
}

export interface RemoteNodeDialogProps {
  node: RemoteNode;
  /** The user's consent for this node: write its source into the custom
   *  package and add it from there. */
  onUseLocally: () => void;
  onClose: () => void;
}

const buttonStyle: React.CSSProperties = {
  fontSize: "12px",
  padding: "4px 12px",
  borderRadius: "4px",
  cursor: "pointer",
  border: `1px solid ${COLOR.gray300}`,
  background: COLOR.white,
  color: COLOR.gray700,
};

/**
 * Asks how to get a node that is not installed: the server's install hint,
 * or "Use locally", which saves the node's source into the custom package and
 * runs it.  Nothing reaches the canvas until the user picks one.
 */
export default function RemoteNodeDialog({
  node,
  onUseLocally,
  onClose,
}: RemoteNodeDialogProps) {
  return (
    <div
      role="dialog"
      aria-label={`${node.name} is not installed`}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 1000,
        background: "rgba(17,24,39,0.35)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
      }}
      onClick={onClose}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          background: COLOR.white,
          borderRadius: "8px",
          boxShadow: "0 8px 32px rgba(0,0,0,0.22)",
          padding: "16px 18px",
          width: "min(640px, 90vw)",
          maxHeight: "85vh",
          overflow: "auto",
          fontSize: "12px",
          color: COLOR.gray700,
          lineHeight: 1.5,
        }}
      >
        <div style={{ fontSize: "14px", fontWeight: 600, color: COLOR.gray900 }}>
          {node.name} is not installed
        </div>
        <div style={{ color: COLOR.gray500, marginBottom: "12px" }}>
          <code>{node.importPath}</code> from {node.server}
          {node.atlasId ? ` (sim-atlas id ${node.atlasId})` : ""}
        </div>

        <div style={{ fontWeight: 600, marginBottom: "4px" }}>Install it</div>
        {node.installHint ? (
          <div>
            Run this in the environment of your kernel, then restart the kernel:
            <pre
              data-testid="install-hint"
              style={{
                background: COLOR.gray100,
                padding: "6px 8px",
                borderRadius: "4px",
                userSelect: "all",
                margin: "4px 0 0",
              }}
            >
              {node.installHint}
            </pre>
          </div>
        ) : (
          <div>The server names no package that provides this node.</div>
        )}

        <div style={{ fontWeight: 600, margin: "14px 0 4px" }}>Use it locally</div>
        {node.canUseLocally ? (
          <>
            <div style={{ marginBottom: "6px" }}>
              Saves the code below, as {node.server} returns it, into your
              custom node package (<code>atlas</code>) and runs it there. Only
              do this if you trust the code.
            </div>
            <CodeBlock code={node.source} title="Source" maxHeight="40vh" />
          </>
        ) : !node.source ? (
          <div>
            The server sent no source with this node, so it cannot be used
            locally.
          </div>
        ) : (
          <div>
            To use it without installing it, set a <code>custom_nodes</code>{" "}
            package in Settings → Node libraries.
          </div>
        )}

        <div
          style={{
            display: "flex",
            justifyContent: "flex-end",
            gap: "8px",
            marginTop: "14px",
          }}
        >
          <button style={buttonStyle} onClick={onClose}>
            {node.canUseLocally ? "Cancel" : "Close"}
          </button>
          {node.canUseLocally && (
            <button
              style={{
                ...buttonStyle,
                background: COLOR.accent,
                borderColor: COLOR.accent,
                color: COLOR.white,
              }}
              onClick={onUseLocally}
            >
              Use locally
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
