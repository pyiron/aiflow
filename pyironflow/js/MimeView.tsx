/**
 * MimeView.tsx
 *
 * Renders the MIME bundle carried by the `output_mime` traitlet.
 *
 * A node with several output ports sends one group of parts per port, each
 * part tagged `metadata.port`.  Those groups become tabs — "All", then one
 * per port — so a node returning, say, a structure and a table shows each in
 * its own proper rendering instead of one flat tuple repr.  Parts with no
 * `port` (everything a single-output node sends, plus the execution-time
 * line) render flat, exactly as they always have.
 */

import React, { useRef, useEffect } from "react";
import { marked } from "marked";

import { COLOR, TEXT, BORDER } from "./theme";
import DataFrameView from "./DataFrameView";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface MimePart {
  mime_type: string;
  data: string;
  metadata?: Record<string, unknown>;
}

export interface PortGroup {
  port: string;
  parts: MimePart[];
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

export function htmlToPlainText(html: string): string {
  if (typeof document === "undefined") return html;
  const div = document.createElement("div");
  div.innerHTML = html;
  return div.textContent ?? div.innerText ?? html;
}

export function unescapeLiteralNewlines(text: string): string {
  return text.replace(/\\n/g, "\n").replace(/\\t/g, "\t");
}

export function looksLikeMarkdown(text: string): boolean {
  if (/^#{1,6} /m.test(text)) return true;
  if (/^```/m.test(text)) return true;
  if (/^---+\s*$/m.test(text)) return true;
  if (/\*\*[^*]+\*\*/.test(text)) return true;
  return false;
}

/** Plain-text rendering of a run of parts — what the Copy button hands over. */
export function partsToText(parts: MimePart[]): string {
  return parts
    .map((p) =>
      p.mime_type === "text/html" || p.mime_type === "application/x-widget-html"
        ? htmlToPlainText(p.data)
        : p.mime_type.startsWith("image/")
          ? ""
          : p.data,
    )
    .filter((t) => t.trim())
    .join("\n");
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

/**
 * Split parts into per-port groups plus the un-ported remainder.
 *
 * Port order follows first appearance, which is the node's own port order.
 * `footer` holds every part with no `metadata.port` — the execution-time line
 * and every bundle predating per-port output.
 */
export function groupPartsByPort(parts: MimePart[]): {
  ports: PortGroup[];
  footer: MimePart[];
} {
  const ports: PortGroup[] = [];
  const byPort = new Map<string, PortGroup>();
  const footer: MimePart[] = [];

  for (const part of parts) {
    const port = part.metadata?.port;
    if (typeof port !== "string" || !port) {
      footer.push(part);
      continue;
    }
    let group = byPort.get(port);
    if (!group) {
      group = { port, parts: [] };
      byPort.set(port, group);
      ports.push(group);
    }
    group.parts.push(part);
  }

  return { ports, footer };
}

// ---------------------------------------------------------------------------
// Styles
// ---------------------------------------------------------------------------

const portTabStyle = (active: boolean): React.CSSProperties => ({
  padding: "2px 10px",
  border: "none",
  borderRadius: "3px 3px 0 0",
  borderBottom: active ? `2px solid ${COLOR.accent}` : "2px solid transparent",
  background: active ? COLOR.accentGlow : "transparent",
  color: active ? COLOR.accentText : TEXT.secondary,
  cursor: "pointer",
  fontSize: "11px",
  fontWeight: active ? 600 : 400,
  fontFamily: "'JetBrains Mono','Fira Code',monospace",
  flexShrink: 0,
});

const portHeaderStyle: React.CSSProperties = {
  padding: "6px 14px 2px",
  fontSize: "11px",
  fontWeight: 600,
  color: TEXT.muted,
  fontFamily: "'JetBrains Mono','Fira Code',monospace",
};

// ---------------------------------------------------------------------------
// Markdown rendering with clickable file:// links
// ---------------------------------------------------------------------------

const MarkdownView: React.FC<{
  markdown: string;
  onOpenPath?: (path: string) => void;
  onRunCommand?: (cmd: string, arg: string) => void;
}> = ({ markdown, onOpenPath, onRunCommand }) => {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const container = ref.current;
    if (!container) return;
    const handler = (e: MouseEvent) => {
      const target = e.target as HTMLElement;
      // data-pf-open opens a file; data-pf-cmd sends an arbitrary backend
      // command. Both exist because a webview intercepts a real href before
      // React ever sees the click.
      const link = target?.closest?.("[data-pf-open]");
      if (link) {
        e.preventDefault();
        const path = link.getAttribute("data-pf-open") ?? "";
        if (path) onOpenPath?.(path);
        return;
      }
      const action = target?.closest?.("[data-pf-cmd]");
      if (!action) return;
      e.preventDefault();
      const cmd = action.getAttribute("data-pf-cmd") ?? "";
      if (cmd) onRunCommand?.(cmd, action.getAttribute("data-pf-arg") ?? "");
    };
    container.addEventListener("click", handler);
    return () => container.removeEventListener("click", handler);
  }, [onOpenPath, onRunCommand]);
  const html = marked(markdown) as string;
  return (
    <div
      ref={ref}
      style={{ padding: "10px 14px", fontSize: "13px", lineHeight: 1.6, color: TEXT.primary }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

// ---------------------------------------------------------------------------
// Part rendering
// ---------------------------------------------------------------------------

function renderPart(
  part: MimePart,
  key: React.Key,
  onOpenWorkflowFile?: (path: string) => void,
  onRunCommand?: (cmd: string, arg: string) => void,
): React.ReactNode {
  if (part.mime_type === "application/x-widget-html") {
    return (
      <iframe key={key} srcDoc={part.data}
        style={{ width: "100%", flex: 1, border: "none", display: "block", minHeight: 0 }}
        sandbox="allow-scripts allow-same-origin" />
    );
  }
  if (part.mime_type === "text/html") {
    return <DataFrameView key={key} html={part.data} onOpenPath={onOpenWorkflowFile} />;
  }
  if (part.mime_type === "image/png" || part.mime_type === "image/jpeg") {
    return (
      <img key={key} src={`data:${part.mime_type};base64,${part.data}`}
        alt="output" style={{ maxWidth: "100%", display: "block", margin: "8px 0" }} />
    );
  }
  if (part.mime_type === "image/svg+xml") {
    return <DataFrameView key={key} html={part.data} />;
  }
  if (part.mime_type === "text/markdown") {
    return (
      <MarkdownView
        key={key}
        markdown={unescapeLiteralNewlines(part.data)}
        onOpenPath={onOpenWorkflowFile}
        onRunCommand={onRunCommand}
      />
    );
  }
  const isError = part.metadata?.error === true;
  const text = unescapeLiteralNewlines(part.data);
  if (!isError && looksLikeMarkdown(text)) {
    const html = marked(text) as string;
    return (
      <div key={key}
        style={{ padding: "10px 14px", fontSize: "13px", lineHeight: 1.6, color: TEXT.primary }}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return (
    <pre key={key} style={{
      margin: 0, padding: "10px", fontSize: "12px",
      fontFamily: "'JetBrains Mono','Fira Code',monospace",
      whiteSpace: "pre-wrap", wordBreak: "break-word",
      color: isError ? COLOR.error : TEXT.primary,
      background: isError ? "rgba(239,68,68,0.08)" : "transparent",
    }}>
      {text}
    </pre>
  );
}

// ---------------------------------------------------------------------------
// MimeView
// ---------------------------------------------------------------------------

const MimeView: React.FC<{
  outputMime: string;
  outputData: string;
  onOpenWorkflowFile?: (path: string) => void;
  /** Sends a backend command on behalf of a `data-pf-cmd` link in markdown. */
  onRunCommand?: (cmd: string, arg: string) => void;
  /** Selected output port; `null` is the "All" tab. Ignored when un-tabbed. */
  activePort?: string | null;
  onSelectPort?: (port: string | null) => void;
}> = ({ outputMime, outputData, onOpenWorkflowFile, onRunCommand, activePort = null, onSelectPort }) => {
  let parts: MimePart[] = [];
  try { parts = JSON.parse(outputMime); } catch { /* ignore */ }
  if (!Array.isArray(parts)) parts = [];

  if (!parts.length && !outputData) {
    return (
      <div style={{ padding: "14px", color: TEXT.muted, fontSize: "11px", fontStyle: "italic" }}>
        No output yet. Run a node or convert to code.
      </div>
    );
  }

  const { ports, footer } = groupPartsByPort(parts);
  const tabbed = ports.length > 1;

  // A port the current bundle no longer has falls back to "All" rather than
  // showing an empty pane — new output can arrive with different ports.
  const selected =
    tabbed && activePort !== null && ports.some((g) => g.port === activePort)
      ? activePort
      : null;

  const visible: MimePart[] = tabbed
    ? selected === null
      ? ports.flatMap((g) => g.parts)
      : (ports.find((g) => g.port === selected)?.parts ?? [])
    : parts;

  // Widgets own their vertical space via an iframe, so the scroll container
  // must not also scroll — but only when a widget is actually on screen.
  const hasWidget = visible.some((p) => p.mime_type === "application/x-widget-html");

  const body = tabbed && selected === null
    ? ports.map((group) => (
        <React.Fragment key={group.port}>
          <div style={portHeaderStyle}>{group.port}</div>
          {group.parts.map((part, i) => renderPart(part, `${group.port}-${i}`, onOpenWorkflowFile, onRunCommand))}
        </React.Fragment>
      ))
    : visible.map((part, i) => renderPart(part, i, onOpenWorkflowFile, onRunCommand));

  return (
    <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
      {tabbed && (
        <div
          role="tablist"
          aria-label="Output ports"
          style={{
            display: "flex", alignItems: "flex-end", gap: "2px",
            padding: "3px 8px 0", flexShrink: 0,
            borderBottom: `1px solid ${BORDER.light}`, overflowX: "auto",
          }}
        >
          <button role="tab" aria-selected={selected === null}
            onClick={() => onSelectPort?.(null)} style={portTabStyle(selected === null)}>
            All
          </button>
          {ports.map((group) => (
            <button key={group.port} role="tab" aria-selected={selected === group.port}
              onClick={() => onSelectPort?.(group.port)} style={portTabStyle(selected === group.port)}>
              {group.port}
            </button>
          ))}
        </div>
      )}

      <div style={{
        flex: 1, minHeight: 0, display: "flex", flexDirection: "column",
        overflowY: hasWidget ? "hidden" : "auto",
      }}>
        {body}
      </div>

      {tabbed && footer.map((part, i) => (
        <div key={`footer-${i}`} style={{ flexShrink: 0, borderTop: `1px solid ${BORDER.light}` }}>
          {renderPart(part, i, onOpenWorkflowFile, onRunCommand)}
        </div>
      ))}
    </div>
  );
};

export default MimeView;
