/**
 * OutputPanel.tsx
 *
 * Three display modes:
 *  view  — syntax-highlighted HTML / images / plain text (read-only)
 *  edit  — Monaco editor for live workflow code editing
 *  node  — plain textarea + compact single-line metadata toolbar
 *          for creating/editing node functions
 */

import React, {
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import Editor, { OnMount, loader } from "@monaco-editor/react";
import * as monaco from "monaco-editor";
import type * as Monaco from "monaco-editor";

loader.config({ monaco });

import { SendCommandContext } from "./contexts";
import { COLOR, FONT, TEXT, BORDER, SURFACE } from "./theme";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface OutputPanelProps {
  outputData: string;
  outputMime: string;
  onClear: () => void;
  onRegenerateCode: (gs: "list" | "decorator", il: boolean) => void;
  title: string;
  maxHeight: string;
  groupStyle: "list" | "decorator";
  setGroupStyle: (v: "list" | "decorator") => void;
  inlineLocalNodes: boolean;
  setInlineLocalNodes: (v: boolean) => void;
}

type PanelMode = "view" | "edit" | "node";
type ViewTab = "output" | "source";
type RunMode = "graph" | "script";
type ValidStatus = "idle" | "valid" | "error";

interface ValidateResult {
  valid: boolean;
  error: string | null;
  lineno?: number;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function htmlToPlainText(html: string): string {
  if (typeof document === "undefined") return html;
  const div = document.createElement("div");
  div.innerHTML = html;
  return div.textContent ?? div.innerText ?? html;
}

function extractCodeFromMime(mime: string): string {
  try {
    const parts = JSON.parse(mime) as Array<{
      mime_type: string;
      data: string;
    }>;
    const plain = parts.find((p) => p.mime_type === "text/plain");
    if (plain) return plain.data;
    const html = parts.find((p) => p.mime_type === "text/html");
    if (html) return htmlToPlainText(html.data);
  } catch {
    /* ignore */
  }
  return "";
}

function readMimeMeta(mime: string): Record<string, unknown> {
  try {
    const parts = JSON.parse(mime) as Array<{
      mime_type: string;
      metadata: Record<string, unknown>;
    }>;
    return parts[0]?.metadata ?? {};
  } catch {
    return {};
  }
}

function mimeHasContent(mime: string): boolean {
  try {
    const parts = JSON.parse(mime) as Array<{ mime_type: string }>;
    return parts.length > 0;
  } catch {
    return false;
  }
}

function mimeIsSourceCode(mime: string): boolean {
  try {
    const parts = JSON.parse(mime) as Array<{
      mime_type: string;
      metadata?: Record<string, unknown>;
    }>;
    if (!parts.length) return false;
    const meta = parts[0]?.metadata ?? {};

    // Explicitly marked as source code by the backend
    if (meta.source_node !== undefined) return true;
    if (meta.is_group !== undefined) return true;

    // Do NOT classify all text/html as source code — DataFrames are
    // also text/html but should be shown as run output, not source.
    // Only treat as source when the metadata explicitly says so.
    return false;
  } catch {
    return false;
  }
}

function codeMimeFromText(code: string): string {
  return JSON.stringify([
    {
      mime_type: "text/plain",
      data: code,
      metadata: {},
    },
  ]);
}

// ---------------------------------------------------------------------------
// Shared button style
// ---------------------------------------------------------------------------

const btn = (
  active = false,
  danger = false,
  running = false,
): React.CSSProperties => ({
  padding: "1px 7px",
  border: `1px solid ${
    danger
      ? COLOR.error
      : running
        ? COLOR.accent
        : active
          ? COLOR.accent
          : BORDER.darkMedium
  }`,
  borderRadius: "4px",
  background: running
    ? "rgba(99,102,241,0.30)"
    : active
      ? COLOR.accentGlow
      : danger
        ? "rgba(239,68,68,0.12)"
        : "transparent",
  color: running
    ? COLOR.accentText
    : active
      ? COLOR.accentText
      : danger
        ? COLOR.error
        : TEXT.darkSecond,
  cursor: "pointer",
  fontSize: "11px",
  display: "flex",
  alignItems: "center",
  gap: "3px",
  flexShrink: 0,
  transition: "all 0.15s",
  whiteSpace: "nowrap" as const,
  justifyContent: "center",
  lineHeight: "1.5",
});

const tabBtnStyle = (active: boolean): React.CSSProperties => ({
  padding: "0 10px",
  border: "none",
  borderRadius: "3px 3px 0 0",
  borderBottom: active ? `2px solid ${COLOR.accent}` : "2px solid transparent",
  background: active ? COLOR.accentGlow : "transparent",
  color: active ? COLOR.accentText : TEXT.secondary,
  cursor: "pointer",
  fontSize: "11px",
  fontWeight: active ? 600 : 400,
  height: "100%",
  flexShrink: 0,
});

// Shared style for node-editor plain inputs
const nodeInputStyle: React.CSSProperties = {
  fontSize: "11px",
  padding: "2px 7px",
  border: `1px solid ${BORDER.darkMedium}`,
  borderRadius: "4px",
  background: "rgba(255,255,255,0.07)",
  color: "#e2e8f0",
  outline: "none",
  fontFamily: "'JetBrains Mono','Fira Code',monospace",
  boxSizing: "border-box" as const,
  minWidth: 0,
  flex: 1,
};

// ---------------------------------------------------------------------------
// DataFrameView
// Renders HTML output (pandas DataFrames, styled tables, etc.) by:
//  1. Extracting <style> blocks and injecting them into document.head
//     (so CSS class rules like .dataframe actually apply)
//  2. Setting innerHTML on a ref div for the remaining table/body markup
// This bypasses dangerouslySetInnerHTML which does not execute <style>
// tags reliably in all Jupyter/VS Code environments.
// ---------------------------------------------------------------------------

const injectedStyleIds = new Set<string>();

function hashStr(s: string): string {
  let h = 0;
  for (let i = 0; i < Math.min(s.length, 200); i++) {
    h = (Math.imul(31, h) + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h).toString(36);
}

const DataFrameView: React.FC<{ html: string }> = ({ html }) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!html) return;

    // Parse the full HTML string
    const parser = new DOMParser();
    const doc = parser.parseFromString(html, "text/html");

    // Extract every <style> element and inject into document <head>
    // with deduplication so identical DataFrame CSS is only added once.
    Array.from(doc.querySelectorAll("style")).forEach((styleEl) => {
      const css = styleEl.textContent ?? "";
      if (!css.trim()) return;
      const id = `pf-df-style-${hashStr(css)}`;
      if (!document.getElementById(id)) {
        const tag = document.createElement("style");
        tag.id = id;
        tag.textContent = css;
        document.head.appendChild(tag);
        injectedStyleIds.add(id);
      }
      // Remove from the parsed doc so it is not re-rendered inline
      styleEl.remove();
    });

    // Inject remaining markup (the actual table) into the container div
    if (containerRef.current) {
      containerRef.current.innerHTML = doc.body.innerHTML;
    }
  }, [html]);

  return (
    <div
      ref={containerRef}
      style={{
        overflow: "auto",
        background: "#ffffff",
        padding: "10px 14px",
        borderRadius: "4px",
        margin: "4px 0",
        fontSize: "13px",
        fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        color: "#111827",
        // Ensure table borders and backgrounds render correctly
        lineHeight: "1.4",
      }}
    />
  );
};

// ---------------------------------------------------------------------------
// Sub-component: MIME renderer
// ---------------------------------------------------------------------------

const MimeView: React.FC<{
  outputMime: string;
  outputData: string;
  maxHeight: string;
}> = ({ outputMime, outputData, maxHeight }) => {
  let parts: Array<{
    mime_type: string;
    data: string;
    metadata?: Record<string, unknown>;
  }> = [];
  try {
    parts = JSON.parse(outputMime);
  } catch {
    /* ignore */
  }

  if (!parts.length && !outputData) {
    return (
      <div
        style={{
          padding: "14px",
          color: TEXT.muted,
          fontSize: "11px",
          fontStyle: "italic",
        }}
      >
        No output yet. Run a node or convert to code.
      </div>
    );
  }

  return (
    <div style={{ overflowY: "auto", maxHeight }}>
      {parts.map((part, i) => {
        // ── text/html ────────────────────────────────────────────────
        // Use DataFrameView which extracts <style> blocks into <head>
        // so CSS class rules (e.g. .dataframe) actually apply.
        if (part.mime_type === "text/html") {
          return <DataFrameView key={i} html={part.data} />;
        }

        // ── raster images ─────────────────────────────────────────────
        if (part.mime_type === "image/png" || part.mime_type === "image/jpeg") {
          return (
            <img
              key={i}
              src={`data:${part.mime_type};base64,${part.data}`}
              alt="output"
              style={{
                maxWidth: "100%",
                display: "block",
                margin: "8px 0",
              }}
            />
          );
        }

        // ── SVG ──────────────────────────────────────────────────────
        if (part.mime_type === "image/svg+xml") {
          return <DataFrameView key={i} html={part.data} />;
        }

        // ── text/plain ───────────────────────────────────────────────
        const isError = part.metadata?.error === true;
        return (
          <pre
            key={i}
            style={{
              margin: 0,
              padding: "10px",
              fontSize: "12px",
              fontFamily: "'JetBrains Mono','Fira Code',monospace",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              color: isError ? COLOR.error : TEXT.primary,
              background: isError ? "rgba(239,68,68,0.08)" : "transparent",
            }}
          >
            {part.data}
          </pre>
        );
      })}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Sub-component: read-only source view (Monaco)
// ---------------------------------------------------------------------------

const SourceView: React.FC<{ code: string; maxHeight: string }> = ({
  code,
  maxHeight,
}) => {
  if (!code)
    return (
      <div
        style={{
          padding: "14px",
          color: TEXT.muted,
          fontSize: "11px",
          fontStyle: "italic",
        }}
      >
        No source code available.
      </div>
    );
  return (
    <div style={{ height: maxHeight, overflow: "hidden" }}>
      <Editor
        height="100%"
        defaultLanguage="python"
        value={code}
        theme="vs-dark"
        options={{
          readOnly: true,
          minimap: { enabled: false },
          fontSize: 12,
          fontFamily: "'JetBrains Mono','Fira Code',monospace",
          wordWrap: "on",
          lineNumbers: "on",
          scrollBeyondLastLine: false,
          padding: { top: 8, bottom: 8 },
          renderLineHighlight: "none",
          overviewRulerBorder: false,
          occurrencesHighlight: "off",
          selectionHighlight: false,
        }}
      />
    </div>
  );
};

// ---------------------------------------------------------------------------
// Sub-component: Validation badge
// ---------------------------------------------------------------------------

const ValidBadge: React.FC<{
  status: ValidStatus;
  error: string | null;
}> = ({ status, error }) => {
  if (status === "idle") return null;
  const ok = status === "valid";
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "flex-end",
        gap: "2px",
        flexShrink: 0,
        maxWidth: "260px",
      }}
    >
      <span
        style={{
          fontSize: "11px",
          color: ok ? "#22c55e" : COLOR.error,
          fontWeight: 600,
          padding: "1px 7px",
          borderRadius: "4px",
          background: ok ? "rgba(34,197,94,0.10)" : "rgba(239,68,68,0.10)",
          border: `1px solid ${ok ? "#22c55e" : COLOR.error}`,
        }}
      >
        {ok ? "✓ Valid" : "✗ Parse error"}
      </span>
      {!ok && error && (
        <span
          style={{
            fontSize: "10px",
            color: COLOR.error,
            fontFamily: "'JetBrains Mono','Fira Code',monospace",
            wordBreak: "break-word",
            textAlign: "right",
            lineHeight: "1.3",
          }}
        >
          {error}
        </span>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

const OutputPanel: React.FC<OutputPanelProps> = ({
  outputData,
  outputMime,
  onClear,
  onRegenerateCode,
  title,
  maxHeight,
  groupStyle,
  setGroupStyle,
  inlineLocalNodes,
  setInlineLocalNodes,
}) => {
  const sendCommand = useContext(SendCommandContext);

  // Keep a ref so Monaco mount callback (empty deps []) can access latest value
  const sendCommandRef = useRef(sendCommand);
  useEffect(() => {
    sendCommandRef.current = sendCommand;
  }, [sendCommand]);

  // ── Mode & tabs ──────────────────────────────────────────────────
  const [mode, setMode] = useState<PanelMode>("view");
  const [viewTab, setViewTab] = useState<ViewTab>("output");

  // Ref so handleEditorMount (empty deps) can check current mode
  const modeRef = useRef<PanelMode>("view");
  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  // ── Editor state ─────────────────────────────────────────────────
  const [editedCode, setEditedCode] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("graph");
  const [validStatus, setValidStatus] = useState<ValidStatus>("idle");
  const [validError, setValidError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [runOutputReady, setRunOutputReady] = useState(false);

  // ── MIME buckets ─────────────────────────────────────────────────
  const [sourceMime, setSourceMime] = useState("");
  const [runOutputMime, setRunOutputMime] = useState("");
  const [hasRunOutput, setHasRunOutput] = useState(false);

  // ── Node editor state ────────────────────────────────────────────
  const [nodeFilePath, setNodeFilePath] = useState("");
  const [nodeName, setNodeName] = useState("");
  const [lockedPath, setLockedPath] = useState(false);

  // ── Refs ─────────────────────────────────────────────────────────
  const editorRef = useRef<Monaco.editor.IStandaloneCodeEditor | null>(null);
  const runFromEditRef = useRef(false);
  const validateTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const runTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const prevMimeRef = useRef(outputMime);
  const prevDataRef = useRef(outputData);
  const monacoHasFocusRef = useRef(false);

  // ── Cleanup ──────────────────────────────────────────────────────
  useEffect(() => {
    return () => {
      if (validateTimerRef.current) clearTimeout(validateTimerRef.current);
      if (runTimerRef.current) clearTimeout(runTimerRef.current);
      const editor = editorRef.current;
      if (editor && (editor as any)._cleanup) (editor as any)._cleanup();
    };
  }, []);

  // ── Protect standard inputs from Jupyter's global key handler ────
  // REPLACE the entire protectInputs useEffect with:
  useEffect(() => {
    const protectInputs = (e: KeyboardEvent) => {
      const target = e.target as Element | null;
      if (!target) return;
      if (target.closest?.(".monaco-editor")) return;
      if (!target.closest?.(".pf-sidebar")) return;
      if (
        !(
          target instanceof HTMLInputElement ||
          target instanceof HTMLTextAreaElement ||
          target instanceof HTMLSelectElement
        )
      )
        return;
      e.stopPropagation(); // bubble only — capture-phase handlers still fire
    };

    window.addEventListener("keydown", protectInputs, false);
    // keypress intentionally omitted (deprecated)
    window.addEventListener("keyup", protectInputs, false);

    return () => {
      window.removeEventListener("keydown", protectInputs, false);
      window.removeEventListener("keyup", protectInputs, false);
    };
  }, []);

  // ── Monaco mount ─────────────────────────────────────────────────
  const handleEditorMount: OnMount = useCallback((editor, monacoInstance) => {
    editorRef.current = editor;

    const disableJupyterKM = () => {
      /* unchanged */
    };
    const enableJupyterKM = () => {
      /* unchanged */
    };

    editor.onDidFocusEditorWidget(() => {
      monacoHasFocusRef.current = true;
      disableJupyterKM();
    });

    editor.onDidBlurEditorWidget(() => {
      monacoHasFocusRef.current = false;
      enableJupyterKM();
      const value = editor.getValue();
      if (sendCommandRef.current && value.trim()) {
        sendCommandRef.current("validateCode", value);
      }
    });

    // Monaco's own key handler — fires AFTER Monaco has processed the key.
    // Only stop propagation; do NOT stopImmediatePropagation here because
    // Monaco itself needs the event for cursor movement etc.
    editor.onKeyDown((e) => {
      e.browserEvent.stopPropagation();
      // DO NOT call stopImmediatePropagation here
    });

    // Window-level guard — only intercepts events that bubble up to window
    // WITHOUT originating inside Monaco's own DOM subtree.
    const keyHandler = (e: KeyboardEvent) => {
      if (!monacoHasFocusRef.current) return;

      // Always ignore pure modifier keys
      if (
        e.key === "Control" ||
        e.key === "Alt" ||
        e.key === "Shift" ||
        e.key === "Meta"
      )
        return;

      const target = e.target as Element | null;

      // If the event originates inside Monaco's DOM, only stop it from
      // reaching Jupyter's document-level handlers — do NOT prevent default
      // or stop immediate propagation, because Monaco needs to process it.
      if (target?.closest?.(".monaco-editor")) {
        e.stopPropagation(); // prevents Jupyter bubble-phase handlers
        return; // do NOT stopImmediatePropagation
      }

      // Event reached window from outside Monaco while Monaco has focus
      // (e.g. a synthetic event injected by Jupyter or the host shell).
      // Kill it completely — it is not a legitimate Monaco key event.
      e.stopImmediatePropagation();
      e.preventDefault();
    };

    // Use bubble phase (false) so Monaco's own capture-phase handlers
    // on the textarea run first and are never interrupted.
    window.addEventListener("keydown", keyHandler, false);
    window.addEventListener("keypress", keyHandler, false);
    window.addEventListener("keyup", keyHandler, false);

    (editor as any)._cleanup = () => {
      window.removeEventListener("keydown", keyHandler, false);
      window.removeEventListener("keypress", keyHandler, false);
      window.removeEventListener("keyup", keyHandler, false);
      monacoHasFocusRef.current = false;
      enableJupyterKM();
    };
  }, []); // empty deps — stable ref pattern via sendCommandRef

  // ── Monaco options ────────────────────────────────────────────────
  const monacoOptions: Monaco.editor.IStandaloneEditorConstructionOptions = {
    accessibilitySupport: "off", // ← ADD THIS
    minimap: { enabled: false },
    fontSize: 12,
    fontFamily: "'JetBrains Mono','Fira Code',monospace",
    wordWrap: "on",
    lineNumbers: "on",
    scrollBeyondLastLine: false,
    automaticLayout: true,
    padding: { top: 8, bottom: 8 },
    renderLineHighlight: "none",
    overviewRulerBorder: false,
    quickSuggestions: false,
    suggestOnTriggerCharacters: false,
    acceptSuggestionOnEnter: "off",
    tabCompletion: "off",
    wordBasedSuggestions: "off",
    parameterHints: { enabled: false },
    hover: { enabled: false },
    links: false,
    // occurrencesHighlight: "off",
    selectionHighlight: false,
    cursorBlinking: "solid",
    cursorStyle: "line",
  };

  // ── Track incoming outputMime ─────────────────────────────────────
  useEffect(() => {
    if (outputMime === prevMimeRef.current) return;
    prevMimeRef.current = outputMime;

    try {
      const parts = JSON.parse(outputMime);
      if (!Array.isArray(parts) || !parts.length) return;

      const meta = parts[0]?.metadata ?? {};
      if (meta.editor_mode === "node") return;

      if (mimeIsSourceCode(outputMime)) {
        // Source code from "Source" button or "Regenerate"
        if (modeRef.current !== "edit") {
          setSourceMime(outputMime);
          setViewTab("source");
        }
        setHasRunOutput(false);
      } else {
        // Run output (includes DataFrames, plots, text, etc.)
        setRunOutputMime(outputMime);
        setHasRunOutput(true);
        setViewTab("output"); // ← always show Output tab for run results

        setIsRunning(false);
        if (runTimerRef.current) {
          clearTimeout(runTimerRef.current);
          runTimerRef.current = null;
        }

        if (runFromEditRef.current) {
          runFromEditRef.current = false;
          setRunOutputReady(true);
        }
      }
    } catch {
      /* ignore */
    }
  }, [outputMime]);

  // ── Belt-and-suspenders: clear spinner on outputData change ──────
  useEffect(() => {
    if (outputData === prevDataRef.current) return;
    prevDataRef.current = outputData;

    if (isRunning) {
      setIsRunning(false);
      if (runTimerRef.current) {
        clearTimeout(runTimerRef.current);
        runTimerRef.current = null;
      }
    }

    try {
      const parsed = JSON.parse(outputData) as {
        validate_result?: ValidateResult;
      };
      if (parsed.validate_result) {
        const vr = parsed.validate_result;
        setValidStatus(vr.valid ? "valid" : "error");
        setValidError(vr.error ?? null);
      }
    } catch {
      /* not a validate_result */
    }
  }, [outputData, isRunning]);

  // ── Node editor template ──────────────────────────────────────────
  useEffect(() => {
    if (!outputMime) return;
    const meta = readMimeMeta(outputMime);
    if (meta.editor_mode === "node") {
      const code = extractCodeFromMime(outputMime);
      setEditedCode(code);
      setNodeFilePath((meta.file_path as string) ?? "");
      setLockedPath(!!meta.locked_path);
      setNodeName("");
      setMode("node");
    }
  }, [outputMime]);

  // ── Handlers ──────────────────────────────────────────────────────

  const handleCodeChange = useCallback((value: string | undefined) => {
    setEditedCode(value ?? "");
    setValidStatus("idle");
    setValidError(null);
  }, []);

  const handleTextareaChange = useCallback(
    (e: React.ChangeEvent<HTMLTextAreaElement>) => {
      setEditedCode(e.target.value);
    },
    [],
  );

  const enterEditMode = useCallback(() => {
    const code = extractCodeFromMime(sourceMime || outputMime);
    setEditedCode(code);
    setValidStatus("idle");
    setValidError(null);
    setRunOutputReady(false);
    runFromEditRef.current = false;
    setMode("edit");
  }, [sourceMime, outputMime]);

  const handleCancel = useCallback(() => {
    setMode("view");
    setValidStatus("idle");
    setValidError(null);
    setIsRunning(false);
    setRunOutputReady(false);
    runFromEditRef.current = false;
    if (validateTimerRef.current) clearTimeout(validateTimerRef.current);
    if (runTimerRef.current) clearTimeout(runTimerRef.current);
  }, []);

  const handleApply = useCallback(() => {
    if (!sendCommand) return;
    setSourceMime(codeMimeFromText(editedCode));
    sendCommand("applyWorkflowCode", editedCode);
    setMode("view");
    setViewTab("source");
    setValidStatus("idle");
    setRunOutputReady(false);
    runFromEditRef.current = false;
  }, [sendCommand, editedCode]);

  const _doRun = useCallback(
    (code: string, rm: RunMode, fromEdit: boolean) => {
      if (!sendCommand || !code.trim()) return;
      setSourceMime(codeMimeFromText(code));
      runFromEditRef.current = fromEdit;
      setIsRunning(true);
      setRunOutputReady(false);
      if (runTimerRef.current) clearTimeout(runTimerRef.current);
      runTimerRef.current = setTimeout(() => {
        setIsRunning(false);
        runFromEditRef.current = false;
      }, 10_000);
      sendCommand("runWorkflowCode", JSON.stringify({ code, mode: rm }));
    },
    [sendCommand],
  );

  const handleRun = useCallback(() => {
    _doRun(editedCode, runMode, true);
  }, [_doRun, editedCode, runMode]);

  const handleRunFromView = useCallback(() => {
    const code = extractCodeFromMime(sourceMime || outputMime);
    _doRun(code, "graph", false);
  }, [_doRun, sourceMime, outputMime]);

  const handleViewOutput = useCallback(() => {
    setRunOutputReady(false);
    setMode("view");
    setViewTab("output");
  }, []);

  const handleBackToEdit = useCallback(() => {
    setMode("edit");
    setRunOutputReady(false);
  }, []);

  const handleSaveNode = useCallback(() => {
    if (!sendCommand) return;
    sendCommand(
      "saveNodeSource",
      JSON.stringify({
        code: editedCode,
        file_path: nodeFilePath,
        node_name: nodeName,
      }),
    );
    setMode("view");
  }, [sendCommand, editedCode, nodeFilePath, nodeName]);

  const handleNewNode = useCallback(() => {
    if (!sendCommand) return;
    sendCommand("newNodeTemplate", JSON.stringify({ file_path: "" }));
  }, [sendCommand]);

  const handleCopy = useCallback(() => {
    let text = "";
    if (mode !== "view") {
      text = editedCode;
    } else if (viewTab === "source") {
      text = extractCodeFromMime(sourceMime);
    } else {
      text = extractCodeFromMime(runOutputMime) || outputData;
    }
    navigator.clipboard.writeText(text).catch(() => {});
  }, [mode, viewTab, editedCode, sourceMime, runOutputMime, outputData]);

  const handleRegenerate = useCallback(() => {
    onRegenerateCode(groupStyle, inlineLocalNodes);
  }, [onRegenerateCode, groupStyle, inlineLocalNodes]);

  const handleClearAll = useCallback(() => {
    onClear();
    setHasRunOutput(false);
    setRunOutputMime("");
    setSourceMime("");
    setViewTab("output");
    setRunOutputReady(false);
  }, [onClear]);

  // ── Derived ───────────────────────────────────────────────────────
  const btnDisabled = sendCommand === null;
  const hasSource = !!sourceMime || mimeHasContent(outputMime);
  const codePresentInView = mode === "view" && hasSource;
  const showTabStrip = (hasRunOutput || hasSource) && mode !== "node";

  const currentViewMime =
    viewTab === "source"
      ? sourceMime || outputMime
      : hasRunOutput
        ? runOutputMime
        : sourceMime || outputMime;

  // Shared run button
  const RunBtn = (onClick: () => void, disabled: boolean) => (
    <button
      onClick={onClick}
      disabled={disabled || isRunning}
      style={{
        ...btn(false, false, isRunning),
        opacity: disabled ? 0.4 : 1,
        minWidth: "76px",
      }}
      title={isRunning ? "Running…" : "Run workflow"}
    >
      {isRunning ? "⏳ Running…" : "▶ Run"}
    </button>
  );

  // ── Render ────────────────────────────────────────────────────────
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        overflow: "hidden",
        boxSizing: "border-box",
        minHeight: 0,
      }}
    >
      {/* ── Toolbar row 1: top-level controls ───────────────────── */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "4px",
          padding: "2px 8px",
          borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0,
          background: SURFACE.panelTabs,
          minHeight: "26px",
          overflow: "hidden",
        }}
      >
        {/* Code-gen controls — view mode only */}
        {mode === "view" && (
          <>
            <select
              value={groupStyle}
              onChange={(e) =>
                setGroupStyle(e.target.value as "list" | "decorator")
              }
              title="Group style"
              style={{
                fontSize: "11px",
                padding: "1px 4px",
                border: `1px solid ${BORDER.darkMedium}`,
                borderRadius: "4px",
                background: "transparent",
                color: TEXT.darkSecond,
                cursor: "pointer",
                maxWidth: "90px",
              }}
            >
              <option value="decorator">@decorator</option>
              <option value="list">list</option>
            </select>

            <label
              title="Include local node definitions in generated code"
              style={{
                display: "flex",
                alignItems: "center",
                gap: "3px",
                fontSize: "11px",
                color: TEXT.darkSecond,
                cursor: "pointer",
                flexShrink: 0,
                whiteSpace: "nowrap",
              }}
            >
              <input
                type="checkbox"
                checked={inlineLocalNodes}
                onChange={(e) => setInlineLocalNodes(e.target.checked)}
                style={{ margin: 0 }}
              />
              nodes
            </label>

            <button
              onClick={handleRegenerate}
              style={btn()}
              title="Regenerate code"
            >
              ↺
            </button>
          </>
        )}

        <div style={{ flex: 1 }} />

        {codePresentInView && RunBtn(handleRunFromView, btnDisabled)}

        <button onClick={handleCopy} style={btn()} title="Copy to clipboard">
          Copy
        </button>

        {mode === "view" && (
          <button
            onClick={handleClearAll}
            style={btn(false, true)}
            title="Clear output"
          >
            Clear
          </button>
        )}

        {codePresentInView && (
          <button
            onClick={enterEditMode}
            disabled={btnDisabled}
            style={{ ...btn(), opacity: btnDisabled ? 0.4 : 1 }}
            title="Edit code in Monaco editor"
          >
            ✎ Edit
          </button>
        )}

        {mode === "view" && (
          <button
            onClick={handleNewNode}
            disabled={btnDisabled}
            style={{ ...btn(), opacity: btnDisabled ? 0.4 : 1 }}
            title="Create a new node function"
          >
            + Node
          </button>
        )}

        {(mode === "edit" || mode === "node") && (
          <button
            onClick={handleCancel}
            style={btn(false, true)}
            title="Discard changes"
          >
            ✗ Cancel
          </button>
        )}
      </div>

      {/* ── Output / Source tab strip ────────────────────────────── */}
      {showTabStrip && (
        <div
          style={{
            display: "flex",
            height: "24px",
            flexShrink: 0,
            background: SURFACE.panelTabs,
            borderBottom: `1px solid ${BORDER.light}`,
            padding: "0 4px",
            gap: "2px",
            alignItems: "center",
          }}
        >
          {hasRunOutput && (
            <button
              onClick={() => {
                setViewTab("output");
                if (mode === "edit") handleViewOutput();
              }}
              style={tabBtnStyle(viewTab === "output" && mode === "view")}
            >
              Output
            </button>
          )}

          {(hasSource || mode === "edit") && (
            <button
              onClick={() => {
                if (mode !== "edit") setViewTab("source");
              }}
              style={tabBtnStyle(
                mode === "edit" || (viewTab === "source" && mode === "view"),
              )}
            >
              {mode === "edit" ? "✎ Editing" : "Source"}
            </button>
          )}

          {mode === "view" && !!editedCode && (
            <button
              onClick={handleBackToEdit}
              style={{
                marginLeft: "auto",
                padding: "1px 8px",
                border: `1px solid ${COLOR.accent}`,
                borderRadius: "4px",
                background: COLOR.accentGlow,
                color: COLOR.accentText,
                cursor: "pointer",
                fontSize: "10px",
                flexShrink: 0,
              }}
              title="Return to Monaco editor with edits preserved"
            >
              ✎ Back to editor
            </button>
          )}
        </div>
      )}

      {/* ── Edit-mode toolbar row 2 ──────────────────────────────── */}
      {mode === "edit" && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "4px",
            padding: "2px 8px",
            borderBottom: `1px solid ${BORDER.light}`,
            flexShrink: 0,
            background: SURFACE.panelContent,
            minHeight: "28px",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              display: "flex",
              border: `1px solid ${BORDER.darkMedium}`,
              borderRadius: "4px",
              overflow: "hidden",
              flexShrink: 0,
            }}
          >
            {(["graph", "script"] as RunMode[]).map((rm) => (
              <button
                key={rm}
                onClick={() => setRunMode(rm)}
                style={{
                  padding: "1px 8px",
                  border: "none",
                  background: runMode === rm ? COLOR.accentGlow : "transparent",
                  color: runMode === rm ? COLOR.accentText : TEXT.darkSecond,
                  cursor: "pointer",
                  fontSize: "11px",
                  fontWeight: runMode === rm ? 600 : 400,
                }}
              >
                {rm}
              </button>
            ))}
          </div>

          <button
            onClick={handleApply}
            disabled={btnDisabled}
            style={{ ...btn(true), opacity: btnDisabled ? 0.4 : 1 }}
            title="Apply code to graph"
          >
            ✓ Apply
          </button>

          {RunBtn(handleRun, btnDisabled)}

          <div style={{ flex: 1 }} />

          <ValidBadge status={validStatus} error={validError} />
        </div>
      )}

      {/* ── Node-editor toolbar: single compact line ─────────────── */}
      {mode === "node" && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "6px",
            padding: "4px 8px",
            borderBottom: `1px solid ${BORDER.light}`,
            flexShrink: 0,
            background: SURFACE.panelContent,
            minHeight: "32px",
            overflow: "hidden",
          }}
        >
          {/* File label */}
          <span style={{ fontSize: "11px", color: TEXT.muted, flexShrink: 0 }}>
            File:
          </span>

          {lockedPath ? (
            <span
              title={nodeFilePath}
              style={{
                fontSize: "11px",
                color: COLOR.accentText,
                fontFamily: "'JetBrains Mono','Fira Code',monospace",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                flexShrink: 1,
                minWidth: 0,
                maxWidth: "220px",
                background: "rgba(99,102,241,0.08)",
                padding: "1px 6px",
                borderRadius: "4px",
                border: `1px solid ${BORDER.darkMedium}`,
              }}
            >
              {nodeFilePath.split("/").slice(-2).join("/")}
            </span>
          ) : (
            <input
              type="text"
              value={nodeFilePath}
              onChange={(e) => setNodeFilePath(e.target.value)}
              placeholder="path/to/nodes/my_node.py"
              aria-label="Node file path"
              style={{ ...nodeInputStyle, maxWidth: "220px", flexShrink: 1 }}
            />
          )}

          <span
            style={{
              color: BORDER.darkMedium,
              flexShrink: 0,
              fontSize: "14px",
              lineHeight: 1,
            }}
          >
            |
          </span>

          <span style={{ fontSize: "11px", color: TEXT.muted, flexShrink: 0 }}>
            Node:
          </span>

          <input
            type="text"
            value={nodeName}
            onChange={(e) => setNodeName(e.target.value)}
            placeholder="function_name"
            aria-label="Node function name"
            style={{ ...nodeInputStyle, maxWidth: "150px", flexShrink: 1 }}
          />

          <div style={{ flex: 1 }} />

          <button
            onClick={handleSaveNode}
            disabled={btnDisabled || !nodeFilePath.trim()}
            style={{
              ...btn(true),
              opacity: btnDisabled || !nodeFilePath.trim() ? 0.4 : 1,
              cursor:
                btnDisabled || !nodeFilePath.trim() ? "not-allowed" : "pointer",
              flexShrink: 0,
            }}
            title={
              !nodeFilePath.trim()
                ? "Enter a file path first"
                : "Save node source and reload"
            }
          >
            ✓ Save &amp; Reload
          </button>
        </div>
      )}

      {/* ── Content area ─────────────────────────────────────────── */}
      <div
        style={{
          flex: 1,
          overflow: "hidden",
          position: "relative",
          minHeight: 0,
          display: "flex",
          flexDirection: "column",
        }}
      >
        {/* VIEW mode */}
        {mode === "view" && (
          <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
            {viewTab === "source" ? (
              <SourceView
                code={extractCodeFromMime(sourceMime || outputMime)}
                maxHeight={maxHeight}
              />
            ) : (
              <MimeView
                outputMime={currentViewMime}
                outputData={outputData}
                maxHeight={maxHeight}
              />
            )}
          </div>
        )}

        {/* NODE mode */}
        {mode === "node" && (
          <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
            {lockedPath ? (
              // File path came from tree view — use Monaco with syntax highlighting
              // The metadata inputs are read-only so Monaco focus-stealing is not
              // an issue here.
              <Editor
                height="100%"
                defaultLanguage="python"
                value={editedCode}
                onChange={handleCodeChange}
                onMount={handleEditorMount} // ← unchanged
                theme="vs-dark"
                options={monacoOptions}
              />
            ) : (
              // File path is manually entered — use plain textarea so the
              // File/Node name inputs above can receive keyboard focus.
              <textarea
                value={editedCode}
                onChange={handleTextareaChange}
                spellCheck={false}
                style={{
                  width: "100%",
                  height: "100%",
                  resize: "none",
                  border: "none",
                  outline: "none",
                  padding: "10px 12px",
                  fontSize: "12px",
                  fontFamily: "'JetBrains Mono','Fira Code',monospace",
                  background: "#1e1e1e",
                  color: "#d4d4d4",
                  boxSizing: "border-box",
                  lineHeight: "1.6",
                  tabSize: 4,
                  whiteSpace: "pre",
                  overflowWrap: "normal",
                  overflowX: "auto",
                  overflowY: "auto",
                  display: "block",
                }}
              />
            )}
          </div>
        )}

        {/* EDIT mode — Monaco editor */}
        {mode === "edit" && (
          <>
            {/* Run-complete banner */}
            {runOutputReady && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "8px",
                  padding: "3px 10px",
                  background: "rgba(34,197,94,0.12)",
                  borderBottom: "1px solid rgba(34,197,94,0.3)",
                  flexShrink: 0,
                  fontSize: "11px",
                  color: "#22c55e",
                }}
              >
                <span>✓ Run complete</span>
                <button
                  onClick={handleViewOutput}
                  style={{
                    padding: "1px 8px",
                    border: "1px solid rgba(34,197,94,0.4)",
                    borderRadius: "4px",
                    background: "rgba(34,197,94,0.15)",
                    color: "#22c55e",
                    cursor: "pointer",
                    fontSize: "11px",
                  }}
                >
                  View output
                </button>
                <button
                  onClick={() => setRunOutputReady(false)}
                  style={{
                    padding: "1px 6px",
                    border: "none",
                    background: "transparent",
                    color: "#22c55e",
                    cursor: "pointer",
                    fontSize: "11px",
                    opacity: 0.6,
                  }}
                >
                  ✗
                </button>
              </div>
            )}

            <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
              <Editor
                height="100%"
                defaultLanguage="python"
                value={editedCode}
                onChange={handleCodeChange}
                onMount={handleEditorMount}
                theme="vs-dark"
                options={monacoOptions}
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export default OutputPanel;
