/**
 * OutputPanel.tsx
 *
 * Three display modes:
 *  view  — syntax-highlighted HTML / images / plain text (read-only)
 *  edit  — Monaco editor for live workflow code editing
 *  node  — plain textarea + compact single-line metadata toolbar
 *          for creating/editing node functions
 *          (Monaco is deliberately NOT rendered in node mode so it cannot
 *           steal focus from the metadata input fields)
 */

import React, {
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import Editor, { OnMount } from "@monaco-editor/react";
import type * as Monaco from "monaco-editor";

import { SendCommandContext } from "./contexts";
import { COLOR, FONT, TEXT, BORDER, SURFACE } from "./theme";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface OutputPanelProps {
  outputData:          string;
  outputMime:          string;
  onClear:             () => void;
  onRegenerateCode:    (gs: "list" | "decorator", il: boolean) => void;
  title:               string;
  maxHeight:           string;
  groupStyle:          "list" | "decorator";
  setGroupStyle:       (v: "list" | "decorator") => void;
  inlineLocalNodes:    boolean;
  setInlineLocalNodes: (v: boolean) => void;
}

type PanelMode   = "view" | "edit" | "node";
type ViewTab     = "output" | "source";
type RunMode     = "graph" | "script";
type ValidStatus = "idle" | "valid" | "error";

interface ValidateResult {
  valid:   boolean;
  error:   string | null;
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
      data:      string;
    }>;
    const plain = parts.find((p) => p.mime_type === "text/plain");
    if (plain) return plain.data;
    const html = parts.find((p) => p.mime_type === "text/html");
    if (html) return htmlToPlainText(html.data);
  } catch { /* ignore */ }
  return "";
}

function readMimeMeta(mime: string): Record<string, unknown> {
  try {
    const parts = JSON.parse(mime) as Array<{
      mime_type: string;
      metadata:  Record<string, unknown>;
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
    return (
      parts.some((p) => p.mime_type === "text/html") ||
      meta.source_node !== undefined ||
      meta.is_group    !== undefined
    );
  } catch {
    return false;
  }
}

function codeMimeFromText(code: string): string {
  return JSON.stringify([{
    mime_type: "text/plain",
    data:      code,
    metadata:  {},
  }]);
}

// ---------------------------------------------------------------------------
// Shared button style
// ---------------------------------------------------------------------------

const btn = (
  active  = false,
  danger  = false,
  running = false,
): React.CSSProperties => ({
  padding:        "1px 7px",
  border:         `1px solid ${
    danger   ? COLOR.error
    : running ? COLOR.accent
    : active  ? COLOR.accent
    : BORDER.darkMedium
  }`,
  borderRadius:   "4px",
  background:     running ? "rgba(99,102,241,0.30)"
                 : active  ? COLOR.accentGlow
                 : danger   ? "rgba(239,68,68,0.12)"
                 : "transparent",
  color:          running ? COLOR.accentText
                 : active  ? COLOR.accentText
                 : danger   ? COLOR.error
                 : TEXT.darkSecond,
  cursor:         "pointer",
  fontSize:       "11px",
  display:        "flex",
  alignItems:     "center",
  gap:            "3px",
  flexShrink:     0,
  transition:     "all 0.15s",
  whiteSpace:     "nowrap" as const,
  justifyContent: "center",
  lineHeight:     "1.5",
});

const tabBtnStyle = (active: boolean): React.CSSProperties => ({
  padding:      "0 10px",
  border:       "none",
  borderRadius: "3px 3px 0 0",
  borderBottom: active
    ? `2px solid ${COLOR.accent}`
    : "2px solid transparent",
  background:   active ? COLOR.accentGlow : "transparent",
  color:        active ? COLOR.accentText  : TEXT.secondary,
  cursor:       "pointer",
  fontSize:     "11px",
  fontWeight:   active ? 600 : 400,
  height:       "100%",
  flexShrink:   0,
});

// Shared style for node-editor plain inputs
const nodeInputStyle: React.CSSProperties = {
  fontSize:     "11px",
  padding:      "2px 7px",
  border:       `1px solid ${BORDER.darkMedium}`,
  borderRadius: "4px",
  background:   "rgba(255,255,255,0.07)",
  color:        "#e2e8f0",
  outline:      "none",
  fontFamily:   "'JetBrains Mono','Fira Code',monospace",
  boxSizing:    "border-box" as const,
  minWidth:     0,
  flex:         1,
};

// ---------------------------------------------------------------------------
// Sub-component: MIME renderer
// ---------------------------------------------------------------------------

const MimeView: React.FC<{
  outputMime: string;
  outputData: string;
  maxHeight:  string;
}> = ({ outputMime, outputData, maxHeight }) => {
  let parts: Array<{
    mime_type: string;
    data:      string;
    metadata?: Record<string, unknown>;
  }> = [];
  try { parts = JSON.parse(outputMime); } catch { /* ignore */ }

  if (!parts.length && !outputData) {
    return (
      <div style={{
        padding:   "14px",
        color:     TEXT.muted,
        fontSize:  "11px",
        fontStyle: "italic",
      }}>
        No output yet. Run a node or convert to code.
      </div>
    );
  }

  return (
    <div style={{ overflowY: "auto", maxHeight }}>
      {parts.map((part, i) => {
        if (part.mime_type === "text/html")
          return (
            <div
              key={i}
              dangerouslySetInnerHTML={{ __html: part.data }}
              style={{ overflow: "auto" }}
            />
          );
        if (
          part.mime_type === "image/png" ||
          part.mime_type === "image/jpeg"
        )
          return (
            <img
              key={i}
              src={`data:${part.mime_type};base64,${part.data}`}
              alt="output"
              style={{ maxWidth: "100%", display: "block", margin: "8px 0" }}
            />
          );
        if (part.mime_type === "image/svg+xml")
          return (
            <div
              key={i}
              dangerouslySetInnerHTML={{ __html: part.data }}
              style={{ overflow: "auto" }}
            />
          );
        const isError = part.metadata?.error === true;
        return (
          <pre key={i} style={{
            margin:     0,
            padding:    "10px",
            fontSize:   "12px",
            fontFamily: "'JetBrains Mono','Fira Code',monospace",
            whiteSpace: "pre-wrap",
            wordBreak:  "break-word",
            color:      isError ? COLOR.error : TEXT.primary,
            background: isError ? "rgba(239,68,68,0.08)" : "transparent",
          }}>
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
      <div style={{
        padding:   "14px",
        color:     TEXT.muted,
        fontSize:  "11px",
        fontStyle: "italic",
      }}>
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
          readOnly:             true,
          minimap:              { enabled: false },
          fontSize:             12,
          fontFamily:           "'JetBrains Mono','Fira Code',monospace",
          wordWrap:             "on",
          lineNumbers:          "on",
          scrollBeyondLastLine: false,
          padding:              { top: 8, bottom: 8 },
          renderLineHighlight:  "none",
          overviewRulerBorder:  false,
          occurrencesHighlight: "off",
          selectionHighlight:   false,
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
  error:  string | null;
}> = ({ status, error }) => {
  if (status === "idle") return null;
  const ok = status === "valid";
  return (
    <div style={{
      display:       "flex",
      flexDirection: "column",
      alignItems:    "flex-end",
      gap:           "2px",
      flexShrink:    0,
      maxWidth:      "260px",
    }}>
      <span style={{
        fontSize:     "11px",
        color:        ok ? "#22c55e" : COLOR.error,
        fontWeight:   600,
        padding:      "1px 7px",
        borderRadius: "4px",
        background:   ok ? "rgba(34,197,94,0.10)" : "rgba(239,68,68,0.10)",
        border:       `1px solid ${ok ? "#22c55e" : COLOR.error}`,
      }}>
        {ok ? "✓ Valid" : "✗ Parse error"}
      </span>
      {!ok && error && (
        <span style={{
          fontSize:   "10px",
          color:      COLOR.error,
          fontFamily: "'JetBrains Mono','Fira Code',monospace",
          wordBreak:  "break-word",
          textAlign:  "right",
          lineHeight: "1.3",
        }}>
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
  useEffect(() => { sendCommandRef.current = sendCommand; }, [sendCommand]);

  // ── Mode & tabs ──────────────────────────────────────────────────
  const [mode,    setMode]    = useState<PanelMode>("view");
  const [viewTab, setViewTab] = useState<ViewTab>("output");

  // Ref so handleEditorMount (empty deps) can check current mode
  const modeRef = useRef<PanelMode>("view");
  useEffect(() => { modeRef.current = mode; }, [mode]);

  // ── Editor state ─────────────────────────────────────────────────
  const [editedCode,     setEditedCode]     = useState("");
  const [runMode,        setRunMode]        = useState<RunMode>("graph");
  const [validStatus,    setValidStatus]    = useState<ValidStatus>("idle");
  const [validError,     setValidError]     = useState<string | null>(null);
  const [isRunning,      setIsRunning]      = useState(false);
  const [runOutputReady, setRunOutputReady] = useState(false);

  // ── MIME buckets ─────────────────────────────────────────────────
  const [sourceMime,    setSourceMime]    = useState("");
  const [runOutputMime, setRunOutputMime] = useState("");
  const [hasRunOutput,  setHasRunOutput]  = useState(false);

  // ── Node editor state ────────────────────────────────────────────
  const [nodeFilePath, setNodeFilePath] = useState("");
  const [nodeName,     setNodeName]     = useState("");
  const [lockedPath,   setLockedPath]   = useState(false);

  // ── Refs ─────────────────────────────────────────────────────────
  const editorRef           = useRef<Monaco.editor.IStandaloneCodeEditor | null>(null);
  const runFromEditRef      = useRef(false);
  const validateTimerRef    = useRef<ReturnType<typeof setTimeout> | null>(null);
  const runTimerRef         = useRef<ReturnType<typeof setTimeout> | null>(null);
  const prevMimeRef         = useRef(outputMime);
  const prevDataRef         = useRef(outputData);
  const monacoHasFocusRef   = useRef(false);

  // ── Cleanup ──────────────────────────────────────────────────────
  useEffect(() => {
    return () => {
      if (validateTimerRef.current) clearTimeout(validateTimerRef.current);
      if (runTimerRef.current)      clearTimeout(runTimerRef.current);
      const editor = editorRef.current;
      if (editor && (editor as any)._cleanup) (editor as any)._cleanup();
    };
  }, []);

  // ── Protect standard inputs from Jupyter's global key handler ────
  useEffect(() => {
    const protectInputs = (e: KeyboardEvent) => {
      const target = e.target as Element | null;
      if (!target) return;

      // Check if this input is INSIDE a Monaco editor container.
      // Monaco uses a hidden <textarea> as its keyboard input surface.
      // We must NOT intercept those events — Monaco needs them for
      // cursor movement, selection, typing, etc.
      if (target.closest(".monaco-editor")) return;

      // For all other standard inputs (our File/Node name fields),
      // block Jupyter's command-mode handler from seeing the event.
      if (
        target instanceof HTMLInputElement    ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement
      ) {
        e.stopImmediatePropagation();
      }
    };

    window.addEventListener("keydown",  protectInputs, true);
    window.addEventListener("keypress", protectInputs, true);
    window.addEventListener("keyup",    protectInputs, true);

    return () => {
      window.removeEventListener("keydown",  protectInputs, true);
      window.removeEventListener("keypress", protectInputs, true);
      window.removeEventListener("keyup",    protectInputs, true);
    };
  }, []);

  // ── Monaco mount (edit mode only) ────────────────────────────────
  const handleEditorMount: OnMount = useCallback((editor) => {
    editorRef.current = editor;

    const keyHandler = (e: KeyboardEvent) => {
      if (!monacoHasFocusRef.current) return;
      const target = e.target as Element | null;
      if (!target) return;

      // Never intercept events originating from inside Monaco's own DOM.
      // Monaco uses a hidden <textarea> as its keyboard surface — blocking
      // its events would break cursor movement, selection, and typing.
      if ((target as Element).closest?.(".monaco-editor")) return;

      // Allow standard HTML inputs to receive their own keystrokes.
      if (
        target instanceof HTMLInputElement    ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement   ||
        (target instanceof HTMLElement && target.isContentEditable)
      ) {
        return;
      }

      // Block Jupyter's command-mode handler from seeing this event.
      e.stopImmediatePropagation();
    };

    window.addEventListener("keydown",  keyHandler, true);
    window.addEventListener("keypress", keyHandler, true);
    window.addEventListener("keyup",    keyHandler, true);

    editor.onDidFocusEditorWidget(() => {
      monacoHasFocusRef.current = true;
    });

    editor.onDidBlurEditorWidget(() => {
      monacoHasFocusRef.current = false;
      const value = editor.getValue();
      if (sendCommandRef.current && value.trim()) {
        sendCommandRef.current("validateCode", value);
      }
    });

    (editor as any)._cleanup = () => {
      window.removeEventListener("keydown",  keyHandler, true);
      window.removeEventListener("keypress", keyHandler, true);
      window.removeEventListener("keyup",    keyHandler, true);
      monacoHasFocusRef.current = false;
    };
  }, []);

  // ── Monaco options ────────────────────────────────────────────────
  const monacoOptions: Monaco.editor.IStandaloneEditorConstructionOptions = {
    minimap:                    { enabled: false },
    fontSize:                   12,
    fontFamily:                 "'JetBrains Mono','Fira Code',monospace",
    wordWrap:                   "on",
    lineNumbers:                "on",
    scrollBeyondLastLine:       false,
    automaticLayout:            true,
    padding:                    { top: 8, bottom: 8 },
    renderLineHighlight:        "none",
    overviewRulerBorder:        false,
    quickSuggestions:           false,
    suggestOnTriggerCharacters: false,
    acceptSuggestionOnEnter:    "off",
    tabCompletion:              "off",
    wordBasedSuggestions:       "off",
    parameterHints:             { enabled: false },
    hover:                      { enabled: false },
    links:                      false,
    occurrencesHighlight:       "off",
    selectionHighlight:         false,
    cursorBlinking:             "solid",
    cursorStyle:                "line",
  };

  // ── Track incoming outputMime ─────────────────────────────────────
  useEffect(() => {
    if (outputMime === prevMimeRef.current) return;
    prevMimeRef.current = outputMime;

    try {
      const parts = JSON.parse(outputMime);
      if (!Array.isArray(parts) || !parts.length) return;

      const meta = parts[0]?.metadata ?? {};
      if (meta.editor_mode === "node") return; // handled below

      if (mimeIsSourceCode(outputMime)) {
        if (modeRef.current !== "edit") {
          setSourceMime(outputMime);
          setViewTab("source");
        }
        setHasRunOutput(false);
      } else {
        setRunOutputMime(outputMime);
        setHasRunOutput(true);
        setViewTab("output");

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
    } catch { /* ignore */ }
  }, [outputMime]);

  // ── Validate result + spinner clear via outputData ────────────────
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
    } catch { /* not a validate_result */ }
  }, [outputData, isRunning]);

  // ── Node editor template ──────────────────────────────────────────
  useEffect(() => {
    if (!outputMime) return;
    const meta = readMimeMeta(outputMime);
    if (meta.editor_mode === "node") {
      const code = extractCodeFromMime(outputMime);
      setEditedCode(code);
      setNodeFilePath((meta.file_path as string) ?? "");
      setLockedPath(!!(meta.locked_path));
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
    if (runTimerRef.current)      clearTimeout(runTimerRef.current);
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
    sendCommand("saveNodeSource", JSON.stringify({
      code:      editedCode,
      file_path: nodeFilePath,
      node_name: nodeName,
    }));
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

// ── Monaco mount for NODE mode ────────────────────────────────────
// Same keyboard handling as edit mode but also blurs Monaco on mount
// so the File / Node name inputs can receive focus immediately.
const handleNodeEditorMount: OnMount = useCallback((editor) => {
  editorRef.current = editor;

  setTimeout(() => {
    monacoHasFocusRef.current = false;
    try {
      const domNode = editor.getDomNode();
      if (domNode) (domNode as HTMLElement).blur();
    } catch { /* ignore */ }
  }, 0);

  const keyHandler = (e: KeyboardEvent) => {
    if (!monacoHasFocusRef.current) return;
    const target = e.target as Element | null;
    if (!target) return;

    // Never intercept events from inside Monaco's own DOM
    if ((target as Element).closest?.(".monaco-editor")) return;

    if (
      target instanceof HTMLInputElement    ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement   ||
      (target instanceof HTMLElement && target.isContentEditable)
    ) {
      return;
    }

    e.stopImmediatePropagation();
  };

  window.addEventListener("keydown",  keyHandler, true);
  window.addEventListener("keypress", keyHandler, true);
  window.addEventListener("keyup",    keyHandler, true);

  editor.onDidFocusEditorWidget(() => {
    monacoHasFocusRef.current = true;
  });

  editor.onDidBlurEditorWidget(() => {
    monacoHasFocusRef.current = false;
  });

  (editor as any)._cleanup = () => {
    window.removeEventListener("keydown",  keyHandler, true);
    window.removeEventListener("keypress", keyHandler, true);
    window.removeEventListener("keyup",    keyHandler, true);
    monacoHasFocusRef.current = false;
  };
}, []);

  // ── Derived ───────────────────────────────────────────────────────
  const btnDisabled       = sendCommand === null;
  const hasSource         = !!sourceMime || mimeHasContent(outputMime);
  const codePresentInView = mode === "view" && hasSource;
  const showTabStrip      = (hasRunOutput || hasSource) && mode !== "node";

  const currentViewMime =
    viewTab === "source"
      ? (sourceMime || outputMime)
      : (hasRunOutput ? runOutputMime : (sourceMime || outputMime));

  // Shared run button
  const RunBtn = (onClick: () => void, disabled: boolean) => (
    <button
      onClick={onClick}
      disabled={disabled || isRunning}
      style={{
        ...btn(false, false, isRunning),
        opacity:  disabled ? 0.4 : 1,
        minWidth: "76px",
      }}
      title={isRunning ? "Running…" : "Run workflow"}
    >
      {isRunning ? "⏳ Running…" : "▶ Run"}
    </button>
  );

  // ── Render ────────────────────────────────────────────────────────
  return (
    <div style={{
      display:       "flex",
      flexDirection: "column",
      height:        "100%",
      overflow:      "hidden",
      boxSizing:     "border-box",
      minHeight:     0,
    }}>

      {/* ── Toolbar row 1: top-level controls ───────────────────── */}
      <div style={{
        display:      "flex",
        alignItems:   "center",
        gap:          "4px",
        padding:      "2px 8px",
        borderBottom: `1px solid ${BORDER.light}`,
        flexShrink:   0,
        background:   SURFACE.panelTabs,
        minHeight:    "26px",
        overflow:     "hidden",
      }}>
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
                fontSize:     "11px",
                padding:      "1px 4px",
                border:       `1px solid ${BORDER.darkMedium}`,
                borderRadius: "4px",
                background:   "transparent",
                color:        TEXT.darkSecond,
                cursor:       "pointer",
                maxWidth:     "90px",
              }}
            >
              <option value="decorator">@decorator</option>
              <option value="list">list</option>
            </select>

            <label
              title="Include local node definitions in generated code"
              style={{
                display:    "flex",
                alignItems: "center",
                gap:        "3px",
                fontSize:   "11px",
                color:      TEXT.darkSecond,
                cursor:     "pointer",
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

        {/* Run — view mode when source present */}
        {codePresentInView && RunBtn(handleRunFromView, btnDisabled)}

        {/* Copy */}
        <button onClick={handleCopy} style={btn()} title="Copy to clipboard">
          Copy
        </button>

        {/* Clear — view mode only */}
        {mode === "view" && (
          <button
            onClick={handleClearAll}
            style={btn(false, true)}
            title="Clear output"
          >
            Clear
          </button>
        )}

        {/* Edit — view mode, source present */}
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

        {/* + Node — view mode only */}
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

        {/* Cancel — edit / node modes */}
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
        <div style={{
          display:      "flex",
          height:       "24px",
          flexShrink:   0,
          background:   SURFACE.panelTabs,
          borderBottom: `1px solid ${BORDER.light}`,
          padding:      "0 4px",
          gap:          "2px",
          alignItems:   "center",
        }}>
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
                mode === "edit" ||
                (viewTab === "source" && mode === "view"),
              )}
            >
              {mode === "edit" ? "✎ Editing" : "Source"}
            </button>
          )}

          {/* Back to editor — view mode when prior edits exist */}
          {mode === "view" && !!editedCode && (
            <button
              onClick={handleBackToEdit}
              style={{
                marginLeft:   "auto",
                padding:      "1px 8px",
                border:       `1px solid ${COLOR.accent}`,
                borderRadius: "4px",
                background:   COLOR.accentGlow,
                color:        COLOR.accentText,
                cursor:       "pointer",
                fontSize:     "10px",
                flexShrink:   0,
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
        <div style={{
          display:      "flex",
          alignItems:   "center",
          gap:          "4px",
          padding:      "2px 8px",
          borderBottom: `1px solid ${BORDER.light}`,
          flexShrink:   0,
          background:   SURFACE.panelContent,
          minHeight:    "28px",
          overflow:     "hidden",
        }}>
          {/* Run mode toggle */}
          <div style={{
            display:      "flex",
            border:       `1px solid ${BORDER.darkMedium}`,
            borderRadius: "4px",
            overflow:     "hidden",
            flexShrink:   0,
          }}>
            {(["graph", "script"] as RunMode[]).map((rm) => (
              <button
                key={rm}
                onClick={() => setRunMode(rm)}
                style={{
                  padding:    "1px 8px",
                  border:     "none",
                  background: runMode === rm ? COLOR.accentGlow : "transparent",
                  color:      runMode === rm ? COLOR.accentText : TEXT.darkSecond,
                  cursor:     "pointer",
                  fontSize:   "11px",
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
        <div style={{
          display:      "flex",
          alignItems:   "center",
          gap:          "6px",
          padding:      "4px 8px",
          borderBottom: `1px solid ${BORDER.light}`,
          flexShrink:   0,
          background:   SURFACE.panelContent,
          minHeight:    "32px",
          overflow:     "hidden",
        }}>
          {/* File label */}
          <span style={{
            fontSize:   "11px",
            color:      TEXT.muted,
            flexShrink: 0,
          }}>
            File:
          </span>

          {/* File value — read-only badge when from tree, editable otherwise */}
          {lockedPath ? (
            <span
              title={nodeFilePath}
              style={{
                fontSize:     "11px",
                color:        COLOR.accentText,
                fontFamily:   "'JetBrains Mono','Fira Code',monospace",
                overflow:     "hidden",
                textOverflow: "ellipsis",
                whiteSpace:   "nowrap",
                flexShrink:   1,
                minWidth:     0,
                maxWidth:     "220px",
                background:   "rgba(99,102,241,0.08)",
                padding:      "1px 6px",
                borderRadius: "4px",
                border:       `1px solid ${BORDER.darkMedium}`,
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
              style={{
                ...nodeInputStyle,
                maxWidth:   "220px",
                flexShrink: 1,
              }}
            />
          )}

          {/* Divider */}
          <span style={{
            color:      BORDER.darkMedium,
            flexShrink: 0,
            fontSize:   "14px",
            lineHeight: 1,
          }}>
            |
          </span>

          {/* Node label */}
          <span style={{
            fontSize:   "11px",
            color:      TEXT.muted,
            flexShrink: 0,
          }}>
            Node:
          </span>

          {/* Node name input */}
          <input
            type="text"
            value={nodeName}
            onChange={(e) => setNodeName(e.target.value)}
            placeholder="function_name"
            aria-label="Node function name"
            style={{
              ...nodeInputStyle,
              maxWidth:   "150px",
              flexShrink: 1,
            }}
          />

          {/* Spacer pushes Save to the right */}
          <div style={{ flex: 1 }} />

          {/* Save & Reload */}
          <button
            onClick={handleSaveNode}
            disabled={btnDisabled || !nodeFilePath.trim()}
            style={{
              ...btn(true),
              opacity:    btnDisabled || !nodeFilePath.trim() ? 0.4 : 1,
              cursor:     btnDisabled || !nodeFilePath.trim()
                ? "not-allowed"
                : "pointer",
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
      <div style={{
        flex:          1,
        overflow:      "hidden",
        position:      "relative",
        minHeight:     0,
        display:       "flex",
        flexDirection: "column",
      }}>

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
        

        {/* NODE mode: Monaco editor WITH syntax highlighting.
          The handleEditorMount handler manages focus correctly via
          monacoHasFocusRef — Monaco is blurred immediately on mount
          so the File / Node name inputs in the toolbar can receive focus.
          The window-level protectInputs handler ensures Jupyter does not
          intercept keystrokes directed at the metadata inputs. */}
      {mode === "node" && (
        <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
          <Editor
            height="100%"
            defaultLanguage="python"
            value={editedCode}
            onChange={handleCodeChange}
            onMount={handleNodeEditorMount}
            theme="vs-dark"
            options={monacoOptions}
          />
        </div>
      )}

        {/* EDIT mode: Monaco editor */}
        {mode === "edit" && (
          <>
            {/* Run-complete banner */}
            {runOutputReady && (
              <div style={{
                display:      "flex",
                alignItems:   "center",
                gap:          "8px",
                padding:      "3px 10px",
                background:   "rgba(34,197,94,0.12)",
                borderBottom: "1px solid rgba(34,197,94,0.3)",
                flexShrink:   0,
                fontSize:     "11px",
                color:        "#22c55e",
              }}>
                <span>✓ Run complete</span>
                <button
                  onClick={handleViewOutput}
                  style={{
                    padding:      "1px 8px",
                    border:       "1px solid rgba(34,197,94,0.4)",
                    borderRadius: "4px",
                    background:   "rgba(34,197,94,0.15)",
                    color:        "#22c55e",
                    cursor:       "pointer",
                    fontSize:     "11px",
                  }}
                >
                  View output
                </button>
                <button
                  onClick={() => setRunOutputReady(false)}
                  style={{
                    padding:    "1px 6px",
                    border:     "none",
                    background: "transparent",
                    color:      "#22c55e",
                    cursor:     "pointer",
                    fontSize:   "11px",
                    opacity:    0.6,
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