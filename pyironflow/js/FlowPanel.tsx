/**
 * FlowPanel.tsx
 *
 * Unified panel for all workflow views.
 * Sub-tabs: Output | Log | Description | Source | Settings
 *
 * Source sub-tab modes:
 *   view  — read-only syntax-highlighted source view
 *   edit  — Monaco editor for live workflow code editing
 *   node  — textarea + metadata toolbar for new node creation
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
import { COLOR, TEXT, BORDER, SURFACE } from "./theme";
import DataFrameView from "./DataFrameView";
import LogPanel from "./LogPanel";
import SettingsPanelInline, { ControlSettings } from "./SettingsPanelInline";
import type { LogEntry } from "./types";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type FlowSubTab = "output" | "log" | "description" | "source" | "settings";
type PanelMode = "view" | "edit" | "node";
type RunMode = "graph" | "script";
type ValidStatus = "idle" | "valid" | "error";

interface ValidateResult {
  valid: boolean;
  error: string | null;
  lineno?: number;
}

export interface FlowPanelProps {
  outputData: string;
  outputMime: string;
  onClear: () => void;
  onRegenerateCode: (gs: "list" | "decorator", il: boolean) => void;
  groupStyle: "list" | "decorator";
  setGroupStyle: (v: "list" | "decorator") => void;
  inlineLocalNodes: boolean;
  setInlineLocalNodes: (v: boolean) => void;
  onOpenWorkflowFile?: (path: string) => void;
  logData: LogEntry[];
  onClearLog: () => void;
  logFilterLevel: "all" | "info" | "warning" | "error";
  onLogFilterChange: (v: "all" | "info" | "warning" | "error") => void;
  currentSettings: ControlSettings;
  onSaveSettings: (settings: ControlSettings) => void;
  isEditingSettings: boolean;
  onEditSettings: () => void;
  onCancelSettings: () => void;
  selectedSubTab: FlowSubTab;
  onSelectSubTab: (tab: FlowSubTab) => void;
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
    const parts = JSON.parse(mime) as Array<{ mime_type: string; data: string }>;
    const plain = parts.find((p) => p.mime_type === "text/plain");
    if (plain) return plain.data;
    const html = parts.find((p) => p.mime_type === "text/html");
    if (html) return htmlToPlainText(html.data);
  } catch { /* ignore */ }
  return "";
}

function readMimeMeta(mime: string): Record<string, unknown> {
  try {
    const parts = JSON.parse(mime) as Array<{ metadata: Record<string, unknown> }>;
    return parts[0]?.metadata ?? {};
  } catch {
    return {};
  }
}

function mimeIsDescription(mime: string): boolean {
  try {
    const parts = JSON.parse(mime) as Array<{ metadata?: Record<string, unknown> }>;
    return parts[0]?.metadata?.content_type === "description";
  } catch {
    return false;
  }
}

function mimeIsSourceCode(mime: string): boolean {
  try {
    const parts = JSON.parse(mime) as Array<{ metadata?: Record<string, unknown> }>;
    if (!parts.length) return false;
    const meta = parts[0]?.metadata ?? {};
    return meta.source_node !== undefined || meta.is_group !== undefined;
  } catch {
    return false;
  }
}

function codeMimeFromText(code: string): string {
  return JSON.stringify([{ mime_type: "text/plain", data: code, metadata: {} }]);
}

// ---------------------------------------------------------------------------
// Styles
// ---------------------------------------------------------------------------

const btn = (active = false, danger = false, running = false): React.CSSProperties => ({
  padding: "1px 7px",
  border: `1px solid ${
    danger ? COLOR.error : running ? COLOR.accent : active ? COLOR.accent : BORDER.darkMedium
  }`,
  borderRadius: "4px",
  background: running
    ? "rgba(99,102,241,0.30)"
    : active ? COLOR.accentGlow : danger ? "rgba(239,68,68,0.12)" : "transparent",
  color: running
    ? COLOR.accentText
    : active ? COLOR.accentText : danger ? COLOR.error : TEXT.secondary,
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

const subTabBtnStyle = (active: boolean): React.CSSProperties => ({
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
// MimeView
// ---------------------------------------------------------------------------

const MimeView: React.FC<{
  outputMime: string;
  outputData: string;
  onOpenWorkflowFile?: (path: string) => void;
}> = ({ outputMime, outputData, onOpenWorkflowFile }) => {
  let parts: Array<{ mime_type: string; data: string; metadata?: Record<string, unknown> }> = [];
  try { parts = JSON.parse(outputMime); } catch { /* ignore */ }

  if (!parts.length && !outputData) {
    return (
      <div style={{ padding: "14px", color: TEXT.muted, fontSize: "11px", fontStyle: "italic" }}>
        No output yet. Run a node or convert to code.
      </div>
    );
  }

  const hasWidget = parts.some((p) => p.mime_type === "application/x-widget-html");
  return (
    <div style={{
      flex: 1, minHeight: 0, display: "flex", flexDirection: "column",
      overflowY: hasWidget ? "hidden" : "auto",
    }}>
      {parts.map((part, i) => {
        if (part.mime_type === "application/x-widget-html") {
          return (
            <iframe key={i} srcDoc={part.data}
              style={{ width: "100%", flex: 1, border: "none", display: "block", minHeight: 0 }}
              sandbox="allow-scripts allow-same-origin" />
          );
        }
        if (part.mime_type === "text/html") {
          return <DataFrameView key={i} html={part.data} onOpenPath={onOpenWorkflowFile} />;
        }
        if (part.mime_type === "image/png" || part.mime_type === "image/jpeg") {
          return (
            <img key={i} src={`data:${part.mime_type};base64,${part.data}`}
              alt="output" style={{ maxWidth: "100%", display: "block", margin: "8px 0" }} />
          );
        }
        if (part.mime_type === "image/svg+xml") {
          return <DataFrameView key={i} html={part.data} />;
        }
        const isError = part.metadata?.error === true;
        return (
          <pre key={i} style={{
            margin: 0, padding: "10px", fontSize: "12px",
            fontFamily: "'JetBrains Mono','Fira Code',monospace",
            whiteSpace: "pre-wrap", wordBreak: "break-word",
            color: isError ? COLOR.error : TEXT.primary,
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
// SourceView — read-only Monaco
// ---------------------------------------------------------------------------

const SourceView: React.FC<{
  code: string;
  onEditorMount?: (ed: Monaco.editor.IStandaloneCodeEditor) => void;
}> = ({ code, onEditorMount }) => {
  const handleMount: OnMount = useCallback((editor) => {
    onEditorMount?.(editor);
    editor.onKeyDown((e) => {
      const bkc = e.browserEvent.keyCode;
      const isCtrlMeta = e.browserEvent.ctrlKey || e.browserEvent.metaKey;
      if (bkc === 70 && isCtrlMeta && !e.browserEvent.shiftKey && !e.browserEvent.altKey) {
        e.preventDefault(); e.stopPropagation();
        e.browserEvent.preventDefault(); e.browserEvent.stopPropagation();
        editor.trigger("keyboard", "actions.find", null);
      }
    });
  }, [onEditorMount]);

  if (!code) {
    return (
      <div style={{ padding: "14px", color: TEXT.muted, fontSize: "11px", fontStyle: "italic" }}>
        No source code available. Use "Convert to code" on the canvas to generate workflow source.
      </div>
    );
  }
  return (
    <div style={{ flex: 1, minHeight: 0, overflow: "hidden" }}>
      <Editor
        height="100%"
        defaultLanguage="python"
        value={code}
        theme="vs-dark"
        onMount={handleMount}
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
// ValidBadge
// ---------------------------------------------------------------------------

const ValidBadge: React.FC<{ status: ValidStatus; error: string | null }> = ({ status, error }) => {
  if (status === "idle") return null;
  const ok = status === "valid";
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: "2px", flexShrink: 0, maxWidth: "260px" }}>
      <span style={{
        fontSize: "11px", color: ok ? "#22c55e" : COLOR.error, fontWeight: 600,
        padding: "1px 7px", borderRadius: "4px",
        background: ok ? "rgba(34,197,94,0.10)" : "rgba(239,68,68,0.10)",
        border: `1px solid ${ok ? "#22c55e" : COLOR.error}`,
      }}>
        {ok ? "✓ Valid" : "✗ Parse error"}
      </span>
      {!ok && error && (
        <span style={{
          fontSize: "10px", color: COLOR.error,
          fontFamily: "'JetBrains Mono','Fira Code',monospace",
          wordBreak: "break-word", textAlign: "right", lineHeight: "1.3",
        }}>
          {error}
        </span>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// FlowPanel
// ---------------------------------------------------------------------------

const FlowPanel: React.FC<FlowPanelProps> = ({
  outputData, outputMime, onClear, onRegenerateCode,
  groupStyle, setGroupStyle, inlineLocalNodes, setInlineLocalNodes,
  onOpenWorkflowFile,
  logData, onClearLog, logFilterLevel, onLogFilterChange,
  currentSettings, onSaveSettings, isEditingSettings, onEditSettings, onCancelSettings,
  selectedSubTab, onSelectSubTab,
}) => {
  const sendCommand = useContext(SendCommandContext);
  const sendCommandRef = useRef(sendCommand);
  useEffect(() => { sendCommandRef.current = sendCommand; }, [sendCommand]);

  const onSelectSubTabRef = useRef(onSelectSubTab);
  useEffect(() => { onSelectSubTabRef.current = onSelectSubTab; }, [onSelectSubTab]);

  // ── Source editor mode ────────────────────────────────────────────────
  const [mode, setMode] = useState<PanelMode>("view");
  const modeRef = useRef<PanelMode>("view");
  useEffect(() => { modeRef.current = mode; }, [mode]);

  const [editedCode, setEditedCode] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("graph");
  const [validStatus, setValidStatus] = useState<ValidStatus>("idle");
  const [validError, setValidError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [runOutputReady, setRunOutputReady] = useState(false);

  // ── MIME buckets ─────────────────────────────────────────────────────
  const [sourceMime, setSourceMime] = useState("");
  const [runOutputMime, setRunOutputMime] = useState("");
  const [hasRunOutput, setHasRunOutput] = useState(false);
  const [descriptionMime, setDescriptionMime] = useState("");

  // ── Node editor state ────────────────────────────────────────────────
  const [nodeFilePath, setNodeFilePath] = useState("");
  const [nodeName, setNodeName] = useState("");
  const [lockedPath, setLockedPath] = useState(false);

  // ── Description state ────────────────────────────────────────────────
  const [descriptionText, setDescriptionText] = useState("");
  const [isEditingDescription, setIsEditingDescription] = useState(false);

  // ── Copy feedback ─────────────────────────────────────────────────────
  const [copiedRecently, setCopiedRecently] = useState(false);

  // ── Refs ─────────────────────────────────────────────────────────────
  const editorRef = useRef<Monaco.editor.IStandaloneCodeEditor | null>(null);
  const sourceEditorRef = useRef<Monaco.editor.IStandaloneCodeEditor | null>(null);
  const runFromEditRef = useRef(false);
  const validateTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const runTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const prevMimeRef = useRef(outputMime);
  const prevDataRef = useRef(outputData);
  const monacoHasFocusRef = useRef(false);

  // ── Cleanup ──────────────────────────────────────────────────────────
  useEffect(() => {
    return () => {
      if (validateTimerRef.current) clearTimeout(validateTimerRef.current);
      if (runTimerRef.current) clearTimeout(runTimerRef.current);
      const editor = editorRef.current;
      if (editor && (editor as any)._cleanup) (editor as any)._cleanup();
    };
  }, []);

  // ── Protect sidebar inputs from Jupyter's global key handler ─────────
  useEffect(() => {
    const protectInputs = (e: KeyboardEvent) => {
      const target = e.target as Element | null;
      if (!target) return;
      if (target.closest?.(".monaco-editor")) return;
      if (!target.closest?.(".pf-sidebar")) return;
      if (!(target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement)) return;
      e.stopPropagation();
    };
    window.addEventListener("keydown", protectInputs, false);
    window.addEventListener("keyup", protectInputs, false);
    return () => {
      window.removeEventListener("keydown", protectInputs, false);
      window.removeEventListener("keyup", protectInputs, false);
    };
  }, []);

  // ── Monaco editor mount ───────────────────────────────────────────────
  const handleEditorMount: OnMount = useCallback((editor) => {
    editorRef.current = editor;

    const dbgLog = (category: string, msg: string, data?: Record<string, unknown>) => {
      const line = `[Monaco/${category}] ${msg}${data ? " | " + JSON.stringify(data) : ""}`;
      console.log(line);
      try { sendCommandRef.current?.("debugLog", line); } catch { /* ignore */ }
    };

    dbgLog("mount", "start");

    const CURSOR_CMDS: Record<number, [string, string]> = {
      38: ["cursorUp", "cursorUpSelect"],
      40: ["cursorDown", "cursorDownSelect"],
      37: ["cursorLeft", "cursorLeftSelect"],
      39: ["cursorRight", "cursorRightSelect"],
      36: ["cursorHome", "cursorHomeSelect"],
      35: ["cursorEnd", "cursorEndSelect"],
      33: ["cursorPageUp", "cursorPageUpSelect"],
      34: ["cursorPageDown", "cursorPageDownSelect"],
    };
    const CTRL_CMDS: Record<number, [string, string]> = {
      37: ["cursorWordStartLeft", "cursorWordStartLeftSelect"],
      39: ["cursorWordEndRight", "cursorWordEndRightSelect"],
      38: ["cursorTop", "cursorTopSelect"],
      40: ["cursorBottom", "cursorBottomSelect"],
      36: ["cursorTop", "cursorTopSelect"],
      35: ["cursorBottom", "cursorBottomSelect"],
    };
    const ALT_CMDS: Record<number, [string, string]> = {
      38: ["editor.action.moveLinesUpAction", "editor.action.moveLinesUpAction"],
      40: ["editor.action.moveLinesDownAction", "editor.action.moveLinesDownAction"],
      37: ["cursorWordStartLeft", "cursorWordStartLeftSelect"],
      39: ["cursorWordEndRight", "cursorWordEndRightSelect"],
    };

    editor.onKeyDown((e) => {
      const bkc = e.browserEvent.keyCode;
      const isCtrlMeta = e.browserEvent.ctrlKey || e.browserEvent.metaKey;

      // Ctrl+F → open Monaco find widget before browser captures it
      if (bkc === 70 && isCtrlMeta && !e.browserEvent.shiftKey && !e.browserEvent.altKey) {
        e.preventDefault(); e.stopPropagation();
        e.browserEvent.preventDefault(); e.browserEvent.stopPropagation();
        editor.trigger("keyboard", "actions.find", null);
        return;
      }

      const BROKEN_KEYS = new Set([13, 37, 38, 39, 40, 35, 36, 33, 34]);
      if (!BROKEN_KEYS.has(bkc)) return;

      const isCtrl = e.browserEvent.ctrlKey || e.browserEvent.metaKey;
      const isShift = e.browserEvent.shiftKey;
      const isAlt = e.browserEvent.altKey;

      if (bkc === 13) {
        e.preventDefault(); e.stopPropagation();
        e.browserEvent.preventDefault(); e.browserEvent.stopPropagation();
        const cmd = isCtrl
          ? "editor.action.insertLineAfter"
          : isShift ? "editor.action.insertLineBefore" : "";
        if (cmd) editor.trigger("keyboard", cmd, null);
        else editor.trigger("keyboard", "type", { text: "\n" });
        return;
      }

      let pair: [string, string] | undefined;
      if (isCtrl) pair = CTRL_CMDS[bkc] ?? CURSOR_CMDS[bkc];
      else if (isAlt) pair = ALT_CMDS[bkc] ?? CURSOR_CMDS[bkc];
      else pair = CURSOR_CMDS[bkc];
      if (!pair) return;

      const cmd = isShift ? pair[1] : pair[0];
      e.preventDefault(); e.stopPropagation();
      e.browserEvent.preventDefault(); e.browserEvent.stopPropagation();
      editor.trigger("keyboard", cmd, null);
    });

    try {
      const origExecCommand = document.execCommand.bind(document);
      (document as any).execCommand = (cmd: string, ...args: any[]) => {
        try { return origExecCommand(cmd, ...args); } catch { return false; }
      };
    } catch { /* ignore */ }

    editor.onDidFocusEditorWidget(() => {
      monacoHasFocusRef.current = true;
      dbgLog("focus", "focused");
    });
    editor.onDidBlurEditorWidget(() => {
      monacoHasFocusRef.current = false;
      dbgLog("blur", "blurred");
      const value = editor.getValue();
      if (sendCommandRef.current && value.trim()) sendCommandRef.current("validateCode", value);
    });
    (editor as any)._cleanup = () => { monacoHasFocusRef.current = false; };
    dbgLog("mount", "complete");
  }, []);

  const monacoOptions: Monaco.editor.IStandaloneEditorConstructionOptions = {
    accessibilitySupport: "off",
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
    selectionHighlight: false,
    cursorBlinking: "solid",
    cursorStyle: "line",
  };

  // ── Track incoming outputMime ─────────────────────────────────────────
  useEffect(() => {
    if (outputMime === prevMimeRef.current) return;
    prevMimeRef.current = outputMime;

    try {
      const parts = JSON.parse(outputMime);
      if (!Array.isArray(parts) || !parts.length) return;

      const meta = parts[0]?.metadata ?? {};
      if (meta.editor_mode === "node") return;
      if (meta.content_type === "description_edit") return;

      if (mimeIsSourceCode(outputMime)) {
        if (modeRef.current !== "edit") {
          setSourceMime(outputMime);
        }
        setHasRunOutput(false);
      } else if (meta.content_type === "description") {
        setDescriptionMime(outputMime);
        setIsRunning(false);
        if (runTimerRef.current) { clearTimeout(runTimerRef.current); runTimerRef.current = null; }
      } else {
        setRunOutputMime(outputMime);
        setHasRunOutput(true);
        setIsRunning(false);
        if (runTimerRef.current) { clearTimeout(runTimerRef.current); runTimerRef.current = null; }
        if (runFromEditRef.current) {
          runFromEditRef.current = false;
          setRunOutputReady(true);
        }
      }
    } catch { /* ignore */ }
  }, [outputMime]);

  // ── Sync descriptionText from descriptionMime ──────────────────────────
  useEffect(() => {
    if (!descriptionMime) return;
    const text = extractCodeFromMime(descriptionMime);
    if (text) setDescriptionText(text);
  }, [descriptionMime]);

  // ── Clear spinner on outputData change ───────────────────────────────
  useEffect(() => {
    if (outputData === prevDataRef.current) return;
    prevDataRef.current = outputData;
    if (isRunning) {
      setIsRunning(false);
      if (runTimerRef.current) { clearTimeout(runTimerRef.current); runTimerRef.current = null; }
    }
    try {
      const parsed = JSON.parse(outputData) as { validate_result?: ValidateResult };
      if (parsed.validate_result) {
        const vr = parsed.validate_result;
        setValidStatus(vr.valid ? "valid" : "error");
        setValidError(vr.error ?? null);
      }
    } catch { /* not a validate_result */ }
  }, [outputData, isRunning]);

  // ── Node editor template ──────────────────────────────────────────────
  useEffect(() => {
    if (!outputMime) return;
    const meta = readMimeMeta(outputMime);
    if (meta.editor_mode === "node") {
      setEditedCode(extractCodeFromMime(outputMime));
      setNodeFilePath((meta.file_path as string) ?? "");
      setLockedPath(!!meta.locked_path);
      setNodeName("");
      setMode("node");
      onSelectSubTabRef.current("source");
    }
  }, [outputMime]);

  // ── Description editor trigger from backend ───────────────────────────
  useEffect(() => {
    if (!outputMime) return;
    const meta = readMimeMeta(outputMime);
    if (meta.content_type === "description_edit") {
      setDescriptionText(extractCodeFromMime(outputMime));
      setIsEditingDescription(true);
      onSelectSubTabRef.current("description");
    }
  }, [outputMime]);

  // ── Handlers ──────────────────────────────────────────────────────────

  const enterEditMode = useCallback(() => {
    setEditedCode(extractCodeFromMime(sourceMime || outputMime));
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
    setValidStatus("idle");
    setRunOutputReady(false);
    runFromEditRef.current = false;
  }, [sendCommand, editedCode]);

  const _doRun = useCallback((code: string, rm: RunMode, fromEdit: boolean) => {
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
  }, [sendCommand]);

  const handleRun = useCallback(() => {
    _doRun(editedCode, runMode, true);
  }, [_doRun, editedCode, runMode]);

  const handleRunFromView = useCallback(() => {
    _doRun(extractCodeFromMime(sourceMime || outputMime), "graph", false);
  }, [_doRun, sourceMime, outputMime]);

  const handleViewOutput = useCallback(() => {
    setRunOutputReady(false);
    setMode("view");
    onSelectSubTabRef.current("output");
  }, []);

  const handleSaveNode = useCallback(() => {
    if (!sendCommand) return;
    sendCommand("saveNodeSource", JSON.stringify({ code: editedCode, file_path: nodeFilePath, node_name: nodeName }));
    setMode("view");
  }, [sendCommand, editedCode, nodeFilePath, nodeName]);

  const handleNewNode = useCallback(() => {
    sendCommand?.("newNodeTemplate", JSON.stringify({ file_path: "" }));
  }, [sendCommand]);

  const handleCopy = useCallback(() => {
    let text = "";
    if (selectedSubTab === "source") {
      text = (mode === "edit" || mode === "node") ? editedCode : extractCodeFromMime(sourceMime);
    } else if (selectedSubTab === "description") {
      text = descriptionText;
    } else {
      text = extractCodeFromMime(runOutputMime) || outputData;
    }
    navigator.clipboard.writeText(text).then(() => {
      setCopiedRecently(true);
      setTimeout(() => setCopiedRecently(false), 2000);
    }).catch(() => {});
  }, [selectedSubTab, mode, editedCode, descriptionText, sourceMime, runOutputMime, outputData]);

  const handleRegenerate = useCallback(() => {
    onRegenerateCode(groupStyle, inlineLocalNodes);
  }, [onRegenerateCode, groupStyle, inlineLocalNodes]);

  const handleClearOutput = useCallback(() => {
    onClear();
    setHasRunOutput(false);
    setRunOutputMime("");
    setSourceMime("");
    setRunOutputReady(false);
    setEditedCode("");
  }, [onClear]);

  const handleSaveDescription = useCallback(() => {
    sendCommand?.("saveWorkflowDescription", descriptionText);
    setIsEditingDescription(false);
  }, [sendCommand, descriptionText]);

  const handleSourceEditorMount = useCallback(
    (ed: Monaco.editor.IStandaloneCodeEditor) => { sourceEditorRef.current = ed; },
    [],
  );

  // ── Derived ───────────────────────────────────────────────────────────
  const btnDisabled = sendCommand === null;
  const hasSource = !!sourceMime || mimeIsSourceCode(outputMime);
  const hasDescription = !!descriptionText || !!descriptionMime;

  const handleSelectSubTab = useCallback((tab: FlowSubTab) => {
    // Auto-generate source code when Source tab is opened with nothing loaded yet
    if (tab === "source" && !hasSource) {
      onRegenerateCode(groupStyle, inlineLocalNodes);
    }
    onSelectSubTab(tab);
  }, [onSelectSubTab, onRegenerateCode, groupStyle, inlineLocalNodes, hasSource]);

  const handleFind = useCallback(() => {
    if (mode === "edit" || mode === "node") {
      editorRef.current?.trigger("keyboard", "actions.find", null);
    } else {
      sourceEditorRef.current?.trigger("keyboard", "actions.find", null);
    }
  }, [mode]);

  const RunBtn = (onClick: () => void, disabled: boolean, title?: string) => (
    <button
      onClick={onClick}
      disabled={disabled || isRunning}
      style={{ ...btn(false, false, isRunning), opacity: disabled ? 0.4 : 1, minWidth: "76px" }}
      title={isRunning ? "Running…" : title ?? "Run workflow"}
    >
      {isRunning ? "⏳ Running…" : "▶ Run"}
    </button>
  );

  // ── Context buttons (right side of sub-tab strip) ─────────────────────
  const renderContextButtons = () => {
    switch (selectedSubTab) {
      case "output":
        return (
          <>
            <button onClick={handleClearOutput}
              style={{ ...btn(false, true), fontSize: "10px", padding: "1px 7px" }}
              title="Clear output">
              Clear
            </button>
            <button onClick={handleCopy} title="Copy to clipboard"
              style={{
                ...btn(copiedRecently),
                ...(copiedRecently ? { borderColor: "#22c55e", color: "#22c55e" } : {}),
                fontSize: "10px", padding: "1px 7px",
              }}>
              {copiedRecently ? "✓ Copied" : "Copy"}
            </button>
          </>
        );

      case "log":
        return (
          <>
            <select value={logFilterLevel} onChange={(e) => onLogFilterChange(e.target.value as any)}
              style={{
                fontSize: "11px", padding: "1px 4px",
                border: `1px solid ${BORDER.darkMedium}`, borderRadius: "4px",
                background: "transparent", color: TEXT.secondary, cursor: "pointer",
              }}>
              <option value="all">All</option>
              <option value="error">Error</option>
              <option value="warning">Warning</option>
              <option value="info">Info</option>
              <option value="debug">Debug</option>
            </select>
            <button onClick={onClearLog}
              style={{ ...btn(false, true), fontSize: "10px", padding: "1px 7px" }}>
              Clear
            </button>
          </>
        );

      case "description":
        return isEditingDescription ? (
          <>
            <button onClick={handleSaveDescription} disabled={btnDisabled}
              style={{ ...btn(true), fontSize: "10px", padding: "1px 7px", opacity: btnDisabled ? 0.4 : 1 }}>
              ✓ Save
            </button>
            <button onClick={() => setIsEditingDescription(false)}
              style={{ ...btn(false, true), fontSize: "10px", padding: "1px 7px" }}>
              ✗ Cancel
            </button>
          </>
        ) : (
          <button
            onClick={() => sendCommand?.("editWorkflowDescription")}
            disabled={btnDisabled}
            title={hasDescription ? "Edit workflow description" : "Add workflow description"}
            style={{ ...btn(), fontSize: "10px", padding: "1px 7px", opacity: btnDisabled ? 0.4 : 1 }}>
            {hasDescription ? "✎ Edit desc" : "✎ Describe"}
          </button>
        );

      case "source":
        return (
          <>
            <button onClick={handleFind}
              style={{ ...btn(), fontSize: "10px", padding: "1px 7px" }}
              title="Find in editor (Ctrl+F)">
              ⌕ Find
            </button>
            <button onClick={handleCopy} title="Copy source to clipboard"
              style={{
                ...btn(copiedRecently),
                ...(copiedRecently ? { borderColor: "#22c55e", color: "#22c55e" } : {}),
                fontSize: "10px", padding: "1px 7px",
              }}>
              {copiedRecently ? "✓ Copied" : "Copy"}
            </button>
            {(mode === "edit" || mode === "node") ? (
              <button onClick={handleCancel}
                style={{ ...btn(false, true), fontSize: "10px", padding: "1px 7px" }}
                title="Exit editing mode">
                ✗ Cancel
              </button>
            ) : (
              <>
                <button onClick={enterEditMode} disabled={btnDisabled}
                  title="Edit source code"
                  style={{ ...btn(), fontSize: "10px", padding: "1px 7px", opacity: btnDisabled ? 0.4 : 1 }}>
                  ✎ Edit code
                </button>
                {!!editedCode && (
                  <button onClick={() => { setMode("edit"); setRunOutputReady(false); }}
                    style={{
                      padding: "1px 8px", border: `1px solid ${COLOR.accent}`,
                      borderRadius: "4px", background: COLOR.accentGlow, color: COLOR.accentText,
                      cursor: "pointer", fontSize: "10px", flexShrink: 0,
                    }}>
                    ✎ Back to editor
                  </button>
                )}
              </>
            )}
          </>
        );

      case "settings":
        return null;
    }
  };

  // ── Render ────────────────────────────────────────────────────────────
  return (
    <div style={{
      display: "flex", flexDirection: "column",
      height: "100%", overflow: "hidden", boxSizing: "border-box", minHeight: 0,
    }}>

      {/* ── Sub-tab strip ───────────────────────────────────────────── */}
      <div style={{
        display: "flex",
        height: "28px",
        flexShrink: 0,
        background: SURFACE.panelTabs,
        borderBottom: `1px solid ${BORDER.light}`,
        padding: "0 4px",
        gap: "2px",
        alignItems: "center",
      }}>
        {(["output", "log", "description", "source", "settings"] as FlowSubTab[]).map((tab) => (
          <button key={tab} onClick={() => handleSelectSubTab(tab)} style={subTabBtnStyle(selectedSubTab === tab)}>
            {tab.charAt(0).toUpperCase() + tab.slice(1)}
          </button>
        ))}
        <div style={{ flex: 1 }} />
        {renderContextButtons()}
      </div>

      {/* ── Code-gen row (Source tab, view mode, source present) ─────── */}
      {selectedSubTab === "source" && hasSource && mode === "view" && (
        <div style={{
          display: "flex", alignItems: "center", gap: "4px",
          padding: "2px 8px", borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0, background: SURFACE.panelTabs, minHeight: "26px", overflow: "hidden",
        }}>
          <select value={groupStyle} onChange={(e) => setGroupStyle(e.target.value as "list" | "decorator")}
            style={{
              fontSize: "11px", padding: "1px 4px",
              border: `1px solid ${BORDER.darkMedium}`, borderRadius: "4px",
              background: "transparent", color: TEXT.secondary,
              cursor: "pointer", maxWidth: "90px",
            }}>
            <option value="decorator">@decorator</option>
            <option value="list">list</option>
          </select>
          <label style={{
            display: "flex", alignItems: "center", gap: "3px",
            fontSize: "11px", color: TEXT.secondary, cursor: "pointer",
            flexShrink: 0, whiteSpace: "nowrap",
          }}>
            <input type="checkbox" checked={inlineLocalNodes}
              onChange={(e) => setInlineLocalNodes(e.target.checked)} style={{ margin: 0 }} />
            nodes
          </label>
          <button onClick={handleRegenerate} style={btn()} title="Regenerate code">↺</button>
          <div style={{ flex: 1 }} />
          {RunBtn(handleRunFromView, btnDisabled, "Run saved workflow (graph mode)")}
        </div>
      )}

      {/* ── Edit toolbar (Source tab, edit mode) ─────────────────────── */}
      {selectedSubTab === "source" && mode === "edit" && (
        <div style={{
          display: "flex", alignItems: "center", gap: "4px",
          padding: "2px 8px", borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0, background: SURFACE.panelContent, minHeight: "28px", overflow: "hidden",
        }}>
          <div style={{
            display: "flex", border: `1px solid ${BORDER.darkMedium}`,
            borderRadius: "4px", overflow: "hidden", flexShrink: 0,
          }}>
            {(["graph", "script"] as RunMode[]).map((rm) => (
              <button key={rm} onClick={() => setRunMode(rm)} style={{
                padding: "1px 8px", border: "none",
                background: runMode === rm ? COLOR.accentGlow : "transparent",
                color: runMode === rm ? COLOR.accentText : TEXT.secondary,
                cursor: "pointer", fontSize: "11px", fontWeight: runMode === rm ? 600 : 400,
              }}>
                {rm}
              </button>
            ))}
          </div>
          <button onClick={handleApply} disabled={btnDisabled}
            style={{ ...btn(true), opacity: btnDisabled ? 0.4 : 1 }}>
            ✓ Apply
          </button>
          {RunBtn(handleRun, btnDisabled, "Run editor code in selected mode")}
          <div style={{ flex: 1 }} />
          <button onClick={handleNewNode} disabled={btnDisabled}
            style={{ ...btn(), opacity: btnDisabled ? 0.4 : 1 }}
            title="Add a new node to the library">
            + Node
          </button>
          <ValidBadge status={validStatus} error={validError} />
        </div>
      )}

      {/* ── Node editor toolbar ──────────────────────────────────────── */}
      {mode === "node" && (
        <div style={{
          display: "flex", alignItems: "center", gap: "6px",
          padding: "4px 8px", borderBottom: `1px solid ${BORDER.light}`,
          flexShrink: 0, background: SURFACE.panelContent, minHeight: "32px", overflow: "hidden",
        }}>
          <span style={{ fontSize: "11px", color: TEXT.muted, flexShrink: 0 }}>File:</span>
          {lockedPath ? (
            <span title={nodeFilePath} style={{
              fontSize: "11px", color: COLOR.accentText,
              fontFamily: "'JetBrains Mono','Fira Code',monospace",
              overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
              flexShrink: 1, minWidth: 0, maxWidth: "220px",
              background: "rgba(99,102,241,0.08)", padding: "1px 6px",
              borderRadius: "4px", border: `1px solid ${BORDER.darkMedium}`,
            }}>
              {nodeFilePath.split("/").slice(-2).join("/")}
            </span>
          ) : (
            <input type="text" value={nodeFilePath} onChange={(e) => setNodeFilePath(e.target.value)}
              placeholder="path/to/nodes/my_node.py"
              style={{ ...nodeInputStyle, maxWidth: "220px", flexShrink: 1 }} />
          )}
          <span style={{ color: BORDER.darkMedium, flexShrink: 0, fontSize: "14px" }}>|</span>
          <span style={{ fontSize: "11px", color: TEXT.muted, flexShrink: 0 }}>Node:</span>
          <input type="text" value={nodeName} onChange={(e) => setNodeName(e.target.value)}
            placeholder="function_name"
            style={{ ...nodeInputStyle, maxWidth: "150px", flexShrink: 1 }} />
          <div style={{ flex: 1 }} />
          <button onClick={handleSaveNode} disabled={btnDisabled || !nodeFilePath.trim()}
            style={{
              ...btn(true),
              opacity: btnDisabled || !nodeFilePath.trim() ? 0.4 : 1,
              cursor: btnDisabled || !nodeFilePath.trim() ? "not-allowed" : "pointer",
              flexShrink: 0,
            }}>
            ✓ Save &amp; Reload
          </button>
        </div>
      )}

      {/* ── Content area ─────────────────────────────────────────────── */}
      <div style={{
        flex: 1, overflow: "hidden", position: "relative",
        minHeight: 0, display: "flex", flexDirection: "column",
      }}>

        {/* OUTPUT sub-tab */}
        {selectedSubTab === "output" && (
          <MimeView
            outputMime={hasRunOutput ? runOutputMime : mimeIsDescription(outputMime) ? "[]" : outputMime}
            outputData={outputData}
            onOpenWorkflowFile={onOpenWorkflowFile}
          />
        )}

        {/* LOG sub-tab */}
        {selectedSubTab === "log" && (
          <LogPanel
            logData={logData}
            onClear={onClearLog}
            filterLevel={logFilterLevel}
            onFilterChange={onLogFilterChange}
            headerless
            autoScroll
          />
        )}

        {/* DESCRIPTION sub-tab */}
        {selectedSubTab === "description" && (
          <div style={{ flex: 1, display: "flex", flexDirection: "column", minHeight: 0, overflow: "hidden" }}>
            {isEditingDescription ? (
              <textarea
                value={descriptionText}
                onChange={(e) => setDescriptionText(e.target.value)}
                spellCheck={false}
                placeholder="Add a markdown description for this workflow…"
                style={{
                  flex: 1, width: "100%", resize: "none", border: "none", outline: "none",
                  padding: "10px 12px", fontSize: "12px",
                  fontFamily: "'JetBrains Mono','Fira Code',monospace",
                  background: SURFACE.panelContent, color: TEXT.primary,
                  boxSizing: "border-box" as const, lineHeight: "1.6", overflowY: "auto",
                }}
              />
            ) : hasDescription ? (
              descriptionMime ? (
                <MimeView outputMime={descriptionMime} outputData="" />
              ) : (
                <div style={{
                  flex: 1, padding: "10px 14px", overflow: "auto",
                  fontSize: "13px", lineHeight: "1.7",
                  color: TEXT.primary, background: SURFACE.panelContent,
                  whiteSpace: "pre-wrap",
                }}>
                  {descriptionText}
                </div>
              )
            ) : (
              <div style={{
                flex: 1, display: "flex", flexDirection: "column",
                alignItems: "center", justifyContent: "center", gap: "12px",
                background: SURFACE.panelContent,
              }}>
                <span style={{ fontSize: "12px", color: TEXT.muted, fontStyle: "italic" }}>
                  No description yet.
                </span>
                <button onClick={() => sendCommand?.("editWorkflowDescription")} disabled={btnDisabled}
                  style={{ ...btn(true), opacity: btnDisabled ? 0.4 : 1 }}>
                  ✎ Add description
                </button>
              </div>
            )}
          </div>
        )}

        {/* SOURCE sub-tab */}
        {selectedSubTab === "source" && (
          <div style={{ flex: 1, overflow: "hidden", minHeight: 0, display: "flex", flexDirection: "column" }}>
            {mode === "view" && (
              <SourceView
                code={extractCodeFromMime(sourceMime || outputMime)}
                onEditorMount={handleSourceEditorMount}
              />
            )}
            {mode === "node" && (
              <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
                {lockedPath ? (
                  <Editor
                    height="100%"
                    defaultLanguage="python"
                    value={editedCode}
                    onChange={(v) => { setEditedCode(v ?? ""); setValidStatus("idle"); setValidError(null); }}
                    onMount={handleEditorMount}
                    theme="vs-dark"
                    options={monacoOptions}
                  />
                ) : (
                  <textarea
                    value={editedCode}
                    onChange={(e) => setEditedCode(e.target.value)}
                    spellCheck={false}
                    style={{
                      width: "100%", height: "100%", resize: "none", border: "none", outline: "none",
                      padding: "10px 12px", fontSize: "12px",
                      fontFamily: "'JetBrains Mono','Fira Code',monospace",
                      background: "#1e1e1e", color: "#d4d4d4",
                      boxSizing: "border-box" as const, lineHeight: "1.6", tabSize: 4,
                      whiteSpace: "pre", overflowWrap: "normal",
                      overflowX: "auto", overflowY: "auto", display: "block",
                    }}
                  />
                )}
              </div>
            )}
            {mode === "edit" && (
              <>
                {runOutputReady && (
                  <div style={{
                    display: "flex", alignItems: "center", gap: "8px",
                    padding: "3px 10px", background: "rgba(34,197,94,0.12)",
                    borderBottom: "1px solid rgba(34,197,94,0.3)",
                    flexShrink: 0, fontSize: "11px", color: "#22c55e",
                  }}>
                    <span>✓ Run complete</span>
                    <button onClick={handleViewOutput} style={{
                      padding: "1px 8px", border: "1px solid rgba(34,197,94,0.4)",
                      borderRadius: "4px", background: "rgba(34,197,94,0.15)",
                      color: "#22c55e", cursor: "pointer", fontSize: "11px",
                    }}>
                      View output
                    </button>
                    <button onClick={() => setRunOutputReady(false)} style={{
                      padding: "1px 6px", border: "none", background: "transparent",
                      color: "#22c55e", cursor: "pointer", fontSize: "11px", opacity: 0.6,
                    }}>
                      ✗
                    </button>
                  </div>
                )}
                <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
                  <Editor
                    height="100%"
                    defaultLanguage="python"
                    value={editedCode}
                    onChange={(v) => { setEditedCode(v ?? ""); setValidStatus("idle"); setValidError(null); }}
                    onMount={handleEditorMount}
                    theme="vs-dark"
                    options={monacoOptions}
                  />
                </div>
              </>
            )}
          </div>
        )}

        {/* SETTINGS sub-tab */}
        {selectedSubTab === "settings" && (
          <div style={{ flex: 1, overflow: "auto", minHeight: 0 }}>
            <SettingsPanelInline
              currentSettings={currentSettings}
              onSave={onSaveSettings}
              isEditing={isEditingSettings}
              onEdit={onEditSettings}
              onCancel={onCancelSettings}
            />
          </div>
        )}
      </div>
    </div>
  );
};

export default FlowPanel;
