/**
 * OutputPanel.tsx
 *
 * Three display modes:
 *  view  — syntax-highlighted HTML / images / plain text (read-only)
 *  edit  — Monaco editor for live workflow code editing
 *  node  — plain textarea + compact single-line metadata toolbar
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
  /** Open the .py file behind a workflow link in a rendered DataFrame. */
  onOpenWorkflowFile?: (path: string) => void;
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
    if (meta.source_node !== undefined) return true;
    if (meta.is_group !== undefined) return true;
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
// DataFrameView — injects <style> blocks into <head> then renders table HTML
// ---------------------------------------------------------------------------

const injectedStyleIds = new Set<string>();

function hashStr(s: string): string {
  let h = 0;
  for (let i = 0; i < Math.min(s.length, 200); i++) {
    h = (Math.imul(31, h) + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h).toString(36);
}

const DataFrameView: React.FC<{
  html: string;
  onOpenPath?: (path: string) => void;
}> = ({ html, onOpenPath }) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!html) return;
    const parser = new DOMParser();
    const doc = parser.parseFromString(html, "text/html");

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
      styleEl.remove();
    });

    const container = containerRef.current;
    if (!container) return;
    container.innerHTML = doc.body.innerHTML;

    // Cells tagged data-pf-workflow (see _dataframe_html_with_links in
    // gui_utilities.py) open the workflow file they point at.
    const handleClick = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      const link = target?.closest?.("[data-pf-workflow]");
      if (!link) return;
      e.preventDefault();
      const path = link.getAttribute("data-pf-workflow") ?? "";
      if (path) onOpenPath?.(path);
    };
    container.addEventListener("click", handleClick);
    return () => container.removeEventListener("click", handleClick);
  }, [html, onOpenPath]);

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
        lineHeight: "1.4",
      }}
    />
  );
};

// ---------------------------------------------------------------------------
// MimeView
// ---------------------------------------------------------------------------

const MimeView: React.FC<{
  outputMime: string;
  outputData: string;
  onOpenWorkflowFile?: (path: string) => void;
}> = ({ outputMime, outputData, onOpenWorkflowFile }) => {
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

  const hasWidget = parts.some((p) => p.mime_type === "application/x-widget-html");

  return (
    <div
      style={{
        flex: 1,
        minHeight: 0,
        display: "flex",
        flexDirection: "column",
        overflowY: hasWidget ? "hidden" : "auto",
      }}
    >
      {parts.map((part, i) => {
        if (part.mime_type === "application/x-widget-html") {
          return (
            <iframe
              key={i}
              srcDoc={part.data}
              style={{ width: "100%", flex: 1, border: "none", display: "block", minHeight: 0 }}
              sandbox="allow-scripts allow-same-origin"
            />
          );
        }
        if (part.mime_type === "text/html") {
          return (
            <DataFrameView
              key={i}
              html={part.data}
              onOpenPath={onOpenWorkflowFile}
            />
          );
        }
        if (part.mime_type === "image/png" || part.mime_type === "image/jpeg") {
          return (
            <img
              key={i}
              src={`data:${part.mime_type};base64,${part.data}`}
              alt="output"
              style={{ maxWidth: "100%", display: "block", margin: "8px 0" }}
            />
          );
        }
        if (part.mime_type === "image/svg+xml") {
          return <DataFrameView key={i} html={part.data} />;
        }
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
// SourceView — read-only Monaco
// ---------------------------------------------------------------------------

const SourceView: React.FC<{ code: string }> = ({
  code,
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
    <div style={{ flex: 1, minHeight: 0, overflow: "hidden" }}>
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
// ValidBadge
// ---------------------------------------------------------------------------

const ValidBadge: React.FC<{ status: ValidStatus; error: string | null }> = ({
  status,
  error,
}) => {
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
  onOpenWorkflowFile,
}) => {
  const sendCommand = useContext(SendCommandContext);

  const sendCommandRef = useRef(sendCommand);
  useEffect(() => {
    sendCommandRef.current = sendCommand;
  }, [sendCommand]);

  // ── Mode & tabs ──────────────────────────────────────────────────
  const [mode, setMode] = useState<PanelMode>("view");
  const [viewTab, setViewTab] = useState<ViewTab>("output");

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
  // Tracks whether Monaco's editor widget currently has focus.
  // Written by onDidFocusEditorWidget / onDidBlurEditorWidget.
  // Read by the window keydown guard to decide whether to act.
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

  // ── Protect sidebar inputs from Jupyter's global key handler ─────
  //
  // Register in bubble phase so Monaco's own capture-phase listeners
  // on its textarea always fire first and are never interrupted.
  // Only call stopPropagation (never stopImmediatePropagation) so
  // sibling bubble-phase listeners on the same element still fire.
  useEffect(() => {
    const protectInputs = (e: KeyboardEvent) => {
      const target = e.target as Element | null;
      if (!target) return;
      // Never interfere with Monaco's own input element
      if (target.closest?.(".monaco-editor")) return;
      // Only act on sidebar inputs
      if (!target.closest?.(".pf-sidebar")) return;
      if (
        !(
          target instanceof HTMLInputElement ||
          target instanceof HTMLTextAreaElement ||
          target instanceof HTMLSelectElement
        )
      )
        return;
      // Bubble-phase stop: Jupyter's document handler won't see it,
      // but capture-phase handlers on the element itself already ran.
      e.stopPropagation();
    };

    window.addEventListener("keydown", protectInputs, false);
    window.addEventListener("keyup", protectInputs, false);
    // keypress intentionally omitted (deprecated in modern browsers)

    return () => {
      window.removeEventListener("keydown", protectInputs, false);
      window.removeEventListener("keyup", protectInputs, false);
    };
  }, []);

  const handleEditorMount: OnMount = useCallback((editor, monacoInstance) => {
    editorRef.current = editor;

    const dbgLog = (
      category: string,
      msg: string,
      data?: Record<string, unknown>,
    ) => {
      const line = `[Monaco/${category}] ${msg}${
        data ? " | " + JSON.stringify(data) : ""
      }`;
      console.log(line);
      if (sendCommandRef.current) {
        try {
          sendCommandRef.current("debugLog", line);
        } catch {
          /* ignore */
        }
      }
    };

    dbgLog("mount", "start");

    // ── Fix broken keyCode mapping in sandboxed iframe context ────
    //
    // In a Jupyter output cell (sandboxed iframe), Monaco's internal
    // keyCode translation maps:
    //   browser 38 (ArrowUp)   → Monaco 16 (Shift)  ✗
    //   browser 40 (ArrowDown) → Monaco 18 (Alt)    ✗
    // causing cursor movement commands to never fire.
    //
    // Fix: intercept ONLY the broken navigation keys in onKeyDown,
    // prevent Monaco's default (broken) handling, and trigger the
    // correct command directly via editor.trigger().
    //
    // All other keys (Backspace, Delete, Enter, character keys, etc.)
    // are left completely untouched so Monaco handles them natively.

    // Keys whose Monaco keyCode mapping is broken in sandboxed context.
    // These are browser keyCodes (always reliable).
    const BROKEN_NAV_KEYS = new Set([
      37, // ArrowLeft  (include for completeness / Ctrl+Left)
      38, // ArrowUp
      39, // ArrowRight (include for completeness / Ctrl+Right)
      40, // ArrowDown
      35, // End
      36, // Home
      33, // PageUp
      34, // PageDown
    ]);

    // browser keyCode → [plain command, shift command]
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

    // Ctrl/Cmd + nav key commands
    const CTRL_CMDS: Record<number, [string, string]> = {
      37: ["cursorWordStartLeft", "cursorWordStartLeftSelect"],
      39: ["cursorWordEndRight", "cursorWordEndRightSelect"],
      38: ["cursorTop", "cursorTopSelect"],
      40: ["cursorBottom", "cursorBottomSelect"],
      36: ["cursorTop", "cursorTopSelect"],
      35: ["cursorBottom", "cursorBottomSelect"],
    };

    // Alt + nav key commands (move lines, jump by word on Mac)
    const ALT_CMDS: Record<number, [string, string]> = {
      38: [
        "editor.action.moveLinesUpAction",
        "editor.action.moveLinesUpAction",
      ],
      40: [
        "editor.action.moveLinesDownAction",
        "editor.action.moveLinesDownAction",
      ],
      37: ["cursorWordStartLeft", "cursorWordStartLeftSelect"],
      39: ["cursorWordEndRight", "cursorWordEndRightSelect"],
    };

    editor.onKeyDown((e) => {
      const bkc = e.browserEvent.keyCode;

      // Keys whose Monaco internal keyCode mapping is broken in the
      // sandboxed Jupyter iframe context. All other keys pass through
      // untouched so Monaco handles them with its native logic.
      const BROKEN_NAV_KEYS = new Set([
        13, // Enter
        37, // ArrowLeft
        38, // ArrowUp
        39, // ArrowRight
        40, // ArrowDown
        35, // End
        36, // Home
        33, // PageUp
        34, // PageDown
      ]);

      if (!BROKEN_NAV_KEYS.has(bkc)) {
        // No stopPropagation — let Monaco handle natively.
        return;
      }

      const isCtrl = e.browserEvent.ctrlKey || e.browserEvent.metaKey;
      const isShift = e.browserEvent.shiftKey;
      const isAlt = e.browserEvent.altKey;

      // ── Enter ────────────────────────────────────────────────────
      if (bkc === 13) {
        e.preventDefault();
        e.stopPropagation();
        e.browserEvent.preventDefault();
        e.browserEvent.stopPropagation();

        if (isCtrl || isShift) {
          // Ctrl+Enter or Shift+Enter = insert line below / above
          // without splitting the current line
          const cmd = isCtrl
            ? "editor.action.insertLineAfter"
            : "editor.action.insertLineBefore";
          editor.trigger("keyboard", cmd, null);
        } else {
          // Plain Enter = newline with auto-indent
          editor.trigger("keyboard", "type", { text: "\n" });
        }
        return;
      }

      // ── Navigation / cursor keys ──────────────────────────────────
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
        38: [
          "editor.action.moveLinesUpAction",
          "editor.action.moveLinesUpAction",
        ],
        40: [
          "editor.action.moveLinesDownAction",
          "editor.action.moveLinesDownAction",
        ],
        37: ["cursorWordStartLeft", "cursorWordStartLeftSelect"],
        39: ["cursorWordEndRight", "cursorWordEndRightSelect"],
      };

      let pair: [string, string] | undefined;
      if (isCtrl) {
        pair = CTRL_CMDS[bkc] ?? CURSOR_CMDS[bkc];
      } else if (isAlt) {
        pair = ALT_CMDS[bkc] ?? CURSOR_CMDS[bkc];
      } else {
        pair = CURSOR_CMDS[bkc];
      }

      if (!pair) return;

      const cmd = isShift ? pair[1] : pair[0];

      e.preventDefault();
      e.stopPropagation();
      e.browserEvent.preventDefault();
      e.browserEvent.stopPropagation();

      editor.trigger("keyboard", cmd, null);
    });

    // ── Suppress NotAllowedError from execCommand ─────────────────
    // Monaco calls document.execCommand() for clipboard in some
    // browsers. In a sandboxed iframe this throws NotAllowedError
    // repeatedly. Suppress it so the console stays clean.
    try {
      const origExecCommand = document.execCommand.bind(document);
      (document as any).execCommand = (cmd: string, ...args: any[]) => {
        try {
          return origExecCommand(cmd, ...args);
        } catch {
          return false;
        }
      };
    } catch {
      /* ignore */
    }

    // ── Cursor position (kept for verification, remove when stable) ─
    editor.onDidChangeCursorPosition((e) => {
      dbgLog("cursor", "moved", {
        line: e.position.lineNumber,
        col: e.position.column,
        reason: e.reason,
        source: e.source,
      });
    });

    // ── Focus / blur ──────────────────────────────────────────────
    editor.onDidFocusEditorWidget(() => {
      monacoHasFocusRef.current = true;
      dbgLog("focus", "focused");
    });

    editor.onDidBlurEditorWidget(() => {
      monacoHasFocusRef.current = false;
      dbgLog("blur", "blurred");
      const value = editor.getValue();
      if (sendCommandRef.current && value.trim()) {
        sendCommandRef.current("validateCode", value);
      }
    });

    // ── Cleanup ────────────────────────────────────────────────────
    (editor as any)._cleanup = () => {
      monacoHasFocusRef.current = false;
    };

    dbgLog("mount", "complete");
  }, []);

  // ── Monaco options ────────────────────────────────────────────────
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
    } catch {
      /* ignore */
    }
  }, [outputMime]);

  // ── Clear spinner on outputData change ───────────────────────────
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
      {/* ── Toolbar row 1 ────────────────────────────────────────── */}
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
        {mode === "view" && (
          <>
            <select
              value={groupStyle}
              onChange={(e) =>
                setGroupStyle(e.target.value as "list" | "decorator")
              }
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
          >
            ✎ Edit
          </button>
        )}

        {mode === "view" && (
          <button
            onClick={handleNewNode}
            disabled={btnDisabled}
            style={{ ...btn(), opacity: btnDisabled ? 0.4 : 1 }}
          >
            + Node
          </button>
        )}

        {(mode === "edit" || mode === "node") && (
          <button onClick={handleCancel} style={btn(false, true)}>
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
          >
            ✓ Apply
          </button>

          {RunBtn(handleRun, btnDisabled)}

          <div style={{ flex: 1 }} />

          <ValidBadge status={validStatus} error={validError} />
        </div>
      )}

      {/* ── Node-editor toolbar ──────────────────────────────────── */}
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
              style={{ ...nodeInputStyle, maxWidth: "220px", flexShrink: 1 }}
            />
          )}

          <span
            style={{
              color: BORDER.darkMedium,
              flexShrink: 0,
              fontSize: "14px",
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
          <div
            style={{
              flex: 1,
              overflow: "hidden",
              minHeight: 0,
              display: "flex",
              flexDirection: "column",
            }}
          >
            {viewTab === "source" ? (
              <SourceView
                code={extractCodeFromMime(sourceMime || outputMime)}
              />
            ) : (
              <MimeView
                outputMime={currentViewMime}
                outputData={outputData}
                onOpenWorkflowFile={onOpenWorkflowFile}
              />
            )}
          </div>
        )}

        {/* NODE mode */}
        {mode === "node" && (
          <div style={{ flex: 1, overflow: "hidden", minHeight: 0 }}>
            {lockedPath ? (
              <Editor
                height="100%"
                defaultLanguage="python"
                value={editedCode}
                onChange={handleCodeChange}
                onMount={handleEditorMount}
                theme="vs-dark"
                options={monacoOptions}
              />
            ) : (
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

        {/* EDIT mode */}
        {mode === "edit" && (
          <>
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
