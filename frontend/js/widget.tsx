import "@xyflow/react/dist/style.css";

import React          from "react";
import { createRoot } from "react-dom/client";
import type { AnyModel } from "@anywidget/types";

import App             from "./App";
import { WidgetModel } from "./types";

// ---------------------------------------------------------------------------
// PersistentDebugLog
// ---------------------------------------------------------------------------
export class PersistentDebugLog {
  readonly el:      HTMLDivElement;
  readonly showBtn: HTMLButtonElement;
  private listEl:   HTMLDivElement;
  private model:    WidgetModel;
  private entries:  { ts: string; level: string; msg: string }[] = [];
  private _visible  = false;

  constructor(model: WidgetModel) {
    this.model = model;

    // ── Always-visible toggle button ──────────────────────────────
    this.showBtn = document.createElement("button");
    Object.assign(this.showBtn.style, {
      width:      "100%",
      padding:    "3px 10px",
      background: "rgba(15,17,23,0.95)",
      border:     "none",
      borderTop:  "1px solid rgba(99,102,241,0.3)",
      color:      "#818cf8",
      fontFamily: "monospace",
      fontSize:   "11px",
      cursor:     "pointer",
      textAlign:  "left",
      flexShrink: "0",
      boxSizing:  "border-box",
    });
    this._updateBtnLabel();
    this.showBtn.addEventListener("click", () => {
      if (this._visible) this.hide();
      else               this.show();
    });

    // ── Panel container ───────────────────────────────────────────
    this.el = document.createElement("div");
    Object.assign(this.el.style, {
      width:         "100%",
      background:    "rgba(10,12,20,0.97)",
      fontFamily:    "monospace",
      fontSize:      "11px",
      display:       "flex",
      flexDirection: "column",
      flexShrink:    "0",
      boxSizing:     "border-box",
      overflow:      "hidden",
    });

    // ── Header ────────────────────────────────────────────────────
    const header = document.createElement("div");
    Object.assign(header.style, {
      display:        "flex",
      justifyContent: "space-between",
      alignItems:     "center",
      padding:        "3px 10px",
      background:     "rgba(99,102,241,0.15)",
      borderBottom:   "1px solid rgba(99,102,241,0.3)",
      flexShrink:     "0",
    });
    const title = document.createElement("span");
    title.style.color      = "#818cf8";
    title.style.fontWeight = "600";
    title.textContent      = "🔍 PyironFlow debug log";
    header.appendChild(title);

    const btnRow = document.createElement("div");
    btnRow.style.display = "flex";
    btnRow.style.gap     = "6px";
    btnRow.append(
      this._makeBtn("Clear", () => {
        this.entries = [];
        this.listEl.innerHTML = "";
      }),
      this._makeBtn("Copy", () => {
        const text = this.entries
          .map((e) => `[${e.ts}] ${e.level} ${e.msg}`)
          .join("\n");
        navigator.clipboard.writeText(text).catch(() => {});
      }),
      this._makeBtn("Hide", () => this.hide()),
    );
    header.appendChild(btnRow);

    // ── Log list ──────────────────────────────────────────────────
    this.listEl = document.createElement("div");
    Object.assign(this.listEl.style, {
      overflowY: "auto",
      flex:      "1",
      padding:   "4px 0",
      minHeight: "0",
    });

    this.el.append(header, this.listEl);
  }

  private _makeBtn(label: string, onClick: () => void): HTMLButtonElement {
    const b = document.createElement("button");
    b.textContent = label;
    Object.assign(b.style, {
      padding:      "2px 8px",
      background:   "rgba(99,102,241,0.2)",
      border:       "1px solid rgba(99,102,241,0.4)",
      borderRadius: "4px",
      color:        "#818cf8",
      cursor:       "pointer",
      fontSize:     "10px",
    });
    b.addEventListener("click", onClick);
    return b;
  }

  private _updateBtnLabel() {
    this.showBtn.textContent =
      this._visible ? "🔍 Debug log  ▼" : "🔍 Debug log  ▶";
  }

  log(level: "info" | "warn" | "error", msg: string) {
    const ts = new Date().toISOString().split("T")[1].slice(0, 12);
    this.entries.push({ ts, level, msg });

    const row = document.createElement("div");
    row.style.padding = "1px 10px";
    row.innerHTML =
      `<span style="color:#4b5268;margin-right:6px">${ts}</span>` +
      `<span style="color:${
        level === "error" ? "#f87171" :
        level === "warn"  ? "#fbbf24" : "#6366f1"
      };margin-right:4px">[${level.toUpperCase()}]</span>` +
      `<span style="color:${
        level === "error" ? "#f87171" :
        level === "warn"  ? "#fbbf24" : "#a3e635"
      }">${this._esc(msg)}</span>`;
    this.listEl.appendChild(row);
    this.listEl.scrollTop = this.listEl.scrollHeight;

    this._pushToModel(level, msg);

    if      (level === "error") console.error("[PyironFlow]", msg);
    else if (level === "warn")  console.warn("[PyironFlow]",  msg);
    else                        console.log("[PyironFlow]",   msg);
  }

  show() {
    this._visible         = true;
    this.el.style.display = "flex";
    this._updateBtnLabel();
  }

  hide() {
    this._visible         = false;
    this.el.style.display = "none";
    this._updateBtnLabel();
  }

  isVisible(): boolean {
    return this._visible;
  }

  setHeight(px: number) {
    this.el.style.height = `${px}px`;
  }

  private _pushToModel(level: string, msg: string) {
    try {
      const existing = JSON.parse(
        this.model.get("log_data") || "[]"
      ) as unknown[];
      existing.push({
        timestamp: new Date().toISOString(),
        level:     level === "warn" ? "warning" : level,
        message:   msg,
      });
      this.model.set("log_data", JSON.stringify(existing));
      this.model.save_changes();
    } catch { /* ignore */ }
  }

  private _esc(s: string): string {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }
}

// ---------------------------------------------------------------------------
// Error boundary
// ---------------------------------------------------------------------------
interface EBState { hasError: boolean; error: string; }

class ErrorBoundary extends React.Component<
  React.PropsWithChildren<{ dbg: PersistentDebugLog }>,
  EBState
> {
  constructor(props: React.PropsWithChildren<{ dbg: PersistentDebugLog }>) {
    super(props);
    this.state = { hasError: false, error: "" };
  }
  static getDerivedStateFromError(err: unknown): EBState {
    return { hasError: true, error: err instanceof Error ? err.message : String(err) };
  }
  componentDidCatch(err: unknown, info: React.ErrorInfo) {
    const msg   = err instanceof Error ? err.message : String(err);
    const stack = err instanceof Error ? (err.stack ?? "") : "";
    const comp  = info.componentStack ?? "";
    this.props.dbg.log("error", `Render error: ${msg}`);
    this.props.dbg.log("error",
      `JS stack: ${stack.split("\n").slice(0, 6).join(" | ")}`);
    this.props.dbg.log("error",
      `Component: ${comp.trim().split("\n").slice(0, 5).join(" | ")}`);
    this.props.dbg.show();
  }
  render() {
    if (!this.state.hasError) return this.props.children;
    return (
      <div style={{
        padding: "16px", background: "#1a1d27", color: "#f87171",
        fontFamily: "monospace", fontSize: "12px",
        borderRadius: "6px", margin: "8px",
        border: "1px solid rgba(248,113,113,0.3)",
      }}>
        <strong style={{ fontSize: "13px" }}>⚠ PyironFlow render error</strong>
        <div style={{ color: "#fca5a5", margin: "8px 0" }}>{this.state.error}</div>
        <div style={{
          color: "#8b92a5", fontSize: "11px",
          fontFamily: "sans-serif", marginBottom: "10px",
        }}>
          See the debug log panel below for the full stack trace.
        </div>
        <button
          onClick={() => this.setState({ hasError: false, error: "" })}
          style={{
            padding: "5px 14px", background: "rgba(99,102,241,0.2)",
            border: "1px solid rgba(99,102,241,0.4)", borderRadius: "6px",
            color: "#818cf8", cursor: "pointer", fontSize: "12px",
          }}
        >Retry</button>
      </div>
    );
  }
}

// ---------------------------------------------------------------------------
// render() — anywidget entry point
// ---------------------------------------------------------------------------
export function render({
  model,
  el,
}: {
  model: AnyModel;
  el:    HTMLElement;
}) {
  const typedModel = model as unknown as WidgetModel;
  const dbg        = new PersistentDebugLog(typedModel);

  // ── Layout constants ───────────────────────────────────────────────
  const APP_HEIGHT_MIN    = 200;
  const APP_HEIGHT_INIT   = 600;
  const DEBUG_HEIGHT_MIN  = 60;
  const DEBUG_HEIGHT_INIT = 100;
  const TOGGLE_BTN_H      = 22;   // height of the show/hide toggle button
  const DRAG_HANDLE_H     = 5;    // height of the drag strip

  // ── Heights (mutable) ─────────────────────────────────────────────
  let appHeight   = APP_HEIGHT_INIT;
  let debugHeight = DEBUG_HEIGHT_INIT;

  // ── Host element — flex column, hugs children exactly ─────────────
  Object.assign(el.style, {
    display:       "flex",
    flexDirection: "column",
    width:         "100%",
    boxSizing:     "border-box",
    overflow:      "hidden",
    padding:       "0",
    margin:        "0",
  });

  // ── Sync el height to sum of visible children ──────────────────────
  const syncElHeight = () => {
    const total =
      appHeight +
      DRAG_HANDLE_H +
      TOGGLE_BTN_H +
      (dbg.isVisible() ? debugHeight : 0);
    el.style.height = `${total}px`;
  };

  // ── App container ──────────────────────────────────────────────────
  const appContainer = document.createElement("div");
  Object.assign(appContainer.style, {
    width:      "100%",
    height:     `${appHeight}px`,
    overflow:   "hidden",
    display:    "block",
    boxSizing:  "border-box",
    flexShrink: "0",
  });

  // ── Drag handle between app and debug log ──────────────────────────
  const dragHandle = document.createElement("div");
  Object.assign(dragHandle.style, {
    width:      "100%",
    height:     `${DRAG_HANDLE_H}px`,
    background: "rgba(99,102,241,0.35)",
    cursor:     "ns-resize",
    flexShrink: "0",
    transition: "background 0.15s",
  });
  dragHandle.title = "Drag to resize app / debug split";

  dragHandle.addEventListener("mouseenter", () => {
    dragHandle.style.background = "rgba(99,102,241,0.65)";
  });
  dragHandle.addEventListener("mouseleave", () => {
    dragHandle.style.background = "rgba(99,102,241,0.35)";
  });

  // ── Drag logic ─────────────────────────────────────────────────────
  dragHandle.addEventListener("mousedown", (e: MouseEvent) => {
    e.preventDefault();
    const startY         = e.clientY;
    const startAppHeight = appHeight;
    const startDbgHeight = debugHeight;
    document.body.style.userSelect = "none";
    document.body.style.cursor     = "ns-resize";

    const onMove = (ev: MouseEvent) => {
      const delta    = ev.clientY - startY;
      const newApp   = Math.max(APP_HEIGHT_MIN,   startAppHeight + delta);
      const newDebug = Math.max(DEBUG_HEIGHT_MIN, startDbgHeight - delta);
      appHeight      = newApp;
      debugHeight    = newDebug;
      appContainer.style.height = `${newApp}px`;
      if (dbg.isVisible()) {
        dbg.setHeight(newDebug);
      }
      syncElHeight();
    };

    const onUp = () => {
      document.body.style.userSelect = "";
      document.body.style.cursor     = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup",   onUp);
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup",   onUp);
  });

  // ── Patch show/hide to keep el height in sync ──────────────────────
  const origShow = dbg.show.bind(dbg);
  const origHide = dbg.hide.bind(dbg);

  dbg.show = () => {
    origShow();
    dbg.setHeight(debugHeight);
    syncElHeight();
  };

  dbg.hide = () => {
    origHide();
    syncElHeight();
  };

  // ── Initialise debug log height ────────────────────────────────────
  dbg.setHeight(DEBUG_HEIGHT_INIT);

  // ── Stack: app → drag handle → toggle button → debug panel ────────
  el.appendChild(appContainer);
  el.appendChild(dragHandle);
  el.appendChild(dbg.showBtn);
  el.appendChild(dbg.el);

  // ── Initialise collapsed, then sync el height ──────────────────────
  dbg.hide();   // calls patched hide() → syncElHeight() included

  // ── Global error handlers ──────────────────────────────────────────
  const onError = (e: ErrorEvent) => {
    dbg.log("error", `window.onerror: ${e.message} @ ${e.filename}:${e.lineno}`);
    dbg.show();
  };
  const onUnhandled = (e: PromiseRejectionEvent) => {
    const msg = e.reason instanceof Error ? e.reason.message : String(e.reason);
    dbg.log("error", `Unhandled rejection: ${msg}`);
    dbg.show();
  };
  window.addEventListener("error",              onError);
  window.addEventListener("unhandledrejection", onUnhandled);

  dbg.log("info", "widget.tsx render() called");
  dbg.log("info", `host el: ${el.tagName} ${el.className || "(no class)"}`);

  // ── Mount React ────────────────────────────────────────────────────
  const root = createRoot(appContainer);
  dbg.log("info", "Creating React root…");
  try {
    root.render(
      <React.StrictMode>
        <ErrorBoundary dbg={dbg}>
          <App model={typedModel} dbg={dbg} />
        </ErrorBoundary>
      </React.StrictMode>
    );
    dbg.log("info", "root.render() called successfully");
  } catch (e) {
    dbg.log("error", `root.render() threw: ${e}`);
    dbg.show();
  }

  // ── Cleanup ────────────────────────────────────────────────────────
  return () => {
    window.removeEventListener("error",              onError);
    window.removeEventListener("unhandledrejection", onUnhandled);
    root.unmount();
    dbg.el.remove();
    dbg.showBtn.remove();
    dragHandle.remove();
  };
}