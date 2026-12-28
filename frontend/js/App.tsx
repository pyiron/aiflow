import "@xyflow/react/dist/style.css";

import React, {
  useState,
  useCallback,
  useEffect,
  useRef,
  useMemo,
} from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Controls,
  ControlButton,
  MiniMap,
  Background,
  BackgroundVariant,
  applyEdgeChanges,
  applyNodeChanges,
  addEdge,
  Node,
  Edge,
  OnNodesChange,
  OnEdgesChange,
  OnConnect,
  useReactFlow,
} from "@xyflow/react";
import {
  SymbolIcon,
  UploadIcon,
  DownloadIcon,
  Cross1Icon,
  GroupIcon,
  PlusIcon,
  LayersIcon,
  ChevronDownIcon,
} from "@radix-ui/react-icons";

import { getLayoutedNodes } from "./useElkLayout";
import {
  shouldDeferToNativeUndo,
  computeGroupCandidateUpdate,
  storageIndicator,
  SelectionDelta,
} from "./utils";
import { PersistentDebugLog } from "./widget";
import { UpdateDataContext, SendCommandContext, RunStateContext } from "./contexts";
import type { RunState } from "./contexts";
import {
  AIConfig,
  AIState,
  AppState,
  ChatMessage,
  DbData,
  LogEntry,
  StorageState,
  TreeNode,
  UpdateDataFn,
  WidgetModel,
  WorkflowRoot,
  WorkflowTab,
} from "./types";
import CustomNodeImport from "./CustomNode";
import BoundaryPortNode from "./BoundaryPortNode";
import TreeView from "./TreeView";
import FlowPanel, { FlowSubTab } from "./FlowPanel";
import AIChat from "./AIChat";
import {
  ControlSettings,
  DatabaseConfig,
  EMPTY_DISCOVERY,
  SecretStatus,
  SettingsStatus,
} from "./SettingsPanelInline";
import DirectoryPicker, { smallButton } from "./DirectoryPicker";
import type { BrowseResult } from "./DirectoryPicker";
import TabStrip, { TabMenuList } from "./TabStrip";
import DatabasePanel from "./DatabasePanel";
import MigrationPanel from "./MigrationPanel";
import { createCommandQueue } from "./commandQueue";
import InteractionDialog from "./InteractionDialog";
import type { InteractionRequest } from "./InteractionDialog";
import RemoteNodeDialog, {
  RemoteNode,
  dropAction,
  remoteNodeOf,
  localUsePayload,
} from "./RemoteNodeDialog";

import {
  COLOR,
  SURFACE,
  BORDER,
  TEXT,
  CHROME,
  EDGE,
  FONT,
  GLOBAL_CSS,
  ERROR_CARD_STYLE,
  nodeStatusStyle,
  groupCandidateStyle,
} from "./theme";
import logoImage from "./og-logo-281c44f14f2114ed3fe50e666618ff96341055a2f8ce31aa0fd70471a30ca9ed.jpg";

// ---------------------------------------------------------------------------
// resolveCustomNode
// ---------------------------------------------------------------------------
type ReactComponentFn = React.ComponentType<Record<string, unknown>>;

function resolveCustomNode(): ReactComponentFn {
  const raw = CustomNodeImport as unknown;
  if (typeof raw === "function") return raw as ReactComponentFn;
  if (raw && typeof raw === "object") {
    const obj = raw as Record<string, unknown>;
    if (obj["$$typeof"] !== undefined) return raw as ReactComponentFn;
    if (typeof obj["default"] === "function")
      return obj["default"] as ReactComponentFn;
    if (
      obj["default"] &&
      typeof obj["default"] === "object" &&
      (obj["default"] as Record<string, unknown>)["$$typeof"] !== undefined
    )
      return obj["default"] as ReactComponentFn;
    for (const k of ["CustomNode", "Node", "NodeComponent"])
      if (typeof obj[k] === "function") return obj[k] as ReactComponentFn;
  }
  console.error("[PyironFlow] CustomNode unresolvable — using fallback");
  return function FallbackNode(props: Record<string, unknown>) {
    const data = props.data as Record<string, unknown> | undefined;
    return (
      <div style={{ ...ERROR_CARD_STYLE, minWidth: "120px" }}>
        <div style={{ fontWeight: 600, marginBottom: "2px" }}>
          ⚠ CustomNode unavailable
        </div>
        <div style={{ color: COLOR.gray500 }}>
          {String(data?.label ?? props.id ?? "")}
        </div>
      </div>
    );
  };
}

const ResolvedCustomNode = resolveCustomNode();

// ---------------------------------------------------------------------------
// NodeErrorBoundary + SafeCustomNode
// ---------------------------------------------------------------------------
class NodeErrorBoundary extends React.Component<
  { children: React.ReactNode; onError: (msg: string) => void },
  { hasError: boolean }
> {
  constructor(props: {
    children: React.ReactNode;
    onError: (msg: string) => void;
  }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }
  componentDidCatch(err: unknown) {
    console.error("[NodeErrorBoundary]", err);
    this.props.onError(err instanceof Error ? err.message : String(err));
  }
  render() {
    return this.state.hasError ? null : this.props.children;
  }
}

function SafeCustomNode(props: Record<string, unknown>) {
  const [nodeError, setNodeError] = React.useState<string | null>(null);
  const data = props.data as Record<string, unknown> | undefined;
  if (nodeError) {
    return (
      <div style={ERROR_CARD_STYLE}>
        <div style={{ fontWeight: 600, marginBottom: "4px" }}>
          ⚠ Node render error
        </div>
        <div
          style={{
            color: COLOR.gray500,
            marginBottom: "4px",
            fontSize: "10px",
          }}
        >
          {String(data?.label ?? props.id ?? "")}
        </div>
        <div
          style={{
            wordBreak: "break-all",
            marginBottom: "6px",
            fontSize: "10px",
          }}
        >
          {nodeError}
        </div>
        <button
          onClick={() => setNodeError(null)}
          style={{
            padding: "2px 8px",
            background: COLOR.accentGlow,
            border: `1px solid ${COLOR.accent}`,
            borderRadius: "4px",
            color: COLOR.accentText,
            cursor: "pointer",
            fontSize: "10px",
          }}
        >
          Retry
        </button>
      </div>
    );
  }
  return (
    <NodeErrorBoundary onError={setNodeError}>
      <ResolvedCustomNode {...props} />
    </NodeErrorBoundary>
  );
}

const NODE_TYPES = {
  customNode: SafeCustomNode,
  boundaryPortNode: BoundaryPortNode,
};

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------
/** Milliseconds between two commands sent in a burst; see commandQueue.ts. */
const COMMAND_GAP_MS = 30;

const CMD = {
  CHANGE_NODE_VALUE: "change_node_value",
  ANSWER_INTERACTION: "answer_interaction",
  SELECTED_NODES: "selected_nodes",
  ADD_EDGE: "add_edge",
  DELETE_NODE: "delete_node",
  DELETE_EDGE: "delete_edge",
  PASTE_NODES: "pasteNodes",
  CUT_NODES: "cutNodes",
  COPY_NODES: "copyNodes",
  UNDO: "undo",
  REDO: "redo",
  REFRESH_GRAPH_VIEW: "refreshGraphView",
  SAVE_FLOW: "saveFlow",
  RESTORE_FLOW: "restoreFlow",
  SET_SAVE_ROOT: "setSaveRoot",
  TOGGLE_RECORDING: "toggleRecording",
  CLEAR_FLOW: "clearFlow",
  GROUP_NODES: "groupSelectedNodes",
  SAVE_WORKFLOW_NAME: "saveWorkflowName",
  CONVERT_TO_CODE: "convert_to_code",
  LOAD_WORKFLOW: "loadWorkflow",
  ADD_TAB: "addTab",
  REMOVE_TAB: "removeTab",
  SWITCH_TAB: "switchTab",
  CLEAR_OUTPUT: "clearOutput",
  CLEAR_LOG: "clearLog",
  CLEAR_AI: "clearAI",
  AI_SEND: "ai_send",
  AI_REQUEST: "ai_request",
  AI_STOP: "ai_stop",
  AI_CONFIRM: "ai_confirm",
  AI_APPLY_CODE: "ai_apply_code",
  AI_GET_CONFIG: "ai_get_config",
  AI_SET_CONFIG: "ai_set_config",
  AI_LIST_MODELS: "ai_list_models",
  AI_SAVE_CONVERSATION: "ai_save_conversation",
  AI_LOAD_CONVERSATION: "ai_load_conversation",
  AI_NEW_CONVERSATION: "ai_new_conversation",
  // The History tab: the saved sessions, removing one, and opening a workflow
  // out of one as its own canvas tab.
  AI_HISTORY: "ai_history",
  AI_DELETE_CONVERSATION: "ai_delete_conversation",
  AI_OPEN_WORKFLOW: "ai_open_workflow",
  UPDATE_SETTINGS: "updateSettings",
  BROWSE_DIR: "browse_dir",
  DB_TEST_CONNECTION: "db_test_connection",
  GET_CREDENTIALS: "get_credentials",
  SET_CREDENTIAL: "set_credential",
  CLEAR_CREDENTIAL: "clear_credential",
  SET_AI_ENDPOINT: "set_ai_endpoint",
  DROP_NODE: "dropNode",
  USE_NODE_LOCALLY: "useNodeLocally",
  DB_REFRESH: "db_refresh",
  DB_FILTER: "db_filter",
  DB_TO_DATAFRAME: "db_to_dataframe",
  DB_OPEN_WORKFLOW: "db_open_workflow",
  DB_ADD_AS_GROUP: "db_add_as_group",
  // Reopens a queued node's workflow as it was submitted and collects its
  // result if the job has written one.
  DB_RECOVER: "db_recover",
  // The post-mortem of one queue job — scheduler state, resources, working
  // directory — into the Output panel, and the tail of one file from it.
  DB_JOB_INFO: "db_job_info",
  DB_JOB_FILE: "db_job_file",
  // Archives a dead job's files and frees its cache key.  Submits nothing:
  // re-running is a decision, and it is taken on the canvas.
  DB_RETRY: "db_retry",
  // Writes down every finished job's result at once, without opening a canvas
  // tab per row.
  DB_COLLECT_READY: "db_collect_ready",
  DB_DELETE_NODE: "db_delete_node",
  OPEN_WORKFLOW_FILE: "open_workflow_file",
  // Cancels the run in flight.  Answered before the command lock is taken, so
  // it never waits on the run it is ending.
  STOP_NODE: "stop",
  MIGRATE: "migrate",
} as const;

/**
 * Commands whose payload carries a secret.  The Log panel echoes every command
 * it sends, and that log is rendered in the notebook and saved with it — so for
 * these the payload is replaced by a mask before it is logged.  The value still
 * travels to Python; it just never appears in the transcript.
 */
const SECRET_CMDS: ReadonlySet<string> = new Set<string>([
  CMD.SET_CREDENTIAL,
  CMD.DB_TEST_CONNECTION,
]);

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------
function normaliseNodes(nodes: Node[]): Node[] {
  const groupIds = new Set(
    (nodes ?? []).filter((n) => n.parentId).map((n) => n.parentId as string),
  );
  return (nodes ?? []).map((n) => {
    const isGroup = groupIds.has(n.id);
    const sw = (n.style as Record<string, unknown>)?.width;
    const sh = (n.style as Record<string, unknown>)?.height;
    const width =
      typeof n.width === "number" ? n.width : typeof sw === "number" ? sw : 280;
    const height = isGroup
      ? 0
      : typeof n.height === "number"
        ? n.height
        : typeof sh === "number"
          ? sh
          : 100;
    return {
      ...n,
      position: n.position ?? { x: 0, y: 0 },
      width,
      height,
      // The run-status ring lives on the wrapper so it lines up with the node's
      // own border.  Set from the payload here and refreshed in place by the
      // node_status listener while a run is in flight.
      style: {
        ...n.style,
        width,
        height: isGroup ? undefined : height,
        ...nodeStatusStyle((n.data as { status?: string })?.status),
      },
    };
  });
}

function normaliseEdges(edges: Edge[]): Edge[] {
  return (edges ?? []).map((e) => ({ ...e, id: String(e.id) }));
}

// ---------------------------------------------------------------------------
// useSidebarDrag
// ---------------------------------------------------------------------------
function useSidebarDrag(
  initial: number,
  min: number,
  getMax: () => number,
): [number, React.PointerEventHandler<HTMLDivElement>, (w: number) => void] {
  const [width, setWidth] = useState(initial);
  const ref = useRef({ startX: 0, startW: 0 });
  const onPointerDown: React.PointerEventHandler<HTMLDivElement> = useCallback(
    (e) => {
      e.preventDefault();
      ref.current = { startX: e.clientX, startW: width };
      const el = e.currentTarget as HTMLDivElement;
      el.setPointerCapture(e.pointerId);
      document.body.classList.add("pf-dragging");
      const move = (ev: PointerEvent) => {
        if (!el.hasPointerCapture(ev.pointerId)) return;
        setWidth(
          Math.max(
            min,
            Math.min(
              getMax(),
              ref.current.startW + ev.clientX - ref.current.startX,
            ),
          ),
        );
      };
      const up = (ev: PointerEvent) => {
        el.releasePointerCapture(ev.pointerId);
        document.body.classList.remove("pf-dragging");
        el.removeEventListener("pointermove", move as EventListener);
        el.removeEventListener("pointerup", up as EventListener);
      };
      el.addEventListener("pointermove", move as EventListener);
      el.addEventListener("pointerup", up as EventListener);
    },
    [width, min, getMax],
  );
  return [width, onPointerDown, setWidth];
}

// ---------------------------------------------------------------------------
// usePanelDrag
// ---------------------------------------------------------------------------
function usePanelDrag(
  initial: number,
  min: number,
  getMax: () => number,
): [number, React.PointerEventHandler<HTMLDivElement>, (h: number) => void] {
  const [height, setHeight] = useState(initial);
  const ref = useRef({ startY: 0, startH: 0 });
  const onPointerDown: React.PointerEventHandler<HTMLDivElement> = useCallback(
    (e) => {
      e.preventDefault();
      ref.current = { startY: e.clientY, startH: height };
      const el = e.currentTarget as HTMLDivElement;
      el.setPointerCapture(e.pointerId);
      document.body.classList.add("pf-dragging");
      const move = (ev: PointerEvent) => {
        if (!el.hasPointerCapture(ev.pointerId)) return;
        const delta = ref.current.startY - ev.clientY;
        setHeight(
          Math.max(min, Math.min(getMax(), ref.current.startH + delta)),
        );
      };
      const up = (ev: PointerEvent) => {
        el.releasePointerCapture(ev.pointerId);
        document.body.classList.remove("pf-dragging");
        el.removeEventListener("pointermove", move as EventListener);
        el.removeEventListener("pointerup", up as EventListener);
      };
      el.addEventListener("pointermove", move as EventListener);
      el.addEventListener("pointerup", up as EventListener);
    },
    [height, min, getMax],
  );
  return [height, onPointerDown, setHeight];
}

// ---------------------------------------------------------------------------
// CanvasDropZone
// ---------------------------------------------------------------------------
interface CanvasDropZoneProps {
  mainHeight: number;
  isDragOver: boolean;
  onDragOver: React.DragEventHandler<HTMLDivElement>;
  onDragEnter: React.DragEventHandler<HTMLDivElement>;
  onDragLeave: React.DragEventHandler<HTMLDivElement>;
  onNodeDrop: (importPath: string, name: string, x: number, y: number) => void;
  /** A node of a server that is not installed: asks before anything is added. */
  onRemoteNodeDrop: (node: RemoteNode, x: number, y: number) => void;
  onWorkflowDrop: (path: string) => void;
  setIsDragOver: (v: boolean) => void;
  dbg: PersistentDebugLog;
  children: React.ReactNode;
}

function CanvasDropZone({
  mainHeight,
  isDragOver,
  onDragOver,
  onDragEnter,
  onDragLeave,
  onNodeDrop,
  onRemoteNodeDrop,
  onWorkflowDrop,
  setIsDragOver,
  dbg,
  children,
}: CanvasDropZoneProps) {
  const { screenToFlowPosition } = useReactFlow();

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragOver(false);

      const wfRaw = e.dataTransfer.getData("application/pyironflow-workflow");
      if (wfRaw) {
        try {
          const wfData: { path: string; name: string } = JSON.parse(wfRaw);
          dbg.log("info", `Drop workflow: ${wfData.name}`);
          onWorkflowDrop(wfData.path);
        } catch {
          dbg.log("error", `Drop workflow: bad JSON: ${wfRaw}`);
        }
        return;
      }

      const raw = e.dataTransfer.getData("application/pyironflow-node");
      if (!raw) return;
      let nodeData: {
        import_path?: string;
        name: string;
        decorator?: string;
        remote?: RemoteNode | null;
      };
      try {
        nodeData = JSON.parse(raw);
      } catch {
        dbg.log("error", `Drop: bad JSON: ${raw}`);
        return;
      }
      if (!nodeData.name || !nodeData.import_path) return;
      const flowPos = screenToFlowPosition({ x: e.clientX, y: e.clientY });
      dbg.log(
        "info",
        `Drop: ${nodeData.name}`
        + (nodeData.remote ? " [not installed]" : "")
        + ` flow=(${Math.round(flowPos.x)},${Math.round(flowPos.y)})`,
      );
      const action = dropAction(nodeData);
      if ("ask" in action) onRemoteNodeDrop(action.ask, flowPos.x, flowPos.y);
      else onNodeDrop(action.add, nodeData.name, flowPos.x, flowPos.y);
    },
    [screenToFlowPosition, onNodeDrop, onRemoteNodeDrop, onWorkflowDrop, setIsDragOver, dbg],
  );

  return (
    <div
      style={{
        flex: 1,
        height: `${mainHeight}px`,
        position: "relative",
        overflow: "hidden",
        minWidth: 0,
        outline: isDragOver ? `2px dashed ${COLOR.accent}` : "none",
        outlineOffset: "-2px",
        transition: "outline 0.12s",
      }}
      onDragOver={onDragOver}
      onDragEnter={onDragEnter}
      onDragLeave={onDragLeave}
      onDrop={handleDrop}
    >
      {children}
      {isDragOver && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            background: "rgba(99,102,241,0.06)",
            pointerEvents: "none",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 10,
          }}
        >
          <div
            style={{
              padding: "10px 22px",
              background: "rgba(99,102,241,0.88)",
              color: "#fff",
              borderRadius: "8px",
              fontSize: "14px",
              fontWeight: 600,
              boxShadow: "0 4px 20px rgba(99,102,241,0.4)",
              pointerEvents: "none",
              letterSpacing: "0.02em",
            }}
          >
            ＋ Drop to add node
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------
interface AppProps {
  model: WidgetModel;
  dbg: PersistentDebugLog;
}

// ---------------------------------------------------------------------------
// useJupyterKeyboardManager
// ---------------------------------------------------------------------------
function useJupyterKeyboardManager(dbg: PersistentDebugLog) {
  const disable = useCallback(() => {
    try {
      const w = window as any;
      if (w.jupyterapp?.commands?.keymap) {
        w.jupyterapp.commands.keymap.enabled = false;
        dbg.log("info", "[jupyterKM] JupyterLab 4 keymap DISABLED");
        return;
      }
      if (typeof w.jupyterapp?.keymap?.disable === "function") {
        w.jupyterapp.keymap.disable();
        dbg.log("info", "[jupyterKM] JupyterLab 3 keymap DISABLED");
        return;
      }
      if (typeof w.Jupyter?.keyboard_manager?.disable === "function") {
        w.Jupyter.keyboard_manager.disable();
        dbg.log("info", "[jupyterKM] Classic keyboard_manager DISABLED");
        return;
      }
      dbg.log(
        "info",
        "[jupyterKM] no keyboard manager found (non-Jupyter env)",
      );
    } catch (err) {
      dbg.log("info", `[jupyterKM] disable error (ignored): ${err}`);
    }
  }, [dbg]);

  const enable = useCallback(() => {
    try {
      const w = window as any;
      if (w.jupyterapp?.commands?.keymap) {
        w.jupyterapp.commands.keymap.enabled = true;
        dbg.log("info", "[jupyterKM] JupyterLab 4 keymap RE-ENABLED");
        return;
      }
      if (typeof w.jupyterapp?.keymap?.enable === "function") {
        w.jupyterapp.keymap.enable();
        dbg.log("info", "[jupyterKM] JupyterLab 3 keymap RE-ENABLED");
        return;
      }
      if (typeof w.Jupyter?.keyboard_manager?.enable === "function") {
        w.Jupyter.keyboard_manager.enable();
        dbg.log("info", "[jupyterKM] Classic keyboard_manager RE-ENABLED");
        return;
      }
    } catch (err) {
      dbg.log("info", `[jupyterKM] enable error (ignored): ${err}`);
    }
  }, [dbg]);

  return { disable, enable };
}

// ---------------------------------------------------------------------------
// WorkflowNameInput
// ---------------------------------------------------------------------------
// VS Code webview host consumes keydown events (including Enter) at the
// iframe boundary — no DOM listener receives them regardless of phase.
// Text input events (oninput / onchange) do pass through.
//
// Strategy:
//   1. Track whether the value has changed from the placeholder via the
//      native "input" event.
//   2. Commit on blur if the value is non-empty and different from the
//      current workflow name (auto-commit on blur).
//   3. Show a small ✓ confirm button that appears once the user starts
//      typing — provides explicit confirmation without requiring Enter.
//
// The component remains uncontrolled (no React state for the text value)
// to avoid re-render focus-loss in VS Code webview.
// ---------------------------------------------------------------------------
interface WorkflowNameInputProps {
  placeholder: string;
  onCommit: (value: string) => void;
  onFocusIn: () => void;
  onFocusOut: () => void;
  onPasteNodes: () => void;
  dbg: PersistentDebugLog;
}

const WorkflowNameInput = React.memo(function WorkflowNameInput({
  placeholder,
  onCommit,
  onFocusIn,
  onFocusOut,
  onPasteNodes,
  dbg,
}: WorkflowNameInputProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const hasChangeRef = useRef(false); // true when input differs from placeholder

  // Stable callback refs — updated without re-registering listeners
  const onCommitRef = useRef(onCommit);
  const onFocusInRef = useRef(onFocusIn);
  const onFocusOutRef = useRef(onFocusOut);
  const onPasteNodesRef = useRef(onPasteNodes);
  const dbgRef = useRef(dbg);
  const placeholderRef = useRef(placeholder);

  useEffect(() => {
    onCommitRef.current = onCommit;
  }, [onCommit]);
  useEffect(() => {
    onFocusInRef.current = onFocusIn;
  }, [onFocusIn]);
  useEffect(() => {
    onFocusOutRef.current = onFocusOut;
  }, [onFocusOut]);
  useEffect(() => {
    onPasteNodesRef.current = onPasteNodes;
  }, [onPasteNodes]);
  useEffect(() => {
    dbgRef.current = dbg;
  }, [dbg]);
  useEffect(() => {
    placeholderRef.current = placeholder;
  }, [placeholder]);

  // Show/hide the confirm button by toggling display directly on the DOM
  // node — no React state, no re-render.
  const showBtn = useCallback(() => {
    if (btnRef.current) btnRef.current.style.display = "flex";
  }, []);
  const hideBtn = useCallback(() => {
    if (btnRef.current) btnRef.current.style.display = "none";
  }, []);

  const doCommit = useCallback(() => {
    const el = inputRef.current;
    if (!el) return;
    const value = el.value.trim();
    dbgRef.current.log(
      "info",
      `[workflowInput] doCommit: value="${value}" hasChange=${hasChangeRef.current}`,
    );
    if (value && hasChangeRef.current) {
      onCommitRef.current(value);
      el.value = "";
      hasChangeRef.current = false;
      hideBtn();
      dbgRef.current.log("info", "[workflowInput] committed and cleared");
    }
  }, [hideBtn]);

  // Register all native listeners once on mount
  useEffect(() => {
    const el = inputRef.current;
    const btn = btnRef.current;
    if (!el) return;

    // "input" fires on every character change — reliably passes through
    // VS Code webview host, unlike keydown for special keys.
    const onInput = () => {
      const value = el.value;
      hasChangeRef.current = value.length > 0;
      dbgRef.current.log(
        "info",
        `[workflowInput/native] input: value="${value}" hasChange=${hasChangeRef.current}`,
      );
      if (hasChangeRef.current) showBtn();
      else hideBtn();
    };

    // keydown: fires for regular characters; may or may not fire for Enter
    // depending on the host. Log it either way — useful for diagnostics.
    const onKeyDown = (e: KeyboardEvent) => {
      // This field has no legitimate use for a raw clipboard-text paste,
      // and Ctrl/Cmd+V is reserved app-wide for pasting a copied node.
      // Below, every other key stops propagation so it can't reach the
      // canvas handler — without this check that would silently let the
      // browser's native paste overwrite the workflow name with whatever
      // text happens to be on the OS clipboard.
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "v") {
        e.preventDefault();
        dbgRef.current.log(
          "info",
          "[workflowInput/native] Ctrl/Cmd+V — routing to node paste",
        );
        onPasteNodesRef.current();
        return;
      }
      e.stopImmediatePropagation();
      e.stopPropagation();
      dbgRef.current.log(
        "info",
        `[workflowInput/native] keydown: key="${e.key}" value="${el.value}"`,
      );
      if (e.key === "Enter") {
        e.preventDefault();
        dbgRef.current.log(
          "info",
          "[workflowInput/native] Enter received — committing",
        );
        doCommit();
      }
      if (e.key === "Escape") {
        el.value = "";
        hasChangeRef.current = false;
        hideBtn();
        el.blur();
      }
    };

    const onFocus = () => {
      el.style.borderColor = COLOR.accent;
      dbgRef.current.log(
        "info",
        `[workflowInput/native] focus — placeholder="${el.placeholder}"`,
      );
      onFocusInRef.current();
    };

    // On blur: auto-commit if the user typed something and moved away
    // without clicking the confirm button (e.g. clicked elsewhere).
    // Check relatedTarget to avoid committing when focus moves to the
    // confirm button itself (which would double-commit).
    const onBlur = (e: FocusEvent) => {
      const movingToBtn = e.relatedTarget === btnRef.current;
      dbgRef.current.log(
        "info",
        `[workflowInput/native] blur — movingToBtn=${movingToBtn} ` +
          `hasChange=${hasChangeRef.current} value="${el.value}"`,
      );
      el.style.borderColor = BORDER.darkMedium;
      onFocusOutRef.current();

      if (!movingToBtn) {
        // Auto-commit on blur if there is a pending change
        doCommit();
      }
    };

    el.addEventListener("input", onInput);
    el.addEventListener("keydown", onKeyDown, { capture: true });
    el.addEventListener("focus", onFocus);
    el.addEventListener("blur", onBlur);

    if (btn) {
      btn.addEventListener("mousedown", (e) => {
        // Prevent the input from blurring before the click registers
        e.preventDefault();
      });
      btn.addEventListener("click", () => {
        dbgRef.current.log("info", "[workflowInput] confirm button clicked");
        doCommit();
        inputRef.current?.blur();
      });
    }

    dbgRef.current.log("info", "[workflowInput/native] listeners registered");

    return () => {
      el.removeEventListener("input", onInput);
      el.removeEventListener("keydown", onKeyDown, { capture: true } as any);
      el.removeEventListener("focus", onFocus);
      el.removeEventListener("blur", onBlur);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: "3px",
        flexShrink: 0,
      }}
    >
      <input
        ref={inputRef}
        type="text"
        placeholder={placeholder}
        defaultValue=""
        style={{
          padding: "4px 9px",
          border: `1px solid ${BORDER.darkMedium}`,
          borderRadius: "6px",
          fontSize: `${FONT.baseUI}px`,
          background: "rgba(255,255,255,0.07)",
          color: TEXT.darkPrimary,
          width: "140px",
          flexShrink: 0,
          outline: "none",
          transition: "border-color 0.15s",
        }}
      />
      {/* Confirm button — hidden until user types, shown via DOM ref */}
      <button
        ref={btnRef}
        title="Rename workflow (or press Enter)"
        style={{
          display: "none", // shown by showBtn() when input has content
          alignItems: "center",
          justifyContent: "center",
          width: "22px",
          height: "22px",
          padding: "0",
          border: `1px solid ${COLOR.accent}`,
          borderRadius: "5px",
          background: COLOR.accentGlow,
          color: COLOR.accentText,
          cursor: "pointer",
          fontSize: "13px",
          flexShrink: 0,
          lineHeight: 1,
        }}
      >
        ✓
      </button>
    </div>
  );
});

// ---------------------------------------------------------------------------
// AppInner
// ---------------------------------------------------------------------------
function AppInner({ model, dbg }: AppProps) {
  const { fitView, setCenter, getZoom } = useReactFlow();

  // ── Graph state ────────────────────────────────────────────────────
  const [nodes, setNodes] = useState<Node[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  useEffect(() => { setNodesRef.current = setNodes; }, [setNodes]);
  useEffect(() => { setEdgesRef.current = setEdges; }, [setEdges]);

  // ── UI state ───────────────────────────────────────────────────────
  const [appState, setAppState] = useState<AppState>({
    tabs: [],
    activeTabIndex: 0,
    sidebarWidth: CHROME.sidebarWidthInit,
    selectedPanel: "flow",
    sidebarVisible: true,
  });
  const [selectedFlowTab, setSelectedFlowTab] = useState<FlowSubTab>("output");
  const selectedFlowTabRef = useRef<FlowSubTab>("output");
  useEffect(() => { selectedFlowTabRef.current = selectedFlowTab; }, [selectedFlowTab]);
  const [isDragOver, setIsDragOver] = useState(false);

  // ── Panel data ─────────────────────────────────────────────────────
  const [treeData, setTreeData] = useState<TreeNode[]>([]);
  // The library before the sidebar's filter narrowed it.  The Migrate picker
  // browses it in its own right, so a query typed in the sidebar must not
  // shorten its list.
  const [treeDataFull, setTreeDataFull] = useState<TreeNode[]>([]);
  const [outputData, setOutputData] = useState<string>("");
  const [outputMime, setOutputMime] = useState<string>("[]");
  const [logData, setLogData] = useState<LogEntry[]>([]);
  const [logFilterLevel, setLogFilterLevel] = useState<"all" | "info" | "warning" | "error">("all");
  const prevErrorCountRef = useRef<number>(0);
  // A tab switch replaces the whole log with the one belonging to the tab
  // being switched to.  Old errors in it are not news, so the jump to the Log
  // panel that a rising error count normally triggers is skipped for that one
  // push — otherwise every switch to a tab that has ever failed yanks the user
  // away from whatever panel they had open.
  const suppressLogJumpRef = useRef<boolean>(false);
  const [aiData, setAIData] = useState<ChatMessage[]>([]);
  const [aiState, setAIState] = useState<AIState>({});
  // Node run state — drives the toolbar Run/Stop swap.  Kept out of `nodes` on
  // purpose: it changes twice per run and is the same for every node, so
  // pushing it through a context avoids touching the node array at all.
  const [runState, setRunState] = useState<RunState>({
    running: false,
    node: null,
    executing: null,
    stopping: false,
  });
  // The question an interactive node is asking, if one is: shown as a dialog
  // until it is answered or the run is stopped.
  const [interaction, setInteraction] = useState<InteractionRequest | null>(null);
  const [dbData, setDbData] = useState<DbData>({ status: "ok", rows: [] });
  // Rows whose recovery the backend has not acknowledged yet.  Recovery takes
  // seconds, so the row's button has to show that something is happening.
  const [recoveringIds, setRecoveringIds] = useState<Set<number>>(new Set());

  // ── Settings ───────────────────────────────────────────────────────
  const [currentSettings, setCurrentSettings] = useState<ControlSettings>({
    debug: false,
    force_module_reload: false,
    workflow_path: "",
    extra_workflow_paths: [],
    database: null,
    recording_enabled: true,
    discovery: EMPTY_DISCOVERY,
  });
  // Pushed alongside the settings, but deliberately not part of them: whether
  // the configured connection has a password stored, and where it came from.
  // Presence and origin only — the value never leaves Python.
  const [dbPasswordStatus, setDbPasswordStatus] = useState<SecretStatus | null>(
    null,
  );
  // Starting values for an empty database form, from Python (the OS account
  // name, which the browser cannot see).
  const [dbDefaults, setDbDefaults] = useState<Partial<DatabaseConfig> | null>(
    null,
  );
  // One directory listing, shared by the settings panel's path pickers and the
  // tab bar's save-directory menu — each picker filters on its own `field`.
  const [browseResult, setBrowseResult] = useState<BrowseResult | null>(null);
  // The save-directory menu: open state and the x-offset it is anchored at.
  // Anchored absolutely against the outer container rather than rendered in
  // flow, because the tab bar is a fixed-height `overflow: hidden` strip that
  // would clip it, and because a `position: fixed` popover comes adrift inside
  // a Jupyter output area (the same reason DirectoryPicker expands inline).
  const [rootMenuOpen, setRootMenuOpen] = useState(false);
  const [rootMenuLeft, setRootMenuLeft] = useState(0);
  const rootButtonRef = useRef<HTMLButtonElement | null>(null);
  // The tab-list menu, anchored the same way for the same reasons.  It is the
  // guaranteed way to reach a tab: the strip below scrolls, but a list needs no
  // scrolling and no guessing about which tabs are currently clipped.
  const [tabMenuOpen, setTabMenuOpen] = useState(false);
  const [tabMenuLeft, setTabMenuLeft] = useState(0);
  const tabMenuButtonRef = useRef<HTMLButtonElement | null>(null);
  // The latest answer to a settings action (test connection, credential
  // save/clear, save verdict).  The panel routes it by `kind`.
  const [settingsStatus, setSettingsStatus] = useState<SettingsStatus | null>(
    null,
  );

  // ── Dimensions ─────────────────────────────────────────────────────
  const [containerHeight, setContainerHeight] = useState(600);
  const [containerWidth, setContainerWidth] = useState(1200);

  // ── Selection ──────────────────────────────────────────────────────
  // Node ids eligible for "Group selected nodes" — i.e. selected via
  // Ctrl/Cmd+click or a drag-select box, never via a bare click. Drives the
  // amber ring (theme.ts .pf-group-candidate) and is what actually gets
  // sent to the backend as the group's membership (see onNodesChangeHandler
  // below) — React Flow's own node.selected stays untouched by any of this,
  // so a plain click still selects a node for copy/cut/delete exactly as
  // before, it just isn't a group candidate.
  //
  // groupCandidateIdsRef mirrors the state so onNodesChangeHandler can read
  // the just-computed value synchronously (setState is async) when sending
  // it to the backend, without needing the state itself in its deps.
  const [groupCandidateIds, setGroupCandidateIdsState] = useState<
    Set<string>
  >(() => new Set());
  const groupCandidateIdsRef = useRef<Set<string>>(new Set());
  const setGroupCandidateIds = useCallback((next: Set<string>) => {
    groupCandidateIdsRef.current = next;
    setGroupCandidateIdsState(next);
  }, []);
  useEffect(() => { setGroupCandidateIdsRef.current = setGroupCandidateIds; }, [setGroupCandidateIds]);

  // Set by a capture-phase mousedown listener on the ReactFlow wrapper —
  // capture phase, and mousedown rather than click, because node selection
  // here actually fires on mousedown (via d3-drag's drag-start handler,
  // since selectNodesOnDrag defaults to true for draggable nodes) which
  // happens before any click event would. This guarantees the modifier key
  // state is known before React Flow updates selection, which is what
  // onNodesChangeHandler reacts to.
  const modClickRef = useRef(false);
  // True between a drag-select box starting and ending (onSelectionStart /
  // onSelectionEnd below) — treated the same as a Ctrl/Cmd click: nodes
  // caught by the box are also group candidates, per the "either box-select
  // or Ctrl+click" requirement.
  const isBoxSelectingRef = useRef(false);

  // ── Refs ───────────────────────────────────────────────────────────
  const containerRef = useRef<HTMLDivElement>(null);
  const keyboardRef = useRef<HTMLDivElement>(null);
  const selectedNodesRef = useRef<Node[]>([]);
  const clipboardRef = useRef<
    { id: string; x: number; y: number }[]
  >([]);
  const mountedRef = useRef(true);
  const sendCommandRef = useRef<(cmd: string, payload?: string) => void>(
    () => {},
  );
  const autoRegenTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const setNodesRef = useRef<React.Dispatch<React.SetStateAction<Node[]>>>(() => {});
  const setEdgesRef = useRef<React.Dispatch<React.SetStateAction<Edge[]>>>(() => {});
  const setGroupCandidateIdsRef = useRef<(next: Set<string>) => void>(() => {});
  const treeClipboardRef = useRef<string | null>(null);
  const hoveredTreeWorkflowRef = useRef<string | null>(null);
  const hoveredTreeDirRef = useRef<string | null>(null);
  // Last-known canvas position per node id, kept live from `nodes` below.
  // Undo/redo reads it to put a restored node back where it was instead of
  // running the usual ELK layout (which would also reset the viewport).
  const positionCacheRef = useRef<Map<string, { x: number; y: number }>>(
    new Map(),
  );
  // Bumped on every undo/redo pan+focus request; a stale request (its
  // setCenter animation still resolving when a newer one starts) checks
  // this before touching focus, so it can't win a race and yank focus back
  // to an input the user has already moved on from.
  const focusRequestIdRef = useRef(0);

  // ── Jupyter keyboard manager ───────────────────────────────────────
  const jupyterKM = useJupyterKeyboardManager(dbg);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // ── Derived sizes ──────────────────────────────────────────────────
  const mainHeight = containerHeight - CHROME.tabBarHeight;
  // Ref lets getSidebarMax (defined before isPanelMaximized) see the
  // maximized state at drag time, so the max matches sidebarFullWidth
  // when the panel is maximized and the drag tracks correctly.
  const isPanelMaximizedRef = useRef(false);
  const getSidebarMax = useCallback(
    () => isPanelMaximizedRef.current
      ? containerWidth - CHROME.dragHandleSize - CHROME.toggleBtnWidth
      : Math.max(CHROME.sidebarWidthMin + 100, containerWidth - 100),
    [containerWidth],
  );
  const getPanelMax = useCallback(
    () =>
      Math.min(CHROME.panelHeightMax, mainHeight - CHROME.panelTabsHeight - 60),
    [mainHeight],
  );
  const [sidebarWidth, sidebarDragDown, setSidebarWidth] = useSidebarDrag(
    CHROME.sidebarWidthInit,
    CHROME.sidebarWidthMin,
    getSidebarMax,
  );
  const [panelHeight, panelDragDown, setPanelHeight] = usePanelDrag(
    CHROME.panelHeightInit,
    CHROME.panelHeightMin,
    getPanelMax,
  );
  const [isPanelMaximized, setIsPanelMaximized] = useState(false);
  isPanelMaximizedRef.current = isPanelMaximized;
  const prevPanelHeightRef = useRef(CHROME.panelHeightInit);
  const prevSidebarWidthRef = useRef(CHROME.sidebarWidthInit);
  const libraryPrevPanelHeightRef = useRef(CHROME.panelHeightInit);
  const panelFullHeight = mainHeight - CHROME.panelTabsHeight - CHROME.dragHandleSize - 40;
  const sidebarFullWidth = containerWidth - CHROME.dragHandleSize - CHROME.toggleBtnWidth;
  const togglePanelMaximize = useCallback(() => {
    if (isPanelMaximized) {
      setPanelHeight(prevPanelHeightRef.current);
      setSidebarWidth(prevSidebarWidthRef.current);
      setIsPanelMaximized(false);
    } else {
      prevPanelHeightRef.current = panelHeight;
      prevSidebarWidthRef.current = sidebarWidth;
      setPanelHeight(panelFullHeight);
      setSidebarWidth(sidebarFullWidth);
      setIsPanelMaximized(true);
    }
  }, [isPanelMaximized, panelHeight, sidebarWidth, panelFullHeight, sidebarFullWidth]);
  const treeHeight = Math.max(
    40,
    mainHeight - panelHeight - CHROME.panelTabsHeight - 5,
  );

  // ── Global CSS ─────────────────────────────────────────────────────
  useEffect(() => {
    const id = "pf-global-styles";
    if (!document.getElementById(id)) {
      const tag = document.createElement("style");
      tag.id = id;
      tag.textContent = GLOBAL_CSS;
      document.head.appendChild(tag);
    }
    return () => {
      document.getElementById(id)?.remove();
    };
  }, []);

  // ── Measure container ──────────────────────────────────────────────
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (height > 0) setContainerHeight(height);
        if (width > 0) setContainerWidth(width);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // When the notebook is resized while the panel is maximized, the canvas
  // (flex:1) is 0 px wide and cannot absorb the width change — so we must
  // keep sidebarWidth in sync with the new sidebarFullWidth manually.
  useEffect(() => {
    if (isPanelMaximizedRef.current) setSidebarWidth(sidebarFullWidth);
  }, [containerWidth]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── sendCommand ────────────────────────────────────────────────────
  // The commands go out one at a time: two set in the same tick would leave
  // only the last (see commandQueue.ts).
  const commandQueue = useMemo(
    () =>
      createCommandQueue((msg) => {
        model.set("commands", msg);
        model.save_changes();
      }, COMMAND_GAP_MS),
    [model],
  );

  const sendCommand = useCallback(
    // `logAs` replaces the payload in the Log panel — for a command that is not
    // wholly secret but carries one field that is, so the rest stays readable.
    (command: string, payload = "__global__", logAs?: string) => {
      // Route debug-only messages straight to the local log
      // without sending to the Python backend.
      if (command === "debugLog") {
        // Push directly to logData so it appears in the Log panel
        setLogData((prev) => [
          ...prev,
          {
            level: "info",
            message: payload,
            timestamp: new Date().toISOString(),
          } as LogEntry,
        ]);
        dbg.log("info", payload);
        return;
      }
      const msg = `${command}: ${payload} - ${Date.now()}`;
      dbg.log(
        "info",
        `→ ${command} | ${
          SECRET_CMDS.has(command) ? "***" : (logAs ?? payload).slice(0, 80)
        }`,
      );
      commandQueue.push(msg);
    },
    [commandQueue, dbg],
  );

  useEffect(() => {
    sendCommandRef.current = sendCommand;
  }, [sendCommand]);

  // ── AI settings ────────────────────────────────────────────────────
  // Ask once for the saved assistant settings, so the control bar opens on
  // what the user last chose rather than on the defaults.
  useEffect(() => {
    sendCommand(CMD.AI_GET_CONFIG, "");
  }, [sendCommand]);

  // ── updateData ─────────────────────────────────────────────────────
  const updateData = useCallback<UpdateDataFn>(
    (nodeLabel, handleIndex, newValue, handleLabel) => {
      sendCommand(
        CMD.CHANGE_NODE_VALUE,
        JSON.stringify({
          label: nodeLabel,
          handle: handleLabel ?? handleIndex,
          value: newValue,
        }),
      );
      setNodes((prev) =>
        prev.map((node) => {
          if (node.id !== nodeLabel) return node;
          const tv = [...(node.data.target_values as unknown[])];
          tv[handleIndex] = newValue;
          return { ...node, data: { ...node.data, target_values: tv } };
        }),
      );
    },
    [sendCommand],
  );

  // Mirror every node's position into positionCacheRef as it changes, so a
  // node id that disappears (deleted, cut, undone-away) still has a
  // last-known spot to come back to later.
  useEffect(() => {
    const cache = positionCacheRef.current;
    nodes.forEach((n) => {
      if (n.position) cache.set(n.id, n.position);
    });
  }, [nodes]);

  // ── applyGraphData ─────────────────────────────────────────────────
  const applyGraphData = useCallback(
    (
      rawNodes: Node[],
      rawEdges: Edge[],
      source?: string,
      focus?: { node?: string; port?: string } | null,
      snapshotPositions?: Record<string, { x: number; y: number }> | null,
    ) => {
      dbg.log(
        "info",
        `applyGraphData: ${rawNodes.length} nodes, ${rawEdges.length} edges` +
          (source ? ` (source=${source})` : ""),
      );

      // Every path below calls setNodes(...) directly rather than going
      // through onNodesChangeHandler, so none of them generate the 'select'
      // NodeChanges that function relies on to keep groupCandidateIds in
      // sync. Left stale, that shows the amber ring on nodes an undo/redo,
      // group, ungroup, layout refresh, or drop just replaced — and since
      // nothing is left in React Flow's own selection to change afterwards,
      // no subsequent plain click can trigger onNodesChangeHandler to clear
      // it either. A backend-driven graph replacement makes any prior
      // selection stale by definition, so clear it here unconditionally.
      setGroupCandidateIds(new Set());

      // Undo/redo restore a graph the user has already laid out. The
      // backend hands back the *exact* arrangement it had right before the
      // edit now being undone/redone (see _current_frontend_positions in
      // flow_widget.py) — using that, rather than each node's own
      // independently-remembered last position, is what keeps a node's
      // neighbours from drifting out of sync with it (deleting a node
      // re-lays-out whatever's left, so "last seen" positions for the
      // survivors and for the node undo just brought back can otherwise
      // belong to two different layouts). Skip ELK/fitView either way — the
      // whole point is not to reset the viewport on every Ctrl+Z/Ctrl+Y.
      if (source === "undo" || source === "redo") {
        const cache = positionCacheRef.current;
        const restored = normaliseNodes(rawNodes).map((n) => ({
          ...n,
          position:
            snapshotPositions?.[n.id] ??
            cache.get(n.id) ??
            n.position ?? { x: 100, y: 100 },
        }));
        if (!mountedRef.current) return;
        setNodes(restored);
        setEdges(normaliseEdges(rawEdges));
        model.set("nodes", JSON.stringify(restored));
        model.save_changes();

        // With many nodes on the canvas, the one an undo/redo just touched
        // can easily be off-screen or its change too small to notice (a
        // one-character value edit in a small input). Pan to it, and — for
        // a plain text/number field — put the cursor back in it so the
        // change is impossible to miss.
        //
        // focusRequestIdRef guards against a *stale* pan/focus landing late:
        // setCenter's own promise (it resolves once its pan animation
        // actually finishes, @xyflow/react v12) replaces a blind setTimeout
        // guess, but a second Ctrl+Z fired before the first one's animation
        // settles would otherwise still let the first request's focus() win
        // the race and yank focus back into an input the user has already
        // moved away from — which is exactly the "goes back to the field"
        // bug this fixes.
        const target = focus?.node
          ? restored.find((n) => n.id === focus.node)
          : undefined;
        if (target?.position) {
          const requestId = ++focusRequestIdRef.current;
          const w = (target.width as number) ?? 280;
          const h = (target.height as number) ?? 100;
          const cx = target.position.x + w / 2;
          const cy = target.position.y + h / 2;
          const port = focus?.port;
          const nodeId = target.id;
          setCenter(cx, cy, { zoom: getZoom(), duration: 400 }).then(() => {
            if (
              !mountedRef.current ||
              !port ||
              focusRequestIdRef.current !== requestId
            )
              return;
            requestAnimationFrame(() => {
              if (
                !mountedRef.current ||
                focusRequestIdRef.current !== requestId
              )
                return;
              const el = containerRef.current?.querySelector(
                `[data-node-port="${nodeId}::${port}"]`,
              ) as HTMLInputElement | null;
              el?.focus();
              el?.select();
            });
          });
        }
        return;
      }

      const droppedNodes: Node[] = [];
      const layoutNodes: Node[] = [];
      rawNodes.forEach((n) => {
        if ((n as any)._use_drop_position) droppedNodes.push(n);
        else layoutNodes.push(n);
      });

      const safeEdges = normaliseEdges(rawEdges);
      const safeDropped = normaliseNodes(droppedNodes).map((n) => ({
        ...n,
        position: n.position ?? { x: 100, y: 100 },
      }));

      if (layoutNodes.length === 0 && droppedNodes.length === 0) {
        if (!mountedRef.current) return;
        setNodes([]);
        setEdges([]);
        model.set("nodes", "[]");
        model.save_changes();
        return;
      }

      if (layoutNodes.length === 0) {
        if (!mountedRef.current) return;
        let finalNodes: Node[] = [];
        setNodes((prev) => {
          const ids = new Set(safeDropped.map((n) => n.id));
          finalNodes = [...prev.filter((n) => !ids.has(n.id)), ...safeDropped];
          return finalNodes;
        });
        setEdges(safeEdges);
        // Keep the backend's undo-position snapshot fresh (see
        // _current_frontend_positions in flow_widget.py) — every path that
        // moves a node syncs back here, not just user drags.
        model.set("nodes", JSON.stringify(finalNodes));
        model.save_changes();
        return;
      }

      const safeLayout = normaliseNodes(layoutNodes);
      dbg.log("info", `Calling ELK for ${safeLayout.length} node(s)…`);
      getLayoutedNodes(safeLayout, safeEdges, dbg)
        .then((layouted) => {
          if (!mountedRef.current) return;
          dbg.log("info", `ELK done: ${layouted.length} nodes`);
          const finalNodes = [...layouted, ...safeDropped];
          setNodes(finalNodes);
          setEdges(safeEdges);
          model.set("nodes", JSON.stringify(finalNodes));
          model.save_changes();
          setTimeout(() => fitView({ padding: 0.1 }), 100);
        })
        .catch((err: unknown) => {
          const msg = err instanceof Error ? err.message : String(err);
          const stack = err instanceof Error ? (err.stack ?? "") : "";
          dbg.log("error", `ELK failed: ${msg}`);
          dbg.log(
            "error",
            `ELK stack: ${stack.split("\n").slice(0, 5).join(" | ")}`,
          );
          dbg.show();
          if (!mountedRef.current) return;
          const finalNodes = [...safeLayout, ...safeDropped];
          setNodes(finalNodes);
          setEdges(safeEdges);
          model.set("nodes", JSON.stringify(finalNodes));
          model.save_changes();
          setTimeout(() => fitView({ padding: 0.1 }), 100);
        });
    },
    [model, dbg, fitView, setCenter, getZoom, setGroupCandidateIds],
  );

  // ── Model listeners ────────────────────────────────────────────────
  useEffect(() => {
    const onMyData = () => {
      try {
        const raw = model.get("mydata");
        if (!raw || raw === "{}" || raw === "") return;
        let data: {
          nodes: Node[];
          edges: Edge[];
          date: string;
          source?: string;
          focus?: { node?: string; port?: string } | null;
          positions?: Record<string, { x: number; y: number }> | null;
        };
        try {
          data = JSON.parse(raw);
        } catch {
          return;
        }
        dbg.log(
          "info",
          `mydata OK: ${data.nodes?.length ?? 0} nodes, ${data.edges?.length ?? 0} edges`,
        );
        applyGraphData(
          data.nodes ?? [],
          data.edges ?? [],
          data.source,
          data.focus,
          data.positions,
        );
        if (selectedFlowTabRef.current === "source") {
          if (autoRegenTimerRef.current) clearTimeout(autoRegenTimerRef.current);
          autoRegenTimerRef.current = setTimeout(() => {
            sendCommandRef.current(CMD.CONVERT_TO_CODE);
          }, 300);
        }
      } catch (e) {
        dbg.log("error", `onMyData: ${e}`);
      }
    };
    const onTreeData = () => {
      try {
        const raw = model.get("tree_data");
        if (!raw || raw === "[]" || raw === "") return;
        const p = JSON.parse(raw);
        if (Array.isArray(p)) setTreeData(p as TreeNode[]);
      } catch (e) {
        dbg.log("error", `onTreeData: ${e}`);
      }
    };
    const onTreeDataFull = () => {
      try {
        const raw = model.get("tree_data_full");
        if (!raw || raw === "[]" || raw === "") return;
        const p = JSON.parse(raw);
        if (Array.isArray(p)) setTreeDataFull(p as TreeNode[]);
      } catch (e) {
        dbg.log("error", `onTreeDataFull: ${e}`);
      }
    };
    const onOutputData = () => {
      try {
        setOutputData(model.get("output_data") || "");
      } catch (e) {
        dbg.log("error", `onOutputData: ${e}`);
      }
    };
    const onOutputMime = () => {
      try {
        const raw = model.get("output_mime");
        if (!raw || raw === "{}" || raw === "") return;
        // An empty bundle means "this tab has nothing to show" and has to
        // empty the panel.  Ignoring it, as this used to, left whichever tab
        // was in front last showing its result under a different workflow's
        // canvas — now that every tab carries its own output, that is wrong
        // on every switch to a tab that has not run anything.
        if (raw === "[]") {
          setOutputMime("[]");
          setOutputData("");
          return;
        }
        const p = JSON.parse(raw);
        if (Array.isArray(p) && p.length > 0) {
          setOutputMime(raw);
          setAppState((prev) => ({ ...prev, selectedPanel: "flow" }));
          const meta = (p[0]?.metadata ?? {}) as Record<string, unknown>;
          if (meta.editor_mode === "view") {
            setSelectedFlowTab("source");
          } else if (meta.content_type === "description") {
            setSelectedFlowTab("description");
          } else if (meta.content_type !== "description_edit") {
            setSelectedFlowTab("output");
          }
        }
      } catch (e) {
        dbg.log("error", `onOutputMime: ${e}`);
      }
    };
    const onLogData = () => {
      try {
        const raw = model.get("log_data");
        if (!raw || raw === "") return;
        const p = JSON.parse(raw);
        if (!Array.isArray(p)) return;
        const newErrorCount = (p as LogEntry[]).filter(e => e.level === "error").length;
        if (suppressLogJumpRef.current) {
          suppressLogJumpRef.current = false;
        } else if (newErrorCount > prevErrorCountRef.current) {
          setAppState(prev => ({ ...prev, selectedPanel: "flow" }));
          setSelectedFlowTab("log");
          setLogFilterLevel("error");
        }
        prevErrorCountRef.current = newErrorCount;
        setLogData(p as LogEntry[]);
      } catch {
        /* ignore */
      }
    };
    const onAIData = () => {
      try {
        const raw = model.get("ai_data");
        if (!raw || raw === "") return;
        const p = JSON.parse(raw);
        if (Array.isArray(p)) setAIData(p as ChatMessage[]);
      } catch (e) {
        dbg.log("error", `onAIData: ${e}`);
      }
    };
    const onAIState = () => {
      try {
        const raw = model.get("ai_state");
        if (!raw || raw === "") return;
        setAIState(JSON.parse(raw) as AIState);
      } catch (e) {
        dbg.log("error", `onAIState: ${e}`);
      }
    };
    const onRunState = () => {
      try {
        const raw = model.get("run_state");
        const s = raw
          ? (JSON.parse(raw) as Partial<RunState> & {
              interaction?: InteractionRequest | null;
            })
          : {};
        setRunState({
          running: !!s.running,
          node: s.node ?? null,
          executing: s.executing ?? null,
          stopping: !!s.stopping,
        });
        setInteraction(s.interaction ?? null);
      } catch (e) {
        dbg.log("error", `onRunState: ${e}`);
      }
    };
    const onAppState = () => {
      try {
        const raw = model.get("app_state");
        if (!raw || raw === "{}" || raw === "") return;
        dbg.log("info", `[onAppState] received: ${raw.slice(0, 120)}`);
        const incoming = JSON.parse(raw) as {
          tabs?: WorkflowTab[];
          activeTabIndex?: number;
          storage?: StorageState;
          roots?: WorkflowRoot[];
          saveRoot?: string;
        };
        setAppState((prev) => {
          const next = {
            ...prev,
            ...(Array.isArray(incoming.tabs) ? { tabs: incoming.tabs } : {}),
            ...(typeof incoming.activeTabIndex === "number"
              ? { activeTabIndex: incoming.activeTabIndex }
              : {}),
            ...(incoming.storage ? { storage: incoming.storage } : {}),
            ...(Array.isArray(incoming.roots) ? { roots: incoming.roots } : {}),
            ...(typeof incoming.saveRoot === "string"
              ? { saveRoot: incoming.saveRoot }
              : {}),
          };
          const prevLabel = prev.tabs[prev.activeTabIndex]?.label ?? "(none)";
          const nextLabel = next.tabs[next.activeTabIndex]?.label ?? "(none)";
          if (prevLabel !== nextLabel)
            dbg.log(
              "info",
              `[onAppState] active tab label: "${prevLabel}" → "${nextLabel}"`,
            );
          return next;
        });
      } catch (e) {
        dbg.log("error", `onAppState: ${e}`);
      }
    };
    const onSettingsData = () => {
      try {
        const raw = model.get("settings_data");
        if (!raw || raw === "{}" || raw === "") return;
        const d = JSON.parse(raw);
        setCurrentSettings({
          debug: d.debug ?? false,
          force_module_reload: d.force_module_reload ?? false,
          workflow_path: d.workflow_path ?? "",
          extra_workflow_paths: d.extra_workflow_paths ?? [],
          database: d.database ?? null,
          recording_enabled: d.recording_enabled ?? true,
          discovery: { ...EMPTY_DISCOVERY, ...(d.discovery ?? {}) },
        });
        // Ride along with the settings but are not settings themselves — kept
        // out of `currentSettings` so they can never be sent back on Save.
        setDbPasswordStatus(d.database_password ?? null);
        if (d.db_defaults) setDbDefaults(d.db_defaults);
      } catch (e) {
        dbg.log("error", `onSettingsData: ${e}`);
      }
    };
    const onBrowseData = () => {
      try {
        const raw = model.get("browse_data");
        if (!raw || raw === "{}" || raw === "") return;
        setBrowseResult(JSON.parse(raw) as BrowseResult);
      } catch (e) {
        dbg.log("error", `onBrowseData: ${e}`);
      }
    };
    const onSettingsStatus = () => {
      try {
        const raw = model.get("settings_status");
        if (!raw || raw === "{}" || raw === "") return;
        setSettingsStatus(JSON.parse(raw) as SettingsStatus);
      } catch (e) {
        dbg.log("error", `onSettingsStatus: ${e}`);
      }
    };
    const onDbData = () => {
      try {
        const raw = model.get("db_data");
        if (!raw || raw === "{}" || raw === "") return;
        const d = JSON.parse(raw) as DbData;
        setDbData(d);
        // The backend refreshes the table as the last step of every command,
        // so a new table is the signal that any pending recovery has finished.
        setRecoveringIds((prev) => (prev.size ? new Set() : prev));
      } catch (e) {
        dbg.log("error", `onDbData: ${e}`);
      }
    };

    // Per-node run status.  Merged straight into `nodes` — deliberately *not*
    // through applyGraphData, which would re-run the ELK layout and fitView and
    // make the canvas jump on every progress tick.  Nodes whose status is
    // unchanged keep their identity, so the memo-wrapped CustomNode skips them.
    const onNodeStatus = () => {
      try {
        const map = JSON.parse(model.get("node_status") || "{}") as Record<
          string,
          string
        >;
        setNodes((prev) =>
          prev.map((n) => {
            if (n.type !== "customNode") return n; // boundary port proxies
            const s = map[n.id] ?? "NotRun";
            return n.data?.status === s
              ? n
              : {
                  ...n,
                  // nodeStatusStyle() always returns every key it owns, so
                  // spreading it here clears the previous ring rather than
                  // layering a new one on top of it.
                  style: { ...n.style, ...nodeStatusStyle(s) },
                  data: { ...n.data, status: s },
                };
          }),
        );
      } catch (e) {
        dbg.log("error", `onNodeStatus: ${e}`);
      }
    };

    model.on("change:mydata", onMyData);
    model.on("change:node_status", onNodeStatus);
    model.on("change:tree_data", onTreeData);
    model.on("change:tree_data_full", onTreeDataFull);
    model.on("change:output_data", onOutputData);
    model.on("change:output_mime", onOutputMime);
    model.on("change:log_data", onLogData);
    model.on("change:ai_data", onAIData);
    model.on("change:ai_state", onAIState);
    model.on("change:run_state", onRunState);
    model.on("change:app_state", onAppState);
    model.on("change:settings_data", onSettingsData);
    model.on("change:browse_data", onBrowseData);
    model.on("change:settings_status", onSettingsStatus);
    model.on("change:db_data", onDbData);

    onMyData();
    onNodeStatus();
    onTreeData();
    onTreeDataFull();
    onOutputData();
    onOutputMime();
    onLogData();
    onAIData();
    onAIState();
    onRunState();
    onAppState();
    onSettingsData();

    return () => {
      model.off("change:mydata", onMyData);
      model.off("change:node_status", onNodeStatus);
      model.off("change:tree_data", onTreeData);
      model.off("change:tree_data_full", onTreeDataFull);
      model.off("change:output_data", onOutputData);
      model.off("change:output_mime", onOutputMime);
      model.off("change:log_data", onLogData);
      model.off("change:ai_data", onAIData);
      model.off("change:ai_state", onAIState);
      model.off("change:run_state", onRunState);
      model.off("change:app_state", onAppState);
      model.off("change:settings_data", onSettingsData);
      model.off("change:browse_data", onBrowseData);
      model.off("change:settings_status", onSettingsStatus);
      model.off("change:db_data", onDbData);
    };
  }, [model, applyGraphData, dbg]);

  // ── Suppress nglview null-comm errors ─────────────────────────────
  useEffect(() => {
    const handler = (e: PromiseRejectionEvent) => {
      const msg =
        e.reason instanceof Error ? e.reason.message : String(e.reason ?? "");
      if (
        msg.includes("Cannot read properties of null") &&
        msg.includes("replace")
      ) {
        e.preventDefault();
        dbg.log("warn", "Suppressed nglview null-comm error");
      }
    };
    window.addEventListener("unhandledrejection", handler);
    return () => window.removeEventListener("unhandledrejection", handler);
  }, [dbg]);


  // ── ReactFlow handlers ─────────────────────────────────────────────
  const onNodesChangeHandler: OnNodesChange = useCallback(
    (changes) => {
      // computeGroupCandidateUpdate (utils.ts) owns the actual candidacy
      // rules and is unit-tested there directly; this just wires it to the
      // click state (modClickRef/isBoxSelectingRef) and the current set.
      const hasSelectChange = changes.some((c) => c.type === "select");
      let reselectIds = new Set<string>();
      let nextCandidateIds: Set<string> | null = null;
      if (hasSelectChange) {
        const selectionChanges: SelectionDelta[] = [];
        for (const c of changes) {
          if (c.type === "select") {
            selectionChanges.push({ id: c.id, selected: c.selected });
          }
        }
        const result = computeGroupCandidateUpdate(
          selectionChanges,
          groupCandidateIdsRef.current,
          modClickRef.current || isBoxSelectingRef.current,
        );
        reselectIds = result.reselectIds;
        nextCandidateIds = result.candidateIds;
      }

      let updated: Node[] = [];
      setNodes((nds) => {
        updated = applyNodeChanges(changes, nds);
        if (reselectIds.size) {
          updated = updated.map((n) =>
            reselectIds.has(n.id) ? { ...n, selected: true } : n,
          );
        }
        selectedNodesRef.current = updated.filter((n) => n.selected);
        return updated;
      });

      if (nextCandidateIds) {
        setGroupCandidateIds(nextCandidateIds);
      }

      // What "Group selected nodes" acts on server-side — see the
      // "selected_nodes" command handler in flow_widget.py — so this must
      // be the group-candidate set, not every React-Flow-selected node.
      sendCommand(
        CMD.SELECTED_NODES,
        Array.from(groupCandidateIdsRef.current).join(","),
      );
      model.set("nodes", JSON.stringify(updated));
      model.save_changes();
    },
    [model, sendCommand, setGroupCandidateIds],
  );

  const onEdgesChangeHandler: OnEdgesChange = useCallback(
    (changes) => {
      let updated: Edge[] = [];
      setEdges((eds) => {
        updated = applyEdgeChanges(changes, eds);
        return updated;
      });
      model.set("edges", JSON.stringify(updated));
      model.save_changes();
    },
    [model],
  );

  const onConnectHandler: OnConnect = useCallback(
    (params) => {
      let newEdges: Edge[] = [];
      setEdges((eds) => {
        newEdges = addEdge(params, eds);
        return newEdges;
      });
      model.set("edges", JSON.stringify(newEdges));
      model.save_changes();
      sendCommand(
        CMD.ADD_EDGE,
        `${params.source}/${params.sourceHandle} > ` +
          `${params.target}/${params.targetHandle}`,
      );
    },
    [model, sendCommand],
  );

  const onEdgesDelete = useCallback(
    (deleted: Edge[]) => {
      // One command for the whole batch, not one per edge.  ipywidgets allows
      // a single widget sync message in flight and merges the rest into a
      // buffer keyed by attribute name, so a burst of writes to `commands` in
      // one tick collapses: the first goes out, the last overwrites the
      // buffer, and every edge in between is silently never deleted.
      // Deleting one node hits this immediately — React Flow reports all of
      // that node's edges here at once.
      if (!deleted.length) return;
      sendCommand(
        CMD.DELETE_EDGE,
        JSON.stringify(
          deleted.map(
            (e) =>
              `${e.source}/${e.sourceHandle} > ${e.target}/${e.targetHandle}`,
          ),
        ),
      );
    },
    [sendCommand],
  );

  // ── Canvas keyboard handler ────────────────────────────────────────
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest(".monaco-editor")) return;
      if (t.closest(".pf-sidebar")) return;
      if (
        t.tagName === "INPUT" ||
        t.tagName === "TEXTAREA" ||
        t.isContentEditable
      )
        return;
      const mod = e.ctrlKey || e.metaKey;
      const key = e.key.toLowerCase();
      const isCopy = mod && key === "c";
      const isCut = mod && key === "x";
      const isPaste = mod && key === "v";
      const isDelete = e.key === "Delete" || e.key === "Backspace";

      // Undo/redo are handled by a separate window-level, capture-phase
      // listener below — see the "Undo/redo" effect — because the host
      // (JupyterLab/VS Code notebooks) binds Ctrl+Z/Ctrl+Y itself at the
      // document level for its own cell-undo, and would otherwise consume
      // the keystroke before it ever bubbles up to this element.

      // Copy/Cut both snapshot the current selection to the clipboard, and
      // tell the backend to snapshot each node's *current* values right
      // now rather than re-reading them at paste time — otherwise pasting
      // after editing the original (or a not-yet-committed in-progress
      // edit) would silently clone the wrong value instead of what was
      // actually copied.
      if (isCopy || isCut) {
        const sel = selectedNodesRef.current.filter(
          (n) => !n.id.includes("::"),
        );
        if (!sel.length) return;
        e.preventDefault();
        clipboardRef.current = sel.map((n) => ({
          id: n.id,
          x: n.position?.x ?? 0,
          y: n.position?.y ?? 0,
        }));

        if (isCut) {
          sendCommand(
            CMD.CUT_NODES,
            JSON.stringify({ nodes: clipboardRef.current }),
          );
          setNodes((nds) => nds.filter((n) => !sel.some((s) => s.id === n.id)));
          setEdges((eds) =>
            eds.filter(
              (ed) => !sel.some((s) => s.id === ed.source || s.id === ed.target),
            ),
          );
          selectedNodesRef.current = [];
          setGroupCandidateIds(new Set());
          keyboardRef.current?.focus();
        } else {
          sendCommand(
            CMD.COPY_NODES,
            JSON.stringify({ nodes: clipboardRef.current }),
          );
        }
        return;
      }

      if (isPaste) {
        if (!clipboardRef.current.length) return;
        e.preventDefault();
        sendCommand(
          CMD.PASTE_NODES,
          JSON.stringify({ nodes: clipboardRef.current }),
        );
        return;
      }

      if (!isDelete) return;
      const sel = selectedNodesRef.current;
      if (!sel.length) return;
      e.preventDefault();
      // One command for the whole selection — see onEdgesDelete for why a
      // loop here loses every node but the first and the last.
      sendCommand(CMD.DELETE_NODE, JSON.stringify(sel.map((n) => n.id)));
      setNodes((nds) => nds.filter((n) => !sel.some((s) => s.id === n.id)));
      setEdges((eds) =>
        eds.filter(
          (ed) => !sel.some((s) => s.id === ed.source || s.id === ed.target),
        ),
      );
      selectedNodesRef.current = [];
      setGroupCandidateIds(new Set());
      // Deleting the focused node's DOM element makes the browser drop
      // focus to <body>, outside this handler's element — Ctrl+V right
      // after a Cut would then go unheard. Reclaim focus explicitly.
      keyboardRef.current?.focus();
    },
    [sendCommand],
  );

  useEffect(() => {
    const el = keyboardRef.current;
    if (!el) return;
    el.addEventListener("keydown", handleKeyDown);
    return () => el.removeEventListener("keydown", handleKeyDown);
  }, [handleKeyDown]);

  // ── Undo/redo (window-level, capture phase) ─────────────────────────
  // Ctrl+Z/Ctrl+Shift+Z/Ctrl+Y are already bound by the notebook host
  // (JupyterLab's "notebook:undo/redo-cell-action", VS Code's own
  // undo/redo) on `document`. A listener on our own element — even in the
  // capture phase — would still lose that race, because during the
  // capture phase `window` fires strictly before `document`, which fires
  // strictly before every element below it, regardless of registration
  // order. Attaching here, in capture, is the only place that reliably
  // runs *before* the host's handler and lets us stopPropagation it away.
  useEffect(() => {
    const onWindowKeyDown = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      if (!mod) return;
      const key = e.key.toLowerCase();
      const isUndo = key === "z" && !e.shiftKey;
      const isRedo = key === "y" || (key === "z" && e.shiftKey);
      const isCopy = key === "c";
      const isCut  = key === "x";
      const isPaste = key === "v";
      if (!isUndo && !isRedo && !isCopy && !isCut && !isPaste) return;

      const root = containerRef.current;
      const target = e.target as HTMLElement | null;

      // ── Copy of a plain text selection (Output / Log / Description) ──
      // This has to run before the `root.contains(target)` check below:
      // dragging a selection across a non-focusable <div> never moves focus
      // there, so e.target is <body> or the canvas wrapper, not the panel.
      // The clipboard is written explicitly rather than left to the native
      // copy, because the host (JupyterLab / VS Code) may already have called
      // preventDefault on this keystroke by the time we see it.
      if ((isCopy || isCut) && root) {
        const textSel = window.getSelection();
        const anchor = textSel?.anchorNode ?? null;
        const anchorEl =
          anchor && (anchor.nodeType === 3 ? anchor.parentElement : (anchor as HTMLElement));
        if (
          textSel && !textSel.isCollapsed && anchorEl && root.contains(anchorEl) &&
          anchorEl.closest(".pf-sidebar") &&
          // Monaco and real form fields handle their own copy.
          !anchorEl.closest(".monaco-editor") &&
          !anchorEl.closest("input, textarea")
        ) {
          const text = textSel.toString();
          if (text) {
            e.preventDefault();
            e.stopPropagation();
            e.stopImmediatePropagation();
            navigator.clipboard.writeText(text).catch(() => {});
            return;
          }
        }
      }

      // Outside this widget entirely (another cell, another app) — leave
      // it alone so the host's own undo/redo still works there.
      if (!root || !target || !root.contains(target)) return;

      if (isUndo || isRedo) {
        if (shouldDeferToNativeUndo(target)) return;
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        sendCommandRef.current(isUndo ? CMD.UNDO : CMD.REDO, "");
        return;
      }

      // Defer to native for Monaco editor, text inputs, etc.
      if (shouldDeferToNativeUndo(target)) return;

      // Copy / Cut: canvas nodes take priority; fall back to tree workflow.
      if (isCopy || isCut) {
        const sel = selectedNodesRef.current.filter((n) => !n.id.includes("::"));
        if (sel.length > 0) {
          // ── Canvas node copy / cut ──
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          clipboardRef.current = sel.map((n) => ({
            id: n.id,
            x: (n as any).position?.x ?? 0,
            y: (n as any).position?.y ?? 0,
          }));
          treeClipboardRef.current = null;
          if (isCut) {
            sendCommandRef.current(CMD.CUT_NODES, JSON.stringify({ nodes: clipboardRef.current }));
            setNodesRef.current((nds) => nds.filter((n) => !sel.some((s) => s.id === n.id)));
            setEdgesRef.current((eds) =>
              eds.filter((ed) => !sel.some((s) => s.id === ed.source || s.id === ed.target)),
            );
            selectedNodesRef.current = [];
            setGroupCandidateIdsRef.current(new Set());
            keyboardRef.current?.focus();
          } else {
            sendCommandRef.current(CMD.COPY_NODES, JSON.stringify({ nodes: clipboardRef.current }));
          }
        } else if (isCopy && hoveredTreeWorkflowRef.current) {
          // ── Tree workflow copy (hover-based) ──
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          treeClipboardRef.current = hoveredTreeWorkflowRef.current;
          clipboardRef.current = [];
          sendCommandRef.current("treeClipboardCopy", hoveredTreeWorkflowRef.current);
        }
        return;
      }

      // Paste: prefer tree clipboard over canvas clipboard.
      if (isPaste) {
        if (treeClipboardRef.current) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          sendCommandRef.current(
            "duplicateWorkflowFile",
            JSON.stringify({ path: treeClipboardRef.current, target_dir: hoveredTreeDirRef.current ?? null }),
          );
        } else if (clipboardRef.current.length > 0) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          sendCommandRef.current(CMD.PASTE_NODES, JSON.stringify({ nodes: clipboardRef.current }));
        }
      }
    };
    window.addEventListener("keydown", onWindowKeyDown, { capture: true });
    return () =>
      window.removeEventListener("keydown", onWindowKeyDown, {
        capture: true,
      } as any);
  }, []);

  // ── Canvas drag handlers ───────────────────────────────────────────
  const handleCanvasDragOver = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      if (
        e.dataTransfer.types.includes("application/pyironflow-node") ||
        e.dataTransfer.types.includes("application/pyironflow-workflow")
      ) {
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
        setIsDragOver(true);
      }
    },
    [],
  );
  const handleCanvasDragEnter = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      if (
        e.dataTransfer.types.includes("application/pyironflow-node") ||
        e.dataTransfer.types.includes("application/pyironflow-workflow")
      ) {
        e.preventDefault();
        setIsDragOver(true);
      }
    },
    [],
  );
  const handleCanvasDragLeave = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      if (
        e.clientX <= rect.left ||
        e.clientX >= rect.right ||
        e.clientY <= rect.top ||
        e.clientY >= rect.bottom
      )
        setIsDragOver(false);
    },
    [],
  );
  const handleNodeDrop = useCallback(
    (importPath: string, name: string, x: number, y: number) => {
      sendCommand(CMD.DROP_NODE, JSON.stringify({ import_path: importPath, name, x, y }));
    },
    [sendCommand],
  );

  // A node of a server that is not installed, waiting for the user's choice
  // in RemoteNodeDialog; where it was dropped, if it was.
  const [remoteNodeAsked, setRemoteNodeAsked] = useState<
    { node: RemoteNode; x?: number; y?: number } | null
  >(null);
  const handleRemoteNodeDrop = useCallback(
    (node: RemoteNode, x: number, y: number) => setRemoteNodeAsked({ node, x, y }),
    [],
  );
  const handleUseLocally = useCallback(() => {
    if (!remoteNodeAsked) return;
    const { node, x, y } = remoteNodeAsked;
    sendCommand(CMD.USE_NODE_LOCALLY, localUsePayload(node, x, y));
    setRemoteNodeAsked(null);
  }, [remoteNodeAsked, sendCommand]);

  const handleWorkflowDrop = useCallback(
    (path: string) => { sendCommand("loadWorkflowFile:", path); },
    [sendCommand],
  );

  // ── Tree / tab / panel handlers ────────────────────────────────────
  const handleTreeNodeClick = useCallback(
    (node: TreeNode) => {
      if (node.type === "function") {
        const remote = remoteNodeOf(node);
        if (remote) setRemoteNodeAsked({ node: remote });
        else if (node.importPath)
          sendCommand("add_node", `${node.importPath}:${node.name}`);
      } else if (node.type === "file") {
        if (node.path.endsWith(".json") || node.fileType === "workflow") {
          sendCommand("loadWorkflowFile:", node.path);
        } else if (node.path.endsWith(".py"))
          sendCommand("get_module_functions", node.path);
      }
    },
    [sendCommand],
  );

  const handleRefreshTree = useCallback(
    () => sendCommand("refreshTree", ""),
    [sendCommand],
  );
  const handleAddTab = useCallback(() => {
    suppressLogJumpRef.current = true;
    sendCommand(CMD.ADD_TAB, "");
  }, [sendCommand]);

  const handleSwitchTab = useCallback(
    (tab: WorkflowTab) => {
      setAppState((prev) => ({
        ...prev,
        activeTabIndex: prev.tabs.findIndex((t) => t.id === tab.id),
      }));
      // The log that arrives next belongs to the tab being opened, not to this
      // one — see suppressLogJumpRef.
      suppressLogJumpRef.current = true;
      sendCommand(CMD.SWITCH_TAB, tab.id);
    },
    [sendCommand],
  );
  const handleRemoveTab = useCallback(
    (e: React.MouseEvent, tab: WorkflowTab) => {
      e.stopPropagation();
      // TabStrip has already asked, if the tab had a run that closing throws
      // away; by the time this fires the decision is made.
      suppressLogJumpRef.current = true;
      sendCommand(CMD.REMOVE_TAB, tab.id);
    },
    [sendCommand],
  );

  const handleClearOutput = useCallback(() => {
    setOutputData("");
    setOutputMime("[]");
    sendCommand(CMD.CLEAR_OUTPUT);
  }, [sendCommand]);
  const handleClearLog = useCallback(() => {
    setLogData([]);
    prevErrorCountRef.current = 0;
    setLogFilterLevel("all");
    sendCommand(CMD.CLEAR_LOG);
  }, [sendCommand]);
  const handleClearAI = useCallback(() => {
    setAIData([]);
    sendCommand(CMD.CLEAR_AI);
  }, [sendCommand]);
  const handleSendAIMessage = useCallback(
    (message: string, config?: AIConfig) => {
      // Shown at once so the prompt does not sit in limbo while the kernel
      // starts the run; Python re-sends the whole history a moment later.
      setAIData((prev) => [
        ...prev,
        {
          id: Date.now().toString(),
          role: "user",
          content: message,
          timestamp: new Date().toISOString(),
        } as ChatMessage,
      ]);
      setAIState((prev) => ({ ...prev, running: true }));
      sendCommand(
        CMD.AI_REQUEST,
        JSON.stringify({ ...(config ?? {}), prompt: message }),
      );
    },
    [sendCommand],
  );
  const handleStopAI = useCallback(() => {
    sendCommand(CMD.AI_STOP, "");
  }, [sendCommand]);
  const handleConfirmAI = useCallback(
    (pendingId: string, approve: boolean) => {
      sendCommand(CMD.AI_CONFIRM, JSON.stringify({ id: pendingId, approve }));
    },
    [sendCommand],
  );
  // Roll back to a workflow further up the transcript.  The chat keeps every
  // version the assistant produced, so a bad last run is undone by picking the
  // one before it rather than by asking the model to try again.
  const handleApplyAICode = useCallback(
    (code: string) => {
      sendCommand(CMD.AI_APPLY_CODE, JSON.stringify({ code }));
    },
    [sendCommand],
  );
  const handleAIConfigChange = useCallback(
    (config: AIConfig) => {
      sendCommand(CMD.AI_SET_CONFIG, JSON.stringify(config));
    },
    [sendCommand],
  );
  // Ask the engines again which models they offer: a list can change with
  // the settings, such as the OpenAI-compatible endpoint.
  const handleRefreshModels = useCallback(() => {
    sendCommand(CMD.AI_LIST_MODELS, "{}");
  }, [sendCommand]);
  const handleSaveConversation = useCallback(
    (name: string) => {
      sendCommand(CMD.AI_SAVE_CONVERSATION, JSON.stringify({ name }));
    },
    [sendCommand],
  );
  const handleLoadConversation = useCallback(
    (name: string) => {
      sendCommand(CMD.AI_LOAD_CONVERSATION, JSON.stringify({ name }));
    },
    [sendCommand],
  );
  const handleDeleteConversation = useCallback(
    (name: string) => {
      sendCommand(CMD.AI_DELETE_CONVERSATION, JSON.stringify({ name }));
    },
    [sendCommand],
  );
  // Clearing out every session that produced nothing: one command, so the
  // history is re-read once rather than flickering through each removal.
  const handleDeleteConversations = useCallback(
    (names: string[]) => {
      sendCommand(CMD.AI_DELETE_CONVERSATION, JSON.stringify({ names }));
    },
    [sendCommand],
  );
  // A workflow out of a past session lands on its own tab, so whatever is on
  // the canvas now survives the comparison.
  const handleOpenHistoryWorkflow = useCallback(
    (name: string, version: number) => {
      sendCommand(CMD.AI_OPEN_WORKFLOW, JSON.stringify({ name, version }));
    },
    [sendCommand],
  );
  const handleRefreshHistory = useCallback(() => {
    sendCommand(CMD.AI_HISTORY, "");
  }, [sendCommand]);
  // Python saves the chat before emptying it, so this loses nothing; clearing
  // the panel here only spares the user the round trip.
  const handleNewConversation = useCallback(() => {
    setAIData([]);
    sendCommand(CMD.AI_NEW_CONVERSATION, "");
  }, [sendCommand]);
  const handleSaveSettings = useCallback(
    (settings: ControlSettings, dbPassword?: string) => {
      // One command, even when a password comes along: two writes to
      // `commands` in the same tick are merged by the ipywidgets sync throttle
      // and the first is lost whenever a message is already in flight.  Python
      // takes the password out of the envelope and never writes it into the
      // settings section of the config file.
      const payload = dbPassword
        ? JSON.stringify({ settings, db_password: dbPassword })
        : JSON.stringify(settings);
      sendCommand(
        CMD.UPDATE_SETTINGS,
        payload,
        dbPassword ? JSON.stringify(settings) : undefined,
      );
      // Optimistic, so the form stops reading as dirty immediately; Python
      // re-pushes the settings it actually adopted right after.
      setCurrentSettings(settings);
    },
    [sendCommand],
  );

  const handleRegenerateCode = useCallback(
    () => sendCommand(CMD.CONVERT_TO_CODE),
    [sendCommand],
  );

  const toolbar = useMemo(
    () => ({
      refresh: () => sendCommand(CMD.REFRESH_GRAPH_VIEW),
      save: () => sendCommand(CMD.SAVE_FLOW),
      restore: () => sendCommand(CMD.RESTORE_FLOW),
      clear: () => sendCommand(CMD.CLEAR_FLOW),
      group: () => sendCommand(CMD.GROUP_NODES),
      // Per graph, so Python owns the state and answers on app_state.  Writing
      // the whole settings object back (as this used to) both saved the config
      // file on every click and forced every other tab to match.
      toggleRecording: () => sendCommand(CMD.TOGGLE_RECORDING),
      setSaveRoot: (path: string) =>
        sendCommand(CMD.SET_SAVE_ROOT, JSON.stringify({ path })),
    }),
    [sendCommand],
  );

  const saveRootLabel = useMemo(() => {
    const current = appState.saveRoot ?? "";
    const match = (appState.roots ?? []).find((r) => r.path === current);
    if (match) return match.name;
    // A subdirectory reached through Browse… is not one of the roots, so show
    // its own folder name rather than the root it merely happens to sit under.
    return current.split("/").filter(Boolean).pop() ?? "Workflows";
  }, [appState.roots, appState.saveRoot]);

  // Where a tab-bar menu should be anchored: the button's x-offset inside the
  // outer container.  Both rects come from the same layout pass, so their
  // difference is valid however Jupyter has re-parented the widget.
  const menuAnchorLeft = useCallback(
    (btnRef: React.RefObject<HTMLButtonElement | null>) => {
      const btn = btnRef.current?.getBoundingClientRect();
      const box = containerRef.current?.getBoundingClientRect();
      return btn && box ? btn.left - box.left : 0;
    },
    [],
  );

  const toggleRootMenu = useCallback(() => {
    if (rootMenuOpen) {
      setRootMenuOpen(false);
      return;
    }
    setRootMenuLeft(menuAnchorLeft(rootButtonRef));
    setTabMenuOpen(false);
    setRootMenuOpen(true);
  }, [rootMenuOpen, menuAnchorLeft]);

  const toggleTabMenu = useCallback(() => {
    if (tabMenuOpen) {
      setTabMenuOpen(false);
      return;
    }
    setTabMenuLeft(menuAnchorLeft(tabMenuButtonRef));
    setRootMenuOpen(false);
    setTabMenuOpen(true);
  }, [tabMenuOpen, menuAnchorLeft]);

  const handlePickTab = useCallback(
    (tab: WorkflowTab) => {
      handleSwitchTab(tab);
      setTabMenuOpen(false);
    },
    [handleSwitchTab],
  );

  const handlePickSaveRoot = useCallback(
    (path: string) => {
      toolbar.setSaveRoot(path);
      setRootMenuOpen(false);
    },
    [toolbar],
  );

  // With no database attached there is nothing to toggle, so the button does
  // the one useful thing instead: take the user to where a database is set up.
  const openDatabaseSettings = useCallback(() => {
    setAppState((prev) => ({ ...prev, selectedPanel: "flow" }));
    setSelectedFlowTab("settings");
  }, []);

  // Three states — see storageIndicator() in utils.ts for why "recording on"
  // and "results are actually stored" are two facts and not one.
  const storage = useMemo(
    () => storageIndicator(appState),
    [appState.storage, appState.tabs, appState.activeTabIndex],
  );
  const storageColor =
    storage.text === "ON" ? COLOR.success : TEXT.secondary;

  // Merges the amber group-candidate ring onto exactly those nodes, the
  // same inline-style mechanism nodeStatusStyle() uses for the run-status
  // ring (see groupCandidateStyle() in theme.ts for why: inline style can't
  // be blocked by a stale <style id="pf-global-styles"> tag left behind by
  // an earlier widget render in the same browser tab, the way a stylesheet
  // class rule can). Also passes candidacy down via `data` (rather than
  // context) so CustomNode's NodeToolbar can hide the Run/Source/Ports
  // buttons for a group-candidate node — up there they'd read as "you can
  // act on this node right now", which isn't true while it's queued for
  // grouping. Kept out of `nodes` itself, in a derived layer used only for
  // rendering, so this purely presentational state never gets persisted —
  // nodes is what onNodesChange hands to the backend via
  // model.set("nodes", ...).
  const styledNodes = useMemo(
    () =>
      nodes.map((n) => {
        const isCandidate = groupCandidateIds.has(n.id);
        return {
          ...n,
          data: { ...n.data, isGroupCandidate: isCandidate },
          style: {
            ...n.style,
            ...groupCandidateStyle(isCandidate),
          },
        };
      }),
    [nodes, groupCandidateIds],
  );

  const styledEdges = useMemo(
    () =>
      edges.map((e) => {
        const isNodeEdge = e.sourceHandle === "self";
        return {
          ...e,
          id: String(e.id),
          style: {
            stroke: isNodeEdge ? "#475569" : EDGE.stroke,
            strokeWidth: isNodeEdge ? 2.5 : EDGE.strokeWidth,
            strokeDasharray: isNodeEdge ? "6 3" : undefined,
          },
          markerEnd: {
            type: "arrowclosed" as const,
            color: isNodeEdge ? "#475569" : EDGE.markerColor,
          },
        };
      }),
    [edges],
  );

  // ── WorkflowNameInput callbacks ────────────────────────────────────
  const handleWorkflowCommit = useCallback(
    (value: string) => {
      dbg.log("info", `[workflowInput] commit: "${value}"`);
      sendCommand(CMD.SAVE_WORKFLOW_NAME, value);
    },
    [sendCommand, dbg],
  );
  const handleWorkflowFocusIn = useCallback(
    () => jupyterKM.disable(),
    [jupyterKM],
  );
  const handleWorkflowFocusOut = useCallback(
    () => jupyterKM.enable(),
    [jupyterKM],
  );
  const handleWorkflowPasteNodes = useCallback(() => {
    if (!clipboardRef.current.length) return;
    sendCommand(
      CMD.PASTE_NODES,
      JSON.stringify({ nodes: clipboardRef.current }),
    );
  }, [sendCommand]);
  const workflowPlaceholder =
    appState.tabs[appState.activeTabIndex]?.label ?? "Workflow name…";

  // ── Tab-bar button helpers ─────────────────────────────────────────
  const tbBase: React.CSSProperties = {
    padding: "5px 10px",
    border: `1px solid ${BORDER.dark}`,
    borderRadius: "6px",
    background: "transparent",
    color: TEXT.darkSecond,
    cursor: "pointer",
    display: "flex",
    alignItems: "center",
    gap: "4px",
    fontSize: `${FONT.smallUI}px`,
    flexShrink: 0,
    transition: "all 0.15s",
  };
  const onBtnEnter = (e: React.MouseEvent<HTMLButtonElement>) => {
    const b = e.currentTarget;
    b.style.background = "rgba(99,102,241,0.22)";
    b.style.borderColor = COLOR.accent;
    b.style.color = COLOR.accentLight;
  };
  const onBtnLeave = (e: React.MouseEvent<HTMLButtonElement>) => {
    const b = e.currentTarget;
    b.style.background = "transparent";
    b.style.borderColor = BORDER.dark;
    b.style.color = TEXT.darkSecond;
  };

  // ── Tab-bar dropdown helpers ───────────────────────────────────────
  // Shared by the save-directory menu and the tab list.  Both hang below the
  // tab bar, anchored at their button's offset inside the outer container —
  // the bar itself is `overflow: hidden`, so a menu rendered in flow would be
  // clipped by it.
  const menuBox = (left: number): React.CSSProperties => ({
    position: "absolute",
    top: `${CHROME.tabBarHeight}px`,
    left: `${left}px`,
    zIndex: 30,
    minWidth: "280px",
    maxWidth: "440px",
    background: SURFACE.panelContent,
    border: `1px solid ${BORDER.light}`,
    borderRadius: "6px",
    boxShadow: "0 6px 20px rgba(0,0,0,0.18)",
    padding: "6px",
    boxSizing: "border-box",
  });
  const menuCaption: React.CSSProperties = {
    padding: "2px 6px 6px",
    fontSize: `${FONT.smallUI}px`,
    color: TEXT.muted,
  };
  const menuRow = (active: boolean): React.CSSProperties => ({
    display: "block",
    width: "100%",
    textAlign: "left",
    padding: "5px 8px",
    border: "none",
    borderRadius: "4px",
    background: active ? COLOR.accentGlow : "transparent",
    color: active ? COLOR.accentText : TEXT.primary,
    cursor: "pointer",
    fontSize: `${FONT.baseUI}px`,
    fontWeight: active ? 600 : 400,
  });

  // ── Render ─────────────────────────────────────────────────────────
  return (
    <UpdateDataContext.Provider value={updateData}>
      <SendCommandContext.Provider value={sendCommand}>
        <RunStateContext.Provider value={runState}>
        <div
          ref={containerRef}
          style={{
            width: "100%",
            height: "100%",
            minHeight: "400px",
            display: "flex",
            flexDirection: "column",
            // Anchor for the save-directory menu, which hangs below the tab
            // bar and would otherwise be clipped by its `overflow: hidden`.
            position: "relative",
            fontFamily: FONT.family,
            overflow: "hidden",
            boxSizing: "border-box",
            background: SURFACE.canvas,
          }}
        >
          {/* Also rendered here, not only injected into document.head by the
              effect above.  A <style> inside the widget's own subtree reaches
              the canvas whatever tree the host mounts us into, which is what
              the node status animations depend on: an inline
              `animation: aiflow-ring-pulse …` is inert if its @keyframes never
              made it to the same root.  Duplicate identical rules are
              harmless. */}
          <style>{GLOBAL_CSS}</style>

          {/* ── Tab bar ─────────────────────────────────────────── */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              padding: "0 10px",
              background: SURFACE.tabBar,
              borderBottom: `1px solid ${BORDER.dark}`,
              gap: "5px",
              height: `${CHROME.tabBarHeight}px`,
              flexShrink: 0,
              overflow: "hidden",
            }}
          >
            <img
              src={logoImage}
              alt="Logo"
              style={{
                height: `${CHROME.tabBarHeight - 10}px`,
                width: "auto",
                objectFit: "contain",
                marginRight: "8px",
                flexShrink: 0,
              }}
            />
            <WorkflowNameInput
              placeholder={workflowPlaceholder}
              onCommit={handleWorkflowCommit}
              onFocusIn={handleWorkflowFocusIn}
              onFocusOut={handleWorkflowFocusOut}
              onPasteNodes={handleWorkflowPasteNodes}
              dbg={dbg}
            />

            {/* Which directory Save writes to and Load looks in first.  Kept
                next to the buttons it governs, because the alternative — a
                path buried in Settings — is what made it unclear where a
                workflow had just landed. */}
            <button
              ref={rootButtonRef}
              onClick={toggleRootMenu}
              title={`Save/Load directory: ${
                appState.saveRoot ?? ""
              }\nApplies to this session only — Settings → workflow path stays the default.`}
              style={{
                ...tbBase,
                maxWidth: "190px",
                background: rootMenuOpen ? "rgba(99,102,241,0.22)" : "transparent",
              }}
              onMouseEnter={onBtnEnter}
              onMouseLeave={(e) => {
                onBtnLeave(e);
                if (rootMenuOpen)
                  e.currentTarget.style.background = "rgba(99,102,241,0.22)";
              }}
            >
              <span style={{ flexShrink: 0 }}>📁</span>
              <span
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {saveRootLabel}
              </span>
              <ChevronDownIcon style={{ flexShrink: 0 }} />
            </button>

            {[
              { label: "Save", icon: <UploadIcon />, onClick: toolbar.save },
              {
                label: "Load",
                icon: <DownloadIcon />,
                onClick: toolbar.restore,
              },
            ].map(({ label, icon, onClick }) => (
              <button
                key={label}
                onClick={onClick}
                title={`${label} workflow`}
                style={tbBase}
                onMouseEnter={onBtnEnter}
                onMouseLeave={onBtnLeave}
              >
                {icon}
                <span>{label}</span>
              </button>
            ))}

            <div
              style={{
                width: "1px",
                height: "18px",
                background: BORDER.dark,
                flexShrink: 0,
              }}
            />

            {appState.tabs.length === 0 ? (
              <span
                style={{ color: TEXT.darkMuted, fontSize: `${FONT.baseUI}px` }}
              >
                No tabs — click + to add one
              </span>
            ) : (
              /* The tabs get their own scrollable strip rather than sitting
                 directly in the bar, where the bar's `overflow: hidden` cut
                 off everything past the right edge.  See TabStrip.tsx. */
              <TabStrip
                tabs={appState.tabs}
                activeTabIndex={appState.activeTabIndex}
                onSwitch={handleSwitchTab}
                onClose={handleRemoveTab}
              />
            )}

            {/* With more than one tab, the list is the guaranteed route to any
                of them — it needs no scrolling and shows the ones the strip is
                currently clipping. */}
            {appState.tabs.length > 1 && (
              <button
                ref={tabMenuButtonRef}
                onClick={toggleTabMenu}
                title="All workflow tabs"
                style={{
                  ...tbBase,
                  background: tabMenuOpen
                    ? "rgba(99,102,241,0.22)"
                    : "transparent",
                }}
                onMouseEnter={onBtnEnter}
                onMouseLeave={(e) => {
                  onBtnLeave(e);
                  if (tabMenuOpen)
                    e.currentTarget.style.background = "rgba(99,102,241,0.22)";
                }}
              >
                <ChevronDownIcon />
                <span>{appState.tabs.length}</span>
              </button>
            )}

            <button
              onClick={handleAddTab}
              title="Add workflow tab"
              style={{
                ...tbBase,
                width: "28px",
                height: "28px",
                padding: "0",
                justifyContent: "center",
              }}
              onMouseEnter={onBtnEnter}
              onMouseLeave={onBtnLeave}
            >
              <PlusIcon />
            </button>
          </div>

          {/* ── Save-directory menu ─────────────────────────────── */}
          {rootMenuOpen && (
            <div style={menuBox(rootMenuLeft)}>
              <div style={menuCaption}>
                Save/Load directory — this session only
              </div>

              {(appState.roots ?? []).map((root) => {
                const active = root.path === appState.saveRoot;
                return (
                  <button
                    key={root.path}
                    onClick={() => handlePickSaveRoot(root.path)}
                    style={menuRow(active)}
                  >
                    {root.name}
                    <div
                      style={{
                        fontSize: `${FONT.smallUI}px`,
                        fontFamily: "monospace",
                        color: TEXT.muted,
                        wordBreak: "break-all",
                      }}
                    >
                      {root.path}
                    </div>
                  </button>
                );
              })}

              <div
                style={{
                  borderTop: `1px solid ${BORDER.light}`,
                  marginTop: "6px",
                  paddingTop: "6px",
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                  flexWrap: "wrap",
                }}
              >
                {/* Reaches subdirectories of the roots above.  Python refuses
                    anything outside them and says so in the log — a workflow
                    root itself is added under Settings → Paths, not here. */}
                <DirectoryPicker
                  field="save_root"
                  value={appState.saveRoot ?? ""}
                  onPick={handlePickSaveRoot}
                  browseResult={browseResult}
                />
                <button
                  onClick={() => setRootMenuOpen(false)}
                  style={{ ...smallButton, marginLeft: "auto" }}
                >
                  Close
                </button>
              </div>
            </div>
          )}

          {/* ── Tab list ────────────────────────────────────────── */}
          {tabMenuOpen && (
            <div style={menuBox(tabMenuLeft)}>
              <div style={menuCaption}>Workflow tabs</div>

              <TabMenuList
                tabs={appState.tabs}
                activeTabIndex={appState.activeTabIndex}
                rowStyle={menuRow}
                onPick={handlePickTab}
                onClose={handleRemoveTab}
                onAddTab={() => {
                  handleAddTab();
                  setTabMenuOpen(false);
                }}
                onDismiss={() => setTabMenuOpen(false)}
              />
            </div>
          )}

          {/* ── Main row ────────────────────────────────────────── */}
          <div
            ref={keyboardRef}
            tabIndex={0}
            style={{
              display: "flex",
              flexDirection: "row",
              height: `${mainHeight}px`,
              overflow: "hidden",
              outline: "none",
            }}
          >
            {appState.sidebarVisible && (
              <>
                <div
                  className="pf-sidebar"
                  style={{
                    width: `${sidebarWidth}px`,
                    minWidth: `${sidebarWidth}px`,
                    height: `${mainHeight}px`,
                    background: SURFACE.sidebar,
                    display: "flex",
                    flexDirection: "column",
                    overflow: "hidden",
                    flexShrink: 0,
                    boxShadow: "2px 0 6px rgba(0,0,0,0.06)",
                    zIndex: 1,
                  }}
                >
                  <div
                    style={{
                      height: `${treeHeight}px`,
                      overflow: "auto",
                      boxSizing: "border-box",
                      flexShrink: 0,
                    }}
                  >
                    <TreeView
                      treeData={treeData}
                      onFileClick={handleTreeNodeClick}
                      onRefresh={handleRefreshTree}
                      onSearchFocus={() => jupyterKM.disable()}
                      onSearchBlur={() => jupyterKM.enable()}
                      onHoverNode={(path, isDir, fileType) => {
                        hoveredTreeDirRef.current = isDir ? path : null;
                        hoveredTreeWorkflowRef.current = (!isDir && fileType === "workflow") ? path : null;
                      }}
                      extraActions={
                        <button
                          onClick={() => {
                            if (panelHeight <= CHROME.panelHeightMin) {
                              setPanelHeight(libraryPrevPanelHeightRef.current);
                            } else {
                              libraryPrevPanelHeightRef.current = panelHeight;
                              setPanelHeight(CHROME.panelHeightMin);
                            }
                          }}
                          title={panelHeight <= CHROME.panelHeightMin ? "Restore panel size" : "Expand to full height"}
                          style={{
                            flexShrink:     0,
                            width:          "22px",
                            height:         "22px",
                            border:         "none",
                            background:     "transparent",
                            cursor:         "pointer",
                            color:          TEXT.secondary,
                            fontSize:       "11px",
                            display:        "flex",
                            alignItems:     "center",
                            justifyContent: "center",
                            paddingBottom:  "2px",
                          }}
                        >
                          {panelHeight <= CHROME.panelHeightMin ? "▼" : "▲"}
                        </button>
                      }
                    />
                  </div>

                  <div
                    className="pf-drag-v"
                    onPointerDown={panelDragDown}
                    style={{
                      width: "100%",
                      height: `${CHROME.dragHandleSize}px`,
                      background: SURFACE.dragHandle,
                      cursor: "ns-resize",
                      flexShrink: 0,
                      transition: "background 0.15s",
                    }}
                    title="Drag to resize output panel"
                  />

                  <div
                    style={{
                      display: "flex",
                      height: `${CHROME.panelTabsHeight}px`,
                      flexShrink: 0,
                      background: SURFACE.panelTabs,
                      borderTop: `1px solid ${BORDER.light}`,
                      borderBottom: `1px solid ${BORDER.light}`,
                      padding: "4px 6px",
                      gap: "2px",
                    }}
                  >
                    {(["flow", "ai", "db", "migrate"] as const).map(
                      (panel) => {
                        const active = appState.selectedPanel === panel;
                        return (
                          <button
                            key={panel}
                            onClick={() =>
                              setAppState((prev) => ({
                                ...prev,
                                selectedPanel: panel,
                              }))
                            }
                            style={{
                              flex: 1,
                              height: "100%",
                              border: "none",
                              borderRadius: "5px",
                              background: active
                                ? COLOR.accentGlow
                                : "transparent",
                              cursor: "pointer",
                              fontSize: `${FONT.smallUI}px`,
                              fontWeight: active ? 600 : 400,
                              color: active ? COLOR.accentText : TEXT.secondary,
                              transition: "all 0.15s",
                              letterSpacing: "0.02em",
                              borderBottom: active
                                ? `2px solid ${COLOR.accent}`
                                : "2px solid transparent",
                            }}
                            onMouseEnter={(e) => {
                              if (!active)
                                (e.currentTarget as HTMLElement).style.color =
                                  TEXT.primary;
                            }}
                            onMouseLeave={(e) => {
                              if (!active)
                                (e.currentTarget as HTMLElement).style.color =
                                  TEXT.secondary;
                            }}
                          >
                            {panel === "ai"
                              ? "AI"
                              : panel === "db"
                                ? "DB"
                                : panel === "migrate"
                                  ? "Migrate"
                                  : "Flow"}
                          </button>
                        );
                      },
                    )}
                    <button
                      title={isPanelMaximized ? "Restore panel size" : "Expand to full height"}
                      onClick={togglePanelMaximize}
                      style={{
                        flexShrink: 0,
                        width: "22px",
                        height: "100%",
                        border: "none",
                        background: "transparent",
                        cursor: "pointer",
                        color: TEXT.secondary,
                        fontSize: "11px",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        paddingBottom: "2px",
                      }}
                    >
                      {isPanelMaximized ? "▼" : "▲"}
                    </button>
                  </div>

                  <div
                    style={{
                      height: `${panelHeight}px`,
                      flexShrink: 0,
                      overflow: "hidden",
                      background: SURFACE.panelContent,
                      display: "flex",
                      flexDirection: "column",
                      minHeight: 0,
                    }}
                  >
                    {appState.selectedPanel === "flow" && (
                      <FlowPanel
                        outputData={outputData}
                        outputMime={outputMime}
                        onClear={handleClearOutput}
                        onRegenerateCode={handleRegenerateCode}
                        onOpenWorkflowFile={(path) =>
                          sendCommand(CMD.OPEN_WORKFLOW_FILE, path)
                        }
                        onRunCommand={(cmd, arg) => sendCommand(cmd, arg)}
                        logData={logData}
                        onClearLog={handleClearLog}
                        logFilterLevel={logFilterLevel}
                        onLogFilterChange={setLogFilterLevel}
                        currentSettings={currentSettings}
                        onSaveSettings={handleSaveSettings}
                        dbPasswordStatus={dbPasswordStatus}
                        dbDefaults={dbDefaults}
                        browseResult={browseResult}
                        settingsStatus={settingsStatus}
                        selectedSubTab={selectedFlowTab}
                        onSelectSubTab={setSelectedFlowTab}
                      />
                    )}
                    {appState.selectedPanel === "ai" && (
                      <AIChat
                        aiData={aiData}
                        aiState={aiState}
                        onSendMessage={handleSendAIMessage}
                        onStop={handleStopAI}
                        onConfirm={handleConfirmAI}
                        onApplyCode={handleApplyAICode}
                        onConfigChange={handleAIConfigChange}
                        onRefreshModels={handleRefreshModels}
                        onSaveConversation={handleSaveConversation}
                        onLoadConversation={handleLoadConversation}
                        onDeleteConversation={handleDeleteConversation}
                        onDeleteConversations={handleDeleteConversations}
                        onOpenWorkflow={handleOpenHistoryWorkflow}
                        onRefreshHistory={handleRefreshHistory}
                        onNewConversation={handleNewConversation}
                        onClear={handleClearAI}
                        title="AI Assistant"
                        maxHeight={`${panelHeight}px`}
                      />
                    )}
                    <div
                      style={{
                        display: appState.selectedPanel === "db" ? "flex" : "none",
                        flexDirection: "column",
                        height: "100%",
                      }}
                    >
                      <DatabasePanel
                        dbData={dbData}
                        isVisible={appState.selectedPanel === "db"}
                        onRefresh={() => sendCommand(CMD.DB_REFRESH)}
                        onFilter={(f) =>
                          sendCommand(CMD.DB_FILTER, JSON.stringify(f))
                        }
                        onToDataFrame={(f) =>
                          sendCommand(CMD.DB_TO_DATAFRAME, JSON.stringify(f))
                        }
                        onOpenWorkflow={(id) =>
                          sendCommand(CMD.DB_OPEN_WORKFLOW, String(id))
                        }
                        onAddAsGroup={(id) =>
                          sendCommand(CMD.DB_ADD_AS_GROUP, String(id))
                        }
                        onRecover={(id) => {
                          setRecoveringIds((prev) => new Set(prev).add(id));
                          sendCommand(CMD.DB_RECOVER, String(id));
                        }}
                        recoveringIds={recoveringIds}
                        onJobInfo={(id) =>
                          sendCommand(CMD.DB_JOB_INFO, String(id))
                        }
                        onRetry={(id) => sendCommand(CMD.DB_RETRY, String(id))}
                        onDeleteNode={(id: number) =>
                          sendCommand(CMD.DB_DELETE_NODE, String(id))
                        }
                        onCollectReady={() => sendCommand(CMD.DB_COLLECT_READY)}
                        maxHeight={`${panelHeight}px`}
                      />
                    </div>
                    <div
                      style={{
                        display: appState.selectedPanel === "migrate" ? "flex" : "none",
                        flexDirection: "column",
                        height: "100%",
                      }}
                    >
                      <MigrationPanel
                        onRunMigration={(spec) =>
                          sendCommand(CMD.MIGRATE, JSON.stringify(spec))
                        }
                        onShowLog={() => {
                          setAppState((prev) => ({ ...prev, selectedPanel: "flow" }));
                          setSelectedFlowTab("log");
                        }}
                        treeData={treeDataFull}
                        onLoadFunctions={(path) =>
                          sendCommand("get_module_functions", path)
                        }
                        maxHeight={`${panelHeight}px`}
                      />
                    </div>
                  </div>
                </div>

                <div
                  className="pf-drag-h"
                  onPointerDown={sidebarDragDown}
                  style={{
                    width: `${CHROME.dragHandleSize}px`,
                    minWidth: `${CHROME.dragHandleSize}px`,
                    height: `${mainHeight}px`,
                    background: SURFACE.dragHandle,
                    cursor: "ew-resize",
                    flexShrink: 0,
                    transition: "background 0.15s",
                    zIndex: 1,
                  }}
                  title="Drag to resize sidebar"
                />
              </>
            )}

            <button
              onClick={() =>
                setAppState((prev) => ({
                  ...prev,
                  sidebarVisible: !prev.sidebarVisible,
                }))
              }
              title={appState.sidebarVisible ? "Hide sidebar" : "Show sidebar"}
              style={{
                width: `${CHROME.toggleBtnWidth}px`,
                minWidth: `${CHROME.toggleBtnWidth}px`,
                height: `${mainHeight}px`,
                border: "none",
                borderRight: `1px solid ${BORDER.light}`,
                background: SURFACE.toggle,
                color: TEXT.muted,
                cursor: "pointer",
                flexShrink: 0,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                padding: 0,
                fontSize: `${FONT.tinyUI}px`,
                transition: "background 0.15s, color 0.15s",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.background = COLOR.accentGlow;
                e.currentTarget.style.color = COLOR.accentText;
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.background = SURFACE.toggle;
                e.currentTarget.style.color = TEXT.muted;
              }}
            >
              {appState.sidebarVisible ? "◀" : "▶"}
            </button>

            <CanvasDropZone
              mainHeight={mainHeight}
              isDragOver={isDragOver}
              onDragOver={handleCanvasDragOver}
              onDragEnter={handleCanvasDragEnter}
              onDragLeave={handleCanvasDragLeave}
              onNodeDrop={handleNodeDrop}
              onRemoteNodeDrop={handleRemoteNodeDrop}
              onWorkflowDrop={handleWorkflowDrop}
              setIsDragOver={setIsDragOver}
              dbg={dbg}
            >
              <ReactFlow
                nodes={styledNodes}
                edges={styledEdges}
                onNodesChange={onNodesChangeHandler}
                onEdgesChange={onEdgesChangeHandler}
                onConnect={onConnectHandler}
                onEdgesDelete={onEdgesDelete}
                onPaneClick={() => keyboardRef.current?.focus()}
                // Selection here fires on *mousedown*, not click: draggable
                // nodes select via d3-drag's drag-start handler
                // (selectNodesOnDrag defaults to true), which listens on
                // mousedown, before any click event would fire. A
                // capture-phase listener up on the wrapper still runs before
                // that native listener on the node itself, so by the time
                // the resulting selection change reaches
                // onNodesChangeHandler, modClickRef already reflects
                // whether *this* press held Ctrl/Cmd.
                onMouseDownCapture={(e) => {
                  modClickRef.current = e.ctrlKey || e.metaKey;
                }}
                // Drag-select box: nodes it catches become group candidates
                // too (see onNodesChangeHandler), regardless of any
                // modifier key — the box itself is the "I mean to group
                // these" signal, same as Ctrl+click.
                onSelectionStart={() => {
                  isBoxSelectingRef.current = true;
                }}
                onSelectionEnd={() => {
                  isBoxSelectingRef.current = false;
                }}
                nodeTypes={NODE_TYPES}
                fitView
                minZoom={0.05}
                maxZoom={20}
                style={{ background: SURFACE.canvas }}
              >
                <Background
                  variant={BackgroundVariant.Dots}
                  gap={20}
                  size={1}
                  color={COLOR.canvasDot}
                />
                <MiniMap
                  position="bottom-right"
                  nodeColor={COLOR.accent}
                  maskColor={COLOR.minimapMask}
                  style={{ width: 160, height: 100 }}
                />
                <Controls
                  position="top-right"
                  orientation="horizontal"
                  showZoom={false}
                >
                  <ControlButton
                    onClick={toolbar.refresh}
                    title="Refresh graph layout"
                  >
                    <SymbolIcon />
                  </ControlButton>
                  <ControlButton onClick={toolbar.clear} title="Clear workflow">
                    <Cross1Icon />
                  </ControlButton>
                  <ControlButton
                    onClick={toolbar.group}
                    title="Group selected nodes"
                  >
                    <GroupIcon />
                  </ControlButton>
                  <ControlButton
                    onClick={
                      storage.connected
                        ? toolbar.toggleRecording
                        : openDatabaseSettings
                    }
                    title={storage.tooltip}
                    // Not decoration: the base .react-flow__controls-button
                    // rule pins width to 26px !important, so without this the
                    // ON/OFF label is clipped.
                    className="pf-labeled-control"
                  >
                    <LayersIcon
                      style={{
                        color: storageColor,
                        flexShrink: 0,
                      }}
                    />
                    <span
                      style={{
                        fontSize: "10px",
                        fontWeight: 700,
                        color: storageColor,
                        letterSpacing: "0.5px",
                      }}
                    >
                      {storage.text}
                    </span>
                  </ControlButton>
                </Controls>
              </ReactFlow>
            </CanvasDropZone>
            {interaction && (
              <InteractionDialog
                request={interaction}
                onAnswer={(value) =>
                  sendCommand(
                    CMD.ANSWER_INTERACTION,
                    JSON.stringify({ id: interaction.id, value }),
                  )
                }
                onStop={() => sendCommand(CMD.STOP_NODE, "")}
              />
            )}
            {remoteNodeAsked && (
              <RemoteNodeDialog
                node={remoteNodeAsked.node}
                onUseLocally={handleUseLocally}
                onClose={() => setRemoteNodeAsked(null)}
              />
            )}
          </div>
        </div>
        </RunStateContext.Provider>
      </SendCommandContext.Provider>
    </UpdateDataContext.Provider>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------
export default function App({ model, dbg }: AppProps) {
  return (
    <ReactFlowProvider>
      <AppInner model={model} dbg={dbg} />
    </ReactFlowProvider>
  );
}
