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
} from "@xyflow/react";
import {
  SymbolIcon,
  UploadIcon,
  DownloadIcon,
  Cross1Icon,
  GroupIcon,
  CodeIcon,
  PlusIcon,
  Cross2Icon,
} from "@radix-ui/react-icons";

import { getLayoutedNodes } from "./useElkLayout";
import { PersistentDebugLog } from "./widget";
import { UpdateDataContext, SendCommandContext } from "./contexts";
import {
  AppState,
  ChatMessage,
  LogEntry,
  TreeNode,
  UpdateDataFn,
  WidgetModel,
  WorkflowTab,
} from "./types";
import CustomNodeImport from "./CustomNode";
import TreeView from "./TreeView";
import OutputPanel from "./OutputPanel";
import LogPanel from "./LogPanel";
import AIChat from "./AIChat";

// ---------------------------------------------------------------------------
// Design tokens — unified light theme
// ---------------------------------------------------------------------------
const T = {
  bg: {
    tabBar: "#1e1e2e",
    sidebar: "#f9fafb",
    panelTabs: "#f3f4f6",
    panelContent: "#ffffff",
    canvas: "#f1f5f9",
    toggle: "#f3f4f6",
    dragHandle: "rgba(99,102,241,0.18)",
    dragHandleHover: "rgba(99,102,241,0.45)",
  },
  border: {
    light: "#e5e7eb",
    medium: "#d1d5db",
    dark: "rgba(255,255,255,0.08)",
    darkMedium: "rgba(255,255,255,0.14)",
  },
  text: {
    primary: "#111827",
    secondary: "#6b7280",
    muted: "#9ca3af",
    darkPrimary: "#f1f3f9",
    darkSecond: "#8b92a5",
    darkMuted: "#4b5268",
  },
  accent: {
    main: "#6366f1",
    light: "#818cf8",
    glow: "rgba(99,102,241,0.12)",
    text: "#4f46e5",
  },
} as const;

// ---------------------------------------------------------------------------
// Layout constants
// ---------------------------------------------------------------------------
const TAB_BAR_HEIGHT = 44;
const SIDEBAR_WIDTH_MIN = 120;
const SIDEBAR_WIDTH_INIT = 280;
const PANEL_HEIGHT_MIN = 40;
const PANEL_HEIGHT_MAX = 560;
const PANEL_HEIGHT_INIT = 260;
const PANEL_TABS_HEIGHT = 36;
const TOGGLE_BTN_WIDTH = 8;

// ---------------------------------------------------------------------------
// resolveCustomNode
// React.memo() returns { $$typeof, type, compare } — typeof === "object".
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
      <div
        style={{
          padding: "8px",
          background: "rgba(239,68,68,0.08)",
          border: "1px solid rgba(239,68,68,0.3)",
          borderRadius: "6px",
          color: "#dc2626",
          fontSize: "11px",
          fontFamily: "monospace",
          minWidth: "120px",
        }}
      >
        <div style={{ fontWeight: 600, marginBottom: "2px" }}>
          ⚠ CustomNode unavailable
        </div>
        <div style={{ color: "#6b7280" }}>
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
      <div
        style={{
          padding: "8px 10px",
          background: "rgba(239,68,68,0.08)",
          border: "1px solid rgba(239,68,68,0.25)",
          borderRadius: "6px",
          color: "#dc2626",
          fontFamily: "monospace",
          fontSize: "11px",
          maxWidth: "280px",
        }}
      >
        <div style={{ fontWeight: 600, marginBottom: "4px" }}>
          ⚠ Node render error
        </div>
        <div
          style={{ color: "#6b7280", marginBottom: "4px", fontSize: "10px" }}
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
            background: T.accent.glow,
            border: `1px solid ${T.accent.main}`,
            borderRadius: "4px",
            color: T.accent.text,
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

const NODE_TYPES = { customNode: SafeCustomNode };

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------
const CMD = {
  CHANGE_NODE_VALUE: "change_node_value",
  SELECTED_NODES: "selected_nodes",
  ADD_EDGE: "add_edge",
  DELETE_NODE: "delete_node",
  DELETE_EDGE: "delete_edge",
  REFRESH_GRAPH_VIEW: "refreshGraphView",
  SAVE_FLOW: "saveFlow",
  RESTORE_FLOW: "restoreFlow",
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
} as const;

// ---------------------------------------------------------------------------
// Global CSS
// ---------------------------------------------------------------------------
const GLOBAL_CSS = `
  .pf-sidebar ::-webkit-scrollbar       { width: 4px; height: 4px; }
  .pf-sidebar ::-webkit-scrollbar-track { background: #f3f4f6; }
  .pf-sidebar ::-webkit-scrollbar-thumb {
    background: #d1d5db; border-radius: 2px;
  }
  .pf-sidebar ::-webkit-scrollbar-thumb:hover { background: #9ca3af; }

  .react-flow__controls {
    background:      rgba(255,255,255,0.96) !important;
    backdrop-filter: blur(8px) !important;
    border:          1px solid #e5e7eb !important;
    border-radius:   10px !important;
    box-shadow:      0 2px 12px rgba(0,0,0,0.08) !important;
    padding:         5px !important;
    gap:             3px !important;
  }
  .react-flow__controls-button {
    background:    #ffffff !important;
    border:        1px solid #e5e7eb !important;
    border-radius: 6px !important;
    color:         #6b7280 !important;
    fill:          #6b7280 !important;
    width:         26px !important; height: 26px !important;
    transition:    background 0.15s, color 0.15s, border-color 0.15s !important;
  }
  .react-flow__controls-button:hover {
    background:   rgba(99,102,241,0.08) !important;
    color:        #6366f1 !important; fill: #6366f1 !important;
    border-color: rgba(99,102,241,0.40) !important;
  }
  .react-flow__controls-button svg { width:14px !important; height:14px !important; }
  .react-flow__minimap {
    border-radius: 10px !important; overflow: hidden !important;
    border:        1px solid #e5e7eb !important;
    box-shadow:    0 2px 12px rgba(0,0,0,0.08) !important;
  }
  .react-flow__attribution { opacity: 0.35 !important; font-size: 9px !important; }
  .pf-drag-h:hover { background: rgba(99,102,241,0.45) !important; }
  .pf-drag-v:hover { background: rgba(99,102,241,0.45) !important; }
  .pf-dragging * { user-select: none !important; cursor: inherit !important; }
`;

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------
function normaliseNodes(nodes: Node[]): Node[] {
  // First pass: build a set of group ids so we can identify them
  const groupIds = new Set(
    (nodes ?? [])
      .filter((n) => n.parentId)
      .map((n) => n.parentId as string)
  );

  return (nodes ?? []).map((n) => {
    const isGroup = groupIds.has(n.id);

    const sw = (n.style as Record<string, unknown>)?.width;
    const sh = (n.style as Record<string, unknown>)?.height;

    const width =
      typeof n.width === "number" ? n.width
      : typeof sw === "number" ? sw
      : 280;

    // ✅ For group nodes, do NOT trust the Python-provided height (it is
    //    always 50 — a placeholder). Set it to 0 so computeGroupSize in
    //    the ELK helper takes over and computes the real value from children.
    const height = isGroup
      ? 0
      : typeof n.height === "number" ? n.height
        : typeof sh === "number" ? sh
        : 100;

    return {
      ...n,
      position: n.position ?? { x: 0, y: 0 },
      width,
      height,
      style: {
        ...n.style,
        width,
        // ✅ Same: do not write the wrong Python height into style for groups.
        //    React Flow will receive the correct height from ELK output.
        height: isGroup ? undefined : height,
      },
    };
  });
}
function normaliseEdges(edges: Edge[]): Edge[] {
  return (edges ?? []).map((e) => ({ ...e, id: String(e.id) }));
}

// ---------------------------------------------------------------------------
// useSidebarDrag — horizontal resize
// ---------------------------------------------------------------------------
function useSidebarDrag(
  initial: number,
  min: number,
  getMax: () => number,
): [number, React.PointerEventHandler<HTMLDivElement>] {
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
        const newW = Math.max(
          min,
          Math.min(
            getMax(),
            ref.current.startW + ev.clientX - ref.current.startX,
          ),
        );
        setWidth(newW);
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
  return [width, onPointerDown];
}

// ---------------------------------------------------------------------------
// usePanelDrag — inverted vertical resize (drag UP = taller panel)
// ---------------------------------------------------------------------------
function usePanelDrag(
  initial: number,
  min: number,
  getMax: () => number,
): [number, React.PointerEventHandler<HTMLDivElement>] {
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
        // Drag UP (negative delta) = larger panel
        const delta = ref.current.startY - ev.clientY;
        const newH = Math.max(
          min,
          Math.min(getMax(), ref.current.startH + delta),
        );
        setHeight(newH);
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
  return [height, onPointerDown];
}

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------
interface AppProps {
  model: WidgetModel;
  dbg: PersistentDebugLog;
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------
export default function App({ model, dbg }: AppProps) {
  // ── Graph state ──────────────────────────────────────────────────
  const [nodes, setNodes] = useState<Node[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);

  // ── UI state ─────────────────────────────────────────────────────
  const [appState, setAppState] = useState<AppState>({
    tabs: [],
    activeTabIndex: 0,
    sidebarWidth: SIDEBAR_WIDTH_INIT,
    selectedPanel: "output",
    sidebarVisible: true,
  });

  // ── Panel data ───────────────────────────────────────────────────
  const [treeData, setTreeData] = useState<TreeNode[]>([]);
  const [outputData, setOutputData] = useState<string>("");
  const [outputMime, setOutputMime] = useState<string>("[]");
  const [logData, setLogData] = useState<LogEntry[]>([]);
  const [aiData, setAIData] = useState<ChatMessage[]>([]);
  const [workflowName, setWorkflowName] = useState("");

  // ── Container dimensions ─────────────────────────────────────────
  const [containerHeight, setContainerHeight] = useState(600);
  const [containerWidth, setContainerWidth] = useState(1200);

  // ── Refs ─────────────────────────────────────────────────────────
  const containerRef = useRef<HTMLDivElement>(null);
  const keyboardRef = useRef<HTMLDivElement>(null);
  const selectedNodesRef = useRef<Node[]>([]);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // ── Derived sizes ─────────────────────────────────────────────────
  const mainHeight = containerHeight - TAB_BAR_HEIGHT;

  const getSidebarMax = useCallback(
    () => Math.max(SIDEBAR_WIDTH_MIN + 100, containerWidth - 100),
    [containerWidth],
  );
  const getPanelMax = useCallback(
    () => Math.min(PANEL_HEIGHT_MAX, mainHeight - PANEL_TABS_HEIGHT - 60),
    [mainHeight],
  );

  const [sidebarWidth, sidebarDragDown] = useSidebarDrag(
    SIDEBAR_WIDTH_INIT,
    SIDEBAR_WIDTH_MIN,
    getSidebarMax,
  );
  const [panelHeight, panelDragDown] = usePanelDrag(
    PANEL_HEIGHT_INIT,
    PANEL_HEIGHT_MIN,
    getPanelMax,
  );

  const treeHeight = Math.max(
    40,
    mainHeight - panelHeight - PANEL_TABS_HEIGHT - 5,
  );

  // ── CSS ──────────────────────────────────────────────────────────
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

  // ── Startup diagnostics ──────────────────────────────────────────
  useEffect(() => {
    dbg.log("info", "=== App startup diagnostics ===");
    dbg.log("info", `CustomNodeImport typeof: ${typeof CustomNodeImport}`);
    if (CustomNodeImport && typeof CustomNodeImport === "object") {
      const obj = CustomNodeImport as Record<string, unknown>;
      dbg.log("info", `keys: ${Object.keys(obj).join(", ")}`);
      const sym = obj["$$typeof"];
      dbg.log("info", `$$typeof: ${sym ? sym.toString() : "absent"}`);
    }
    dbg.log(
      "info",
      `ResolvedCustomNode: ${typeof ResolvedCustomNode} / ` +
        `name=${
          (ResolvedCustomNode as React.FC).displayName ??
          (ResolvedCustomNode as React.FC).name ??
          "anon"
        }`,
    );
    dbg.log("info", "=== End diagnostics ===");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── Measure container ────────────────────────────────────────────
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

  // -------------------------------------------------------------------------
  // sendCommand
  // -------------------------------------------------------------------------
  const sendCommand = useCallback(
    (command: string, payload = "__global__") => {
      const msg = `${command}: ${payload} - ${Date.now()}`;
      dbg.log("info", `→ ${command} | ${payload.slice(0, 80)}`);
      model.set("commands", msg);
      model.save_changes();
    },
    [model, dbg],
  );

  // -------------------------------------------------------------------------
  // updateData
  // -------------------------------------------------------------------------
  const updateData = useCallback<UpdateDataFn>(
    (nodeLabel, handleIndex, newValue) => {
      sendCommand(
        CMD.CHANGE_NODE_VALUE,
        JSON.stringify({
          label: nodeLabel,
          handle: handleIndex,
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

  // -------------------------------------------------------------------------
  // applyGraphData
  // -------------------------------------------------------------------------
  const applyGraphData = useCallback(
    (rawNodes: Node[], rawEdges: Edge[]) => {
      dbg.log(
        "info",
        `applyGraphData: ${rawNodes.length} nodes, ${rawEdges.length} edges`,
      );
      const safeNodes = normaliseNodes(rawNodes);
      const safeEdges = normaliseEdges(rawEdges);
      dbg.log("info", "Calling ELK…");
      getLayoutedNodes(safeNodes, safeEdges, dbg)
        .then((layouted) => {
          if (!mountedRef.current) return;
          dbg.log("info", `ELK done: ${layouted.length} nodes`);
          layouted.forEach((node, i) => {
            const name = node.data?.label ?? node.id ?? "(unnamed)";
            const pos = node.position ?? { x: 0, y: 0 };
            const width = node.width ?? 0;
            const height = node.height ?? 0;
            dbg.log(
              "info",
              `  Node[${i}]: name="${name}" pos=(${pos.x}, ${pos.y}) size=${width}x${height}`,
            );
          });
          setNodes(layouted);
          setEdges(safeEdges);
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
          setNodes(safeNodes);
          setEdges(safeEdges);
        });
    },
    [dbg],
  );

  // -------------------------------------------------------------------------
  // Model listeners
  // -------------------------------------------------------------------------
  useEffect(() => {
    dbg.log("info", "Registering model listeners");

    const onMyData = () => {
      try {
        const raw = model.get("mydata");
        dbg.log("info", `mydata: ${raw?.length ?? 0} chars`);
        if (!raw || raw === "{}" || raw === "") {
          dbg.log("warn", "mydata empty");
          return;
        }
        let data: { nodes: Node[]; edges: Edge[]; date: string };
        try {
          data = JSON.parse(raw);
        } catch (pe) {
          dbg.log("error", `mydata parse: ${pe}`);
          return;
        }
        dbg.log(
          "info",
          `mydata OK: ${data.nodes?.length ?? 0} nodes, ` +
            `${data.edges?.length ?? 0} edges, date=${data.date}`,
        );
        applyGraphData(data.nodes ?? [], data.edges ?? []);
      } catch (e) {
        dbg.log("error", `onMyData: ${e}`);
      }
    };

    const onTreeData = () => {
      try {
        const raw = model.get("tree_data");
        dbg.log("info", `tree_data: ${raw?.length ?? 0} chars`);
        if (!raw || raw === "[]" || raw === "") {
          dbg.log("warn", "tree_data empty");
          return;
        }
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) {
          dbg.log("error", "tree_data not array");
          return;
        }
        dbg.log("info", `tree_data: ${parsed.length} root items`);
        setTreeData(parsed as TreeNode[]);
      } catch (e) {
        dbg.log("error", `onTreeData: ${e}`);
      }
    };

    const onOutputData = () => {
      try {
        const val = model.get("output_data") || "";
        dbg.log("info", `output_data: ${val.length} chars`);
        setOutputData(val);
      } catch (e) {
        dbg.log("error", `onOutputData: ${e}`);
      }
    };

    const onOutputMime = () => {
      try {
        const raw = model.get("output_mime");
        dbg.log("info", `output_mime: ${raw?.length ?? 0} chars`);

        // Guard against null/undefined coming from Python
        if (!raw || raw === "[]" || raw === "{}" || raw === "") return;

        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          dbg.log(
            "info",
            `output_mime parts: ${parsed.length} — ` +
              parsed.map((p: { mime_type: string }) => p.mime_type).join(", "),
          );
          setOutputMime(raw);
          setAppState((prev) => ({ ...prev, selectedPanel: "output" }));
        }
      } catch (e) {
        dbg.log("error", `onOutputMime: ${e}`);
      }
    };

    // NOTE: do NOT call dbg.log() inside onLogData — infinite loop
    const onLogData = () => {
      try {
        const raw = model.get("log_data");
        if (!raw || raw === "") return;
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) setLogData(parsed as LogEntry[]);
      } catch (e) {
        console.error("[onLogData]", e);
      }
    };

    const onAIData = () => {
      try {
        const raw = model.get("ai_data");
        if (!raw || raw === "") return;
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) setAIData(parsed as ChatMessage[]);
      } catch (e) {
        dbg.log("error", `onAIData: ${e}`);
      }
    };

    const onAppState = () => {
      try {
        const raw = model.get("app_state");
        dbg.log("info", `app_state: ${raw?.length ?? 0} chars`);
        if (!raw || raw === "{}" || raw === "") {
          dbg.log("warn", "app_state empty");
          return;
        }
        const incoming = JSON.parse(raw) as {
          tabs?: WorkflowTab[];
          activeTabIndex?: number;
        };
        dbg.log(
          "info",
          `app_state: ${incoming.tabs?.length ?? 0} tabs, ` +
            `active=${incoming.activeTabIndex}`,
        );
        incoming.tabs?.forEach((t, i) =>
          dbg.log("info", `  tab[${i}]: id=${t.id} label=${t.label}`),
        );
        setAppState((prev) => ({
          ...prev,
          ...(Array.isArray(incoming.tabs) ? { tabs: incoming.tabs } : {}),
          ...(typeof incoming.activeTabIndex === "number"
            ? { activeTabIndex: incoming.activeTabIndex }
            : {}),
        }));
      } catch (e) {
        dbg.log("error", `onAppState: ${e}`);
      }
    };

    model.on("change:mydata", onMyData);
    model.on("change:tree_data", onTreeData);
    model.on("change:output_data", onOutputData);
    model.on("change:output_mime", onOutputMime);
    model.on("change:log_data", onLogData);
    model.on("change:ai_data", onAIData);
    model.on("change:app_state", onAppState);

    dbg.log("info", "Reading initial traitlet values…");
    onMyData();
    onTreeData();
    onOutputData();
    onOutputMime();
    onLogData();
    onAIData();
    onAppState();
    dbg.log("info", "Initial read complete");

    return () => {
      model.off("change:mydata", onMyData);
      model.off("change:tree_data", onTreeData);
      model.off("change:output_data", onOutputData);
      model.off("change:output_mime", onOutputMime);
      model.off("change:log_data", onLogData);
      model.off("change:ai_data", onAIData);
      model.off("change:app_state", onAppState);
    };
  }, [model, applyGraphData, dbg]);

  useEffect(() => {
    const onUnhandledRejection = (e: PromiseRejectionEvent) => {
      const msg =
        e.reason instanceof Error ? e.reason.message : String(e.reason ?? "");
      // nglview sends null comm messages during widget initialisation in
      // some JupyterLab configurations — suppress this specific error so
      // it does not appear as a red "Unhandled rejection" in the debug log.
      if (
        msg.includes("Cannot read properties of null") &&
        msg.includes("replace")
      ) {
        e.preventDefault();
        dbg.log(
          "warn",
          "Suppressed nglview null-comm error " +
            "(widget is being displayed in notebook cell)",
        );
      }
    };
    window.addEventListener("unhandledrejection", onUnhandledRejection);
    return () =>
      window.removeEventListener("unhandledrejection", onUnhandledRejection);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dbg]);

  // -------------------------------------------------------------------------
  // ReactFlow handlers
  // -------------------------------------------------------------------------
  const onNodesChangeHandler: OnNodesChange = useCallback(
    (changes) => {
      let updated: Node[] = [];
      setNodes((nds) => {
        updated = applyNodeChanges(changes, nds);
        selectedNodesRef.current = updated.filter((n) => n.selected);
        return updated;
      });
      sendCommand(
        CMD.SELECTED_NODES,
        selectedNodesRef.current.map((n) => n.id).join(","),
      );
      model.set("nodes", JSON.stringify(updated));
      model.save_changes();
    },
    [model, sendCommand],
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
      deleted.forEach((e) =>
        sendCommand(
          CMD.DELETE_EDGE,
          `${e.source}/${e.sourceHandle} > ${e.target}/${e.targetHandle}`,
        ),
      );
    },
    [sendCommand],
  );

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (
        t.tagName === "INPUT" ||
        t.tagName === "TEXTAREA" ||
        t.isContentEditable
      )
        return;
      if (e.key !== "Delete" && e.key !== "Backspace") return;
      const sel = selectedNodesRef.current;
      if (!sel.length) return;
      e.preventDefault();
      sel.forEach((n) => sendCommand(CMD.DELETE_NODE, n.id));
      setNodes((nds) => nds.filter((n) => !sel.some((s) => s.id === n.id)));
      setEdges((eds) =>
        eds.filter(
          (ed) => !sel.some((s) => s.id === ed.source || s.id === ed.target),
        ),
      );
      selectedNodesRef.current = [];
    },
    [sendCommand],
  );

  useEffect(() => {
    const el = keyboardRef.current;
    if (!el) return;
    el.addEventListener("keydown", handleKeyDown);
    return () => el.removeEventListener("keydown", handleKeyDown);
  }, [handleKeyDown]);

  // -------------------------------------------------------------------------
  // Tree / tab / panel handlers
  // -------------------------------------------------------------------------
  const handleTreeNodeClick = useCallback(
    (node: TreeNode) => {
      dbg.log("info", `Tree click: ${node.type} | ${node.name}`);

      if (node.type === "function") {
        // Function node clicked - add to graph using importPath
        // Use the node name (function name) as the label
        if (node.importPath) {
          sendCommand("add_node", `${node.importPath}:${node.name}`);
        }
      } else if (node.type === "file") {
        if (node.path.endsWith(".json")) {
          // Workflow file - load it (send the full name with .json extension)
          sendCommand("loadWorkflowFile:", node.name);
        } else if (node.path.endsWith(".py")) {
          // Python module - request functions and expand
          sendCommand("get_module_functions", node.path);
        }
      }
    },
    [sendCommand, dbg],
  );

  const handleAddTab = useCallback(() => {
    dbg.log("info", "Add tab");
    sendCommand(CMD.ADD_TAB, "");
  }, [sendCommand, dbg]);

  const handleSwitchTab = useCallback(
    (tab: WorkflowTab) => {
      dbg.log("info", `Switch tab: ${tab.id}`);
      setAppState((prev) => ({
        ...prev,
        activeTabIndex: prev.tabs.findIndex((t) => t.id === tab.id),
      }));
      sendCommand(CMD.SWITCH_TAB, tab.id);
    },
    [sendCommand, dbg],
  );

  const handleRemoveTab = useCallback(
    (e: React.MouseEvent, tab: WorkflowTab) => {
      e.stopPropagation();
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
    sendCommand(CMD.CLEAR_LOG);
  }, [sendCommand]);

  const handleClearAI = useCallback(() => {
    setAIData([]);
    sendCommand(CMD.CLEAR_AI);
  }, [sendCommand]);

  const handleSendAIMessage = useCallback(
    (message: string) => {
      setAIData((prev) => [
        ...prev,
        {
          id: Date.now().toString(),
          role: "user",
          content: message,
          timestamp: new Date().toISOString(),
        } as ChatMessage,
      ]);
      sendCommand(CMD.AI_SEND, message);
    },
    [sendCommand],
  );

  const handleWorkflowNameKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLInputElement>) => {
      if (e.key !== "Enter") return;
      const t = workflowName.trim();
      if (t) {
        sendCommand(CMD.SAVE_WORKFLOW_NAME, t);
        setWorkflowName("");
      }
    },
    [workflowName, sendCommand],
  );

  const toolbar = useMemo(
    () => ({
      refresh: () => sendCommand(CMD.REFRESH_GRAPH_VIEW),
      save: () => sendCommand(CMD.SAVE_FLOW),
      restore: () => sendCommand(CMD.RESTORE_FLOW),
      clear: () => sendCommand(CMD.CLEAR_FLOW),
      group: () => sendCommand(CMD.GROUP_NODES),
      convertCode: () => sendCommand(CMD.CONVERT_TO_CODE),
    }),
    [sendCommand],
  );

  const styledEdges = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        id: String(e.id),
        style: { stroke: "#6366f1", strokeWidth: 2 },
        markerEnd: { type: "arrowclosed" as const, color: "#6366f1" },
      })),
    [edges],
  );

  // -------------------------------------------------------------------------
  // Render
  // -------------------------------------------------------------------------
  return (
    <UpdateDataContext.Provider value={updateData}>
      <div
        ref={containerRef}
        style={{
          width: "100%",
          height: "100%",
          minHeight: "400px",
          display: "flex",
          flexDirection: "column",
          fontFamily: "'Inter','Segoe UI',system-ui,sans-serif",
          overflow: "hidden",
          boxSizing: "border-box",
          background: T.bg.canvas,
        }}
      >
        {/* ── Tab Bar (dark) ────────────────────── 44 px ── */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            padding: "0 10px",
            background: T.bg.tabBar,
            borderBottom: `1px solid ${T.border.dark}`,
            gap: "5px",
            height: `${TAB_BAR_HEIGHT}px`,
            flexShrink: 0,
            overflow: "hidden",
          }}
        >
          <input
            type="text"
            placeholder="Workflow name…"
            value={workflowName}
            onChange={(e) => setWorkflowName(e.target.value)}
            onKeyDown={handleWorkflowNameKeyDown}
            onFocus={(e) => (e.target.style.borderColor = T.accent.main)}
            onBlur={(e) => (e.target.style.borderColor = T.border.darkMedium)}
            style={{
              padding: "4px 9px",
              border: `1px solid ${T.border.darkMedium}`,
              borderRadius: "6px",
              fontSize: "12px",
              background: "rgba(255,255,255,0.07)",
              color: T.text.darkPrimary,
              width: "155px",
              flexShrink: 0,
              outline: "none",
              transition: "border-color 0.15s",
            }}
          />
          <div
            style={{
              width: "1px",
              height: "18px",
              background: T.border.dark,
              flexShrink: 0,
            }}
          />

          {appState.tabs.length === 0 ? (
            <span style={{ color: T.text.darkMuted, fontSize: "12px" }}>
              No tabs — click + to add one
            </span>
          ) : (
            appState.tabs.map((tab, index) => {
              const active = index === appState.activeTabIndex;
              return (
                <button
                  key={tab.id}
                  onClick={() => handleSwitchTab(tab)}
                  style={{
                    padding: "3px 10px 3px 12px",
                    border: `1px solid ${
                      active ? T.accent.main : T.border.dark
                    }`,
                    borderRadius: "6px",
                    background: active
                      ? "rgba(99,102,241,0.22)"
                      : "transparent",
                    color: active ? T.accent.light : T.text.darkSecond,
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                    fontSize: "12px",
                    fontWeight: active ? 500 : 400,
                    flexShrink: 0,
                    transition: "all 0.15s",
                    whiteSpace: "nowrap",
                  }}
                >
                  {tab.label}
                  <span
                    onClick={(e) => handleRemoveTab(e, tab)}
                    title="Close tab"
                    style={{
                      display: "flex",
                      alignItems: "center",
                      opacity: 0.45,
                      transition: "opacity 0.15s",
                      cursor: "pointer",
                      marginLeft: "2px",
                    }}
                    onMouseEnter={(e) =>
                      ((e.currentTarget as HTMLElement).style.opacity = "1")
                    }
                    onMouseLeave={(e) =>
                      ((e.currentTarget as HTMLElement).style.opacity = "0.45")
                    }
                  >
                    <Cross2Icon />
                  </span>
                </button>
              );
            })
          )}

          <button
            onClick={handleAddTab}
            title="Add workflow tab"
            style={{
              width: "28px",
              height: "28px",
              border: `1px solid ${T.border.dark}`,
              borderRadius: "6px",
              background: "transparent",
              color: T.text.darkSecond,
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
              transition: "all 0.15s",
            }}
            onMouseEnter={(e) => {
              const b = e.currentTarget;
              b.style.background = "rgba(99,102,241,0.22)";
              b.style.borderColor = T.accent.main;
              b.style.color = T.accent.light;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = "transparent";
              b.style.borderColor = T.border.dark;
              b.style.color = T.text.darkSecond;
            }}
          >
            <PlusIcon />
          </button>
        </div>

        {/* ── Main row ─────────────────────────────────────── */}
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
          {/* ── Sidebar (light) ─────────────────────────────── */}
          {appState.sidebarVisible && (
            <>
              <div
                className="pf-sidebar"
                style={{
                  width: `${sidebarWidth}px`,
                  minWidth: `${sidebarWidth}px`,
                  height: `${mainHeight}px`,
                  background: T.bg.sidebar,
                  display: "flex",
                  flexDirection: "column",
                  overflow: "hidden",
                  flexShrink: 0,
                  boxShadow: "2px 0 6px rgba(0,0,0,0.06)",
                  zIndex: 1,
                }}
              >
                {/* Tree view */}
                <div
                  style={{
                    height: `${treeHeight}px`,
                    overflow: "auto",
                    padding: "10px 8px 6px",
                    boxSizing: "border-box",
                  }}
                >
                  <div
                    style={{
                      fontSize: "10px",
                      fontWeight: 700,
                      letterSpacing: "0.08em",
                      textTransform: "uppercase",
                      color: T.text.muted,
                      padding: "0 6px 8px",
                      borderBottom: `1px solid ${T.border.light}`,
                      marginBottom: "6px",
                    }}
                  >
                    Library
                  </div>
                  <TreeView
                    treeData={treeData}
                    onFileClick={handleTreeNodeClick}
                    title="Workflow & Node Library"
                  />
                </div>

                {/* Panel resize handle — drag UP = taller panel */}
                <div
                  className="pf-drag-v"
                  onPointerDown={panelDragDown}
                  style={{
                    width: "100%",
                    height: "5px",
                    background: T.bg.dragHandle,
                    cursor: "ns-resize",
                    flexShrink: 0,
                    transition: "background 0.15s",
                  }}
                  title="Drag to resize output panel"
                />

                {/* Panel selector tabs */}
                <div
                  style={{
                    display: "flex",
                    height: `${PANEL_TABS_HEIGHT}px`,
                    flexShrink: 0,
                    background: T.bg.panelTabs,
                    borderTop: `1px solid ${T.border.light}`,
                    borderBottom: `1px solid ${T.border.light}`,
                    padding: "4px 6px",
                    gap: "2px",
                  }}
                >
                  {(["output", "log", "ai"] as const).map((panel) => {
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
                          background: active ? T.accent.glow : "transparent",
                          cursor: "pointer",
                          fontSize: "11px",
                          fontWeight: active ? 600 : 400,
                          color: active ? T.accent.text : T.text.secondary,
                          transition: "all 0.15s",
                          letterSpacing: "0.02em",
                          borderBottom: active
                            ? `2px solid ${T.accent.main}`
                            : "2px solid transparent",
                        }}
                        onMouseEnter={(e) => {
                          if (!active)
                            (e.currentTarget as HTMLElement).style.color =
                              T.text.primary;
                        }}
                        onMouseLeave={(e) => {
                          if (!active)
                            (e.currentTarget as HTMLElement).style.color =
                              T.text.secondary;
                        }}
                      >
                        {panel === "ai"
                          ? "AI"
                          : panel.charAt(0).toUpperCase() + panel.slice(1)}
                      </button>
                    );
                  })}
                </div>

                {/* Panel content */}
                <div
                  style={{
                    height: `${panelHeight}px`,
                    flexShrink: 0,
                    overflow: "auto",
                    background: T.bg.panelContent,
                  }}
                >
                  {appState.selectedPanel === "output" && (
                    <OutputPanel
                      outputData={outputData}
                      outputMime={outputMime}
                      onClear={handleClearOutput}
                      title="Output"
                      maxHeight={`${panelHeight}px`}
                    />
                  )}
                  {appState.selectedPanel === "log" && (
                    <LogPanel
                      logData={logData}
                      onClear={handleClearLog}
                      title="Log"
                      maxHeight={`${panelHeight}px`}
                    />
                  )}
                  {appState.selectedPanel === "ai" && (
                    <AIChat
                      aiData={aiData}
                      onSendMessage={handleSendAIMessage}
                      onClear={handleClearAI}
                      title="AI Assistant"
                      maxHeight={`${panelHeight}px`}
                    />
                  )}
                </div>
              </div>

              {/* Sidebar / canvas drag handle */}
              <div
                className="pf-drag-h"
                onPointerDown={sidebarDragDown}
                style={{
                  width: "5px",
                  minWidth: "5px",
                  height: `${mainHeight}px`,
                  background: T.bg.dragHandle,
                  cursor: "ew-resize",
                  flexShrink: 0,
                  transition: "background 0.15s",
                  zIndex: 1,
                }}
                title="Drag to resize sidebar"
              />
            </>
          )}

          {/* Sidebar toggle */}
          <button
            onClick={() =>
              setAppState((prev) => ({
                ...prev,
                sidebarVisible: !prev.sidebarVisible,
              }))
            }
            title={appState.sidebarVisible ? "Hide sidebar" : "Show sidebar"}
            style={{
              width: `${TOGGLE_BTN_WIDTH}px`,
              minWidth: `${TOGGLE_BTN_WIDTH}px`,
              height: `${mainHeight}px`,
              border: "none",
              borderRight: `1px solid ${T.border.light}`,
              background: T.bg.toggle,
              color: T.text.muted,
              cursor: "pointer",
              flexShrink: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: 0,
              fontSize: "9px",
              transition: "background 0.15s, color 0.15s",
            }}
            onMouseEnter={(e) => {
              const b = e.currentTarget;
              b.style.background = T.accent.glow;
              b.style.color = T.accent.text;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = T.bg.toggle;
              b.style.color = T.text.muted;
            }}
          >
            {appState.sidebarVisible ? "◀" : "▶"}
          </button>

          {/* ReactFlow canvas */}
          <div
            style={{
              flex: 1,
              height: `${mainHeight}px`,
              position: "relative",
              overflow: "hidden",
              minWidth: 0,
            }}
          >
            <SendCommandContext.Provider value={sendCommand}>
              <ReactFlow
                nodes={nodes}
                edges={styledEdges}
                onNodesChange={onNodesChangeHandler}
                onEdgesChange={onEdgesChangeHandler}
                onConnect={onConnectHandler}
                onEdgesDelete={onEdgesDelete}
                nodeTypes={NODE_TYPES}
                fitView
                style={{ background: T.bg.canvas }}
              >
                <Background
                  variant={BackgroundVariant.Dots}
                  gap={20}
                  size={1}
                  color="#cbd5e1"
                />
                <MiniMap
                  position="bottom-right"
                  nodeColor="#6366f1"
                  maskColor="rgba(241,245,249,0.88)"
                  style={{ width: 160, height: 100 }}
                />
                <Controls position="top-left" orientation="horizontal">
                  <ControlButton
                    onClick={toolbar.refresh}
                    title="Refresh graph layout"
                  >
                    <SymbolIcon />
                  </ControlButton>
                  <ControlButton onClick={toolbar.save} title="Save workflow">
                    <UploadIcon />
                  </ControlButton>
                  <ControlButton
                    onClick={toolbar.restore}
                    title="Restore workflow"
                  >
                    <DownloadIcon />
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
                    onClick={toolbar.convertCode}
                    title="Convert to Python code"
                  >
                    <CodeIcon />
                  </ControlButton>
                </Controls>
              </ReactFlow>
            </SendCommandContext.Provider>
          </div>
        </div>
      </div>
    </UpdateDataContext.Provider>
  );
}
