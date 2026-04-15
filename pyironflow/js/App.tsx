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
  ReloadIcon,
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
import SettingsPanelInline, { ControlSettings } from "./SettingsPanelInline";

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
} from "./theme";

import BoundaryPortNode from "./BoundaryPortNode";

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
      <div
        style={{
          ...ERROR_CARD_STYLE,
          minWidth: "120px",
        }}
      >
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
  boundaryPortNode: BoundaryPortNode, // ← new
};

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
  UPDATE_SETTINGS: "updateSettings",
} as const;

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
      style: {
        ...n.style,
        width,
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
    sidebarWidth: CHROME.sidebarWidthInit,
    selectedPanel: "output",
    sidebarVisible: true,
  });
  const [logPanelCollapsed, setLogPanelCollapsed] = useState(true);

  // ── Panel data ───────────────────────────────────────────────────
  const [treeData, setTreeData] = useState<TreeNode[]>([]);
  const [outputData, setOutputData] = useState<string>("");
  const [outputMime, setOutputMime] = useState<string>("[]");
  const [logData, setLogData] = useState<LogEntry[]>([]);
  const [aiData, setAIData] = useState<ChatMessage[]>([]);
  const [workflowName, setWorkflowName] = useState("");

  // ── Settings state ───────────────────────────────────────────────
  const [isEditingSettings, setIsEditingSettings] = useState(false);
  const [currentSettings, setCurrentSettings] = useState<ControlSettings>({
    debug: false,
    force_module_reload: false,
    hash_nodes: false,
    workflow_path: "",
    nodes_path: "",
    database: null,
  });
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
  const mainHeight = containerHeight - CHROME.tabBarHeight;

  const getSidebarMax = useCallback(
    () => Math.max(CHROME.sidebarWidthMin + 100, containerWidth - 100),
    [containerWidth],
  );
  const getPanelMax = useCallback(
    () =>
      Math.min(CHROME.panelHeightMax, mainHeight - CHROME.panelTabsHeight - 60),
    [mainHeight],
  );

  const [sidebarWidth, sidebarDragDown] = useSidebarDrag(
    CHROME.sidebarWidthInit,
    CHROME.sidebarWidthMin,
    getSidebarMax,
  );
  const [panelHeight, panelDragDown] = usePanelDrag(
    CHROME.panelHeightInit,
    CHROME.panelHeightMin,
    getPanelMax,
  );

  const treeHeight = Math.max(
    40,
    mainHeight - panelHeight - CHROME.panelTabsHeight - 5,
  );

  // ── Inject global CSS once ───────────────────────────────────────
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
    dbg.log("info", `NODE_TYPES keys: ${Object.keys(NODE_TYPES).join(", ")}`);  // ← ADD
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

  // ── sendCommand ──────────────────────────────────────────────────
  const sendCommand = useCallback(
    (command: string, payload = "__global__") => {
      const msg = `${command}: ${payload} - ${Date.now()}`;
      dbg.log("info", `→ ${command} | ${payload.slice(0, 80)}`);
      model.set("commands", msg);
      model.save_changes();
    },
    [model, dbg],
  );

  // ── updateData ───────────────────────────────────────────────────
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

  // ── applyGraphData ───────────────────────────────────────────────
  const applyGraphData = useCallback(
    (rawNodes: Node[], rawEdges: Edge[]) => {
      dbg.log("info", `applyGraphData: ${rawNodes.length} nodes, ${rawEdges.length} edges`);

      // ── LOG ALL EDGES ──────────────────────────────────────────────
      rawEdges.forEach((e, i) => {
        const srcIsProxy = (e.source ?? "").includes("::");
        const tgtIsProxy = (e.target ?? "").includes("::");
        dbg.log("info",
          `  edge[${i}]: ${e.source}[${e.sourceHandle}] → ${e.target}[${e.targetHandle}] ` +
          `srcProxy=${srcIsProxy} tgtProxy=${tgtIsProxy}`
        );
      });

      // ── LOG ALL NODES ──────────────────────────────────────────────
      rawNodes.forEach((n, i) => {
        dbg.log("info",
          `  node[${i}]: id="${n.id}" type="${(n as any).type ?? "?"}" ` +
          `parentId="${(n as any).parentId ?? "-"}"`
        );
      });

      const safeNodes = normaliseNodes(rawNodes);
      const safeEdges = normaliseEdges(rawEdges);
      dbg.log("info", "Calling ELK…");
      getLayoutedNodes(safeNodes, safeEdges, dbg)
        .then((layouted) => {
          if (!mountedRef.current) return;
          dbg.log("info", `ELK done: ${layouted.length} nodes`);

          // ── LOG FINAL EDGES BEING SET ──────────────────────────────
          dbg.log("info", `Setting ${safeEdges.length} edges in React Flow:`);
          safeEdges.forEach((e, i) => {
            dbg.log("info",
              `  setEdge[${i}]: ${e.source}[${e.sourceHandle}] → ${e.target}[${e.targetHandle}]`
            );
          });

          layouted.forEach((node, i) => {
            const name   = node.data?.label ?? node.id ?? "(unnamed)";
            const pos    = node.position ?? { x: 0, y: 0 };
            const width  = node.width  ?? 0;
            const height = node.height ?? 0;
            dbg.log("info", `  Node[${i}]: name="${name}" id="${node.id}" pos=(${pos.x}, ${pos.y}) size=${width}x${height}`);
          });

          setNodes(layouted);
          setEdges(safeEdges);
        })
        .catch((err: unknown) => {
          const msg   = err instanceof Error ? err.message : String(err);
          const stack = err instanceof Error ? (err.stack ?? "") : "";
          dbg.log("error", `ELK failed: ${msg}`);
          dbg.log("error", `ELK stack: ${stack.split("\n").slice(0, 5).join(" | ")}`);
          dbg.show();
          if (!mountedRef.current) return;
          setNodes(safeNodes);
          setEdges(safeEdges);
        });
    },
    [dbg],
  );

  // ── Model listeners ──────────────────────────────────────────────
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
          `app_state: ${incoming.tabs?.length ?? 0} tabs, active=${incoming.activeTabIndex}`,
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

    const onSettingsData = () => {
      try {
        const raw = model.get("settings_data");
        if (!raw || raw === "{}" || raw === "") return;
        const rawData = JSON.parse(raw);
        // Convert None (null) from backend to false for boolean fields
        const settings: ControlSettings = {
          debug: rawData.debug ?? false,
          force_module_reload: rawData.force_module_reload ?? false,
          hash_nodes: rawData.hash_nodes ?? false,
          workflow_path: rawData.workflow_path ?? "",
          nodes_path: rawData.nodes_path ?? "",
          database: rawData.database ?? null,
        };
        setCurrentSettings(settings);
        dbg.log(
          "info",
          `Settings loaded: debug=${settings.debug}, force_module_reload=${settings.force_module_reload}`,
        );
      } catch (e) {
        dbg.log("error", `onSettingsData: ${e}`);
      }
    };

    model.on("change:mydata", onMyData);
    model.on("change:tree_data", onTreeData);
    model.on("change:output_data", onOutputData);
    model.on("change:output_mime", onOutputMime);
    model.on("change:log_data", onLogData);
    model.on("change:ai_data", onAIData);
    model.on("change:app_state", onAppState);
    model.on("change:settings_data", onSettingsData);

    dbg.log("info", "Reading initial traitlet values…");
    onMyData();
    onTreeData();
    onOutputData();
    onOutputMime();
    onLogData();
    onAIData();
    onAppState();
    onSettingsData();
    dbg.log("info", "Initial read complete");

    return () => {
      model.off("change:mydata", onMyData);
      model.off("change:tree_data", onTreeData);
      model.off("change:output_data", onOutputData);
      model.off("change:output_mime", onOutputMime);
      model.off("change:log_data", onLogData);
      model.off("change:ai_data", onAIData);
      model.off("change:app_state", onAppState);
      model.off("change:settings_data", onSettingsData);
    };
  }, [model, applyGraphData, dbg]);

  useEffect(() => {
    const onUnhandledRejection = (e: PromiseRejectionEvent) => {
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
    window.addEventListener("unhandledrejection", onUnhandledRejection);
    return () =>
      window.removeEventListener("unhandledrejection", onUnhandledRejection);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dbg]);

  // ── ReactFlow handlers ───────────────────────────────────────────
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
        `${params.source}/${params.sourceHandle} > ${params.target}/${params.targetHandle}`,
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

  // ── Tree / tab / panel handlers ──────────────────────────────────
  const handleTreeNodeClick = useCallback(
    (node: TreeNode) => {
      dbg.log("info", `Tree click: ${node.type} | ${node.name}`);
      if (node.type === "function") {
        if (node.importPath)
          sendCommand("add_node", `${node.importPath}:${node.name}`);
      } else if (node.type === "file") {
        if (node.path.endsWith(".json"))
          sendCommand("loadWorkflowFile:", node.name);
        else if (node.path.endsWith(".py"))
          sendCommand("get_module_functions", node.path);
      }
    },
    [sendCommand, dbg],
  );

  const handleRefreshTree = useCallback(() => {
    dbg.log("info", "Refresh tree");
    sendCommand("refreshTree", "");
  }, [sendCommand, dbg]);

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

  const handleSaveSettings = useCallback(
    (settings: ControlSettings) => {
      sendCommand(CMD.UPDATE_SETTINGS, JSON.stringify(settings));
    },
    [sendCommand],
  );

  const handleOpenSettings = useCallback(() => {
    sendCommand("getSettings", "");
    setAppState((prev) => ({ ...prev, selectedPanel: "settings" }));
  }, [sendCommand]);

  // State for code generation options (shared with OutputPanel)
  const [groupStyle, setGroupStyle] = useState<"list" | "decorator">(
    "decorator",
  );
  const [inlineLocalNodes, setInlineLocalNodes] = useState(true);

  const handleRegenerateCode = useCallback(
    (groupStyle: "list" | "decorator", inlineLocalNodes: boolean) => {
      sendCommand(
        "regenerate_code_with_options",
        JSON.stringify({ groupStyle, inlineLocalNodes }),
      );
    },
    [sendCommand],
  );

  const toolbar = useMemo(
    () => ({
      refresh: () => sendCommand(CMD.REFRESH_GRAPH_VIEW),
      save: () => sendCommand(CMD.SAVE_FLOW),
      restore: () => sendCommand(CMD.RESTORE_FLOW),
      clear: () => sendCommand(CMD.CLEAR_FLOW),
      group: () => sendCommand(CMD.GROUP_NODES),
      convertCode: () =>
        sendCommand(
          "regenerate_code_with_options",
          JSON.stringify({ groupStyle, inlineLocalNodes }),
        ),
    }),
    [sendCommand, groupStyle, inlineLocalNodes],
  );

  const styledEdges = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        id: String(e.id),
        style: { stroke: EDGE.stroke, strokeWidth: EDGE.strokeWidth },
        markerEnd: { type: "arrowclosed" as const, color: EDGE.markerColor },
      })),
    [edges],
  );

  // ── Render ───────────────────────────────────────────────────────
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
          fontFamily: FONT.family,
          overflow: "hidden",
          boxSizing: "border-box",
          background: SURFACE.canvas,
        }}
      >
        {/* ── Tab Bar ───────────────────────────────────────── */}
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
          <input
            type="text"
            placeholder="Workflow name…"
            value={workflowName}
            onChange={(e) => setWorkflowName(e.target.value)}
            onKeyDown={handleWorkflowNameKeyDown}
            onFocus={(e) => (e.target.style.borderColor = COLOR.accent)}
            onBlur={(e) => (e.target.style.borderColor = BORDER.darkMedium)}
            style={{
              padding: "4px 9px",
              border: `1px solid ${BORDER.darkMedium}`,
              borderRadius: "6px",
              fontSize: `${FONT.baseUI}px`,
              background: "rgba(255,255,255,0.07)",
              color: TEXT.darkPrimary,
              width: "155px",
              flexShrink: 0,
              outline: "none",
              transition: "border-color 0.15s",
            }}
          />

          {/* Save/Load buttons */}
          <button
            onClick={toolbar.save}
            title="Save workflow"
            style={{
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
            }}
            onMouseEnter={(e) => {
              const b = e.currentTarget;
              b.style.background = "rgba(99,102,241,0.22)";
              b.style.borderColor = COLOR.accent;
              b.style.color = COLOR.accentLight;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = "transparent";
              b.style.borderColor = BORDER.dark;
              b.style.color = TEXT.darkSecond;
            }}
          >
            <UploadIcon />
            <span>Save</span>
          </button>
          <button
            onClick={toolbar.restore}
            title="Load workflow"
            style={{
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
            }}
            onMouseEnter={(e) => {
              const b = e.currentTarget;
              b.style.background = "rgba(99,102,241,0.22)";
              b.style.borderColor = COLOR.accent;
              b.style.color = COLOR.accentLight;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = "transparent";
              b.style.borderColor = BORDER.dark;
              b.style.color = TEXT.darkSecond;
            }}
          >
            <DownloadIcon />
            <span>Load</span>
          </button>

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
            appState.tabs.map((tab, index) => {
              const active = index === appState.activeTabIndex;
              return (
                <button
                  key={tab.id}
                  onClick={() => handleSwitchTab(tab)}
                  style={{
                    padding: "3px 10px 3px 12px",
                    border: `1px solid ${active ? COLOR.accent : BORDER.dark}`,
                    borderRadius: "6px",
                    background: active
                      ? "rgba(99,102,241,0.22)"
                      : "transparent",
                    color: active ? COLOR.accentLight : TEXT.darkSecond,
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                    fontSize: `${FONT.baseUI}px`,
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
              border: `1px solid ${BORDER.dark}`,
              borderRadius: "6px",
              background: "transparent",
              color: TEXT.darkSecond,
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
              b.style.borderColor = COLOR.accent;
              b.style.color = COLOR.accentLight;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = "transparent";
              b.style.borderColor = BORDER.dark;
              b.style.color = TEXT.darkSecond;
            }}
          >
            <PlusIcon />
          </button>
        </div>

        {/* ── Main row ──────────────────────────────────────── */}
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
          {/* ── Sidebar ───────────────────────────────────── */}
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
                {/* Tree */}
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
                      fontSize: `${FONT.tinyUI + 1}px`,
                      fontWeight: 700,
                      letterSpacing: "0.08em",
                      textTransform: "uppercase",
                      color: TEXT.muted,
                      padding: "0 6px 8px",
                      borderBottom: `1px solid ${BORDER.light}`,
                      marginBottom: "6px",
                    }}
                  >
                    Library
                  </div>
                  <TreeView
                    treeData={treeData}
                    onFileClick={handleTreeNodeClick}
                    onRefresh={handleRefreshTree}
                    title="Workflow & Node Library"
                  />
                </div>

                {/* Panel resize handle */}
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

                {/* Panel selector tabs */}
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
                  {(["output", "log", "ai", "settings"] as const).map(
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
                            : panel.charAt(0).toUpperCase() + panel.slice(1)}
                        </button>
                      );
                    },
                  )}
                </div>

                {/* Panel content */}
                <div
                  style={{
                    height: `${panelHeight}px`,
                    flexShrink: 0,
                    overflow: "hidden",
                    background: SURFACE.panelContent,
                    display: "flex",
                    flexDirection: "column",
                  }}
                >
                  {appState.selectedPanel === "output" && (
                    <div style={{ height: "100%", overflow: "auto" }}>
                      <OutputPanel
                        outputData={outputData}
                        outputMime={outputMime}
                        onClear={handleClearOutput}
                        onRegenerateCode={handleRegenerateCode}
                        title="Output"
                        maxHeight={`${panelHeight}px`}
                        groupStyle={groupStyle}
                        setGroupStyle={setGroupStyle}
                        inlineLocalNodes={inlineLocalNodes}
                        setInlineLocalNodes={setInlineLocalNodes}
                      />
                    </div>
                  )}
                  {appState.selectedPanel === "log" && (
                    <div style={{ height: "100%", overflow: "auto" }}>
                      <LogPanel
                        logData={logData}
                        onClear={handleClearLog}
                        title="Log"
                        maxHeight={`${panelHeight}px`}
                      />
                    </div>
                  )}
                  {appState.selectedPanel === "ai" && (
                    <div style={{ height: "100%", overflow: "auto" }}>
                      <AIChat
                        aiData={aiData}
                        onSendMessage={handleSendAIMessage}
                        onClear={handleClearAI}
                        title="AI Assistant"
                        maxHeight={`${panelHeight}px`}
                      />
                    </div>
                  )}
                  {appState.selectedPanel === "settings" && (
                    <div style={{ height: "100%", overflow: "auto" }}>
                      <SettingsPanelInline
                        currentSettings={currentSettings}
                        onSave={handleSaveSettings}
                        isEditing={isEditingSettings}
                        onEdit={() => setIsEditingSettings(true)}
                        onCancel={() => setIsEditingSettings(false)}
                      />
                    </div>
                  )}
                </div>

                {/* Log panel (collapsible) */}
                <div
                  style={{
                    flexShrink: 0,
                    borderTop: `1px solid ${BORDER.light}`,
                  }}
                >
                  {/* collapsed state */}
                  {logPanelCollapsed ? (
                    <div
                      onClick={() => setLogPanelCollapsed(false)}
                      style={{
                        height: "28px",
                        background: SURFACE.logCollapsed,
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        padding: "0 10px",
                        borderBottom: `1px solid ${BORDER.light}`,
                      }}
                      title="Click to show debug log"
                    >
                      <span
                        style={{
                          fontSize: `${FONT.smallUI}px`,
                          color: TEXT.muted,
                          fontWeight: 600,
                        }}
                      >
                        Debug Log
                      </span>
                      <PlusIcon style={{ transform: "rotate(90deg)" }} />
                    </div>
                  ) : (
                    /* expanded state */
                    <div
                      style={{
                        height: "150px",
                        display: "flex",
                        flexDirection: "column",
                      }}
                    >
                      {/* header */}
                      <div
                        onClick={() => setLogPanelCollapsed(true)}
                        style={{
                          height: "28px",
                          background: SURFACE.logCollapsed,
                          cursor: "pointer",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          padding: "0 10px",
                          borderBottom: `1px solid ${BORDER.light}`,
                        }}
                        title="Click to hide debug log"
                      >
                        <span
                          style={{
                            fontSize: `${FONT.smallUI}px`,
                            color: TEXT.muted,
                            fontWeight: 600,
                          }}
                        >
                          Debug Log
                        </span>
                        <Cross2Icon />
                      </div>
                      {/* content */}
                      <div
                        style={{
                          height: "calc(100% - 28px)",
                          overflow: "auto",
                        }}
                      >
                        <LogPanel
                          logData={logData}
                          onClear={handleClearLog}
                          title=""
                          maxHeight="100%"
                          autoScroll={true}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Sidebar / canvas drag handle */}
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
              const b = e.currentTarget;
              b.style.background = COLOR.accentGlow;
              b.style.color = COLOR.accentText;
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = SURFACE.toggle;
              b.style.color = TEXT.muted;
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
                <Controls position="top-right" orientation="horizontal">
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
