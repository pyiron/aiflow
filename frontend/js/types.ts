/**
 * types.ts
 * --------
 * Single source of truth for all TypeScript interfaces in PyironFlow.
 *
 * Mirrors the Python dataclasses/dicts that the backend serialises into
 * the traitlets:
 *
 *   mydata      → { nodes: GuiNode[], edges: GuiEdge[] }
 *   tree_data   → TreeNode[]
 *   log_data    → LogEntry[]
 *   ai_data     → ChatMessage[]
 *   app_state   → AppState
 *
 * Keep this file as the authoritative reference — if the Python backend
 * changes a field name, update it here first and let TypeScript errors
 * guide the rest.
 */

// ---------------------------------------------------------------------------
// Graph — nodes
// ---------------------------------------------------------------------------

/**
 * Styling applied to a GuiNode.
 * Mirrors Python's GuiStyle dataclass.
 */
export interface NodeStyle {
  backgroundColor?: string;
  height: number;
  width: number;
  padding: number;
  border?: string;
  borderRadius?: string;
}

/**
 * The data payload inside a GuiNode.
 * Mirrors Python's GuiData dataclass.
 *
 * The index signature `[key: string]: unknown` is required so that
 * NodeData is assignable to ReactFlow's generic `Node<Record<string, unknown>>`
 * constraint.
 */
export interface NodeData {
  label: string;

  /** Output port names (right-hand side handles), including the implicit "self" */
  source_labels: string[];

  /** Input port names (left-hand side handles) */
  target_labels: string[];

  import type { WidgetSpec } from "./widgets";
import_path?: string;

  /**
   * Current values of input ports.
   * "NotData" means no value assigned yet.
   * "NonPrimitive" means the value cannot be serialised to JSON
   * (e.g. numpy arrays, node references).
   */
  target_values: (
    | string
    | number
    | boolean
    | null
    | "NotData"
    | "NonPrimitive"
  )[];

  /**
   * Type strings for input ports.
   * "NonPrimitive" means the type is not editable via a text input.
   */
  target_types: string[];

  /** Current values of output ports */
  source_values: (
    | string
    | number
    | boolean
    | null
    | "NotData"
    | "NonPrimitive"
  )[];

  /** Type strings for output ports */
  source_types: string[];

  /** Whether this GroupNode is expanded to show its children */
  expanded: boolean;

  /** True when this node is a GroupNode (has a subgraph) */
  is_group: boolean;

  /** Parallel array to target_labels — true when a port has an incoming edge */
  target_connected: boolean[];

  /**
   * Execution state of the last run — a core.node.NodeStatus value.  Arrives
   * inside a full mydata push; while a run is in flight it is overwritten in
   * place from the incremental `node_status` traitlet.
   */
  status?: string;

  /**
   * Parallel array to target_labels — the name of the PortList declaration a
   * dynamic port belongs to, or null for an ordinary static port.
   *
   * PortList declarations themselves are NOT in target_labels: they carry the
   * child labels rather than a value, so they get no row and no handle.
   */
  target_portlist?: (string | null)[];

  /**
   * Parallel array to target_labels — the control a port is drawn as (a slider,
   * a choice, …) with its limits already read from the node's other ports, or
   * null for an ordinary editor.
   */
  target_widgets?: (WidgetSpec | null)[];

  /**
   * Ordered PortList declaration names on this node.  Non-empty means the node
   * accepts a variable number of inputs, which is what shows the "+" button.
   */
  portlist_names?: string[];

  // Required by ReactFlow's generic Node<T> constraint
  [key: string]: unknown;
}

/**
 * A single node in the ReactFlow canvas.
 * Mirrors Python's GuiNode dataclass.
 */
export interface GraphNode {
  id: string;
  data: NodeData;
  position: { x: number; y: number };
  style?: NodeStyle;
  /** "left" for all standard nodes */
  targetPosition?: string;
  /** "right" for all standard nodes */
  sourcePosition?: string;
  /** Always "customNode" unless overridden */
  type?: string;
  /** Set when this node is a child of a GroupNode */
  parentId?: string;
  /** "parent" when parentId is set, so the child is clipped to the group */
  extent?: "parent" | string;
}

// ---------------------------------------------------------------------------
// Graph — edges
// ---------------------------------------------------------------------------

/**
 * A directed edge between two node handles.
 * Mirrors Python's Edge / GuiEdge dict.
 *
 * Note: Python sends integer IDs; ReactFlow requires string IDs.
 * The JS layer coerces: edge.id = String(raw.id)
 */
export interface GraphEdge {
  /** String form of the integer index assigned by Python */
  id: string;
  source: string;
  target: string;
  sourceHandle: string;
  targetHandle: string;
  style?: {
    strokeWidth: number;
    stroke: string;
  };
}

// ---------------------------------------------------------------------------
// Tree view
// ---------------------------------------------------------------------------

/**
 * A file or directory entry in the sidebar tree.
 * Mirrors the dict produced by gui_utilities.get_file_tree().
 */
export interface TreeNode {
  name: string;
  /** Absolute filesystem path */
  path: string;
  type: "file" | "directory" | "function";
  /** Present when type === "directory" */
  children?: TreeNode[];
  /** File extension (e.g., ".py", ".json") */
  extension?: string;
  /** Present when type === "file" and .py extension */
  functions?: FunctionNode[];
  /** Whether this file/directory is expanded */
  expanded?: boolean;
  /** Subtype for special handling; `"hint"` is a note row with nothing
   *  behind it (its text is `name`, its explanation `errorMessage`). */
  nodeType?: "file" | "directory" | "function" | "class" | "error" | "remote" | "hint";
  /** Import path for function nodes */
  importPath?: string;
  /** Decorator name for function nodes */
  decorator?: string;
  /** The node's sim-atlas id, when it has one. */
  atlasId?: string;
  /** Error state flag */
  hasError?: boolean;
  /** Error message for display */
  errorMessage?: string;
  /** Error details from backend */
  error?: string;
  /** "workflow" when this file node is a saved workflow (set by Python tree builder) */
  fileType?: string;
  /** The source a server returned with a node that is not installed, shown
   *  in `RemoteNodeDialog`; never run in place. */
  source?: string;
  /** On a search hit of a node a server holds that is not installed: `false`,
   *  with the server, its install hint and whether the custom package can take
   *  it.  Such a node is offered through `RemoteNodeDialog`, never added as is. */
  installed?: boolean;
  server?: string;
  installHint?: string;
  canUseLocally?: boolean;
  /** sha256 of `source`, sent back when the user confirms "Use locally". */
  sourceSha256?: string;
  /** Which top-level section this is the root of, set by `_refresh_tree_data`.
   *  Only the section roots carry it; the sidebar inherits it downwards.  It
   *  decides which folder actions a directory gets — a workflow folder is a
   *  plain directory, a node folder is a Python package. */
  section?: TreeSection;
  /** Nodes section only, set by `_nodes_section` from `NodeDiscovery`:
   *  whether the entry may be changed (created in, edited, renamed,
   *  deleted).  True only inside the `custom_nodes` package; installed
   *  libraries are read-only.  The section holds one directory per library
   *  (`library` set), its packages as directories and its node modules as
   *  `.py` files (`module` set). */
  writable?: boolean;
  /** On a library's own entry: the library's import name. */
  library?: string;
  /** On a node module's entry: its import name. */
  module?: string;
  /** Which catalogs hold this node, set by `aiflow.discovery.sources.availability`. */
  availability?: NodeAvailability;
  /** Sentence for the badge's tooltip, composed in Python so it can name the
   *  catalogs it is talking about. */
  availabilityDetail?: string;
  /** Labels of the catalogs that returned this node, first one first. */
  origins?: string[];
}

/** Sections of the sidebar tree.  A node with no section (the remote catalog
 *  results) is read-only: it has no directory on disk to act on. */
export type TreeSection = "workflow" | "nodes";

/** Which catalogs hold a node.  `"synced"` is both, agreeing on the node's
 *  content hash; `"differs"` is both with the two copies deviating.
 *
 *  Positive evidence only: the remote leg is capped at one page of results,
 *  so `"local"` means "not among the remote matches we saw", not "not there". */
export type NodeAvailability = "local" | "remote" | "synced" | "differs";

export interface FunctionNode {
  name: string;
  path: string;
  type: "function";
  /** `"remote"` on a catalog search hit, which has no file behind it. */
  nodeType: "function" | "class" | "error" | "remote";
  importPath?: string;
  decorator?: string;
  /** The node's sim-atlas id, when it has one. */
  atlasId?: string;
  error?: string;
  /** The source a server returned with a node that is not installed, shown
   *  in `RemoteNodeDialog`; never run in place. */
  source?: string;
  /** On a search hit of a node a server holds that is not installed: `false`,
   *  with the server, its install hint and whether the custom package can take
   *  it.  Such a node is offered through `RemoteNodeDialog`, never added as is. */
  installed?: boolean;
  server?: string;
  installHint?: string;
  canUseLocally?: boolean;
  /** sha256 of `source`, sent back when the user confirms "Use locally". */
  sourceSha256?: string;
  /** Which catalogs hold this node, set by `aiflow.discovery.sources.availability`. */
  availability?: NodeAvailability;
  /** Sentence for the badge's tooltip, composed in Python. */
  availabilityDetail?: string;
  /** Labels of the catalogs that returned this node, first one first. */
  origins?: string[];
}

// ---------------------------------------------------------------------------
// Log panel
// ---------------------------------------------------------------------------

/**
 * A single structured log entry.
 * Mirrors the dicts written by PyironFlowWidget._add_log_entry().
 *
 * Python sends: "info" | "warning" | "error"
 * "debug" is included here for forward compatibility but is not yet
 * emitted by the backend.
 */
export type LogLevel = "info" | "warning" | "error" | "debug";

export interface LogEntry {
  /** ISO-8601 timestamp string */
  timestamp: string;
  level: LogLevel;
  message: string;
}

// ---------------------------------------------------------------------------
// Database panel
// ---------------------------------------------------------------------------

/** A single row from the node database, serialised for the frontend. */
export interface DbRow {
  id: number;
  /** Truncated display hash (first 16 chars + "...") */
  hash: string;
  hash_full: string;
  qualname: string;
  module: string;
  version: string;
  user: string;
  /** ISO-8601 timestamp string */
  start_time: string;
  /** Execution time in seconds */
  cpu_time: number;
  has_output: boolean;
  /** Size of the stored HDF5 output file in bytes, null when there is no output file. */
  file_size: number | null;
  is_terminal: boolean;
  /** Hash of the upstream executor node (e.g. SlurmExecutor), empty string if none. */
  executor: string;
  /**
   * Cores the batch job asked for (cores × threads_per_core), read off the
   * executor's own row; null when the database cannot say.
   */
  cores: number | null;
  /** GPUs the executor was configured with; null when the database cannot say. */
  gpus: number | null;
  /** Hash of the sweep that ran this row as one of its cells; "" for any other row. */
  master_hash: string;
  /** How many cell rows name this row as their master — > 0 only for a sweep. */
  n_cells: number;
  /**
   * Lifecycle of the row: "Submitted" for a node handed to a queue and not yet
   * collected, "" for a finished one.  Always "" on a database whose table has
   * no status column, so the queue fields below stay empty there too.
   */
  status: string;
  /** Scheduler job id of a submitted node, null when it is not known. */
  queue_id: number | null;
  /** Live scheduler state of that job ("running", "pending", …); "" if unknown. */
  queue_status: string;
  /**
   * How the job ended, from the accounting record, for a job the live queue no
   * longer lists and that wrote no result ("OUT_OF_MEMORY", "TIMEOUT", …).
   * Empty whenever the job is still running, its result is ready, or the
   * scheduler remembers nothing about it — "gone" on its own cannot tell a job
   * that finished this morning from one that was killed, and that difference
   * is the only thing worth reading in this column.
   */
  final_state: string;
  /** True once the compute job has written its result, before anyone collects it. */
  result_ready: boolean;
}

/** Shape of the db_data traitlet payload. */
export interface DbData {
  status: "ok" | "no_db";
  rows: DbRow[];
  /** Tabular data produced by "→ DF"; present only after that button is clicked. */
  df_table?: { columns: string[]; rows: unknown[][] };
}

// ---------------------------------------------------------------------------
// AI chat panel
// ---------------------------------------------------------------------------

/**
 * A single message in the AI chat history.
 * Mirrors the dicts written to the ai_data traitlet.
 */
export interface ChatMessage {
  /** Unique string ID (typically String(Date.now())) */
  id: string;
  /**
   * "tool" is one graph tool call the assistant made; "confirm" is a
   * destructive one waiting for the user to approve it; "thinking" is a step
   * of the agent's own reasoning, streamed while the run is still going.
   */
  role: "user" | "assistant" | "system" | "tool" | "confirm" | "thinking";
  content: string;
  /** ISO-8601 timestamp string */
  timestamp: string;

  /** LLM reasoning content (optional, for assistant messages) */
  reasoning?: string;

  /** Debug information (optional, shown when debug mode is enabled) */
  debugInfo?: string;

  /** Whether this message's reasoning/debug section is expanded */
  isExpanded?: boolean;

  /** Name of the graph tool, for "tool" and "confirm" messages */
  tool?: string;
  /** The tool's arguments, JSON-encoded, with any `code` lifted out */
  toolArgs?: string;
  /**
   * Python source carried by this message — the workflow the assistant wrote.
   * Python pulls it out of the tool arguments and formats it with black, so
   * the panel can render it as a listing instead of a one-line JSON string.
   * Every message that has one is a version the user can go back to.
   */
  code?: string;
  /** What the tool returned; absent while the call is still running */
  toolResult?: string;
  /** Identifies the waiting call, echoed back with the ai_confirm command */
  pendingId?: string;
  /**
   * Feedback about the panel's own buttons ("Saved as …", "Could not load …")
   * rather than part of the conversation. Shown like any other system line,
   * but left out of the transcript Python writes to disk.
   */
  ephemeral?: boolean;
  /**
   * Progress marker on a system message, or the fate of a confirmation.
   * A "pending" confirm message is the only one whose buttons are live;
   * "stopped" is one the run ended without an answer to.
   */
  status?:
    | "running"
    | "ok"
    | "warn"
    | "error"
    | "pending"
    | "approved"
    | "declined"
    | "stopped";
}

/**
 * Shape of the ai_state traitlet: what the assistant is doing right now.
 * Drives the chat's control bar and its Stop button.
 */
export interface AIState {
  /** True between ai_request and the run finishing */
  running?: boolean;
  /** The settings the panel shows; mirrors AssistantConfig.to_dict() */
  config?: AIConfig;
  /** Saved conversations that can be loaded back, newest first */
  conversations?: string[];
  /** The same chats with the metadata the History tab lists them by */
  history?: ConversationEntry[];
  /** Which saved chat the panel is currently writing to, if any */
  conversation?: string;
  /** The installed engines, by harness name, each with the models it suggests */
  models?: Record<string, string[]>;
  /** Whether the chosen model works; mirrors workflow_assistant.check_model */
  model_check?: ModelCheck;
}

/**
 * One past chat session, as the History tab lists it.
 * Mirrors a row of workflow_assistant.conversation_entries().
 */
export interface ConversationEntry {
  /** File stem under AI_STORAGE/conversations — the handle for every command */
  name: string;
  /** What the chat opened with, so a row says what was asked */
  title?: string;
  /** ISO-8601, when the session started and when it was last written */
  created?: string;
  saved?: string;
  /** How many messages the transcript holds */
  messages?: number;
  /** How many distinct workflows it produced; they are numbered v1 … vN */
  workflows?: number;
  /** The run's scratch directory, deleted along with the chat */
  session_dir?: string;
}

/**
 * Python's verdict on the model in the control bar.
 *
 * `model`/`harness` say what the verdict was reached for: the panel asks one
 * round trip behind the user's typing, so it has to recognise a stale answer.
 */
export interface ModelCheck {
  /** "ok" suggested by the engine · "replaced" the engine will send something
   *  else · "invalid" the engine cannot be used · "unchecked" cannot be known */
  status?: "ok" | "replaced" | "invalid" | "unchecked";
  message?: string;
  /** The model that will actually be sent */
  effective?: string;
  model?: string;
  harness?: string;
}

/**
 * The assistant's settings, as persisted under AI_SETTINGS.
 * Mirrors pyiron_ai.workflow_assistant.AssistantConfig.
 */
export interface AIConfig {
  /** Which engine runs the request: a harness name, a key of AIState.models */
  harness?: string;
  model?: string;
  /** "create" starts from an empty canvas, "edit" changes what is on it */
  mode?: "create" | "edit";
  /** How far the generated workflow is checked before it is applied */
  verify?: "constructs" | "executes";
  /** How many repair turns the assistant may spend on a failing workflow */
  max_repairs?: number;
  /** Whether the model may call graph tools */
  use_tools?: boolean;
  exec_timeout_s?: number;
  agent_timeout_s?: number;
  max_budget_usd?: number;
  /** After validation, ask the model to fix C1/C2 graph layout violations */
  optimize?: boolean;
}

// ---------------------------------------------------------------------------
// Tab bar
// ---------------------------------------------------------------------------

/**
 * Lightweight tab descriptor pushed by Python via the app_state traitlet.
 *
 * Intentionally does NOT contain nodes/edges — graph data arrives
 * separately via the mydata traitlet.  Keeping tabs lightweight means
 * switching tabs is instant (no re-serialisation of the full graph).
 */
export interface WorkflowTab {
  /** String form of the tab's integer index, e.g. "0", "1" */
  id: string;
  /** The Graph.label value, e.g. "Workflow" or "Workflow_1" */
  label: string;
  /** Whether this graph's results are written to the database.  Per graph,
   *  not global: Graph._recording_enabled is what core/executor consults. */
  recording?: boolean;

  /** A run is in flight in this tab — which may well not be the tab in
   *  front, since each tab runs its own workflow independently. */
  running?: boolean;

  /** That run is waiting on work handed to an executor.  Closing such a tab
   *  lets go of the driver and leaves the queued job alone, so it needs no
   *  confirmation; closing a plain local run throws the work away and does. */
  queued?: boolean;
}

/** Whether results are being stored at all, and where — see _storage_state. */
export interface StorageState {
  /** A database is attached.  Recording on with nothing attached stores nothing. */
  connected: boolean;
  /** Human-readable target, e.g. "postgresql me@host:5433/pyiron (nodes)". */
  label: string;
}

/** One directory a workflow can be saved to or loaded from. */
export interface WorkflowRoot {
  name: string;
  path: string;
}

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------

/**
 * The top-level application state pushed by Python via app_state.
 * Also used as the React state shape for the App component.
 */
export interface AppState {
  /** Ordered list of open workflow tabs */
  tabs: WorkflowTab[];

  /** Zero-based index of the currently displayed tab */
  activeTabIndex: number;

  /** Sidebar width in pixels (default 280) */
  sidebarWidth: number;

  /** Which panel is visible in the lower sidebar */
  selectedPanel: "flow" | "ai" | "db" | "migrate";

  /** Whether the sidebar is currently shown */
  sidebarVisible: boolean;

  /** Database storage target, pushed by Python */
  storage?: StorageState;

  /** Directories Save/Load can target — the tree's top-level sections */
  roots?: WorkflowRoot[];

  /** The directory the next Save writes to (session-only, never persisted) */
  saveRoot?: string;
}

// ---------------------------------------------------------------------------
// Widget model
// ---------------------------------------------------------------------------

/**
 * Typed interface for the anywidget model object passed to App.tsx.
 *
 * Each overload of get() / set() corresponds to one traitlet defined
 * in aiflow/gui/reactflow.py :: ReactFlowWidget.
 *
 * Using overloaded signatures gives precise return types at call sites
 * instead of a generic `string`.
 */
export interface WidgetModel {
  // ── Python → JS (read) ────────────────────────────────────────────
  /** Serialised {nodes: GuiNode[], edges: GuiEdge[], date: string} */
  get(key: "mydata"): string;
  /** Serialised {label: NodeStatus} — pushed incrementally during a run */
  get(key: "node_status"): string;
  /** Serialised TreeNode[] */
  get(key: "tree_data"): string;
  /** Plain-text output */
  get(key: "output_data"): string;
  /** Serialised LogEntry[] */
  get(key: "log_data"): string;
  /** Serialised ChatMessage[] */
  get(key: "ai_data"): string;
  /** Serialised AIState */
  get(key: "ai_state"): string;
  /** Serialised RunState — {running, node} for the toolbar's Run/Stop swap */
  get(key: "run_state"): string;
  /** Serialised {tabs: WorkflowTab[], activeTabIndex: number} */
  get(key: "app_state"): string;
  /** Serialised ControlSettings */
  get(key: "settings_data"): string;
  /** Serialised MIME output bundle */
  get(key: "output_mime"): string;
  /** Serialised BrowseResult — one directory listing for a path picker */
  get(key: "browse_data"): string;
  /** Serialised SettingsStatus — presence/origin of a secret, never its value */
  get(key: "settings_status"): string;
  /** Serialised NodeLibraryItem[] */
  get(key: "available_nodes"): string;
  /** Serialised DbData */
  get(key: "db_data"): string;

  // ── JS → Python (write) ──────────────────────────────────────────
  /** "command: payload - timestamp" */
  set(key: "commands", value: string): void;
  /** Serialised ReactFlow Node[] — mirror kept for Python inspection */
  set(key: "nodes", value: string): void;
  /** Serialised ReactFlow Edge[] — mirror kept for Python inspection */
  set(key: "edges", value: string): void;

  save_changes(): void;

  // ── Event subscription ────────────────────────────────────────────
  on(event: `change:${string}`, callback: () => void): void;
  off(event: `change:${string}`, callback: () => void): void;
}

// ---------------------------------------------------------------------------
// Utility / helper types
// ---------------------------------------------------------------------------

/**
 * Panel identifier union — exported so panel-switching logic is type-safe
 * across App.tsx, OutputPanel.tsx, LogPanel.tsx, AIChat.tsx.
 */
export type PanelId = AppState["selectedPanel"];

/**
 * The function signature exposed via UpdateDataContext.
 * Called by CustomNode when the user edits an input port value.
 */
export type UpdateDataFn = (
  /** The node's id / label */
  nodeLabel: string,
  /** Zero-based index into target_values / target_labels */
  handleIndex: number,
  /** The new value entered by the user */
  newValue: unknown,
  /**
   * The port's label.  Preferred over handleIndex when addressing the Python
   * side: rows are the *visible* ports, which is not the same sequence as
   * node.inputs.ports once hidden PortList declaration ports exist.
   */
  handleLabel?: string,
) => void;

/**
 * Available node descriptor — populated from available_nodes traitlet.
 * Used for future autocomplete / node-picker UI.
 */
export interface NodeLibraryItem {
  name: string;
  /** Dotted Python module path, e.g. "my_pkg.my_node" */
  path: string;
  description?: string;
  inputs?: { name: string; type: string }[];
  outputs?: { name: string; type: string }[];
}

/**
 * The function signature for sending commands to Python.
 * Provided via SendCommandContext so CustomNode does not need useModel().
 */
export type SendCommandFn = (command: string, payload?: string) => void;
