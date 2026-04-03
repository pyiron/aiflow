// TypeScript type definitions for PyironFlow JavaScript UI
// These interfaces mirror the data structures used in the Python backend

/**
 * Represents a node or edge in the workflow graph
 */
export interface GraphNode {
  id: string;
  data: NodeData;
  position: { x: number; y: number };
  style?: NodeStyle;
  targetPosition?: string;
  sourcePosition?: string;
  type?: string;
  parentId?: string;
  extent?: string;
}

/**
 * Data associated with a graph node
 */
export interface NodeData {
  label: string;
  source_labels: string[];
  target_labels: string[];
  import_path?: string;
  target_values: (string | number | boolean | "NonPrimitive")[];
  target_types: string[];
  source_values: (string | number | boolean | "NotData")[];
  source_types: string[];
  expanded: boolean;
  is_group: boolean;
  target_connected: boolean[];
}

/**
 * Styling information for a node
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
 * Represents an edge connecting two nodes
 */
export interface GraphEdge {
  id: number | string;
  source: string;
  target: string;
  sourceHandle: string;
  targetHandle: string;
  style?: { strokeWidth: number; stroke: string };
}

/**
 * Represents a file or directory in the tree view
 */
export interface TreeNode {
  name: string;
  path: string;
  type: "file" | "directory";
  children?: TreeNode[];
  extension?: string;
}

/**
 * A log entry with timestamp and level
 */
export interface LogEntry {
  timestamp: string;
  level: "info" | "warning" | "error" | "debug";
  message: string;
}

/**
 * A message in the AI chat interface
 */
export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
}

/**
 * Command sent from JavaScript to Python backend
 */
export interface Command {
  type: string;
  payload: string;
  timestamp: number;
}

/**
 * Response from Python backend
 */
export interface CommandResponse {
  success: boolean;
  data?: any;
  error?: string;
}

/**
 * Configuration for the GUI layout
 */
export interface GuiLayoutConfig {
  flow_widget_width: number;
  flow_widget_height: number;
  output_widget_width: number;
}

/**
 * Complete workflow data
 */
export interface WorkflowData {
  label: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/**
 * File tree request parameters
 */
export interface FileTreeParams {
  rootPath: string;
  extensions?: string[];
  maxDepth?: number;
}

/**
 * Node library item
 */
export interface NodeLibraryItem {
  name: string;
  path: string;
  description?: string;
  inputs?: { name: string; type: string }[];
  outputs?: { name: string; type: string }[];
}