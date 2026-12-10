import React, { useState, useEffect, useCallback, useRef } from "react";
import { TreeNode, TreeSection } from "./types";
import AvailabilityBadge from "./AvailabilityBadge";
import { remoteNodeOf } from "./RemoteNodeDialog";
import { Cross2Icon, ReloadIcon } from "@radix-ui/react-icons";
import { SendCommandContext } from "./contexts";

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------

interface TreeViewProps {
  treeData:              TreeNode[];
  onFileClick?:          (node: TreeNode) => void;
  onDirectoryClick?:     (node: TreeNode) => void;
  onRefresh?:            () => void;
  searchQuery?:          string;
  extensions?:           string[];
  title?:                string;
  /** Extra buttons/elements rendered in the title bar alongside the refresh button. */
  extraActions?:         React.ReactNode;
  /** When provided the tree acts as a node picker: clicking a function node
   *  calls this instead of onFileClick, and the hover action area is replaced
   *  with a compact "Select" button. */
  onNodeSelect?:         (importPath: string) => void;
  /** Called whenever the hovered tree node changes. Receives null on mouse-leave. */
  onHoverNode?:          (path: string | null, isDirectory: boolean, fileType?: string) => void;
  onSearchFocus?:        () => void;
  onSearchBlur?:         () => void;
}

// ---------------------------------------------------------------------------
// Delete confirm state type
// ---------------------------------------------------------------------------

interface DeleteConfirmState {
  path:          string;
  name:          string;
  isFunction?:   boolean;
  functionName?: string;
}

// ---------------------------------------------------------------------------
// Sub-component: InlineInput
// ---------------------------------------------------------------------------

interface InlineInputProps {
  placeholder: string;
  onConfirm:   (name: string) => void;
  onCancel:    () => void;
  depth:       number;
}

const InlineInput: React.FC<InlineInputProps> = ({
  placeholder,
  onConfirm,
  onCancel,
  depth,
}) => {
  const [value, setValue] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => { inputRef.current?.focus(); }, []);

  const commit = () => {
    const v = value.trim();
    if (v) onConfirm(v);
    else   onCancel();
  };

  return (
    <div style={{
      display:     "flex",
      alignItems:  "center",
      gap:         "4px",
      padding:     "2px 4px 2px 0",
      paddingLeft: `${depth * 16 + 28}px`,
    }}>
      <input
        ref={inputRef}
        type="text"
        value={value}
        placeholder={placeholder}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          e.stopPropagation();
          if (e.key === "Enter")  commit();
          if (e.key === "Escape") onCancel();
        }}
        onKeyUp={(e)    => e.stopPropagation()}
        onKeyPress={(e) => e.stopPropagation()}
        onBlur={onCancel}
        style={{
          flex:         1,
          fontSize:     "11px",
          padding:      "2px 6px",
          border:       "1px solid #6366f1",
          borderRadius: "4px",
          outline:      "none",
          background:   "#fff",
          color:        "#1e293b",
          fontFamily:   "'JetBrains Mono','Fira Code',monospace",
          boxShadow:    "0 0 0 2px rgba(99,102,241,0.15)",
        }}
      />
      <button
        onMouseDown={(e) => { e.preventDefault(); commit(); }}
        style={{
          padding:      "1px 6px",
          border:       "1px solid #6366f1",
          borderRadius: "3px",
          background:   "#6366f1",
          color:        "#fff",
          cursor:       "pointer",
          fontSize:     "10px",
          flexShrink:   0,
        }}
      >
        ✓
      </button>
      <button
        onMouseDown={(e) => { e.preventDefault(); onCancel(); }}
        style={{
          padding:      "1px 6px",
          border:       "1px solid #cbd5e1",
          borderRadius: "3px",
          background:   "transparent",
          color:        "#64748b",
          cursor:       "pointer",
          fontSize:     "10px",
          flexShrink:   0,
        }}
      >
        ✗
      </button>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Sub-component: DeleteConfirm popover
// ---------------------------------------------------------------------------

interface DeleteConfirmProps {
  name:      string;
  onConfirm: () => void;
  onCancel:  () => void;
}

const DeleteConfirm: React.FC<DeleteConfirmProps> = ({
  name,
  onConfirm,
  onCancel,
}) => (
  <div style={{
    position:     "absolute",
    right:        0,
    top:          "100%",
    zIndex:       200,
    background:   "#fff",
    border:       "1px solid #e2e8f0",
    borderRadius: "6px",
    padding:      "8px 10px",
    boxShadow:    "0 4px 16px rgba(0,0,0,0.14)",
    minWidth:     "200px",
    fontSize:     "11px",
  }}>
    <div style={{ color: "#374151", marginBottom: "8px", lineHeight: "1.4" }}>
      Delete <strong>{name}</strong>?
    </div>
    <div style={{ display: "flex", gap: "6px" }}>
      <button
        onClick={onConfirm}
        style={{
          flex:         1,
          padding:      "3px 0",
          border:       "1px solid #ef4444",
          borderRadius: "4px",
          background:   "#ef4444",
          color:        "#fff",
          cursor:       "pointer",
          fontSize:     "11px",
          fontWeight:   600,
        }}
      >
        Delete
      </button>
      <button
        onClick={onCancel}
        style={{
          flex:         1,
          padding:      "3px 0",
          border:       "1px solid #cbd5e1",
          borderRadius: "4px",
          background:   "transparent",
          color:        "#64748b",
          cursor:       "pointer",
          fontSize:     "11px",
        }}
      >
        Cancel
      </button>
    </div>
  </div>
);

// ---------------------------------------------------------------------------
// Shared action button style
// ---------------------------------------------------------------------------

const actionBtn = (danger = false): React.CSSProperties => ({
  width:          "18px",
  height:         "18px",
  border:         `1px solid ${danger ? "#fca5a5" : "#e2e8f0"}`,
  borderRadius:   "3px",
  background:     danger
    ? "rgba(239,68,68,0.08)"
    : "rgba(99,102,241,0.08)",
  color:          danger ? "#ef4444" : "#6366f1",
  cursor:         "pointer",
  display:        "flex",
  alignItems:     "center",
  justifyContent: "center",
  fontSize:       "10px",
  flexShrink:     0,
  lineHeight:     1,
  padding:        0,
  transition:     "all 0.12s",
});

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

/** Milliseconds of idle typing before the query is sent. */
const SEARCH_DEBOUNCE_MS = 400;

/** How the typed query is matched.  See the `searchMode` state below. */
type SearchMode = "filter" | "search";

const MODE_HINT: Record<SearchMode, string> = {
  filter: "Show the nodes whose name or import path contains the text",
  search: "Rank nodes by relevance — tolerates typos, ignores case",
};

export default function TreeView({
  treeData,
  onFileClick,
  onDirectoryClick,
  onRefresh,
  searchQuery        = "",
  extensions,
  title              = "Workflow & Node Explorer",
  extraActions,
  onNodeSelect,
  onHoverNode,
  onSearchFocus,
  onSearchBlur,
}: TreeViewProps) {
  const sendCommand = React.useContext(SendCommandContext);

  // ── Filter / search state ────────────────────────────────────────
  const [expandedDirs,    setExpandedDirs]    = useState<Set<string>>(new Set());
  const [filteredData,    setFilteredData]    = useState<TreeNode[]>([]);
  const [localSearch,     setLocalSearch]     = useState("");
  const [caseSensitive,   setCaseSensitive]   = useState(false);
  // Filter matches substrings and prunes the tree; search ranks with
  // sim-atlas and returns a flat list.  They genuinely disagree — a CamelCase
  // name is one token to the ranking, so "grain" finds BuildMgGrainBoundary
  // in filter mode and not in search mode — so the choice is the user's.
  const [searchMode,      setSearchMode]      = useState<SearchMode>("filter");

  // ── Auto-scroll during drag ──────────────────────────────────────
  const scrollRef    = useRef<HTMLDivElement>(null);
  const scrollRafRef = useRef<number | null>(null);

  const stopAutoScroll = useCallback(() => {
    if (scrollRafRef.current !== null) {
      cancelAnimationFrame(scrollRafRef.current);
      scrollRafRef.current = null;
    }
  }, []);

  const handleDragOverScroll = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    const el = scrollRef.current;
    if (!el) return;
    const ZONE = 60;
    const SPEED = 8;
    const rect = el.getBoundingClientRect();
    const y = e.clientY - rect.top;
    const height = rect.height;

    stopAutoScroll();
    if (y < ZONE) {
      const step = () => {
        el.scrollTop -= SPEED * (1 - y / ZONE);
        scrollRafRef.current = requestAnimationFrame(step);
      };
      scrollRafRef.current = requestAnimationFrame(step);
    } else if (y > height - ZONE) {
      const step = () => {
        el.scrollTop += SPEED * (1 - (height - y) / ZONE);
        scrollRafRef.current = requestAnimationFrame(step);
      };
      scrollRafRef.current = requestAnimationFrame(step);
    }
  }, [stopAutoScroll]);

  // ── Interaction state ────────────────────────────────────────────
  const [hoveredPath,   setHoveredPath]   = useState<string | null>(null);
  const [inlineCreate,  setInlineCreate]  = useState<{
    parentPath: string;
    type:       "directory" | "module";
  } | null>(null);
  const [renaming,      setRenaming]      = useState<string | null>(null);
  const [deleteConfirm, setDeleteConfirm] = useState<DeleteConfirmState | null>(null);

  // ── Initialise & filter ──────────────────────────────────────────
  useEffect(() => { setFilteredData(treeData); }, [treeData]);

  // Matching happens in Python now: `tree_data` arrives already pruned in
  // filter mode, or as the results list alone in search mode.  The only local
  // shaping left is the extension filter.
  useEffect(() => {
    setFilteredData(
      extensions ? filterByExtensions(treeData, extensions) : treeData,
    );
  }, [extensions, treeData]);

  // While a query is active the view is entirely query-driven, so the backend
  // decides what is open — it marks every surviving ancestor and the results
  // section `expanded`.  This replaces the set rather than adding to it, which
  // is why it is gated on there being a query: during ordinary browsing the
  // same flag arrives from `get_module_functions` for a single module, and
  // honouring it there would collapse everything else the user had opened.
  useEffect(() => {
    if (!localSearch.trim()) return;
    const open = new Set<string>();
    const walk = (nodes: TreeNode[]) => {
      for (const node of nodes) {
        if (node.expanded) open.add(node.path);
        if (node.children) walk(node.children);
      }
    };
    walk(treeData);
    setExpandedDirs(open);
  }, [treeData, localSearch]);

  // ── Query (debounced) ────────────────────────────────────────────
  useEffect(() => {
    if (!sendCommand) return;
    const timer = setTimeout(() => {
      sendCommand(
        "search_catalog",
        JSON.stringify({
          query:         localSearch.trim(),
          mode:          searchMode,
          caseSensitive: caseSensitive,
        }),
      );
    }, SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(timer);
    // An empty query is sent too: that is what restores the full tree.
  }, [localSearch, searchMode, caseSensitive, sendCommand]);

  // ── Filter helpers ───────────────────────────────────────────────
  const toggleDir = (path: string) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      next.has(path) ? next.delete(path) : next.add(path);
      return next;
    });
  };

  const filterByExtensions = (nodes: TreeNode[], exts: string[]): TreeNode[] =>
    nodes
      .filter((n) =>
        n.type === "directory" ||
        (extensions?.includes(n.extension ?? "") ?? true),
      )
      .map((n) =>
        n.type === "directory" && n.children
          ? { ...n, children: filterByExtensions(n.children, exts) }
          : n,
      );

  const highlightMatch = (text: string, query: string): React.ReactNode => {
    if (!query.trim()) return text;
    const idx = caseSensitive
      ? text.indexOf(query)
      : text.toLowerCase().indexOf(query.toLowerCase());
    if (idx === -1) return text;
    return (
      <span>
        {text.slice(0, idx)}
        <strong style={{ color: "#6366f1" }}>
          {text.slice(idx, idx + query.length)}
        </strong>
        {text.slice(idx + query.length)}
      </span>
    );
  };

  // ── Tree action handlers ─────────────────────────────────────────
  const handleCreateDirectory = useCallback(
    (parentPath: string, name: string, section?: TreeSection) => {
      if (!sendCommand) return;
      // Two commands, because the backends differ: createNodeDirectory
      // scaffolds an __init__.py and refuses anything outside the custom
      // nodes package,
      // which is exactly wrong for a workflow folder.
      sendCommand(
        section === "workflow" ? "createWorkflowDirectory" : "createNodeDirectory",
        JSON.stringify({ parent_path: parentPath, name }));
      setInlineCreate(null);
      setExpandedDirs((prev) => new Set([...prev, parentPath]));
    },
    [sendCommand],
  );

  const handleCreateModule = useCallback(
    (dirPath: string, name: string) => {
      if (!sendCommand) return;
      sendCommand("createNodeModule",
        JSON.stringify({ dir_path: dirPath, name }));
      setInlineCreate(null);
      setExpandedDirs((prev) => new Set([...prev, dirPath]));
    },
    [sendCommand],
  );

  const handleNewNodeInFile = useCallback(
    (filePath: string) => {
      if (!sendCommand) return;
      sendCommand("newNodeInFile", JSON.stringify({ file_path: filePath }));
    },
    [sendCommand],
  );

  const handleEditModule = useCallback(
    (filePath: string) => {
      if (!sendCommand) return;
      sendCommand("editModuleFile", JSON.stringify({ file_path: filePath }));
    },
    [sendCommand],
  );

  const handleDeleteItem = useCallback(
    (path: string) => {
      if (!sendCommand) return;
      sendCommand("deleteTreeItem", JSON.stringify({ path }));
      setDeleteConfirm(null);
    },
    [sendCommand],
  );

  const handleDeleteNodeFromFile = useCallback(
    (filePath: string, nodeName: string) => {
      if (!sendCommand) return;
      sendCommand("deleteNodeFromFile",
        JSON.stringify({ file_path: filePath, node_name: nodeName }));
      setDeleteConfirm(null);
    },
    [sendCommand],
  );

  const handleRename = useCallback(
    (oldPath: string, newName: string) => {
      if (!sendCommand) return;
      sendCommand("renameTreeItem",
        JSON.stringify({ old_path: oldPath, new_name: newName }));
      setRenaming(null);
    },
    [sendCommand],
  );

  const clearSearch = () => {
    // Clearing the box sends an empty query, which is what restores the
    // unpruned tree on the Python side.
    setLocalSearch("");
  };

  // ── Which section a row belongs to ───────────────────────────────
  // Read off the section root Python marks (see `_refresh_tree_data`) and
  // inherited by every descendant, rather than guessed from the name: an
  // extra workflow root is named after its own directory, so a name test
  // could never tell it apart from a node package.  No section — the remote
  // catalog results — means no file actions at all.  In the Nodes section a
  // row's own `writable` flag decides whether it may be changed.

  // ── Drag ghost helper — declared once, used in renderNode ─────────
  const makeDragGhost = useCallback((label: string): HTMLElement => {
    const ghost = document.createElement("div");
    ghost.textContent = label;
    Object.assign(ghost.style, {
      position:      "fixed",
      top:           "-1000px",
      padding:       "4px 10px",
      background:    "#6366f1",
      color:         "#fff",
      borderRadius:  "6px",
      fontSize:      "12px",
      fontFamily:    "'JetBrains Mono','Fira Code',monospace",
      pointerEvents: "none",
      whiteSpace:    "nowrap",
      boxShadow:     "0 2px 8px rgba(99,102,241,0.4)",
    });
    return ghost;
  }, []);

  // ── Render a single tree row ─────────────────────────────────────
  const renderNode = (
    node: TreeNode,
    depth = 0,
    inherited?: TreeSection,
  ): React.ReactNode => {
    const section = node.section ?? inherited;
    // Use ONLY local expandedDirs state — never node.expanded from the
    // backend (it is a one-way flag that never gets cleared and would
    // prevent collapsing a previously-expanded module).
    const isExpanded   = expandedDirs.has(node.path);
    const isPyFile     = node.type === "file" && node.path.endsWith(".py");
    const isJsonFile      = node.type === "file" && node.path.endsWith(".json");
    const isWorkflowFile  = node.type === "file" && (node.fileType === "workflow" || node.path.endsWith(".json"));
    const hasFunctions = !!(node.functions && node.functions.length > 0);
    const isHovered    = hoveredPath === node.path;
    const showActions  = section !== undefined;
    // Workflow folders are the user's; in the Nodes section only entries
    // Python marks `writable` (the custom_nodes package) may be changed.
    // Installed libraries are read-only: their modules can be viewed only.
    const isEditable   = section === "workflow" || node.writable === true;
    // A node directory is a Python package, so it can hold modules; a
    // workflow directory is a plain folder and 🐍 there would scaffold an
    // __init__.py that has no business in it.
    const isNodeDir    = section === "nodes" && node.type === "directory" && isEditable;
    // A library's own entry is where it is installed: not renamed or deleted
    // from here.
    const canMove      = isEditable && node.library === undefined;

    const icon =
      node.hasError               ? "⚠️"
      : node.nodeType === "hint"  ? "ℹ️"
      : node.type === "directory" ? "📁"
      : isPyFile                  ? "🐍"
      : "📄";

    return (
      <div key={node.path} style={{ position: "relative" }}>

        {/* ── Row ────────────────────────────────────────────────── */}
        <div
          className="tree-node"
          style={{
            paddingLeft: `${depth * 16}px`,
            cursor:      "pointer",
            display:     "flex",
            alignItems:  "center",
            position:    "relative",
          }}
          draggable={(node.type === "function" && !node.hasError) || isWorkflowFile}
          onDragStart={
            isWorkflowFile
              ? (e) => {
                  e.stopPropagation();
                  e.dataTransfer.setData(
                    "application/pyironflow-workflow",
                    JSON.stringify({ path: node.path, name: node.name }),
                  );
                  e.dataTransfer.effectAllowed = "copy";
                  const ghost = makeDragGhost(node.name);
                  document.body.appendChild(ghost);
                  e.dataTransfer.setDragImage(ghost, ghost.offsetWidth / 2, 14);
                  setTimeout(() => document.body.removeChild(ghost), 0);
                }
              : node.type === "function" && !node.hasError
              ? (e) => {
                  e.stopPropagation();
                  const data = JSON.stringify({
                    import_path: node.importPath ?? "",
                    name:        node.name,
                    decorator:   node.decorator ?? "",
                    // A node not installed is offered through the dialog.
                    remote:      remoteNodeOf(node),
                  });
                  e.dataTransfer.setData(
                    "application/pyironflow-node",
                    data,
                  );
                  e.dataTransfer.effectAllowed = "copy";
                  const ghost = makeDragGhost(node.name);
                  document.body.appendChild(ghost);
                  e.dataTransfer.setDragImage(
                    ghost,
                    ghost.offsetWidth / 2,
                    14,
                  );
                  setTimeout(
                    () => document.body.removeChild(ghost),
                    0,
                  );
                }
              : undefined
          }
          onDragEnd={(node.type === "function" || isWorkflowFile) ? (e) => e.stopPropagation() : undefined}
          onMouseEnter={() => { setHoveredPath(node.path); onHoverNode?.(node.path, node.type === "directory", node.fileType); }}
          onMouseLeave={() => { setHoveredPath(null); onHoverNode?.(null, false); }}
          onClick={() => {
            if (node.type === "directory") {
              toggleDir(node.path);
              onDirectoryClick?.(node);
            } else if (isWorkflowFile) {
              onFileClick?.(node);
            } else if (isPyFile) {
              const nowExpanded = !isExpanded;
              toggleDir(node.path);
              if (nowExpanded && !hasFunctions) onFileClick?.(node);
            } else if (node.type === "function") {
              onFileClick?.(node);
            }
          }}
        >
          {/* Expand arrow */}
          {(node.type === "directory" || (isPyFile && !isWorkflowFile)) && (
            <span className="tree-expand-icon">
              {isExpanded ? "▼" : "▶"}
            </span>
          )}

          {/* Icon */}
          <span
            className={`tree-icon ${
              node.type === "directory" ? "folder" : "file"
            }`}
          >
            {icon}
          </span>

          {/* Label or inline rename input */}
          {renaming === node.path ? (
            <input
              type="text"
              defaultValue={node.name}
              autoFocus
              onKeyDown={(e) => {
                e.stopPropagation();
                if (e.key === "Enter")
                  handleRename(
                    node.path,
                    (e.target as HTMLInputElement).value,
                  );
                if (e.key === "Escape") setRenaming(null);
              }}
              onKeyUp={(e)    => e.stopPropagation()}
              onKeyPress={(e) => e.stopPropagation()}
              onBlur={() => setRenaming(null)}
              onClick={(e) => e.stopPropagation()}
              style={{
                flex:         1,
                fontSize:     "11px",
                padding:      "1px 4px",
                border:       "1px solid #6366f1",
                borderRadius: "3px",
                outline:      "none",
                background:   "#fff",
                color:        "#1e293b",
                fontFamily:   "'JetBrains Mono','Fira Code',monospace",
              }}
            />
          ) : (
            <span
              className="tree-label"
              style={{ flex: 1 }}
              title={
                node.hasError || node.nodeType === "hint"
                  ? node.errorMessage
                  : // A search result's `path` is the synthetic `remote::<id>`
                    // the results section keys on — it says nothing about where
                    // the node came from, and showing it raw reads as "remote"
                    // beside a badge that says otherwise.
                    node.type === "function"
                    ? node.importPath ?? node.path
                    : node.path
              }
            >
              {highlightMatch(node.name, localSearch)}
            </span>
          )}

          {/* ── Availability badge ───────────────────────────────── */}
          {/* Search results are rows in their own right; they carry no hover
              actions, so the right edge is theirs. */}
          {node.type === "function" && node.availability && (
            <AvailabilityBadge
              value={node.availability}
              detail={node.availabilityDetail}
            />
          )}

          {/* ── Hover action buttons ─────────────────────────────── */}
          {isHovered && !renaming && showActions && (
            <div
              style={{
                display:    "flex",
                alignItems: "center",
                gap:        "2px",
                marginLeft: "4px",
                flexShrink: 0,
              }}
              onClick={(e) => e.stopPropagation()}
            >
              {node.type === "directory" && isEditable && (
                <>
                  <button
                    style={actionBtn()}
                    title="Add subdirectory"
                    onClick={() =>
                      setInlineCreate({
                        parentPath: node.path,
                        type:       "directory",
                      })
                    }
                  >
                    📁
                  </button>
                  {isNodeDir && (
                    <button
                      style={actionBtn()}
                      title="Add Python module (.py)"
                      onClick={() =>
                        setInlineCreate({
                          parentPath: node.path,
                          type:       "module",
                        })
                      }
                    >
                      🐍
                    </button>
                  )}
                </>
              )}

              {isPyFile && (
                <>
                  {isEditable && (
                    <button
                      style={actionBtn()}
                      title="Add new node function to this module"
                      onClick={() => handleNewNodeInFile(node.path)}
                    >
                      ⚡
                    </button>
                  )}
                  <button
                    style={actionBtn()}
                    title={isEditable ? "Edit entire module" : "View module source (read-only)"}
                    onClick={() => handleEditModule(node.path)}
                  >
                    ✎
                  </button>
                </>
              )}

              {canMove && (node.type === "directory" || isPyFile) && (
                <button
                  style={actionBtn()}
                  title="Rename"
                  onClick={() => setRenaming(node.path)}
                >
                  ✏
                </button>
              )}

              {canMove && (node.type === "directory" || isPyFile) && (
                <button
                  style={actionBtn(true)}
                  title="Delete"
                  onClick={() =>
                    setDeleteConfirm({ path: node.path, name: node.name })
                  }
                >
                  🗑
                </button>
              )}
            </div>
          )}
        </div>

        {/* ── Delete confirmation for files / directories ───────── */}
        {deleteConfirm?.path === node.path && !deleteConfirm.isFunction && (
          <div
            style={{ position: "relative", zIndex: 200 }}
            onClick={(e) => e.stopPropagation()}
          >
            <DeleteConfirm
              name={deleteConfirm.name}
              onConfirm={() => handleDeleteItem(deleteConfirm.path)}
              onCancel={() => setDeleteConfirm(null)}
            />
          </div>
        )}

        {/* ── Inline creation input ─────────────────────────────── */}
        {inlineCreate?.parentPath === node.path && (
          <div onClick={(e) => e.stopPropagation()}>
            {inlineCreate.type === "directory" && (
              <InlineInput
                placeholder="new_directory"
                depth={depth + 1}
                onConfirm={(name) =>
                  handleCreateDirectory(node.path, name, section)
                }
                onCancel={() => setInlineCreate(null)}
              />
            )}
            {inlineCreate.type === "module" && (
              <InlineInput
                placeholder="new_module.py"
                depth={depth + 1}
                onConfirm={(name) => handleCreateModule(node.path, name)}
                onCancel={() => setInlineCreate(null)}
              />
            )}
          </div>
        )}

        {/* ── Directory children ────────────────────────────────── */}
        {node.type === "directory" && isExpanded && node.children && (
          <div className="tree-children">
            {/* Remote catalog results arrive pre-ranked by relevance from the
                API; alphabetizing them would discard that ordering. */}
            {(node.path === "remote::results"
              ? node.children
              : [...node.children].sort((a, b) => {
                  if (a.type === "directory" && b.type !== "directory")
                    return -1;
                  if (a.type !== "directory" && b.type === "directory")
                    return 1;
                  return a.name.localeCompare(b.name, undefined, {
                    sensitivity: "base",
                  });
                })
            ).map((child) => renderNode(child, depth + 1, section))}
          </div>
        )}

        {/* ── Python file: function list ────────────────────────── */}
        {isPyFile && isExpanded && hasFunctions && node.functions && (
          <div className="tree-children">
            {[...node.functions]
              .sort((a, b) =>
                a.name.localeCompare(b.name, undefined, {
                  sensitivity: "base",
                }),
              )
              .map((func, idx) => {
                const funcKey      = `${node.path}::${func.name}`;
                const isFuncHov    = hoveredPath === funcKey;
                const isFuncDel    =
                  deleteConfirm?.path         === node.path &&
                  deleteConfirm?.isFunction   === true &&
                  deleteConfirm?.functionName === func.name;
                const hasNodeError = !!(func.error);

                // Choose icon
                const funcIcon =
                  hasNodeError                      ? "⚠️"
                  : func.decorator === "group_node" ? "🧩"
                  : func.nodeType  === "class"      ? "📦"
                  : "🔧";

                return (
                  <div key={`${node.path}-fn-${idx}`}>
                    <div
                      style={{ paddingLeft: `${(depth + 1) * 16}px` }}
                      onMouseEnter={() => setHoveredPath(funcKey)}
                      onMouseLeave={() => setHoveredPath(null)}
                    >
                      <div
                        className="tree-node"
                        draggable={!hasNodeError}
                        style={{
                          cursor:     hasNodeError ? "not-allowed" : "grab",
                          display:    "flex",
                          alignItems: "center",
                          opacity:    hasNodeError ? 0.65 : 1,
                        }}
                        title={
                          hasNodeError
                            ? `⚠ Cannot use: ${func.error}`
                            : `Drag to canvas  •  Click to add\n` +
                              `${func.decorator ?? ""}: ${func.name}`
                        }
                        onDragStart={
                          hasNodeError
                            ? undefined
                            : (e) => {
                                e.stopPropagation();
                                const data = JSON.stringify({
                                  import_path: func.importPath ?? "",
                                  name:        func.name,
                                  decorator:   func.decorator ?? "",
                                  remote:      remoteNodeOf(func),
                                });
                                e.dataTransfer.setData(
                                  "application/pyironflow-node",
                                  data,
                                );
                                e.dataTransfer.effectAllowed = "copy";
                                const ghost = makeDragGhost(func.name);
                                document.body.appendChild(ghost);
                                e.dataTransfer.setDragImage(
                                  ghost,
                                  ghost.offsetWidth / 2,
                                  14,
                                );
                                setTimeout(
                                  () => document.body.removeChild(ghost),
                                  0,
                                );
                              }
                        }
                        onDragEnd={(e) => e.stopPropagation()}
                        onClick={(e) => {
                          e.stopPropagation();
                          if (hasNodeError) return;
                          if (onNodeSelect && func.importPath)
                            onNodeSelect(func.importPath);
                          else
                            onFileClick?.(func as any);
                        }}
                      >
                        {/* Invisible arrow for alignment */}
                        <span
                          className="tree-expand-icon"
                          style={{ visibility: "hidden" }}
                        >
                          ▶
                        </span>

                        {/* Icon */}
                        <span className="tree-icon">{funcIcon}</span>

                        {/* Function name */}
                        <span
                          className="tree-label"
                          style={{
                            flex:  1,
                            color: hasNodeError ? "#f87171" : undefined,
                          }}
                        >
                          {highlightMatch(func.name, localSearch)}
                        </span>

                        {/* Error badge */}
                        {hasNodeError && (
                          <span style={{
                            fontSize:     "9px",
                            color:        "#f87171",
                            background:   "rgba(239,68,68,0.12)",
                            border:       "1px solid rgba(239,68,68,0.3)",
                            borderRadius: "3px",
                            padding:      "0 4px",
                            flexShrink:   0,
                            marginLeft:   "4px",
                            whiteSpace:   "nowrap",
                          }}>
                            error
                          </span>
                        )}

                        {/* Availability badge — at most one pill per row, so
                            a broken node shows its error and nothing else:
                            where an unusable node is published is noise. */}
                        {!hasNodeError && func.availability && (
                          <AvailabilityBadge
                            value={func.availability}
                            detail={func.availabilityDetail}
                          />
                        )}

                        {/* Hover buttons — valid nodes */}
                        {isFuncHov && !hasNodeError && (
                          <div
                            style={{
                              display:    "flex",
                              alignItems: "center",
                              gap:        "2px",
                              marginLeft: "4px",
                              flexShrink: 0,
                            }}
                            onClick={(e) => e.stopPropagation()}
                          >
                            {onNodeSelect ? (
                              <button
                                style={{
                                  ...actionBtn(),
                                  fontSize: "9px",
                                  width:    "auto",
                                  padding:  "1px 5px",
                                }}
                                title="Select this node"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  if (func.importPath) onNodeSelect(func.importPath);
                                }}
                              >
                                Select
                              </button>
                            ) : (
                              <button
                                style={{
                                  ...actionBtn(),
                                  fontSize: "9px",
                                  width:    "auto",
                                  padding:  "1px 5px",
                                }}
                                title="Add to graph"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onFileClick?.(func as any);
                                }}
                              >
                                + graph
                              </button>
                            )}

                            <button
                              style={actionBtn(true)}
                              title={`Delete '${func.name}' from ${node.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setDeleteConfirm({
                                  path:         node.path,
                                  name:         func.name,
                                  isFunction:   true,
                                  functionName: func.name,
                                });
                              }}
                            >
                              🗑
                            </button>
                          </div>
                        )}

                        {/* Hover buttons — broken nodes */}
                        {isFuncHov && hasNodeError && (
                          <div
                            style={{
                              display:    "flex",
                              alignItems: "center",
                              gap:        "2px",
                              marginLeft: "4px",
                              flexShrink: 0,
                            }}
                            onClick={(e) => e.stopPropagation()}
                          >
                          <button
                            style={{
                              ...actionBtn(true),
                              fontSize: "9px",
                              width:    "auto",
                              padding:  "1px 5px",
                            }}
                            title="Show full error details in output panel"
                            onClick={(e) => {
                              e.stopPropagation();
                              if (sendCommand) {
                                sendCommand(
                                  "showNodeError",
                                  JSON.stringify({
                                    name:  func.name,
                                    path:  node.path,
                                    error: func.error ?? "Unknown error",
                                  }),
                                );
                              }
                            }}
                          >
                            ⚠ details
                          </button>

                            {/* Allow deleting broken nodes */}
                            <button
                              style={actionBtn(true)}
                              title={`Delete '${func.name}' from ${node.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setDeleteConfirm({
                                  path:         node.path,
                                  name:         func.name,
                                  isFunction:   true,
                                  functionName: func.name,
                                });
                              }}
                            >
                              🗑
                            </button>
                          </div>
                        )}
                      </div>

                      {/* Delete confirmation for this function */}
                      {isFuncDel && (
                        <div
                          style={{ position: "relative", zIndex: 200 }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <DeleteConfirm
                            name={`function '${func.name}'`}
                            onConfirm={() =>
                              handleDeleteNodeFromFile(
                                node.path,
                                func.name,
                              )
                            }
                            onCancel={() => setDeleteConfirm(null)}
                          />
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
          </div>
        )}
      </div>
    );
  };

  // ── Render ────────────────────────────────────────────────────────
  return (
    <div
      ref={scrollRef}
      className="tree-view"
      style={{
        fontFamily:   "'Segoe UI',Tahoma,Geneva,Verdana,sans-serif",
        fontSize:     "13px",
        background:   "#f5f5f5",
        border:       "1px solid #ddd",
        borderRadius: "4px",
        overflow:     "auto",
      }}
      onDragOver={handleDragOverScroll}
      onDragLeave={stopAutoScroll}
      onDrop={stopAutoScroll}
      onDragEnd={stopAutoScroll}
    >
      {/* ── Header ──────────────────────────────────────────────── */}
      {title && (
        <div
          className="tree-title"
          style={{
            padding:        "8px 12px",
            background:     "#e0e0e0",
            borderBottom:   "1px solid #ddd",
            fontWeight:     600,
            fontSize:       "14px",
            display:        "flex",
            justifyContent: "space-between",
            alignItems:     "center",
          }}
        >
          <span>{title}</span>
          <div style={{ display: "flex", alignItems: "center", gap: "4px" }}>
            {onRefresh && (
              <button
                onClick={onRefresh}
                title="Refresh library"
                style={{
                  padding:      "4px 8px",
                  border:       "1px solid #ccc",
                  borderRadius: "4px",
                  background:   "#ffffff",
                  cursor:       "pointer",
                  display:      "flex",
                  alignItems:   "center",
                  gap:          "4px",
                  fontSize:     "12px",
                  transition:   "all 0.15s",
                }}
                onMouseEnter={(e) => {
                  const b = e.currentTarget;
                  b.style.background  = "#f0f0f0";
                  b.style.borderColor = "#999";
                }}
                onMouseLeave={(e) => {
                  const b = e.currentTarget;
                  b.style.background  = "#ffffff";
                  b.style.borderColor = "#ccc";
                }}
              >
                <ReloadIcon width={14} height={14} />
              </button>
            )}
            {extraActions}
          </div>
        </div>
      )}

      {/* ── Search ──────────────────────────────────────────────── */}
      <div style={{
        padding:      "6px 8px",
        borderBottom: "1px solid #e5e7eb",
        background:   "#fafafa",
      }}>
        <div style={{
          position:   "relative",
          display:    "flex",
          alignItems: "center",
        }}>
          <input
            type="text"
            placeholder="Search nodes..."
            value={localSearch}
            onChange={(e) => setLocalSearch(e.target.value)}
            style={{
              flex:         1,
              padding:      "6px 28px 6px 10px",
              border:       `1px solid ${localSearch ? "#6366f1" : "#d1d5db"}`,
              borderRadius: "5px",
              fontSize:     "12px",
              background:   "#ffffff",
              outline:      "none",
              transition:   "border-color 0.15s, box-shadow 0.15s",
            }}
            onFocus={(e) => {
              onSearchFocus?.();
              e.target.style.borderColor = "#6366f1";
              e.target.style.boxShadow   = "0 0 0 3px rgba(99,102,241,0.1)";
            }}
            onBlur={(e) => {
              onSearchBlur?.();
              e.target.style.borderColor = localSearch ? "#6366f1" : "#d1d5db";
              e.target.style.boxShadow   = "none";
            }}
          />
          {localSearch && (
            <button
              onClick={clearSearch}
              title="Clear search"
              style={{
                position:       "absolute",
                right:          "8px",
                width:          "18px",
                height:         "18px",
                border:         "none",
                background:     "rgba(99,102,241,0.1)",
                borderRadius:   "50%",
                color:          "#6366f1",
                cursor:         "pointer",
                display:        "flex",
                alignItems:     "center",
                justifyContent: "center",
                fontSize:       "10px",
                transition:     "background 0.15s",
              }}
              onMouseEnter={(e) =>
                ((e.currentTarget as HTMLElement).style.background =
                  "rgba(99,102,241,0.2)")
              }
              onMouseLeave={(e) =>
                ((e.currentTarget as HTMLElement).style.background =
                  "rgba(99,102,241,0.1)")
              }
            >
              <Cross2Icon width={10} height={10} />
            </button>
          )}
        </div>

        <div style={{
          display:    "flex",
          alignItems: "center",
          marginTop:  "6px",
          padding:    "0 2px",
        }}>
          <div
            role="group"
            aria-label="Match mode"
            style={{
              display:      "flex",
              border:       "1px solid #d1d5db",
              borderRadius: "5px",
              overflow:     "hidden",
              marginRight:  "10px",
            }}
          >
            {(["filter", "search"] as SearchMode[]).map((mode) => {
              const active = searchMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setSearchMode(mode)}
                  title={MODE_HINT[mode]}
                  style={{
                    padding:    "2px 9px",
                    border:     "none",
                    background: active ? "#6366f1" : "transparent",
                    color:      active ? "#ffffff" : "#6b7280",
                    fontSize:   "11px",
                    fontWeight: active ? 600 : 400,
                    cursor:     "pointer",
                    transition: "background 0.15s, color 0.15s",
                  }}
                >
                  {mode === "filter" ? "Filter" : "Search"}
                </button>
              );
            })}
          </div>

          <label
            style={{
              display:    "flex",
              alignItems: "center",
              fontSize:   "11px",
              color:      searchMode === "filter" ? "#6b7280" : "#b0b4bb",
              cursor:     searchMode === "filter" ? "pointer" : "not-allowed",
              userSelect: "none",
            }}
            title={
              searchMode === "filter"
                ? "Match the query's capitalisation exactly"
                : "Search ranking is always case-insensitive"
            }
          >
            <input
              type="checkbox"
              checked={caseSensitive}
              onChange={(e) => setCaseSensitive(e.target.checked)}
              // Ranking lowercases every token, so the box would be a lie.
              disabled={searchMode !== "filter"}
              style={{
                marginRight: "6px",
                cursor:      "inherit",
                accentColor: "#6366f1",
              }}
            />
            Case sensitive (Aa)
          </label>
        </div>
      </div>

      {/* ── Tree content ─────────────────────────────────────────── */}
      <div
        className="tree-content"
        style={{ padding: "4px", position: "relative" }}
      >
        {filteredData.length === 0 ? (
          <div className="tree-empty">
            {localSearch
              ? `No matches for "${localSearch}"`
              : "No items found"}
          </div>
        ) : (
          filteredData.map((node) => renderNode(node))
        )}
      </div>

      {/* ── Global styles ────────────────────────────────────────── */}
      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }

        .tree-node {
          display:       flex;
          align-items:   center;
          padding:       3px 6px 3px 0;
          border-radius: 4px;
          transition:    background 0.1s;
          min-height:    24px;
        }
        .tree-node:hover { background: rgba(99,102,241,0.08); }

        .tree-node[draggable="true"]:hover {
          background: rgba(99,102,241,0.13);
          cursor: grab;
        }
        .tree-node[draggable="true"]:active { cursor: grabbing; }

        .tree-expand-icon {
          width:       16px;
          text-align:  center;
          font-size:   9px;
          color:       #94a3b8;
          flex-shrink: 0;
        }
        .tree-icon {
          margin-right: 5px;
          font-size:    13px;
          flex-shrink:  0;
        }
        .tree-label {
          font-size:     12px;
          color:         #374151;
          overflow:      hidden;
          text-overflow: ellipsis;
          white-space:   nowrap;
        }
        .tree-children { margin-left: 0; }
        .tree-empty {
          padding:    16px;
          text-align: center;
          color:      #999;
          font-style: italic;
        }
      `}</style>
    </div>
  );
}