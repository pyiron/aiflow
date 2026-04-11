import React, { useState, useEffect } from "react";
import { TreeNode } from "./types";
import { Cross2Icon, ReloadIcon } from "@radix-ui/react-icons";

interface TreeViewProps {
  treeData: TreeNode[];
  onFileClick?: (node: TreeNode) => void;
  onDirectoryClick?: (node: TreeNode) => void;
  onRefresh?: () => void;
  searchQuery?: string;
  extensions?: string[];
  title?: string;
  onBatchLoadFunctions?: () => void;
  allFunctionsLoaded?: boolean;
}

/**
 * TreeView component for browsing files and directories
 * Supports filtering, search with auto-expand, and click handlers
 */
export default function TreeView({
  treeData,
  onFileClick,
  onDirectoryClick,
  onRefresh,
  searchQuery = "",
  extensions,
  title = "File Browser",
  onBatchLoadFunctions,
  allFunctionsLoaded = false,
}: TreeViewProps) {
  const [expandedDirs, setExpandedDirs] = useState<Set<string>>(new Set());
  const [filteredData, setFilteredData] = useState<TreeNode[]>([]);
  const [localSearch, setLocalSearch] = useState<string>("");
  const [autoExpandPaths, setAutoExpandPaths] = useState<Set<string>>(new Set());
  const [caseSensitive, setCaseSensitive] = useState<boolean>(false);
  const [isBatchLoading, setIsBatchLoading] = useState<boolean>(false);
  const [hasSearchedOnce, setHasSearchedOnce] = useState<boolean>(false);

  // Initialize filteredData
  useEffect(() => {
    setFilteredData(treeData);
  }, [treeData]);

  // Filter data based on local search query (input box)
  useEffect(() => {
    if (localSearch && localSearch.trim()) {
      // Trigger batch load of all functions if not already loaded
      if (!hasSearchedOnce && onBatchLoadFunctions) {
        setIsBatchLoading(true);
        setHasSearchedOnce(true);
        onBatchLoadFunctions();
      }
      
      setFilteredData(filterBySearch(treeData, localSearch.trim()));
    } else if (extensions) {
      // No local search, but extension filter
      setFilteredData(filterByExtensions(treeData, extensions));
      setAutoExpandPaths(new Set());
    } else {
      // No filters
      setFilteredData(treeData);
      setAutoExpandPaths(new Set());
    }
  }, [localSearch, extensions, caseSensitive, treeData]);

  // Auto-expand all matched paths when filtered data changes
  useEffect(() => {
    if (autoExpandPaths.size > 0) {
      setExpandedDirs(autoExpandPaths);
    }
  }, [autoExpandPaths]);

  // Update loading state when functions are loaded
  useEffect(() => {
    if (allFunctionsLoaded && isBatchLoading) {
      setIsBatchLoading(false);
      // Re-apply filter now that functions are loaded
      if (localSearch && localSearch.trim()) {
        setFilteredData(filterBySearch(treeData, localSearch.trim()));
      }
    }
  }, [allFunctionsLoaded, localSearch, treeData]);

  // Toggle directory expansion
  const toggleDir = (path: string) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(path)) {
        next.delete(path);
      } else {
        next.add(path);
      }
      return next;
    });
  };

  // Filter by extensions
  const filterByExtensions = (nodes: TreeNode[], exts: string[]): TreeNode[] => {
    return nodes
      .filter((node) => {
        if (node.type === "directory") {
          return true;
        }
        return extensions && extensions.includes(node.extension || "");
      })
      .map((node) => {
        if (node.type === "directory" && node.children) {
          return {
            ...node,
            children: filterByExtensions(node.children, exts),
          };
        }
        return node;
      });
  };

  // Filter by search query - smart filtering that keeps only matching nodes
  const filterBySearch = (nodes: TreeNode[], query: string): TreeNode[] => {
    const lowerQuery = query.toLowerCase();
    const matchedPaths = new Set<string>();
    
    // Recursive function to filter and track matches
    const filterNode = (node: TreeNode): TreeNode | null => {
      const matches = caseSensitive 
        ? node.name.includes(query)
        : node.name.toLowerCase().includes(lowerQuery);
      
      // For .py files, check functions
      if (node.type === "file" && node.path.endsWith(".py") && node.functions) {
        const matchedFuncs = node.functions.filter((func: any) => 
          caseSensitive 
            ? func.name.includes(query)
            : func.name.toLowerCase().includes(lowerQuery)
        );
        
        if (matchedFuncs.length > 0 || matches) {
          // File or its functions match - keep file with matching functions only
          const result: TreeNode = { ...node };
          if (matchedFuncs.length > 0) {
            result.functions = matchedFuncs;
            matchedPaths.add(node.path); // Auto-expand this file
          }
          return result;
        }
        return null;
      }
      
      // For directories, check children
      if (node.type === "directory" && node.children) {
        const filteredChildren = node.children
          .map(filterNode)
          .filter((n): n is TreeNode => n !== null);
        
        if (filteredChildren.length > 0 || matches) {
          // Directory or its children match
          const result: TreeNode = {
            ...node,
            children: filteredChildren,
          };
          if (filteredChildren.length > 0) {
            matchedPaths.add(node.path); // Auto-expand this directory
          }
          return result;
        }
        return null;
      }
      
      // For regular files or functions
      return matches ? node : null;
    };
    
    const filtered = nodes
      .map(filterNode)
      .filter((n): n is TreeNode => n !== null);
    
    // Auto-expand all matched paths
    setAutoExpandPaths(matchedPaths);
    
    return filtered;
  };

  // Highlight matching text in node name
  const highlightMatch = (text: string, query: string): React.ReactNode => {
    if (!query || !query.trim()) return text;
    
    const index = caseSensitive 
      ? text.indexOf(query)
      : text.toLowerCase().indexOf(query.toLowerCase());
    
    if (index === -1) return text;
    
    const before = text.slice(0, index);
    const match = text.slice(index, index + query.length);
    const after = text.slice(index + query.length);
    
    return (
      <span>
        {before}
        <strong style={{ color: "#6366f1" }}>{match}</strong>
        {after}
      </span>
    );
  };

  // Render tree node
  const renderNode = (node: TreeNode, depth: number = 0): React.ReactNode => {
    const isExpanded = node.expanded || expandedDirs.has(node.path);
    const paddingLeft = `${depth * 16}px`;

    // Determine if this is a Python file that can be expanded
    const isPythonFile = node.type === "file" && node.path.endsWith(".py");
    const isWorkflowFile = node.type === "file" && node.path.endsWith(".json");
    const hasFunctions = node.functions && node.functions.length > 0;
    const hasError = node.hasError;

    return (
      <div key={node.path}>
        <div
          className="tree-node"
          style={{
            paddingLeft,
            cursor: node.type === "directory" || isPythonFile || isWorkflowFile ? "pointer" : "default",
          }}
          onClick={() => {
            if (node.type === "directory") {
              toggleDir(node.path);
              onDirectoryClick?.(node);
            } else if (isPythonFile) {
              // Handle .py file click - expand/collapse to show functions
              if (node.expanded) {
                // Collapse
                node.expanded = false;
                if (node.type === "file") {
                  const nextExpanded = new Set(expandedDirs);
                  nextExpanded.delete(node.path);
                  setExpandedDirs(nextExpanded);
                }
              } else {
                // Expand - will trigger onFileClick to request functions
                node.expanded = true;
                onFileClick?.(node);
              }
            } else if (isWorkflowFile) {
              // Handle workflow JSON file click - load workflow
              onFileClick?.(node);
            } else if (node.type === "function") {
              // Handle function click - add node to graph
              onFileClick?.(node);
            }
          }}
        >
          {node.type === "directory" && (
            <span className="tree-expand-icon">
              {isExpanded ? "▼" : "▶"}
            </span>
          )}
          {isPythonFile && (
            <span className="tree-expand-icon">
              {isExpanded ? "▼" : "▶"}
            </span>
          )}
          <span 
            className={`tree-icon ${node.type === "directory" ? "folder" : "file"}`}
          >
            {hasError ? "⚠️" : 
             node.type === "directory" ? "📁" : 
             isPythonFile ? "🐍" :
             "📄"}
          </span>
          <span className="tree-label" title={hasError ? node.errorMessage : undefined}>
            {highlightMatch(node.name, localSearch)}
          </span>
        </div>
        
        {/* Render children for directories (folders first, then files, both alphabetically) */}
        {node.type === "directory" && isExpanded && node.children && (
          <div className="tree-children">
            {[...node.children].sort((a, b) => {
              // Directories before files
              if (a.type === 'directory' && b.type !== 'directory') return -1;
              if (a.type !== 'directory' && b.type === 'directory') return 1;
              
              // Same type: sort alphabetically
              return a.name.localeCompare(b.name, undefined, { sensitivity: 'base' });
            }).map((child) => renderNode(child, depth + 1))}
          </div>
        )}
        
        {/* Render functions for expanded Python files (sorted alphabetically) */}
        {isPythonFile && isExpanded && hasFunctions && node.functions && (
          <div className="tree-children">
            {[...node.functions].sort((a: any, b: any) => 
              a.name.localeCompare(b.name, undefined, { sensitivity: 'base' })
            ).map((func: any, index: number) => (
              <div key={`${node.path}-func-${index}`} style={{paddingLeft: `${(depth + 1) * 16}px`}}>
                <div
                  className="tree-node"
                  style={{cursor: "pointer"}}
                  onClick={(e) => {
                    e.stopPropagation();
                    onFileClick?.(func);
                  }}
                >
                  <span className="tree-expand-icon" style={{visibility: "hidden"}}>
                    ▶
                  </span>
                  <span className="tree-icon">
                    {func.nodeType === "class" ? "📦" : "🔧"}
                  </span>
                  <span className="tree-label">{highlightMatch(func.name, localSearch)}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  // Clear search
  const clearSearch = () => {
    setLocalSearch("");
    setAutoExpandPaths(new Set());
  };

  return (
    <div className="tree-view" style={{
      fontFamily: "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
      fontSize: "13px",
      background: "#f5f5f5",
      border: "1px solid #ddd",
      borderRadius: "4px",
      overflow: "auto",
    }}>
      {title && <div className="tree-title" style={{
        padding: "8px 12px",
        background: "#e0e0e0",
        borderBottom: "1px solid #ddd",
        fontWeight: "600",
        fontSize: "14px",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center"
      }}>
        <span>{title}</span>
        {onRefresh && (
          <button
            onClick={onRefresh}
            title="Refresh library"
            style={{
              padding: "4px 8px",
              border: "1px solid #ccc",
              borderRadius: "4px",
              background: "#ffffff",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "4px",
              fontSize: "12px",
              transition: "all 0.15s",
            }}
            onMouseEnter={(e) => {
              const b = e.currentTarget;
              b.style.background = "#f0f0f0";
              b.style.borderColor = "#999";
            }}
            onMouseLeave={(e) => {
              const b = e.currentTarget;
              b.style.background = "#ffffff";
              b.style.borderColor = "#ccc";
            }}
          >
            <ReloadIcon width={14} height={14} />
          </button>
        )}
      </div>}
      
      {/* Search input and case sensitivity toggle */}
      <div style={{
        padding: "6px 8px",
        borderBottom: `1px solid #e5e7eb`,
        background: "#fafafa"
      }}>
        <div style={{
          position: "relative",
          display: "flex",
          alignItems: "center"
        }}>
          <input
            type="text"
            placeholder="Search nodes..."
            value={localSearch}
            onChange={(e) => setLocalSearch(e.target.value)}
            disabled={isBatchLoading}
            style={{
              flex: 1,
              padding: "6px 28px 6px 10px",
              border: `1px solid ${localSearch ? "#6366f1" : "#d1d5db"}`,
              borderRadius: "5px",
              fontSize: "12px",
              background: isBatchLoading ? "#f3f4f6" : "#ffffff",
              outline: "none",
              transition: "border-color 0.15s, box-shadow 0.15s",
              opacity: isBatchLoading ? 0.6 : 1,
            }}
            onFocus={(e) => {
              if (!isBatchLoading) {
                e.target.style.borderColor = "#6366f1";
                e.target.style.boxShadow = "0 0 0 3px rgba(99,102,241,0.1)";
              }
            }}
            onBlur={(e) => {
              e.target.style.borderColor = localSearch ? "#6366f1" : "#d1d5db";
              e.target.style.boxShadow = "none";
            }}
          />
          {localSearch && !isBatchLoading && (
            <button
              onClick={clearSearch}
              title="Clear search"
              style={{
                position: "absolute",
                right: "8px",
                width: "18px",
                height: "18px",
                border: "none",
                background: "rgba(99,102,241,0.1)",
                borderRadius: "50%",
                color: "#6366f1",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "10px",
                transition: "background 0.15s",
              }}
              onMouseEnter={(e) => {
                (e.currentTarget as HTMLElement).style.background = "rgba(99,102,241,0.2)";
              }}
              onMouseLeave={(e) => {
                (e.currentTarget as HTMLElement).style.background = "rgba(99,102,241,0.1)";
              }}
            >
              <Cross2Icon width={10} height={10} />
            </button>
          )}
        </div>
        
        {/* Case-sensitive toggle */}
        <div style={{
          display: "flex",
          alignItems: "center",
          marginTop: "6px",
          padding: "0 2px"
        }}>
          <label style={{
            display: "flex",
            alignItems: "center",
            fontSize: "11px",
            color: "#6b7280",
            cursor: "pointer",
            userSelect: "none"
          }}>
            <input
              type="checkbox"
              checked={caseSensitive}
              onChange={(e) => setCaseSensitive(e.target.checked)}
              disabled={isBatchLoading}
              style={{
                marginRight: "6px",
                cursor: "pointer",
                accentColor: "#6366f1"
              }}
            />
            Case sensitive (Aa)
          </label>
        </div>
      </div>
      
      {/* Loading indicator */}
      {isBatchLoading && (
        <div style={{
          padding: "12px",
          background: "rgba(99,102,241,0.05)",
          borderBottom: `1px solid #e5e7eb`,
          display: "flex",
          alignItems: "center",
          gap: "8px",
          fontSize: "11px",
          color: "#6b7280"
        }}>
          <div style={{
            width: "14px",
            height: "14px",
            border: "2px solid #d1d5db",
            borderTopColor: "#6366f1",
            borderRadius: "50%",
            animation: "spin 1s linear infinite"
          }}></div>
          <span>Loading all functions for search...</span>
        </div>
      )}
      
      <div className="tree-content" style={{ padding: "4px", position: "relative" }}>
        {isBatchLoading && (
          <div style={{
            position: "absolute",
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: "rgba(255,255,255,0.6)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 1
          }}>
            <div style={{
              fontSize: "12px",
              color: "#6b7280",
              fontStyle: "italic"
            }}>Searching...</div>
          </div>
        )}
        
        {filteredData.length === 0 && !isBatchLoading ? (
          <div className="tree-empty" style={{
            padding: "16px",
            textAlign: "center",
            color: "#999",
            fontStyle: "italic"
          }}>{localSearch ? `No matches for "${localSearch}"` : "No items found"}</div>
        ) : (
          filteredData.map((node) => renderNode(node))
        )}
      </div>
      
      {/* Spinner animation CSS */}
      <style>{`
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
}