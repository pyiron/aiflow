import React, { useState, useEffect } from "react";
import { TreeNode } from "./types";

interface TreeViewProps {
  treeData: TreeNode[];
  onFileClick?: (node: TreeNode) => void;
  onDirectoryClick?: (node: TreeNode) => void;
  searchQuery?: string;
  extensions?: string[];
  title?: string;
}

/**
 * TreeView component for browsing files and directories
 * Supports filtering, search, and click handlers
 */
export default function TreeView({
  treeData,
  onFileClick,
  onDirectoryClick,
  searchQuery = "",
  extensions,
  title = "File Browser",
}: TreeViewProps) {
  const [expandedDirs, setExpandedDirs] = useState<Set<string>>(new Set());
  const [filteredData, setFilteredData] = useState<TreeNode[]>(treeData);

  // Filter data based on search query and extensions
  useEffect(() => {
    if (!searchQuery && extensions) {
      // Filter by extensions only
      setFilteredData(filterByExtensions(treeData, extensions));
    } else if (searchQuery) {
      // Filter by search query
      setFilteredData(filterBySearch(treeData, searchQuery));
    } else if (!extensions) {
      // No filters
      setFilteredData(treeData);
    } else {
      setFilteredData(treeData);
    }
  }, [treeData, searchQuery, extensions]);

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

  // Filter by search query
  const filterBySearch = (nodes: TreeNode[], query: string): TreeNode[] => {
    const lowerQuery = query.toLowerCase();
    
    return nodes
      .map((node) => {
        if (node.type === "directory" && node.children) {
          const filteredChildren = filterBySearch(node.children, query);
          if (filteredChildren.length > 0 || node.name.toLowerCase().includes(lowerQuery)) {
            return {
              ...node,
              children: filteredChildren,
            };
          }
          return null;
        }
        if (node.name.toLowerCase().includes(lowerQuery)) {
          return node;
        }
        return null;
      })
      .filter((node): node is TreeNode => node !== null);
  };

  // Render tree node
  const renderNode = (node: TreeNode, depth: number = 0): React.ReactNode => {
    const isExpanded = expandedDirs.has(node.path);
    const paddingLeft = `${depth * 16}px`;

    return (
      <div key={node.path}>
        <div
          className="tree-node"
          style={{
            paddingLeft,
            cursor: node.type === "directory" ? "pointer" : "default",
          }}
          onClick={() => {
            if (node.type === "directory") {
              toggleDir(node.path);
              onDirectoryClick?.(node);
            } else {
              onFileClick?.(node);
            }
          }}
        >
          {node.type === "directory" && (
            <span className="tree-expand-icon">
              {isExpanded ? "▼" : "▶"}
            </span>
          )}
          <span 
            className={`tree-icon ${node.type === "directory" ? "folder" : "file"}`}
          >
            {node.type === "directory" ? "📁" : "📄"}
          </span>
          <span className="tree-label">{node.name}</span>
        </div>
        {node.type === "directory" && isExpanded && node.children && (
          <div className="tree-children">
            {node.children.map((child) => renderNode(child, depth + 1))}
          </div>
        )}
      </div>
    );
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
        fontSize: "14px"
      }}>{title}</div>}
      <div className="tree-content" style={{ padding: "4px" }}>
        {filteredData.length === 0 ? (
          <div className="tree-empty" style={{
            padding: "16px",
            textAlign: "center",
            color: "#999",
            fontStyle: "italic"
          }}>No items found</div>
        ) : (
          filteredData.map((node) => renderNode(node))
        )}
      </div>
    </div>
  );
}