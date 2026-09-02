import React, { useEffect, useRef, useState } from "react";
import { LogEntry } from "./types";

interface LogPanelProps {
  logData: LogEntry[];
  onClear?: () => void;
  title?: string;
  maxHeight?: string;
  autoScroll?: boolean;
  filterLevel?: "all" | "info" | "warning" | "error";
  onFilterChange?: (v: "all" | "info" | "warning" | "error") => void;
}

/**
 * LogPanel component for displaying log messages
 * Supports filtering by log level and auto-scroll
 */
export default function LogPanel({
  logData,
  onClear,
  title = "Log",
  maxHeight = "400px",
  autoScroll = true,
  filterLevel: filterLevelProp,
  onFilterChange,
}: LogPanelProps) {
  const logRef = useRef<HTMLDivElement>(null);
  const [internalFilter, setInternalFilter] = useState<"all" | "info" | "warning" | "error">("all");
  const filterLevel = filterLevelProp ?? internalFilter;
  const setFilterLevel = onFilterChange ?? setInternalFilter;

  // Auto-scroll to bottom when logs change
  useEffect(() => {
    if (autoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logData, autoScroll]);

  // Get color for log level
  const getLevelColor = (level: string): string => {
    switch (level) {
      case "error":
        return "#dc3545";
      case "warning":
        return "#ffc107";
      case "debug":
        return "#6c757d";
      case "info":
      default:
        return "#17a2b8";
    }
  };

  // Filter logs by level
  const filteredLogs = logData.filter((log) => {
    if (filterLevel === "all") return true;
    return log.level === filterLevel;
  });

  return (
    <div className="log-panel" style={{
      display: "flex",
      flexDirection: "column",
      border: "1px solid #ddd",
      borderRadius: "4px",
      overflow: "hidden",
      height: "100%",
    }}>
      <div className="log-header" style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        padding: "8px 12px",
        background: "#e0e0e0",
        borderBottom: "1px solid #ddd",
      }}>
        <span className="log-title" style={{
          fontWeight: "600",
          fontSize: "14px",
        }}>
          {title}
        </span>
        <div style={{ display: "flex", gap: "8px" }}>
          <select
            value={filterLevel}
            onChange={(e) => setFilterLevel(e.target.value as any)}
            style={{
              padding: "4px 8px",
              background: "#ffffff",
              border: "1px solid #ccc",
              borderRadius: "3px",
              fontSize: "12px",
              cursor: "pointer",
            }}
          >
            <option value="all">All</option>
            <option value="error">Error</option>
            <option value="warning">Warning</option>
            <option value="info">Info</option>
            <option value="debug">Debug</option>
          </select>
          {onClear && (
            <button
              className="clear-button"
              onClick={onClear}
              style={{
                padding: "4px 12px",
                background: "#ffffff",
                border: "1px solid #ccc",
                borderRadius: "3px",
                cursor: "pointer",
                fontSize: "12px",
              }}
              onMouseOver={(e) => {
                e.currentTarget.style.background = "#f5f5f5";
              }}
              onMouseOut={(e) => {
                e.currentTarget.style.background = "#ffffff";
              }}
            >
              Clear
            </button>
          )}
        </div>
      </div>
      <div
        ref={logRef}
        className="log-content"
        style={{
          padding: "12px",
          fontFamily: "'Consolas', 'Monaco', monospace",
          fontSize: "12px",
          lineHeight: "1.6",
          background: "#ffffff",
          overflow: "auto",
          flex: 1,
          minHeight: 0,
        }}
      >
        {filteredLogs.length === 0 ? (
          <div style={{
            color: "#999",
            fontStyle: "italic",
            textAlign: "center",
            padding: "20px",
          }}>
            No logs yet...
          </div>
        ) : (
          filteredLogs.map((log, index) => (
            <div
              key={`${log.timestamp}-${index}`}
              className="log-entry"
              style={{
                padding: "4px 0",
                borderBottom: "1px solid #f0f0f0",
              }}
            >
              <span
                className="log-timestamp"
                style={{
                  color: "#6c757d",
                  marginRight: "8px",
                  fontSize: "11px",
                }}
              >
                {log.timestamp}
              </span>
              <span
                className="log-level"
                style={{
                  color: getLevelColor(log.level),
                  fontWeight: "600",
                  marginRight: "8px",
                  fontSize: "11px",
                  textTransform: "uppercase",
                }}
              >
                [{log.level}]
              </span>
              <span
                className="log-message"
                style={{
                  color: "#212529",
                }}
              >
                {log.message}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}