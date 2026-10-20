import React, { useEffect, useRef, useState } from "react";
import { LogEntry } from "./types";
import { SURFACE, BORDER, TEXT } from "./theme";

interface LogPanelProps {
  logData: LogEntry[];
  onClear?: () => void;
  title?: string;
  maxHeight?: string;
  autoScroll?: boolean;
  filterLevel?: "all" | "info" | "warning" | "error";
  onFilterChange?: (v: "all" | "info" | "warning" | "error") => void;
  /** When true, skip rendering the header row (filter + clear). Used when embedded in FlowPanel. */
  headerless?: boolean;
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
  headerless = false,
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
      border: `1px solid ${BORDER.light}`,
      borderRadius: "4px",
      overflow: "hidden",
      height: "100%",
    }}>
      {!headerless && <div className="log-header" style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        padding: "4px 8px",
        background: SURFACE.panelTabs,
        borderBottom: `1px solid ${BORDER.light}`,
      }}>
        <span className="log-title" style={{
          fontWeight: "600",
          fontSize: "12px",
          color: TEXT.primary,
        }}>
          {title}
        </span>
        <div style={{ display: "flex", gap: "6px" }}>
          <select
            value={filterLevel}
            onChange={(e) => setFilterLevel(e.target.value as any)}
            style={{
              padding: "1px 4px",
              background: "transparent",
              border: `1px solid ${BORDER.darkMedium}`,
              borderRadius: "4px",
              fontSize: "11px",
              color: TEXT.secondary,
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
                padding: "1px 7px",
                background: "transparent",
                border: `1px solid ${BORDER.darkMedium}`,
                borderRadius: "4px",
                cursor: "pointer",
                fontSize: "11px",
                color: TEXT.secondary,
              }}
            >
              Clear
            </button>
          )}
        </div>
      </div>}
      <div
        ref={logRef}
        className="log-content"
        style={{
          padding: "8px 12px",
          fontFamily: "'JetBrains Mono','Fira Code',monospace",
          fontSize: "12px",
          lineHeight: "1.6",
          background: SURFACE.panelContent,
          overflow: "auto",
          flex: 1,
          minHeight: 0,
        }}
      >
        {filteredLogs.length === 0 ? (
          <div style={{
            color: TEXT.muted,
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
                padding: "3px 0",
                borderBottom: `1px solid ${BORDER.light}`,
              }}
            >
              <span
                className="log-timestamp"
                style={{
                  color: TEXT.muted,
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
                  color: TEXT.primary,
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