import React, { useEffect, useRef } from "react";
import { useState } from "react";

interface OutputPanelProps {
  outputData: string;
  onClear?: () => void;
  title?: string;
  maxHeight?: string;
  syntaxHighlight?: boolean;
}

/**
 * OutputPanel component for displaying execution output
 * Supports syntax highlighting and auto-scroll
 */
export default function OutputPanel({
  outputData,
  onClear,
  title = "Output",
  maxHeight = "400px",
  syntaxHighlight = false,
}: OutputPanelProps) {
  const outputRef = useRef<HTMLPreElement>(null);

  // Auto-scroll to bottom when output changes
  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [outputData]);

  // Simple syntax highlighting for Python code
  const highlightCode = (code: string): string => {
    if (!syntaxHighlight) return code;
    
    // Very basic syntax highlighting - in production use a library like Prism or Highlight.js
    let highlighted = code
      .replace(/&/g, "&")
      .replace(/</g, "<")
      .replace(/>/g, ">")
      .replace(/(def |class |import |from )/g, '<span style="color: #569cd6;">$1</span>')
      .replace(/(".*?"|'.*?')/g, '<span style="color: #ce9178;">$1</span>')
      .replace(/(#[^\n]*)/g, '<span style="color: #6a9955;">$1</span>')
      .replace(/\b(True|False|None)\b/g, '<span style="color: #569cd6;">$1</span>')
      .replace(/\b(\d+)\b/g, '<span style="color: #b5cea8;">$1</span>');
    
    return highlighted;
  };

  return (
    <div className="output-panel" style={{
      display: "flex",
      flexDirection: "column",
      border: "1px solid #ddd",
      borderRadius: "4px",
      overflow: "hidden",
      height: "100%",
    }}>
      <div className="output-header" style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        padding: "8px 12px",
        background: "#e0e0e0",
        borderBottom: "1px solid #ddd",
      }}>
        <span className="output-title" style={{
          fontWeight: "600",
          fontSize: "14px",
        }}>
          {title}
        </span>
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
      <pre
        ref={outputRef}
        className="output-content"
        style={{
          margin: "0",
          padding: "12px",
          fontFamily: "'Consolas', 'Monaco', monospace",
          fontSize: "13px",
          lineHeight: "1.5",
          background: "#ffffff",
          overflow: "auto",
          maxHeight: maxHeight,
          whiteSpace: "pre-wrap",
          wordWrap: "break-word",
        }}
        dangerouslySetInnerHTML={{
          __html: highlightCode(outputData || "No output yet...")
        }}
      />
    </div>
  );
}