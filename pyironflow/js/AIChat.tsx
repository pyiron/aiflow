import React, { useState, useRef, useEffect } from "react";
import { ChatMessage } from "./types";

interface AIChatProps {
  aiData: ChatMessage[];
  onSendMessage?: (message: string) => void;
  onClear?: () => void;
  title?: string;
  maxHeight?: string;
  disabled?: boolean;
}

/**
 * AIChat component for interacting with AI assistant
 * Displays chat history and handles message input
 */
export default function AIChat({
  aiData,
  onSendMessage,
  onClear,
  title = "AI Assistant",
  maxHeight = "400px",
  disabled = false,
}: AIChatProps) {
  const [input, setInput] = useState("");
  const [expandedMessages, setExpandedMessages] = useState<Set<string>>(new Set());
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [aiData]);

  const handleSend = () => {
    if (input.trim() && onSendMessage) {
      onSendMessage(input.trim());
      setInput("");
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const toggleExpand = (messageId: string) => {
    setExpandedMessages((prev) => {
      const next = new Set(prev);
      if (next.has(messageId)) {
        next.delete(messageId);
      } else {
        next.add(messageId);
      }
      return next;
    });
  };

  const getTimeString = (timestamp: string): string => {
    try {
      const date = new Date(timestamp);
      return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  };

  const hasReasoning = (message: ChatMessage): boolean => {
    return message.role === "assistant" && !!message.reasoning && message.reasoning.trim().length > 0;
  };

  const hasDebugInfo = (message: ChatMessage): boolean => {
    return message.role === "assistant" && !!message.debugInfo && message.debugInfo.trim().length > 0;
  };

  return (
    <div className="ai-chat" style={{
      display: "flex",
      flexDirection: "column",
      border: "1px solid #ddd",
      borderRadius: "4px",
      overflow: "hidden",
      height: "100%",
    }}>
      <div className="chat-header" style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        padding: "8px 12px",
        background: "#e0e0e0",
        borderBottom: "1px solid #ddd",
      }}>
        <span className="chat-title" style={{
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
      
      <div
        className="chat-messages"
        style={{
          flex: 1,
          padding: "12px",
          overflowY: "auto",
          background: "#ffffff",
          maxHeight: maxHeight,
        }}
      >
        {aiData.length === 0 ? (
          <div style={{
            color: "#999",
            fontStyle: "italic",
            textAlign: "center",
            padding: "20px",
          }}>
            No messages yet. Start by typing a prompt below.
          </div>
        ) : (
          <>
            {aiData.map((message, index) => (
              <div
                key={message.id || index}
                className={`chat-message ${message.role}`}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  marginBottom: "12px",
                  ...(message.role === "user" ? {
                    alignItems: "flex-end",
                  } : {
                    alignItems: "flex-start",
                  }),
                }}
              >
                {message.role === "system" ? (
                  // System message styling
                  <div style={{
                    padding: "6px 10px",
                    background: "#f0f0f0",
                    color: "#666",
                    fontSize: "12px",
                    fontStyle: "italic",
                    borderRadius: "4px",
                    maxWidth: "100%",
                    textAlign: "center",
                  }}>
                    {message.content}
                  </div>
                ) : (
                  // User and assistant messages
                  <>
                    <div
                      className="message-content"
                      style={{
                        padding: "8px 12px",
                        borderRadius: "8px",
                        maxWidth: "80%",
                        ...(message.role === "user" ? {
                          background: "#007bff",
                          color: "#ffffff",
                        } : {
                          background: "#f0f0f0",
                          color: "#212529",
                        }),
                      }}
                    >
                      {message.content}
                    </div>
                    
                    {/* Expandable Reasoning Section */}
                    {hasReasoning(message) && (
                      <div style={{ width: "80%", marginTop: "4px" }}>
                        <button
                          onClick={() => toggleExpand(message.id || String(index))}
                          style={{
                            padding: "4px 8px",
                            background: "#e9ecef",
                            border: "1px solid #ced4da",
                            borderRadius: "4px",
                            cursor: "pointer",
                            fontSize: "11px",
                            color: "#495057",
                            display: "flex",
                            alignItems: "center",
                            gap: "4px",
                          }}
                          onMouseOver={(e) => {
                            e.currentTarget.style.background = "#dee2e6";
                          }}
                          onMouseOut={(e) => {
                            e.currentTarget.style.background = "#e9ecef";
                          }}
                        >
                          🧠 {expandedMessages.has(message.id || String(index)) ? "Hide Reasoning" : "Show Reasoning"}
                        </button>
                        {expandedMessages.has(message.id || String(index)) && message.reasoning && (
                          <div style={{
                            marginTop: "8px",
                            padding: "8px",
                            background: "#f8f9fa",
                            border: "1px solid #e9ecef",
                            borderRadius: "4px",
                            fontSize: "12px",
                            fontFamily: "'Courier New', monospace",
                            whiteSpace: "pre-wrap",
                            wordBreak: "break-word",
                          }}>
                            <div style={{
                              fontWeight: "600",
                              marginBottom: "4px",
                              fontSize: "11px",
                              color: "#6c757d",
                            }}>
                              LLM Reasoning:
                            </div>
                            {message.reasoning}
                          </div>
                        )}
                      </div>
                    )}
                    
                    {/* Expandable Debug Info Section */}
                    {hasDebugInfo(message) && (
                      <div style={{ width: "80%", marginTop: "4px" }}>
                        <button
                          onClick={() => toggleExpand(`${message.id || String(index)}-debug`)}
                          style={{
                            padding: "4px 8px",
                            background: "#fff3cd",
                            border: "1px solid #ffeaa7",
                            borderRadius: "4px",
                            cursor: "pointer",
                            fontSize: "11px",
                            color: "#856404",
                            display: "flex",
                            alignItems: "center",
                            gap: "4px",
                          }}
                          onMouseOver={(e) => {
                            e.currentTarget.style.background = "#ffeeba";
                          }}
                          onMouseOut={(e) => {
                            e.currentTarget.style.background = "#fff3cd";
                          }}
                        >
                          🔧 {expandedMessages.has(`${message.id || String(index)}-debug`) ? "Hide Debug" : "Show Debug"}
                        </button>
                        {expandedMessages.has(`${message.id || String(index)}-debug`) && message.debugInfo && (
                          <div style={{
                            marginTop: "8px",
                            padding: "8px",
                            background: "#fffbeb",
                            border: "1px solid #fed7aa",
                            borderRadius: "4px",
                            fontSize: "11px",
                            fontFamily: "'Courier New', monospace",
                            whiteSpace: "pre-wrap",
                            wordBreak: "break-word",
                            color: "#92400e",
                          }}>
                            <div style={{
                              fontWeight: "600",
                              marginBottom: "4px",
                              fontSize: "11px",
                            }}>
                              Debug Information:
                            </div>
                            {message.debugInfo}
                          </div>
                        )}
                      </div>
                    )}
                    
                    <span
                      className="message-time"
                      style={{
                        fontSize: "10px",
                        color: "#6c757d",
                        marginTop: "2px",
                      }}
                    >
                      {getTimeString(message.timestamp)}
                    </span>
                  </>
                )}
              </div>
            ))}
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      <div
        className="chat-input-container"
        style={{
          padding: "12px",
          borderTop: "1px solid #ddd",
          background: "#f8f9fa",
        }}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Type your prompt here... (Press Enter to send)"
          disabled={disabled}
          style={{
            width: "100%",
            padding: "8px",
            border: "1px solid #ccc",
            borderRadius: "4px",
            fontFamily: "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
            fontSize: "13px",
            resize: "vertical",
            minHeight: "60px",
            ...(disabled ? {
              background: "#e9ecef",
              cursor: "not-allowed",
            } : {}),
          }}
        />
        <div className="chat-actions" style={{
          display: "flex",
          justifyContent: "flex-end",
          marginTop: "8px",
        }}>
          <button
            className="send-button"
            onClick={handleSend}
            disabled={disabled || !input.trim()}
            style={{
              padding: "6px 16px",
              background: "#007bff",
              color: "#ffffff",
              border: "none",
              borderRadius: "4px",
              cursor: "pointer",
              fontSize: "13px",
              fontWeight: "500",
              ...(disabled || !input.trim() ? {
                opacity: 0.5,
                cursor: "not-allowed",
              } : {}),
            }}
            onMouseOver={(e) => {
              if (!disabled && input.trim()) {
                e.currentTarget.style.background = "#0056b3";
              }
            }}
            onMouseOut={(e) => {
              e.currentTarget.style.background = "#007bff";
            }}
          >
            Send
          </button>
        </div>
      </div>
    </div>
  );
}