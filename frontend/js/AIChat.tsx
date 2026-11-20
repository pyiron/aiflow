import React, { useState, useRef, useEffect } from "react";
import { AIConfig, AIState, ChatMessage, ModelCheck } from "./types";
import CodeBlock from "./CodeBlock";
import AIHistory from "./AIHistory";

interface AIChatProps {
  aiData: ChatMessage[];
  /** The request carries the control bar's settings alongside the prompt. */
  onSendMessage?: (message: string, config?: AIConfig) => void;
  onClear?: () => void;
  /** What the assistant is doing right now, from the ai_state traitlet */
  aiState?: AIState;
  /** Ask a running assistant to stop at its next step */
  onStop?: () => void;
  /** Answer a pending confirmation for a destructive tool call */
  onConfirm?: (pendingId: string, approve: boolean) => void;
  /** Put an earlier version of the workflow back on the canvas */
  onApplyCode?: (code: string) => void;
  /** Persist a control-bar change without sending a request */
  onConfigChange?: (config: AIConfig) => void;
  /** Ask the engine which models it offers, for the model combo box */
  onRefreshModels?: (backend: string) => void;
  /** Write the whole transcript to disk under this name */
  onSaveConversation?: (name: string) => void;
  /** Replace the transcript with a saved one */
  onLoadConversation?: (name: string) => void;
  /** Delete a saved chat, and the scratch directory its run used */
  onDeleteConversation?: (name: string) => void;
  /** Delete several saved chats at once */
  onDeleteConversations?: (names: string[]) => void;
  /** Open one workflow out of a saved chat as a new canvas tab */
  onOpenWorkflow?: (name: string, version: number) => void;
  /** Re-read the saved conversations from disk */
  onRefreshHistory?: () => void;
  /** Put the current chat away and start an empty one */
  onNewConversation?: () => void;
  title?: string;
  maxHeight?: string;
  disabled?: boolean;
}

type AISubTab = "chat" | "history";

/** Mirrors FlowPanel's sub-tab strip, so the two panels read as one GUI. */
const subTabBtnStyle = (active: boolean): React.CSSProperties => ({
  padding: "0 10px",
  border: "none",
  borderRadius: "3px 3px 0 0",
  borderBottom: active ? "2px solid #007bff" : "2px solid transparent",
  background: active ? "#eef4ff" : "transparent",
  color: active ? "#0b3d91" : "#6c757d",
  cursor: "pointer",
  fontSize: "11px",
  fontWeight: active ? 600 : 400,
  height: "100%",
  flexShrink: 0,
});

/** Roles that make up the assistant's working-out rather than its answer. */
const ACTIVITY_ROLES = new Set(["thinking", "tool"]);

type ChatGroup =
  | { kind: "message"; message: ChatMessage; index: number }
  | { kind: "activity"; id: string; messages: ChatMessage[]; index: number };

/**
 * Fold runs of thinking/tool messages into one group each.
 *
 * A single request produces dozens of these; left flat they bury the two lines
 * the user actually asked for.  Grouping them lets the panel show one
 * collapsible block per stretch of work — live while it happens, folded away
 * once the assistant has moved on.
 */
export function groupMessages(messages: ChatMessage[]): ChatGroup[] {
  const groups: ChatGroup[] = [];
  messages.forEach((message, index) => {
    if (!ACTIVITY_ROLES.has(message.role)) {
      groups.push({ kind: "message", message, index });
      return;
    }
    const last = groups[groups.length - 1];
    if (last && last.kind === "activity") {
      last.messages.push(message);
    } else {
      groups.push({
        kind: "activity",
        id: message.id || `activity-${index}`,
        messages: [message],
        index,
      });
    }
  });
  return groups;
}

/**
 * Number the workflow listings in the transcript, oldest first.
 *
 * The chat is the version history: every workflow the assistant produced stays
 * in it, so a run that ended worse than it started is undone by going back up
 * and restoring an earlier one.  Numbering them gives the user something to
 * name the version by ("v2 was the good one") rather than a wall of code.
 *
 * The same code twice in a row — the assistant re-applying what is already on
 * the canvas — counts once, so re-checks do not inflate the numbering.
 */
export function codeVersions(messages: ChatMessage[]): Map<string, number> {
  const versions = new Map<string, number>();
  let n = 0;
  let previous = "";
  messages.forEach((message, index) => {
    if (!message.code) return;
    if (message.code !== previous) n += 1;
    previous = message.code;
    versions.set(message.id || String(index), n);
  });
  return versions;
}

/** A name to offer when saving: the first few words the user asked for. */
export function suggestedName(messages: ChatMessage[]): string {
  const first = messages.find((m) => m.role === "user");
  const words = (first?.content || "").trim().split(/\s+/).slice(0, 6).join(" ");
  return words.slice(0, 60) || "conversation";
}

/** What the panel falls back to before Python has sent its saved settings. */
const DEFAULT_CONFIG: AIConfig = {
  backend: "claude_code",
  model: "sonnet",
  mode: "create",
  verify: "executes",
  max_repairs: 3,
  optimize: true,
};

/**
 * Models to offer before Python has sent its own lists.
 *
 * Mirrors pyiron_ai.workflow_assistant.available_models: Claude Code's aliases
 * are fixed, while the OpenAI-compatible endpoint only gives up its real list
 * when asked over the network — hence the refresh button next to the field.
 */
const FALLBACK_MODELS: Record<string, string[]> = {
  claude_code: ["sonnet", "opus", "haiku", "fable"],
  openai: ["openai-gpt-oss-120b"],
};

/** The select entry that swaps the dropdown for a free-text model id. */
const CUSTOM_MODEL = "__custom__";

/** How Python's verdict on the model is drawn next to the field. */
const MODEL_CHECK_STYLE: Record<string, { mark: string; colour: string }> = {
  ok: { mark: "✓", colour: "#198754" },
  replaced: { mark: "⚠", colour: "#fd7e14" },
  invalid: { mark: "✗", colour: "#dc3545" },
  unchecked: { mark: "?", colour: "#6c757d" },
};

const CONTROL_STYLE: React.CSSProperties = {
  padding: "2px 4px",
  border: "1px solid #ccc",
  borderRadius: "3px",
  fontSize: "11px",
  background: "#ffffff",
};

/** Tint for the little status dot on a system message. */
const STATUS_COLOUR: Record<string, string> = {
  running: "#0d6efd",
  ok: "#198754",
  warn: "#fd7e14",
  error: "#dc3545",
};

/**
 * One stretch of the assistant working, as a collapsible block.
 *
 * Open, it is a running commentary — what the agent is reading, which tool it
 * reached for, what came back wrong.  Closed, it is a single line saying how
 * many steps it took and what the last one was, which is all that is worth
 * keeping once the answer is there.
 */
function ActivityBlock({
  group,
  open,
  live,
  onToggle,
  renderStep,
}: {
  group: Extract<ChatGroup, { kind: "activity" }>;
  open: boolean;
  live: boolean;
  onToggle: (id: string, open: boolean) => void;
  /** How to draw a tool step — the same renderer the flat chat uses, so a
   *  tool call keeps its own expandable arguments and result. */
  renderStep: (message: ChatMessage, index: number) => React.ReactNode;
}) {
  const steps = group.messages.length;
  const last = group.messages[steps - 1];
  const failed = group.messages.some((m) => m.status === "error");

  return (
    <div className="activity-block" style={{ width: "95%", marginBottom: "12px" }}>
      <button
        className="activity-toggle"
        onClick={() => onToggle(group.id, !open)}
        title={open ? "Hide what the assistant is doing" : "Show what the assistant did"}
        style={{
          width: "100%",
          textAlign: "left",
          padding: "4px 8px",
          background: live ? "#eef4ff" : "#f4f4f5",
          border: `1px solid ${live ? "#cfe0ff" : "#e4e4e7"}`,
          borderRadius: "4px",
          cursor: "pointer",
          fontSize: "11px",
          color: failed ? "#dc3545" : live ? "#0b3d91" : "#6c757d",
          display: "flex",
          gap: "6px",
          alignItems: "center",
        }}
      >
        <span>{open ? "▾" : "▸"}</span>
        <span>{live ? "⏳" : "🧠"}</span>
        <span style={{ fontWeight: 600 }}>
          {steps} {steps === 1 ? "step" : "steps"}
        </span>
        {/* Only worth showing while the steps themselves are hidden. */}
        {!open && (
          <span
            className="activity-summary"
            style={{
              flex: 1,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            {last?.tool || last?.content}
          </span>
        )}
      </button>

      {open && (
        <div
          className="activity-steps"
          style={{
            marginTop: "4px",
            padding: "6px 8px",
            background: "#fbfbfc",
            border: "1px solid #e9ecef",
            borderRadius: "4px",
            maxHeight: "320px",
            overflowY: "auto",
          }}
        >
          {group.messages.map((message, i) =>
            message.role === "tool" ? (
              renderStep(message, group.index + i)
            ) : (
              <div
                key={message.id || i}
                className={`activity-step ${message.role}`}
                style={{
                  marginBottom: "4px",
                  fontSize: "11px",
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  color: STATUS_COLOUR[message.status ?? ""] ?? "#495057",
                  fontFamily: message.tool ? "'Courier New', monospace" : "inherit",
                }}
              >
                {message.tool ? `🔧 ${message.tool} · ` : ""}
                {message.content}
              </div>
            )
          )}
        </div>
      )}
    </div>
  );
}

/**
 * AIChat component for interacting with AI assistant
 * Displays chat history and handles message input
 */
export default function AIChat({
  aiData,
  onSendMessage,
  onClear,
  aiState,
  onStop,
  onConfirm,
  onApplyCode,
  onConfigChange,
  onRefreshModels,
  onSaveConversation,
  onLoadConversation,
  onDeleteConversation,
  onDeleteConversations,
  onOpenWorkflow,
  onRefreshHistory,
  onNewConversation,
  title = "AI Assistant",
  maxHeight = "400px",
  disabled = false,
}: AIChatProps) {
  const [subTab, setSubTab] = useState<AISubTab>("chat");
  const [input, setInput] = useState("");
  const [expandedMessages, setExpandedMessages] = useState<Set<string>>(new Set());
  // Only groups the user has clicked on; everything else follows the run.
  const [activityOverrides, setActivityOverrides] = useState<Record<string, boolean>>({});
  const [saveName, setSaveName] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const running = !!aiState?.running;
  // Python owns the settings; the panel only overlays what the user just
  // picked, so a config arriving from another tab does not clobber a choice
  // made half a second ago.
  const [overrides, setOverrides] = useState<AIConfig>({});
  const config: AIConfig = { ...DEFAULT_CONFIG, ...aiState?.config, ...overrides };

  const updateConfig = (change: Partial<AIConfig>) => {
    const next = { ...config, ...change };
    setOverrides((prev) => ({ ...prev, ...change }));
    onConfigChange?.(next);
  };

  /** The models *backend* offers, as far as the panel knows. */
  const modelsFor = (backend: string): string[] =>
    aiState?.models?.[backend] ?? FALLBACK_MODELS[backend] ?? [];

  const models = modelsFor(config.backend as string);
  // A model the engine's list does not have can only have been typed in, so the
  // free-text field is what should be showing it.
  const [customPicked, setCustomPicked] = useState(false);
  const customModel =
    customPicked || (!!config.model && !models.includes(config.model));

  /** Python's verdict, if it is about the model currently on screen. */
  const check: ModelCheck | undefined = aiState?.model_check;
  const modelCheck =
    check &&
    check.model === config.model &&
    check.backend === config.backend &&
    MODEL_CHECK_STYLE[check.status ?? ""]
      ? check
      : undefined;

  /**
   * Switch engine, taking the model with it.
   *
   * One settings file serves both engines, so a Claude alias left in the field
   * after switching to OpenAI would be sent to a provider that has never heard
   * of it.  Python's `_model_for` corrects that before the request goes out;
   * moving the field too is what makes the panel agree with what it will send.
   */
  const updateBackend = (backend: AIConfig["backend"]) => {
    const next = modelsFor(backend as string);
    const keep = config.model && next.includes(config.model);
    if (!keep) setCustomPicked(false);
    updateConfig({ backend, ...(keep ? {} : { model: next[0] ?? "" }) });
  };

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [aiData]);

  // Opening History asks for a fresh list.  Python pushes one after every run
  // too, but a chat saved in another tab, or a file removed on disk, only
  // shows up when somebody looks.
  const historyRef = useRef(onRefreshHistory);
  historyRef.current = onRefreshHistory;
  useEffect(() => {
    if (subTab === "history") historyRef.current?.();
  }, [subTab]);

  const handleSend = () => {
    if (input.trim() && onSendMessage && !running) {
      onSendMessage(input.trim(), config);
      setInput("");
    }
  };

  // Read inside the window listener below, which is registered once and so
  // cannot close over this render's handleSend.
  const sendRef = useRef(handleSend);
  sendRef.current = handleSend;

  /**
   * Enter sends, Shift+Enter adds a line — the usual chat-input contract.
   *
   * Both have to be taken off the event before the notebook host sees it: the
   * widget sits in a Jupyter cell where Shift+Enter means "run this cell",
   * which rebuilds the whole GUI and throws the conversation away with it.
   * The host binds it on `document`, and during the capture phase `window`
   * fires strictly before `document` regardless of registration order, so a
   * window-level capture listener is the only place that reliably runs first —
   * the same reasoning as the undo/redo keys in App.tsx.
   */
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Enter" || e.target !== inputRef.current) return;
      e.stopPropagation();
      e.stopImmediatePropagation();
      if (!e.shiftKey) {
        // Shift+Enter is left to the browser, whose default in a textarea is
        // exactly the new line the user asked for.
        e.preventDefault();
        sendRef.current();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, []);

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

  const groups = groupMessages(aiData);
  const versions = codeVersions(aiData);
  const latestVersion = Math.max(0, ...versions.values());
  const activityGroups = groups.filter(
    (g): g is Extract<ChatGroup, { kind: "activity" }> => g.kind === "activity"
  );
  const lastGroupId = activityGroups.length
    ? activityGroups[activityGroups.length - 1].id
    : "";

  /**
   * Whether an activity block is open.
   *
   * The default follows the run: while the assistant is working its current
   * block is open, so there is something to watch; when it stops, the block
   * folds into its summary line.  A click pins the block either way, because a
   * user reading through a step should not have it close underneath them.
   */
  const activityOpen = (group: ChatGroup & { kind: "activity" }): boolean => {
    const pinned = activityOverrides[group.id];
    if (pinned !== undefined) return pinned;
    return running && group.id === lastGroupId;
  };

  const toggleActivity = (id: string, open: boolean) =>
    setActivityOverrides((prev) => ({ ...prev, [id]: open }));

  const hasReasoning = (message: ChatMessage): boolean => {
    return message.role === "assistant" && !!message.reasoning && message.reasoning.trim().length > 0;
  };

  const hasDebugInfo = (message: ChatMessage): boolean => {
    return message.role === "assistant" && !!message.debugInfo && message.debugInfo.trim().length > 0;
  };

  /**
   * The workflow listing a message carries, if it carries one.
   *
   * The Restore button is offered on every version except the one that is
   * already on the canvas (the newest), and never while a confirmation for it
   * is still open — there the Apply/Discard buttons below are the answer.
   */
  const renderCode = (message: ChatMessage, index: number) => {
    if (!message.code) return null;
    const version = versions.get(message.id || String(index));
    const isLatest = version === latestVersion;
    const pending = message.status === "pending";
    return (
      <CodeBlock
        code={message.code}
        title={version ? `Workflow v${version}` : "Workflow"}
        onApply={
          onApplyCode && !pending && !isLatest
            ? () => onApplyCode(message.code as string)
            : undefined
        }
        initiallyCollapsed={message.role === "tool"}
      />
    );
  };

  /** One chat message, in whatever shape its role calls for. */
  const renderMessage = (message: ChatMessage, index: number) => (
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
                  // Progress line: "generating …", "repair 1/3 — …", a verdict.
                  // The one announcing a workflow reaching the canvas carries
                  // that workflow, and shows it like any other version.
                  <div style={{ width: "95%" }}>
                    <div style={{
                      padding: "6px 10px",
                      background: "#f0f0f0",
                      color: STATUS_COLOUR[message.status ?? ""] ?? "#666",
                      fontSize: "12px",
                      fontStyle: "italic",
                      borderRadius: "4px",
                      maxWidth: "100%",
                      textAlign: "center",
                    }}>
                      {message.content}
                    </div>
                    {renderCode(message, index)}
                  </div>
                ) : message.role === "tool" ? (
                  // One graph tool call, collapsed to a single line by default
                  <div className="tool-message" style={{ width: "95%" }}>
                    <button
                      onClick={() => toggleExpand(message.id || String(index))}
                      style={{
                        width: "100%",
                        textAlign: "left",
                        padding: "4px 8px",
                        background: "#eef4ff",
                        border: "1px solid #cfe0ff",
                        borderRadius: "4px",
                        cursor: "pointer",
                        fontSize: "11px",
                        color: "#0b3d91",
                        fontFamily: "'Courier New', monospace",
                      }}
                    >
                      {message.toolResult === undefined ? "⏳" : "🔧"}{" "}
                      {message.tool || message.content}
                      {message.code
                        ? ` — workflow v${versions.get(message.id || String(index))}`
                        : message.toolArgs
                          ? ` ${message.toolArgs.slice(0, 60)}`
                          : ""}
                    </button>
                    {expandedMessages.has(message.id || String(index)) && (
                      <>
                        {renderCode(message, index)}
                        <pre style={{
                          margin: "4px 0 0",
                          padding: "8px",
                          background: "#f8f9fa",
                          border: "1px solid #e9ecef",
                          borderRadius: "4px",
                          fontSize: "11px",
                          whiteSpace: "pre-wrap",
                          wordBreak: "break-word",
                          maxHeight: "240px",
                          overflowY: "auto",
                        }}>
                          {message.toolArgs || "{}"}
                          {message.toolResult ? `\n\n${message.toolResult}` : ""}
                        </pre>
                      </>
                    )}
                  </div>
                ) : message.role === "confirm" ? (
                  // A destructive tool call: the assistant is blocked until
                  // one of these buttons is pressed (or the run is stopped,
                  // which marks it "stopped").
                  <div
                    className="confirm-message"
                    style={{
                      width: "95%",
                      padding: "8px 10px",
                      background: "#fff8e1",
                      border: "1px solid #ffe0a3",
                      borderRadius: "6px",
                      fontSize: "12px",
                      color: "#7a4f01",
                    }}
                  >
                    <div style={{ fontWeight: 600 }}>
                      {message.code ? (
                        <>
                          Put this workflow on the canvas?{" "}
                          <span style={{ fontWeight: 400, fontStyle: "italic" }}>
                            (replaces what is there now)
                          </span>
                        </>
                      ) : (
                        <>
                          Allow <code>{message.tool}</code>?
                        </>
                      )}
                    </div>
                    {renderCode(message, index)}
                    {/* Anything the call carries besides the code itself. */}
                    {message.toolArgs && message.toolArgs !== "{}" && (
                      <pre style={{
                        margin: "6px 0",
                        fontSize: "11px",
                        whiteSpace: "pre-wrap",
                        wordBreak: "break-word",
                      }}>
                        {message.toolArgs}
                      </pre>
                    )}
                    {message.status === "pending" ? (
                      <div style={{ display: "flex", gap: "8px", marginTop: "4px" }}>
                        <button
                          className="confirm-approve"
                          onClick={() =>
                            onConfirm?.(message.pendingId || "", true)
                          }
                          style={{
                            padding: "4px 12px",
                            background: "#198754",
                            color: "#ffffff",
                            border: "none",
                            borderRadius: "3px",
                            cursor: "pointer",
                            fontSize: "12px",
                          }}
                        >
                          Apply
                        </button>
                        <button
                          className="confirm-decline"
                          onClick={() =>
                            onConfirm?.(message.pendingId || "", false)
                          }
                          style={{
                            padding: "4px 12px",
                            background: "#ffffff",
                            color: "#495057",
                            border: "1px solid #ccc",
                            borderRadius: "3px",
                            cursor: "pointer",
                            fontSize: "12px",
                          }}
                        >
                          Discard
                        </button>
                      </div>
                    ) : (
                      <div style={{ fontStyle: "italic" }}>
                        {message.status === "approved"
                          ? "Applied."
                          : message.status === "stopped"
                            ? "Stopped before it was answered."
                            : "Discarded."}
                      </div>
                    )}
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

                    {/* The workflow this reply produced, if it produced one */}
                    {message.code && (
                      <div style={{ width: "95%" }}>{renderCode(message, index)}</div>
                    )}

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

  );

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
        {running && onStop && (
          <button
            className="stop-button"
            onClick={onStop}
            title="Stop the assistant at its next step"
            style={{
              marginLeft: "auto",
              marginRight: "8px",
              padding: "4px 12px",
              background: "#dc3545",
              color: "#ffffff",
              border: "none",
              borderRadius: "3px",
              cursor: "pointer",
              fontSize: "12px",
            }}
          >
            ■ Stop
          </button>
        )}
        {onNewConversation && (
          <button
            className="new-chat-button"
            onClick={() => {
              onNewConversation();
              setSubTab("chat");
            }}
            disabled={running}
            style={{
              marginLeft: running && onStop ? 0 : "auto",
              marginRight: "6px",
              padding: "4px 12px",
              background: "#ffffff",
              border: "1px solid #ccc",
              borderRadius: "3px",
              cursor: running ? "not-allowed" : "pointer",
              opacity: running ? 0.5 : 1,
              fontSize: "12px",
            }}
            title="Put this chat in the History tab and start an empty one"
          >
            New chat
          </button>
        )}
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

      {/* ── Sub-tab strip ─────────────────────────────────────────────── */}
      <div
        className="ai-subtabs"
        style={{
          display: "flex",
          height: "28px",
          flexShrink: 0,
          background: "#f1f3f5",
          borderBottom: "1px solid #ddd",
          padding: "0 4px",
          gap: "2px",
          alignItems: "center",
        }}
      >
        {(["chat", "history"] as AISubTab[]).map((tab) => (
          <button
            key={tab}
            className={`ai-subtab-${tab}`}
            onClick={() => setSubTab(tab)}
            style={subTabBtnStyle(subTab === tab)}
          >
            {tab === "chat" ? "Chat" : "History"}
          </button>
        ))}
      </div>

      {/* The chat keeps its scroll position, its expanded tool calls and its
          pinned activity blocks across a trip to History, so it is hidden
          rather than unmounted. */}
      <div
        style={{
          display: subTab === "chat" ? "flex" : "none",
          flexDirection: "column",
          flex: 1,
          minHeight: 0,
        }}
      >
      <div
        className="chat-controls"
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: "8px",
          padding: "6px 12px",
          background: "#f8f9fa",
          borderBottom: "1px solid #ddd",
          fontSize: "11px",
          color: "#495057",
        }}
      >
        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Task
          <select
            className="ai-mode-select"
            value={config.mode}
            disabled={running}
            onChange={(e) =>
              updateConfig({ mode: e.target.value as AIConfig["mode"] })
            }
            style={CONTROL_STYLE}
            title="Start from an empty canvas, or change the workflow that is on it"
          >
            <option value="create">New workflow</option>
            <option value="edit">Edit current</option>
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Engine
          <select
            className="ai-backend-select"
            value={config.backend}
            disabled={running}
            onChange={(e) =>
              updateBackend(e.target.value as AIConfig["backend"])
            }
            style={CONTROL_STYLE}
          >
            <option value="claude_code">Claude Code</option>
            <option value="openai">OpenAI</option>
          </select>
        </label>

        {/* The refresh button and the verdict are siblings of the label, not
            children: inside it, every click would also focus the field. */}
        <span style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
            Model
            {/* A select rather than an <input list>: a datalist filters its
                suggestions against whatever is already in the field, so with
                "sonnet" in it the browser hides every other model.  Free-text
                ids stay reachable through the "Custom …" entry. */}
            <select
              className="ai-model-select"
              value={customModel ? CUSTOM_MODEL : config.model}
              disabled={running}
              onChange={(e) => {
                if (e.target.value === CUSTOM_MODEL) {
                  setCustomPicked(true);
                  return;
                }
                setCustomPicked(false);
                updateConfig({ model: e.target.value });
              }}
              style={CONTROL_STYLE}
              title="Which model to ask"
            >
              {models.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
              <option value={CUSTOM_MODEL}>Custom …</option>
            </select>
          </label>

          {customModel && (
            <input
              className="ai-model-input"
              value={config.model ?? ""}
              disabled={running}
              onChange={(e) => updateConfig({ model: e.target.value })}
              placeholder="model id"
              style={{ ...CONTROL_STYLE, width: "150px" }}
              title="Any model id the engine accepts, e.g. claude-haiku-4-5-20251001"
            />
          )}

          {onRefreshModels && (
            <button
              className="ai-refresh-models"
              onClick={() => onRefreshModels(config.backend as string)}
              disabled={running}
              style={{
                ...CONTROL_STYLE,
                cursor: running ? "not-allowed" : "pointer",
                opacity: running ? 0.5 : 1,
              }}
              title="Fetch the list of models this engine offers, and check the one that is set"
            >
              ↻
            </button>
          )}

          {/* Python's verdict, shown only when it is about what is on screen —
              it arrives one round trip behind the user's typing. */}
          {modelCheck && (
            <span
              className={`ai-model-check ${modelCheck.status}`}
              style={{
                color: MODEL_CHECK_STYLE[modelCheck.status ?? ""]?.colour,
                cursor: "help",
              }}
              title={modelCheck.message}
            >
              {MODEL_CHECK_STYLE[modelCheck.status ?? ""]?.mark}
              {modelCheck.status === "replaced" && (
                <span style={{ marginLeft: "3px" }}>
                  sends {modelCheck.effective}
                </span>
              )}
            </span>
          )}
        </span>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Verify
          <select
            className="ai-verify-select"
            value={config.verify}
            disabled={running}
            onChange={(e) =>
              updateConfig({ verify: e.target.value as AIConfig["verify"] })
            }
            style={CONTROL_STYLE}
            title="'Run it' proves the workflow executes; 'Check only' never runs it"
          >
            <option value="executes">Run it</option>
            <option value="constructs">Check only</option>
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Repairs
          <input
            className="ai-repairs-input"
            type="number"
            min={0}
            max={10}
            value={config.max_repairs}
            disabled={running}
            onChange={(e) =>
              updateConfig({
                max_repairs: Math.max(0, Math.min(10, Number(e.target.value) || 0)),
              })
            }
            style={{ ...CONTROL_STYLE, width: "48px" }}
            title="How many times the assistant may fix a failing workflow"
          />
        </label>

        <label
          style={{ display: "flex", alignItems: "center", gap: "4px" }}
          title="After the workflow passes validation, ask the model to fix C1/C2 graph layout violations (long edges, multi-output terminals)"
        >
          <input
            className="ai-optimize-check"
            type="checkbox"
            checked={!!config.optimize}
            disabled={running}
            onChange={(e) => updateConfig({ optimize: e.target.checked })}
          />
          Optimize
        </label>

        <span
          style={{
            marginLeft: "auto",
            display: "flex",
            alignItems: "center",
            gap: "6px",
          }}
        >
          {running && (
            <span
              className="ai-running-indicator"
              style={{ color: "#0d6efd", fontStyle: "italic" }}
            >
              working …
            </span>
          )}

          {onSaveConversation && (
            <>
              <input
                className="ai-conversation-name"
                value={saveName}
                onChange={(e) => setSaveName(e.target.value)}
                placeholder={suggestedName(aiData)}
                style={{ ...CONTROL_STYLE, width: "100px" }}
                title="Name to save this conversation under"
              />
              <button
                className="ai-save-conversation"
                onClick={() =>
                  onSaveConversation(saveName.trim() || suggestedName(aiData))
                }
                disabled={aiData.length === 0}
                style={{
                  ...CONTROL_STYLE,
                  cursor: aiData.length ? "pointer" : "not-allowed",
                  opacity: aiData.length ? 1 : 0.5,
                }}
                title="Save this conversation under this name"
              >
                Save
              </button>
            </>
          )}
        </span>
      </div>

      <div
        className="chat-messages"
        style={{
          flex: 1,
          minHeight: 0,
          padding: "12px",
          overflowY: "auto",
          background: "#ffffff",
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
            {groups.map((group) =>
              group.kind === "activity" ? (
                <ActivityBlock
                  key={group.id}
                  group={group}
                  open={activityOpen(group)}
                  live={running && group.id === lastGroupId}
                  onToggle={toggleActivity}
                  renderStep={renderMessage}
                />
              ) : (
                renderMessage(group.message, group.index)
              )
            )}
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
          ref={inputRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={
            running
              ? "The assistant is working — press Stop to interrupt it."
              : "Type your prompt here... (Enter to send, Shift+Enter for a new line)"
          }
          disabled={disabled || running}
          style={{
            width: "100%",
            padding: "8px",
            border: "1px solid #ccc",
            borderRadius: "4px",
            fontFamily: "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
            fontSize: "13px",
            resize: "vertical",
            minHeight: "60px",
            ...(disabled || running ? {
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
            disabled={disabled || running || !input.trim()}
            style={{
              padding: "6px 16px",
              background: "#007bff",
              color: "#ffffff",
              border: "none",
              borderRadius: "4px",
              cursor: "pointer",
              fontSize: "13px",
              fontWeight: "500",
              ...(disabled || running || !input.trim() ? {
                opacity: 0.5,
                cursor: "not-allowed",
              } : {}),
            }}
            onMouseOver={(e) => {
              if (!disabled && !running && input.trim()) {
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

      {subTab === "history" && (
        <AIHistory
          entries={aiState?.history ?? []}
          current={aiState?.conversation}
          onLoad={(name) => {
            onLoadConversation?.(name);
            setSaveName(name);
            // The point of loading is to read or continue it, so go there.
            setSubTab("chat");
          }}
          onDelete={(name) => onDeleteConversation?.(name)}
          onDeleteMany={
            onDeleteConversations
              ? (names) => onDeleteConversations(names)
              : undefined
          }
          onOpenWorkflow={(name, version) => onOpenWorkflow?.(name, version)}
          onRefresh={onRefreshHistory}
        />
      )}
    </div>
  );
}