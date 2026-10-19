/**
 * AIHistory.tsx
 *
 * The History tab of the AI panel: every past chat session, with the workflows
 * it produced.
 *
 * Chats are saved by Python without being asked to — after every run, and
 * before the panel is cleared — so this list is the record of what the
 * assistant has done, not of what somebody remembered to press Save on.  A row
 * is worth a lot more than a file name: the opening prompt says what the
 * session was about, and the version chips are the workflows it cost money to
 * produce, each one openable on its own canvas tab.
 */

import React, { useEffect, useState } from "react";
import { ConversationEntry } from "./types";

export interface AIHistoryProps {
  entries: ConversationEntry[];
  /** The chat currently in the Chat tab, so its row can say so */
  current?: string;
  /** Replace the transcript with this one */
  onLoad: (name: string) => void;
  /** Delete the chat and the scratch directory it ran in */
  onDelete: (name: string) => void;
  /** Delete several at once — the clear-out of everything fruitless */
  onDeleteMany?: (names: string[]) => void;
  /** Open workflow *version* of this chat as a new canvas tab */
  onOpenWorkflow: (name: string, version: number) => void;
  onRefresh?: () => void;
}

/**
 * Chats that produced no workflow.
 *
 * Most of what the history accumulates is this: a question that went nowhere,
 * a run that was stopped, a prompt typed to see what would happen.  They are
 * the ones worth sweeping out in a batch, because nothing is lost with them —
 * the ones that built something are exactly the ones to keep.
 */
export function fruitless(entries: ConversationEntry[]): string[] {
  return entries.filter((e) => !(e.workflows ?? 0)).map((e) => e.name);
}

const BUTTON: React.CSSProperties = {
  padding: "2px 8px",
  border: "1px solid #ccc",
  borderRadius: "3px",
  background: "#ffffff",
  cursor: "pointer",
  fontSize: "11px",
  color: "#495057",
};

/** "7 Oct 2026, 09:50" — the saved stamp, or nothing if it is unreadable. */
export function formatSaved(stamp?: string): string {
  if (!stamp) return "";
  const date = new Date(stamp);
  if (Number.isNaN(date.getTime())) return stamp;
  return date.toLocaleString([], {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** "12 messages · 3 workflows", skipping whatever the entry does not have. */
export function describeEntry(entry: ConversationEntry): string {
  const parts: string[] = [];
  const messages = entry.messages ?? 0;
  const workflows = entry.workflows ?? 0;
  parts.push(`${messages} ${messages === 1 ? "message" : "messages"}`);
  if (workflows) {
    parts.push(`${workflows} ${workflows === 1 ? "workflow" : "workflows"}`);
  }
  return parts.join(" · ");
}

/**
 * One past session.
 *
 * Delete asks twice.  It takes the scratch directory with it and there is no
 * undo, so the first click only arms the second — the same bargain the
 * database panel strikes before it removes a stored node.
 */
function HistoryRow({
  entry,
  isCurrent,
  isSelected,
  onLoad,
  onDelete,
  onOpenWorkflow,
}: {
  entry: ConversationEntry;
  isCurrent: boolean;
  /** Marked for the pending clear-out, so the user sees what it would take */
  isSelected: boolean;
  onLoad: (name: string) => void;
  onDelete: (name: string) => void;
  onOpenWorkflow: (name: string, version: number) => void;
}) {
  const [armed, setArmed] = useState(false);
  const workflows = entry.workflows ?? 0;

  return (
    <div
      className={
        `history-entry${isCurrent ? " current" : ""}` +
        (isSelected ? " selected" : "")
      }
      style={{
        padding: "8px 10px",
        marginBottom: "6px",
        border: `1px solid ${
          isSelected ? "#f1aeb5" : isCurrent ? "#cfe0ff" : "#e4e4e7"
        }`,
        borderRadius: "4px",
        background: isSelected ? "#fdf2f3" : isCurrent ? "#eef4ff" : "#ffffff",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "baseline",
          gap: "8px",
          fontSize: "11px",
          color: "#6c757d",
        }}
      >
        <span>{formatSaved(entry.saved || entry.created)}</span>
        <span>·</span>
        <span>{describeEntry(entry)}</span>
        {isCurrent && (
          <span style={{ color: "#0b3d91", fontWeight: 600 }}>· open</span>
        )}
      </div>

      <div
        className="history-title"
        style={{
          margin: "3px 0 6px",
          fontSize: "12px",
          color: "#212529",
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
        }}
        title={entry.title || entry.name}
      >
        {entry.title || entry.name}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
        <button
          className="history-load"
          onClick={() => onLoad(entry.name)}
          style={BUTTON}
          title="Put this conversation back in the Chat tab"
        >
          Load chat
        </button>

        {/* The workflows this session produced, newest last — same numbering
            the chat itself gives them. */}
        {Array.from({ length: workflows }, (_, i) => i + 1).map((version) => (
          <button
            key={version}
            className="history-workflow"
            onClick={() => onOpenWorkflow(entry.name, version)}
            style={{ ...BUTTON, color: "#0b3d91", borderColor: "#cfe0ff" }}
            title={`Open workflow v${version} as a new canvas tab`}
          >
            v{version}
          </button>
        ))}

        <span style={{ flex: 1 }} />

        <button
          className="history-delete"
          onClick={() => {
            if (armed) {
              onDelete(entry.name);
              setArmed(false);
            } else {
              setArmed(true);
            }
          }}
          onBlur={() => setArmed(false)}
          style={{
            ...BUTTON,
            color: armed ? "#ffffff" : "#dc3545",
            background: armed ? "#dc3545" : "#ffffff",
            borderColor: armed ? "#dc3545" : "#ccc",
          }}
          title={
            armed
              ? "Click again to delete the chat and its working directory"
              : "Delete this conversation"
          }
        >
          {armed ? "Delete?" : "🗑"}
        </button>
      </div>
    </div>
  );
}

export default function AIHistory({
  entries,
  current,
  onLoad,
  onDelete,
  onDeleteMany,
  onOpenWorkflow,
  onRefresh,
}: AIHistoryProps) {
  // The clear-out shows its work: the first click marks the rows it would
  // take, so the user can see the list before agreeing to lose it, and the
  // second click carries it out.
  const [sweepArmed, setSweepArmed] = useState(false);
  const sweepable = fruitless(entries);
  const selected = sweepArmed ? new Set(sweepable) : new Set<string>();

  // Nothing left to sweep — after the deletion, or after a refresh that
  // changed what is there — must not leave the button sitting armed.
  useEffect(() => {
    if (!sweepable.length) setSweepArmed(false);
  }, [sweepable.length]);

  return (
    <div
      className="ai-history"
      style={{
        flex: 1,
        minHeight: 0,
        display: "flex",
        flexDirection: "column",
        background: "#ffffff",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "8px",
          padding: "6px 12px",
          background: "#f8f9fa",
          borderBottom: "1px solid #ddd",
          fontSize: "11px",
          color: "#495057",
        }}
      >
        <span>
          {entries.length} saved {entries.length === 1 ? "session" : "sessions"}
        </span>
        <span style={{ flex: 1 }} />

        {onDeleteMany && sweepable.length > 0 && (
          <button
            className="history-sweep"
            onClick={() => {
              if (sweepArmed) {
                onDeleteMany(sweepable);
                setSweepArmed(false);
              } else {
                setSweepArmed(true);
              }
            }}
            style={{
              ...BUTTON,
              color: sweepArmed ? "#ffffff" : "#dc3545",
              background: sweepArmed ? "#dc3545" : "#ffffff",
              borderColor: sweepArmed ? "#dc3545" : "#ccc",
            }}
            title={
              sweepArmed
                ? "Click again to delete the marked sessions and their working directories"
                : "Mark every session that produced no workflow"
            }
          >
            {sweepArmed
              ? `Delete ${sweepable.length} marked?`
              : `Select ${sweepable.length} without a workflow`}
          </button>
        )}
        {sweepArmed && (
          <button
            className="history-sweep-cancel"
            onClick={() => setSweepArmed(false)}
            style={BUTTON}
            title="Leave them where they are"
          >
            Cancel
          </button>
        )}

        {onRefresh && (
          <button
            className="history-refresh"
            onClick={onRefresh}
            style={BUTTON}
            title="Re-read the saved conversations from disk"
          >
            ↻
          </button>
        )}
      </div>

      <div style={{ flex: 1, minHeight: 0, overflowY: "auto", padding: "10px 12px" }}>
        {entries.length === 0 ? (
          <div
            style={{
              color: "#999",
              fontStyle: "italic",
              textAlign: "center",
              padding: "20px",
              fontSize: "12px",
            }}
          >
            No sessions yet. Every chat is saved here on its own once it has run.
          </div>
        ) : (
          entries.map((entry) => (
            <HistoryRow
              key={entry.name}
              entry={entry}
              isCurrent={!!current && entry.name === current}
              isSelected={selected.has(entry.name)}
              onLoad={onLoad}
              onDelete={onDelete}
              onOpenWorkflow={onOpenWorkflow}
            />
          ))
        )}
      </div>
    </div>
  );
}
