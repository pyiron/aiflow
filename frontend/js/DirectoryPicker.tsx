/**
 * DirectoryPicker.tsx
 *
 * A "Browse…" button that expands an inline directory listing beneath a path
 * field.  Deliberately inline rather than a `position: fixed` overlay: the
 * widget lives inside a Jupyter output area that clips and re-parents its
 * children, where fixed-position popovers end up detached from the control
 * that opened them.
 *
 * The listing itself comes from Python — one `browse_dir` command per step,
 * answered on the `browse_data` traitlet.  A picker only reacts to answers
 * carrying its own `field`, so several pickers can be mounted at once
 * (workflow path, nodes path, every extra path, the database storage path)
 * while sharing the single traitlet.
 */

import React, { useContext, useEffect, useState } from "react";

import { SendCommandContext } from "./contexts";
import { FONT, FORM } from "./theme";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface BrowseEntry {
  name: string;
  path: string;
}

/** One answer on the `browse_data` traitlet — see `_cmd_browse_dir`. */
export interface BrowseResult {
  field: string;
  path: string;
  parent: string;
  dirs: BrowseEntry[];
  error?: string;
  nonce?: number;
}

interface DirectoryPickerProps {
  /** Identifies this picker in the shared `browse_data` traitlet. */
  field: string;
  /** The path the field currently holds; the listing opens here. */
  value: string;
  onPick: (path: string) => void;
  /** The most recent answer, for any field — filtered here. */
  browseResult: BrowseResult | null;
  disabled?: boolean;
}

// ---------------------------------------------------------------------------
// Styles
// ---------------------------------------------------------------------------

const rowButton: React.CSSProperties = {
  display: "block",
  width: "100%",
  textAlign: "left",
  padding: "4px 8px",
  background: "transparent",
  border: "none",
  borderRadius: "3px",
  color: FORM.inputText,
  fontSize: `${FONT.baseUI}px`,
  fontFamily: "monospace",
  cursor: "pointer",
};

export const smallButton: React.CSSProperties = {
  padding: "4px 10px",
  background: FORM.secondaryBg,
  border: `1px solid ${FORM.secondaryBorder}`,
  borderRadius: "4px",
  color: FORM.secondaryText,
  fontSize: `${FONT.smallUI}px`,
  fontWeight: 500,
  cursor: "pointer",
  whiteSpace: "nowrap",
};

export const primaryButton: React.CSSProperties = {
  ...smallButton,
  background: FORM.primaryBg,
  border: `1px solid ${FORM.primaryBg}`,
  color: FORM.primaryText,
};

// ---------------------------------------------------------------------------
// DirectoryPicker
// ---------------------------------------------------------------------------

export default function DirectoryPicker({
  field,
  value,
  onPick,
  browseResult,
  disabled = false,
}: DirectoryPickerProps) {
  const sendCommand = useContext(SendCommandContext);
  const [open, setOpen] = useState(false);
  const [listing, setListing] = useState<BrowseResult | null>(null);

  // Only answers addressed to this picker are ours.  Without the field check
  // every mounted picker would jump to whichever directory was browsed last.
  useEffect(() => {
    if (browseResult && browseResult.field === field) setListing(browseResult);
  }, [browseResult, field]);

  const browse = (path: string) => {
    sendCommand?.("browse_dir", JSON.stringify({ field, path }));
  };

  const toggle = () => {
    if (open) {
      setOpen(false);
      return;
    }
    setOpen(true);
    browse(value || "");
  };

  return (
    <>
      <button
        type="button"
        onClick={toggle}
        disabled={disabled}
        style={{
          ...smallButton,
          cursor: disabled ? "default" : "pointer",
          opacity: disabled ? 0.5 : 1,
        }}
        title="Pick a directory"
      >
        {open ? "Close" : "Browse…"}
      </button>

      {open && (
        <div
          style={{
            gridColumn: "1 / -1",
            marginTop: "6px",
            border: `1px solid ${FORM.sectionBorder}`,
            borderRadius: "4px",
            background: FORM.sectionBg,
            overflow: "hidden",
          }}
        >
          {/* Breadcrumb / current location */}
          <div
            style={{
              padding: "6px 8px",
              borderBottom: `1px solid ${FORM.sectionBorder}`,
              fontSize: `${FONT.smallUI}px`,
              fontFamily: "monospace",
              color: FORM.label,
              wordBreak: "break-all",
            }}
          >
            {listing?.path || "…"}
          </div>

          {listing?.error && (
            <div
              style={{
                padding: "6px 8px",
                fontSize: `${FONT.smallUI}px`,
                color: FORM.warning,
              }}
            >
              {listing.error}
            </div>
          )}

          {/* Rows */}
          <div style={{ maxHeight: "180px", overflowY: "auto", padding: "4px" }}>
            {listing?.parent && (
              <button
                type="button"
                style={{ ...rowButton, color: FORM.hint }}
                onClick={() => browse(listing.parent)}
              >
                ../
              </button>
            )}
            {(listing?.dirs ?? []).map((d) => (
              <button
                type="button"
                key={d.path}
                style={rowButton}
                onClick={() => browse(d.path)}
                onDoubleClick={() => {
                  onPick(d.path);
                  setOpen(false);
                }}
              >
                📁 {d.name}
              </button>
            ))}
            {listing && (listing.dirs ?? []).length === 0 && !listing.error && (
              <div
                style={{
                  padding: "6px 8px",
                  fontSize: `${FONT.smallUI}px`,
                  color: FORM.hint,
                  fontStyle: "italic",
                }}
              >
                No subdirectories here.
              </div>
            )}
          </div>

          {/* Commit / abandon */}
          <div
            style={{
              display: "flex",
              justifyContent: "flex-end",
              gap: "6px",
              padding: "6px 8px",
              borderTop: `1px solid ${FORM.sectionBorder}`,
            }}
          >
            <button type="button" style={smallButton} onClick={() => setOpen(false)}>
              Cancel
            </button>
            <button
              type="button"
              style={primaryButton}
              disabled={!listing?.path}
              onClick={() => {
                if (listing?.path) onPick(listing.path);
                setOpen(false);
              }}
            >
              Use this folder
            </button>
          </div>
        </div>
      )}
    </>
  );
}
