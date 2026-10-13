import React from "react";

import { NodeAvailability } from "./types";

/**
 * The pill at the end of a sidebar row saying which catalogs hold the node.
 *
 * Styled inline rather than through a class, to match the error badge it sits
 * beside in `TreeView`; the colours are literals for the same reason — that
 * file imports nothing from `theme.ts`, and one more literal is better than
 * two conventions inside one row.
 *
 * `differs` is amber, not red: red belongs to the error badge, and two copies
 * drifting apart is something to notice, not a failure.  Nor can the pill say
 * *which* copy is stale — a node's id carries no version, timestamp or author,
 * so direction is simply unknowable from a search response.
 */

const BADGE: Record<
  NodeAvailability,
  { text: string; color: string; bg: string; border: string; title: string }
> = {
  local: {
    text:   "local",
    color:  "#6b7280",
    bg:     "rgba(107,114,128,0.10)",
    border: "rgba(107,114,128,0.28)",
    title:  "Only in your node library.",
  },
  remote: {
    text:   "remote",
    color:  "#4f46e5",
    bg:     "rgba(99,102,241,0.10)",
    border: "rgba(99,102,241,0.28)",
    title:  "Only in the remote catalog — not installed locally.",
  },
  synced: {
    text:   "synced",
    color:  "#16a34a",
    bg:     "rgba(22,163,74,0.10)",
    border: "rgba(22,163,74,0.28)",
    title:  "In your node library and in the remote catalog.",
  },
  differs: {
    text:   "differs",
    color:  "#b45309",
    bg:     "rgba(245,158,11,0.12)",
    border: "rgba(245,158,11,0.35)",
    title:  "In both, but the two copies differ.",
  },
};

interface Props {
  value: NodeAvailability;
  /** Overrides the static tooltip; Python names the actual catalogs. */
  detail?: string;
}

export default function AvailabilityBadge({ value, detail }: Props) {
  const spec = BADGE[value];
  // `tree_data` is cast, never validated (see App.tsx `onTreeData`), so a value
  // from a newer backend must render as nothing rather than throw.
  if (!spec) return null;

  return (
    <span
      style={{
        fontSize:     "9px",
        color:        spec.color,
        background:   spec.bg,
        border:       `1px solid ${spec.border}`,
        borderRadius: "3px",
        padding:      "0 4px",
        flexShrink:   0,
        marginLeft:   "4px",
        whiteSpace:   "nowrap",
      }}
      title={detail ?? spec.title}
    >
      {spec.text}
    </span>
  );
}
