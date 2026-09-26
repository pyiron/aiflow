  // utils.ts

  /**
   * Helper function to parse pipe syntax unions (e.g., "int | float | None")
   * Returns { optional: true/false, types: ["int", "float", ...] }
   */
  function parsePipeUnion(typeStr: string): {
    optional: boolean;
    types: string[];
  } {
    // Split on pipe operator, handling possible whitespace
    const parts = typeStr.split("|").map((s) => {
      // Remove whitespace and quotes
      return s.trim().replace(/^['"]|['"]$/g, "").toLowerCase();
    });

    // Filter out None / type(None)
    const nonNone = parts.filter(
      (p) => p !== "none" && !p.includes("nonetype")
    );

    return {
      optional: parts.length !== nonNone.length, // True if None was filtered out
      types: nonNone,
    };
  }

  export function parseLiteralType(typeString: string): {
    optional:  boolean;
    options:   string[];
    mode?:     "select" | "input";
    baseType?: string;
  } {
    const trimmed = typeString.trim();
    const compact = trimmed.replace(/\s+/g, "");

    // Strip surrounding single or double quotes from a token
    const stripQuotes = (s: string): string =>
      s.replace(/^(['"])(.*)\1$/, "$2");

    // Split on commas and strip quotes from each token
    const splitOptions = (raw: string): string[] =>
      raw
        .split(",")
        .map((o) => stripQuotes(o.trim()))
        .filter((o) => o.length > 0);

    // Optional[Literal[…]]
    if (compact.startsWith("Optional[Literal[")) {
      const inside     = compact.substring("Optional[Literal[".length);
      const closeIndex = inside.indexOf("]]");
      if (closeIndex >= 0) {
        return {
          optional: true,
          options:  splitOptions(inside.substring(0, closeIndex)),
          mode:     "select",
        };
      }
      return { optional: true, options: [], mode: "select" };
    }

    // Literal[…]
    if (compact.startsWith("Literal[")) {
      const inside     = compact.substring("Literal[".length);
      const closeIndex = inside.indexOf("]");
      if (closeIndex >= 0) {
        return {
          optional: false,
          options:  splitOptions(inside.substring(0, closeIndex)),
          mode:     "select",
        };
      }
      return { optional: false, options: [], mode: "select" };
    }

    // Handle pipe syntax unions: int | float | None
    if (compact.includes("|")) {
      const { optional, types } = parsePipeUnion(trimmed);
      
      // If all types are literals (string values), treat as select
      // Otherwise treat as input with base type
      if (types.length === 0) {
        // Only None was present
        return { optional: true, options: [], mode: "input", baseType: "none" };
      }
      
      // Check if all types are primitive types (int, float, str, bool)
      const primitiveTypes = ["int", "float", "str", "bool", "string"];
      if (types.every((t) => primitiveTypes.includes(t))) {
        // Use the first type as the base type for input
        // This is a simplification - for int | float, we'll use "float" to handle both
        const baseType = types.includes("float") ? "float" : types[0];
        return {
          optional,
          options: [],
          mode: "input",
          baseType,
        };
      }
      
      // Non-primitive types - treat as non-primitive input
      return {
        optional,
        options: [],
        mode: "input",
        baseType: "nonprimitive",
      };
    }

    // Optional[…primitive…]
    if (compact.startsWith("Optional[") && compact.endsWith("]")) {
      const inner = compact.slice(9, -1);
      
      // Check if inner contains pipe syntax (e.g., Optional[int | float])
      if (inner.includes("|")) {
        const { optional, types } = parsePipeUnion(inner);
        const primitiveTypes = ["int", "float", "str", "bool", "string"];
        if (types.every((t) => primitiveTypes.includes(t))) {
          const baseType = types.includes("float") ? "float" : types[0];
          return {
            optional: true, // Always optional when wrapped in Optional[…]
            options: [],
            mode: "input",
            baseType,
          };
        }
        return {
          optional: true,
          options: [],
          mode: "input",
          baseType: "nonprimitive",
        };
      }
      
      // Simple Optional[X] where X is a single type
      return {
        optional: true,
        options:  [],
        mode:     "input",
        baseType: inner.trim().toLowerCase(),
      };
    }

    // Non-optional primitive
    return {
      optional:  false,
      options:   [],
      mode:      "input",
      baseType:  compact.toLowerCase(),
    };
  }

/**
 * True if a Ctrl+Z/Ctrl+Y landing on *target* should be left to the
 * browser's own native text-undo instead of being routed to graph
 * undo/redo.
 *
 * A port's own value input (`data-node-port`) is deliberately NOT one of
 * these: every keystroke there is already its own tracked
 * change_node_value undo step (see CMD.CHANGE_NODE_VALUE in App.tsx), so
 * Ctrl+Z there should walk that same graph-undo chain rather than fall
 * through to the browser's disconnected per-field text-undo — which fights
 * the controlled `value` prop and is why a chain of undos used to appear to
 * "get stuck" the moment focus landed in a field undo/redo had just
 * auto-focused for visibility. Everywhere else that's a genuine text field
 * of ours (workflow name, the code editor) keeps native undo.
 */
export function shouldDeferToNativeUndo(target: HTMLElement): boolean {
  if (target.hasAttribute("data-node-port")) return false;
  return !!(
    target.closest(".monaco-editor") ||
    target.closest(".pf-sidebar") ||
    target.tagName === "INPUT" ||
    target.tagName === "TEXTAREA" ||
    target.isContentEditable
  );
}

/** One React Flow "select" NodeChange, trimmed to the two fields this needs. */
export interface SelectionDelta {
  id: string;
  selected: boolean;
}

export interface GroupCandidateUpdate {
  /**
   * Node ids whose `.selected` must be forced back to `true` in the same
   * update — see computeGroupCandidateUpdate's doc for why.
   */
  reselectIds: Set<string>;
  /** The group-candidate set (App.tsx's groupCandidateIds) after this batch. */
  candidateIds: Set<string>;
}

/**
 * Turns one batch of React Flow "select" changes into the next
 * group-candidate set — the nodes eligible for "Group selected nodes",
 * which is only ever Ctrl/Cmd-click or a drag-select box, never a bare
 * click (see App.tsx's onNodesChangeHandler for where this plugs in, and
 * groupCandidateStyle() in theme.ts for the ring it drives).
 *
 * Not eligible (a plain click, or a programmatic deselect-all): candidacy
 * always clears entirely, regardless of what the change batch contains —
 * a plain click always replaces React Flow's *entire* selection in one
 * batch, however many nodes that touches, and none of them should become
 * candidates just because they used to be selected.
 *
 * Eligible (Ctrl/Cmd held, or a drag-select box in progress): each change's
 * own selected: true/false is applied as an add/remove against the
 * previous candidate set — deliberately not "copy whatever React Flow now
 * has selected", because React Flow's selection is a single flat set with
 * no memory of *how* each member got there. Once a plain-clicked node
 * (left selected on purpose, so Delete/Copy still work on it) and a
 * Ctrl-clicked one are both simply "selected" in its model — Ctrl+click
 * adds to an existing selection rather than replacing it — copying that
 * set wholesale would wrongly promote the plain-clicked one to a candidate
 * too.
 *
 * reselectIds handles one more wrinkle from that same stale-selection
 * problem: React Flow's own click handler picks toggle-off vs add purely
 * from its `.selected` flag, with no notion of "candidate" at all. Ctrl+
 * clicking a node that's `.selected === true` only because of an earlier,
 * unrelated plain click reads to React Flow as "already selected + multi-
 * select key held", which it always takes as toggle off — even though the
 * user's intent was clearly "add this node". Left alone, that costs a
 * wasted click (toggle off, then a second Ctrl+click, now seeing
 * `.selected === false`, finally adds it). A selected: false change for a
 * node that was never actually a candidate is exactly that misread — this
 * function corrects it to an add (candidateIds) and reports the id back
 * via reselectIds so the caller can also restore `.selected = true` on the
 * actual Node object, keeping the two in sync (leaving `.selected` at
 * `false` while treating the node as a candidate would flip the next
 * Ctrl+click on it the wrong way too: React Flow would see `.selected ===
 * false` and take the "add" branch again instead of removing it).
 */
export function computeGroupCandidateUpdate(
  selectionChanges: SelectionDelta[],
  prevCandidateIds: Set<string>,
  eligible: boolean,
): GroupCandidateUpdate {
  if (!eligible) {
    return { reselectIds: new Set(), candidateIds: new Set() };
  }

  const reselectIds = new Set<string>();
  for (const { id, selected } of selectionChanges) {
    if (!selected && !prevCandidateIds.has(id)) {
      reselectIds.add(id);
    }
  }

  const candidateIds = new Set(prevCandidateIds);
  for (const { id, selected } of selectionChanges) {
    if (selected || reselectIds.has(id)) candidateIds.add(id);
    else candidateIds.delete(id);
  }

  return { reselectIds, candidateIds };
}

// ---------------------------------------------------------------------------
// Storage indicator
// ---------------------------------------------------------------------------

/** What the toolbar's storage button shows. */
export interface StorageIndicator {
  /** A database is attached, so the button is a toggle rather than a shortcut
   *  into Settings → Database. */
  connected: boolean;
  /** "—", "ON" or "OFF". */
  text: "—" | "ON" | "OFF";
  tooltip: string;
}

/**
 * Derive the storage indicator from the app state pushed by Python.
 *
 * Two independent facts, not one: `storage.connected` says whether there is a
 * database at all, and the active tab's `recording` says whether *this* graph
 * writes to it.  The button this replaced showed a red "REC" disc from a single
 * global setting, so it claimed results were being recorded with no database
 * attached, and it could not disagree between two tabs even though
 * `Graph._recording_enabled` — what core/executor consults — is per graph.
 */
export function storageIndicator(state: {
  storage?: { connected: boolean; label: string };
  tabs?: { label: string; recording?: boolean }[];
  activeTabIndex?: number;
}): StorageIndicator {
  const target = state.storage?.label || "the configured database";
  const tab = (state.tabs ?? [])[state.activeTabIndex ?? 0];
  const name = tab?.label ?? "this workflow";

  if (!state.storage?.connected) {
    return {
      connected: false,
      text: "—",
      tooltip:
        "No database connected — results are not stored. " +
        "Click to configure one in Settings → Database.",
    };
  }

  // Absent means on: a freshly created graph records by default, and Python
  // only omits the flag for a tab it has not described yet.
  const recording = tab?.recording ?? true;
  return {
    connected: true,
    text: recording ? "ON" : "OFF",
    tooltip: recording
      ? `Storage ON for "${name}" — results go to ${target}. Click to switch off.`
      : `Storage OFF for "${name}" — click to store results in ${target}.`,
  };
}
