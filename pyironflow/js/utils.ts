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
