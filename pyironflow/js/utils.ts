// utils.ts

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

  // Optional[…primitive…]
  if (compact.startsWith("Optional[") && compact.endsWith("]")) {
    const inner = compact.slice(9, -1).trim().toLowerCase();
    return {
      optional: true,
      options:  [],
      mode:     "input",
      baseType: inner,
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