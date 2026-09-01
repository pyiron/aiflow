/**
 * CodeBlock — a read-only Python listing for the chat panel.
 *
 * The assistant's answer *is* the workflow code, so it has to be readable
 * where it lands.  Monaco is already bundled for the editor tab, but one
 * editor instance per chat message is far too heavy for a scrolling
 * transcript, so this draws the listing itself: a small hand-rolled Python
 * scanner, line numbers, and the two things a reader wants next to code —
 * copy it, or put it back on the canvas.
 */
import React, { useState } from "react";

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

export type TokenKind =
  | "comment"
  | "string"
  | "keyword"
  | "constant"
  | "builtin"
  | "number"
  | "decorator"
  | "def"
  | "operator"
  | "plain";

export interface Token {
  kind: TokenKind;
  text: string;
}

const KEYWORDS = new Set([
  "and", "as", "assert", "async", "await", "break", "class", "continue",
  "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
  "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass",
  "raise", "return", "try", "while", "with", "yield", "match", "case",
]);

const CONSTANTS = new Set(["True", "False", "None", "self", "cls"]);

const BUILTINS = new Set([
  "abs", "all", "any", "bool", "dict", "dir", "enumerate", "float", "format",
  "getattr", "hasattr", "int", "isinstance", "len", "list", "map", "max",
  "min", "open", "print", "range", "repr", "reversed", "round", "set",
  "setattr", "sorted", "str", "sum", "super", "tuple", "type", "zip",
]);

const IDENT_START = /[A-Za-z_]/;
const IDENT_CHAR = /[A-Za-z0-9_]/;
const DIGIT = /[0-9]/;
/** String prefixes Python allows in front of the opening quote (f, rb, …). */
const STRING_PREFIX = /^[rRbBuUfF]{0,3}(?=['"])/;

/**
 * Split Python source into coloured tokens.
 *
 * Deliberately a scanner and not a parser: it has to survive the half-written
 * and outright broken code the assistant sometimes produces, so every branch
 * ends by consuming at least one character.  Unterminated strings run to the
 * end of the line (or of the source, for triple quotes) rather than throwing.
 */
export function tokenizePython(source: string): Token[] {
  const tokens: Token[] = [];
  const push = (kind: TokenKind, text: string) => {
    if (!text) return;
    const last = tokens[tokens.length - 1];
    // Merging runs of the same kind keeps the DOM small on long listings.
    if (last && last.kind === kind) last.text += text;
    else tokens.push({ kind, text });
  };

  /** The last token that decides how an identifier is coloured. */
  let previousWord = "";
  let i = 0;

  while (i < source.length) {
    const ch = source[i];

    // -- whitespace ------------------------------------------------------ //
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      push("plain", ch);
      i += 1;
      continue;
    }

    // -- comment --------------------------------------------------------- //
    if (ch === "#") {
      const end = source.indexOf("\n", i);
      const stop = end === -1 ? source.length : end;
      push("comment", source.slice(i, stop));
      i = stop;
      continue;
    }

    // -- string, with or without a prefix -------------------------------- //
    const prefix = STRING_PREFIX.exec(source.slice(i, i + 3));
    const quoteAt = i + (prefix ? prefix[0].length : 0);
    const quote = source[quoteAt];
    if (quote === "'" || quote === '"') {
      const triple = source.slice(quoteAt, quoteAt + 3) === quote.repeat(3);
      const closer = triple ? quote.repeat(3) : quote;
      let j = quoteAt + closer.length;
      while (j < source.length) {
        if (source[j] === "\\") {
          j += 2;
          continue;
        }
        // A single-quoted string never survives a newline; stopping here
        // keeps one stray quote from colouring the rest of the file.
        if (!triple && source[j] === "\n") break;
        if (source.startsWith(closer, j)) {
          j += closer.length;
          break;
        }
        j += 1;
      }
      push("string", source.slice(i, Math.min(j, source.length)));
      i = Math.min(j, source.length);
      previousWord = "";
      continue;
    }

    // -- decorator ------------------------------------------------------- //
    if (ch === "@" && IDENT_START.test(source[i + 1] || "")) {
      let j = i + 1;
      while (j < source.length && (IDENT_CHAR.test(source[j]) || source[j] === ".")) {
        j += 1;
      }
      push("decorator", source.slice(i, j));
      i = j;
      previousWord = "";
      continue;
    }

    // -- number ---------------------------------------------------------- //
    if (DIGIT.test(ch) || (ch === "." && DIGIT.test(source[i + 1] || ""))) {
      let j = i;
      while (j < source.length && /[0-9a-fA-F_.xXoObBjJ]/.test(source[j])) {
        // Exponent signs are part of the literal; a bare '-' is not.
        if (/[eE]/.test(source[j]) && /[+-]/.test(source[j + 1] || "")) j += 1;
        j += 1;
      }
      push("number", source.slice(i, j));
      i = j;
      previousWord = "";
      continue;
    }

    // -- identifier ------------------------------------------------------ //
    if (IDENT_START.test(ch)) {
      let j = i;
      while (j < source.length && IDENT_CHAR.test(source[j])) j += 1;
      const word = source.slice(i, j);
      if (previousWord === "def" || previousWord === "class") push("def", word);
      else if (KEYWORDS.has(word)) push("keyword", word);
      else if (CONSTANTS.has(word)) push("constant", word);
      else if (BUILTINS.has(word)) push("builtin", word);
      else push("plain", word);
      previousWord = word;
      i = j;
      continue;
    }

    // -- everything else ------------------------------------------------- //
    push("operator", ch);
    previousWord = "";
    i += 1;
  }

  return tokens;
}

/**
 * The same tokens, cut into one array per source line.
 *
 * Line numbers need a row per line, and a triple-quoted string or a long
 * f-string spans several — so multi-line tokens are split here rather than
 * leaving the renderer to cope with them.
 */
export function tokenizePythonLines(source: string): Token[][] {
  const lines: Token[][] = [[]];
  for (const token of tokenizePython(source)) {
    const pieces = token.text.split("\n");
    pieces.forEach((piece, n) => {
      if (n > 0) lines.push([]);
      if (piece) lines[lines.length - 1].push({ kind: token.kind, text: piece });
    });
  }
  return lines;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/** GitHub-light, to sit against the chat panel's white background. */
const TOKEN_STYLE: Record<TokenKind, React.CSSProperties> = {
  comment: { color: "#6a737d", fontStyle: "italic" },
  string: { color: "#032f62" },
  keyword: { color: "#d73a49" },
  constant: { color: "#005cc5" },
  builtin: { color: "#6f42c1" },
  number: { color: "#005cc5" },
  decorator: { color: "#6f42c1", fontWeight: 600 },
  def: { color: "#6f42c1", fontWeight: 600 },
  operator: { color: "#d73a49" },
  plain: { color: "#24292e" },
};

const MONO =
  "'JetBrains Mono','Fira Code','SF Mono',Consolas,'Courier New',monospace";

/** Lines shown before a listing is folded down to its head. */
export const COLLAPSED_LINES = 18;

const BUTTON_STYLE: React.CSSProperties = {
  padding: "2px 8px",
  background: "#ffffff",
  border: "1px solid #d0d7de",
  borderRadius: "3px",
  cursor: "pointer",
  fontSize: "10px",
  color: "#24292e",
  whiteSpace: "nowrap",
};

export interface CodeBlockProps {
  code: string;
  /** Shown at the left of the header, e.g. "Workflow v2". */
  title?: string;
  /** Put this listing back on the canvas.  Absent ⇒ no button. */
  onApply?: () => void;
  /** Wording for the apply button; the confirm dialog wants its own. */
  applyLabel?: string;
  /** Start folded — used for the long listings inside an activity block. */
  initiallyCollapsed?: boolean;
  /**
   * How tall the listing may get before it grows its own scrollbar.  Unset by
   * default on purpose: a box that scrolls inside a panel that also scrolls is
   * how a workflow ends up looking truncated, which is the thing this is here
   * to fix.  The fold button is what keeps a long listing manageable.
   */
  maxHeight?: string;
}

/**
 * One Python listing: header bar, line-numbered body, fold/copy/apply.
 *
 * Long workflows are folded to their first {@link COLLAPSED_LINES} lines only
 * when the caller asks for it — the whole point of the panel is that the code
 * the assistant wrote is visible in full, so nothing is cut off silently.
 */
export default function CodeBlock({
  code,
  title,
  onApply,
  applyLabel = "↺ Restore this version",
  initiallyCollapsed = false,
  maxHeight,
}: CodeBlockProps) {
  const lines = tokenizePythonLines(code.replace(/\s+$/, ""));
  const [collapsed, setCollapsed] = useState(
    initiallyCollapsed && lines.length > COLLAPSED_LINES,
  );
  const [copied, setCopied] = useState(false);

  const shown = collapsed ? lines.slice(0, COLLAPSED_LINES) : lines;
  const hidden = lines.length - shown.length;
  const gutterWidth = `${String(lines.length).length + 1}ch`;

  const copy = () => {
    // clipboard is unavailable in a sandboxed Jupyter frame; the fallback
    // keeps the button working there rather than failing silently.
    const done = () => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(code).then(done, () => undefined);
      return;
    }
    const area = document.createElement("textarea");
    area.value = code;
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      done();
    } finally {
      document.body.removeChild(area);
    }
  };

  return (
    <div
      className="code-block"
      style={{
        border: "1px solid #d0d7de",
        borderRadius: "6px",
        overflow: "hidden",
        background: "#f6f8fa",
        margin: "6px 0",
      }}
    >
      <div
        className="code-block-header"
        style={{
          display: "flex",
          alignItems: "center",
          gap: "6px",
          padding: "4px 8px",
          background: "#eaeef2",
          borderBottom: "1px solid #d0d7de",
          fontSize: "10px",
          color: "#57606a",
        }}
      >
        <span style={{ fontWeight: 600 }}>{title || "Python"}</span>
        <span>
          {lines.length} {lines.length === 1 ? "line" : "lines"}
        </span>
        <span style={{ marginLeft: "auto", display: "flex", gap: "4px" }}>
          {lines.length > COLLAPSED_LINES && (
            <button
              className="code-block-fold"
              onClick={() => setCollapsed((c) => !c)}
              style={BUTTON_STYLE}
              title={collapsed ? "Show the whole listing" : "Fold the listing"}
            >
              {collapsed ? "▸ Expand" : "▾ Collapse"}
            </button>
          )}
          <button
            className="code-block-copy"
            onClick={copy}
            style={BUTTON_STYLE}
            title="Copy the code to the clipboard"
          >
            {copied ? "✓ Copied" : "⧉ Copy"}
          </button>
          {onApply && (
            <button
              className="code-block-apply"
              onClick={onApply}
              style={{
                ...BUTTON_STYLE,
                background: "#0969da",
                color: "#ffffff",
                borderColor: "#0969da",
              }}
              title="Put this workflow on the canvas, replacing what is there"
            >
              {applyLabel}
            </button>
          )}
        </span>
      </div>

      <pre
        className="code-block-body"
        style={{
          margin: 0,
          padding: "8px 0",
          fontFamily: MONO,
          fontSize: "11px",
          lineHeight: "1.5",
          maxHeight: collapsed ? undefined : maxHeight,
          overflow: maxHeight && !collapsed ? "auto" : "visible",
          background: "#f6f8fa",
        }}
      >
        {shown.map((tokens, n) => (
          <div key={n} style={{ display: "flex" }}>
            <span
              className="code-block-gutter"
              style={{
                flex: "none",
                width: gutterWidth,
                paddingRight: "10px",
                textAlign: "right",
                color: "#8c959f",
                userSelect: "none",
              }}
            >
              {n + 1}
            </span>
            <span style={{ flex: 1, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
              {tokens.map((token, k) => (
                <span key={k} style={TOKEN_STYLE[token.kind]}>
                  {token.text}
                </span>
              ))}
            </span>
          </div>
        ))}
        {hidden > 0 && (
          <div
            className="code-block-more"
            onClick={() => setCollapsed(false)}
            style={{
              padding: "2px 8px",
              marginLeft: gutterWidth,
              color: "#57606a",
              fontStyle: "italic",
              cursor: "pointer",
            }}
          >
            … {hidden} more {hidden === 1 ? "line" : "lines"} — click to show
          </div>
        )}
      </pre>
    </div>
  );
}
