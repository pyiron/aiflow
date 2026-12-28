/* =======================================================================
   theme.ts  –  single source of truth for all visual tokens
   Zero imports — pure data only.
   ======================================================================= */

// ─── Color palette ────────────────────────────────────────────────────────
export const COLOR = Object.freeze({
  accent:             "#6366f1",
  accentLight:        "#818cf8",
  accentText:         "#4f46e5",
  accentGlow:         "rgba(99,102,241,0.12)",
  accentGlowStrong:   "rgba(99,102,241,0.45)",

  white:              "#ffffff",
  gray50:             "#f9fafb",
  gray100:            "#f3f4f6",
  gray200:            "#e5e7eb",
  gray300:            "#d1d5db",
  gray400:            "#9ca3af",
  gray500:            "#6b7280",
  gray700:            "#374151",
  gray900:            "#111827",

  dark900:            "#1e1e2e",
  darkBorder:         "rgba(255,255,255,0.08)",
  darkBorderMed:      "rgba(255,255,255,0.14)",
  darkText:           "#f1f3f9",
  darkTextSub:        "#8b92a5",
  darkTextMuted:      "#4b5268",

  error:              "#dc2626",
  errorBg:            "rgba(239,68,68,0.08)",
  errorBorder:        "rgba(239,68,68,0.25)",
  errorSurface:       "rgba(248,113,113,0.12)",
  errorSurfaceBorder: "rgba(248,113,113,0.35)",
  errorText:          "#f87171",

  success:            "#16a34a",
  successLight:       "#22c55e",
  warning:            "#ca8a04",
  warningBg:          "#f59e0b",

  canvas:             "#f1f5f9", 
  canvasDot:          "#cbd5e1",
  minimapMask:        "rgba(241,245,249,0.88)",
});

// ─── Node execution state ─────────────────────────────────────────────────
// Keys are the string values of core.node.NodeStatus — adding a member there
// requires an entry in each of the maps below.
//
// Note which hues are NOT available here: gui_utilities.py already colours the
// node *border* by node kind — amber for a GroupNode, emerald for an output
// dataclass, blue for an input dataclass.  A status ring in one of those hues
// sitting flush against a border of the same hue is invisible, which is exactly
// what went wrong before.  So the ring is separated from the border by a gap
// (RING_GAP) and LoadedFromCache reuses the Success green with a dashed stroke
// rather than claiming amber, which would collide with every group node.

/** Indicator colour: the self-handle dot and the header badge. */
export const NODE_STATE_COLOR: Record<string, string> = {
  NotRun:              COLOR.gray300,
  Queued:              COLOR.gray400,
  Running:             COLOR.accent,
  Submitted:           COLOR.accent,
  Success:             COLOR.successLight,
  LoadedFromCache:     COLOR.successLight,
  WillLoadFromCache:   COLOR.successLight,
  Failed:              COLOR.error,
  Cancelled:           COLOR.gray400,
  WaitingForInput:     COLOR.accent,
};

/**
 * Width of the status ring, in px.  `0` for the two idle states so a graph that
 * has never run stays visually quiet — only nodes that actually did something
 * get a ring.
 */
export const NODE_STATE_RING_WIDTH: Record<string, number> = {
  NotRun:            0,
  Queued:            0,
  Running:           3,
  Submitted:         3,
  Success:           3,
  LoadedFromCache:   3,
  WillLoadFromCache: 3,
  Failed:            3,
  Cancelled:         3,
  WaitingForInput:   3,
};

/**
 * Stroke style of the ring.  Cached and freshly-computed both mean "this
 * output is valid", so they share the green; the dashes are what say the
 * result was reused rather than recomputed.
 */
const NODE_STATE_RING_STYLE: Record<string, string> = {
  LoadedFromCache: "dashed",
  // Same accent as Running, but dashed and unanimated: the job is out there,
  // this session is not the one waiting on it.
  Submitted:       "dashed",
  // Dotted green: cache exists for the current inputs but hasn't been loaded
  // yet — the next run will be a cache hit.  Dotted rather than dashed so it
  // reads as "pending" compared to LoadedFromCache's "already done" dashes.
  WillLoadFromCache: "dotted",
  // Dotted, and grey rather than red: the run was stopped, nothing failed.
  // Distinct from the cached dashes so the two reused-vs-skipped cases do not
  // read the same at a glance.
  Cancelled:       "dotted",
  // Dotted accent: it is Running, but only the user can move it on.
  WaitingForInput: "dotted",
};

/** Gap in px between the node's own border and the status ring. */
const RING_GAP = 2;

/**
 * Inline style for the React Flow node *wrapper* — the element that carries
 * the node's own border.
 *
 * The ring is an `outline`, so it follows the wrapper's border-radius and the
 * two roundings agree.  It is applied inline rather than through a stylesheet
 * class because the wrapper's `style` is the one channel React Flow always
 * honours: no injected `<style>` has to reach the canvas and no rule from
 * React Flow's own sheet can outrank it.
 *
 * Every key is always present so that spreading the result over a previous
 * node style *clears* the old ring instead of leaving it behind.
 */
export function nodeStatusStyle(status?: string): {
  outline: string | undefined;
  outlineOffset: string | undefined;
  animation: string | undefined;
} {
  const width = (status && NODE_STATE_RING_WIDTH[status]) || 0;
  if (!width) {
    return { outline: undefined, outlineOffset: undefined, animation: undefined };
  }
  const stroke = NODE_STATE_RING_STYLE[status as string] ?? "solid";
  return {
    outline: `${width}px ${stroke} ${NODE_STATE_COLOR[status as string]}`,
    outlineOffset: `${RING_GAP}px`,
    // Keyframes live in GLOBAL_CSS.  A running animation outranks an inline
    // declaration in the cascade, so it drives outline-color and
    // outline-offset on its own for as long as it runs.
    animation:
      status === "Running"
        ? "aiflow-ring-pulse 1.4s ease-in-out infinite"
        : undefined,
  };
}

/**
 * Inline style for the group-candidate ring (Ctrl+click / drag-select box —
 * see groupCandidateIds in App.tsx). Amber to match the existing GroupNode
 * border colour (rgba(251,191,36,...), see CustomNode.tsx's NodeLabel), so
 * "these will become a group" reads consistently with what a group node
 * already looks like.
 *
 * Inline, for the same reason as nodeStatusStyle() above: GLOBAL_CSS is
 * injected into document.head only once per document (see the "Global CSS"
 * effect in App.tsx), guarded by an element id. A leftover <style> tag from
 * an earlier widget render in the same browser tab silently blocks any
 * *new* rule added to GLOBAL_CSS from ever reaching the page, since the
 * guard sees the id already present and skips injecting the rebuilt CSS.
 * Inline style has no such gap — it is set directly on this node's wrapper
 * every render, unaffected by whatever stylesheet is or isn't in the page.
 *
 * box-shadow rather than outline so it never fights the status ring above:
 * both can be present on the same node (a running node can also be a group
 * candidate) without either disappearing.
 */
export function groupCandidateStyle(isCandidate: boolean): {
  boxShadow: string | undefined;
} {
  return {
    boxShadow: isCandidate
      ? `0 0 0 ${RING_GAP}px ${COLOR.canvas}, 0 0 0 ${RING_GAP + 2}px #fbbf24`
      : undefined,
  };
}

/** Tooltip text for the header badge. */
export const NODE_STATE_LABEL: Record<string, string> = {
  NotRun:            "Not run",
  Queued:            "Queued",
  Running:           "Running…",
  Success:           "Finished successfully",
  LoadedFromCache:   "Loaded from cache — not recomputed",
  WillLoadFromCache: "Cached result available — run will load from cache",
  Failed:            "Failed — see the Log panel",
  Cancelled:         "Stopped before it ran",
  WaitingForInput:   "Waiting for your answer",
};

// ─── Handle colors ────────────────────────────────────────────────────────
export const HANDLE = Object.freeze({
  nodeTypeFill:   "#4a90e2",
  nodeTypeBorder: "#1c5d99",
  highlightColor: COLOR.accent,
  defaultFill:    COLOR.gray300,
});

// ─── Input / field colors ─────────────────────────────────────────────────
export const FIELD = Object.freeze({
  mandatoryBorder:     "1px solid red",
  mandatoryColor:      "gray",
  mandatoryBackground: "#fff8c4",
  normalBorder:        "1px solid #ccc",
  normalColor:         "black",
  normalBackground:    "white",
  connectedOpacity:    0.6,
  connectedFontStyle:  "italic",
  nonPrimitiveColor:   "gray",
});

// ─── Form controls on a light panel ───────────────────────────────────────
// For forms rendered on SURFACE.panelContent (= COLOR.white), i.e. the
// Settings sub-tab of the Flow panel.  It used to reach for TEXT.dark* /
// BORDER.dark* / COLOR.accentText, which are meant for the dark node canvas:
// on white that gives white-on-white inputs, indigo-on-indigo buttons and
// invisible dividers.  Every value below clears WCAG AA for body text
// (≥ 4.5:1) against the surface it sits on:
//   gray900 on white  ≈ 16:1      gray700 on white ≈ 10:1
//   gray500 on white  ≈  4.8:1    white on accent  ≈  4.6:1
export const FORM = Object.freeze({
  inputBg:          COLOR.white,
  inputBorder:      COLOR.gray300,
  inputText:        COLOR.gray900,
  inputPlaceholder: COLOR.gray400,
  inputBgDisabled:  COLOR.gray100,
  inputBorderFocus: COLOR.accent,

  sectionBorder:    COLOR.gray200,
  sectionBg:        COLOR.gray50,
  label:            COLOR.gray700,
  heading:          COLOR.gray900,
  hint:             COLOR.gray500,

  primaryBg:        COLOR.accent,
  primaryText:      COLOR.white,
  secondaryBg:      COLOR.white,
  secondaryText:    COLOR.gray700,
  secondaryBorder:  COLOR.gray300,
  disabledBg:       COLOR.gray100,
  disabledText:     COLOR.gray400,

  code:             COLOR.gray900,
  codeBg:           COLOR.gray100,

  error:            COLOR.error,
  warning:          "#92400e",   // amber-800 — COLOR.warning is 3.3:1 on white
  success:          "#15803d",   // green-700 — COLOR.success is 3.9:1 on white
});

// ─── Edge styling ─────────────────────────────────────────────────────────
export const EDGE = Object.freeze({
  stroke:      COLOR.accent,
  strokeWidth: 2,
  markerColor: COLOR.accent,
});

// ─── Typography ───────────────────────────────────────────────────────────
export const FONT = Object.freeze({
  family:            "'Inter','Segoe UI',system-ui,sans-serif",
  monoFamily:        "monospace",
  inputSize:         10,
  labelSize:         10,
  labelWeight:       "bold",
  labelAlign:        "center",
  labelMarginBottom: "0.3em",
  smallUI:           11,
  baseUI:            12,
  tinyUI:            9,
});

// ─── Node layout ──────────────────────────────────────────────────────────
export const NODE_LAYOUT = Object.freeze({
  inputHeight:        16,
  inputWidth:         100,
  inputMarginLeft:    5,
  verticalRowSpacing: 20,
  handleTop:          30,
  selfHandleOffset:   Object.freeze({ top: 9, right: 9 }),
});

// ─── App chrome dimensions ────────────────────────────────────────────────
export const CHROME = Object.freeze({
  tabBarHeight:     44,
  sidebarWidthMin:  120,
  sidebarWidthInit: 280,
  panelHeightMin:   40,
  panelHeightMax:   560,
  panelHeightInit:  260,
  panelTabsHeight:  36,
  toggleBtnWidth:   8,
  dragHandleSize:   5,
});

// ─── Surface backgrounds ──────────────────────────────────────────────────
export const SURFACE = Object.freeze({
  tabBar:       COLOR.dark900,
  sidebar:      COLOR.gray50,
  panelTabs:    COLOR.gray100,
  panelContent: COLOR.white,
  canvas:       COLOR.canvas,
  toggle:       COLOR.gray100,
  dragHandle:   "rgba(99,102,241,0.18)",
  logCollapsed: COLOR.gray100,
});

// ─── Borders ──────────────────────────────────────────────────────────────
export const BORDER = Object.freeze({
  light:      COLOR.gray200,
  medium:     COLOR.gray300,
  dark:       COLOR.darkBorder,
  darkMedium: COLOR.darkBorderMed,
});

// ─── Text ─────────────────────────────────────────────────────────────────
export const TEXT = Object.freeze({
  primary:     COLOR.gray900,
  secondary:   COLOR.gray500,
  muted:       COLOR.gray400,
  darkPrimary: COLOR.darkText,
  darkSecond:  COLOR.darkTextSub,
  darkMuted:   COLOR.darkTextMuted,
});

// ─── Shared error card style ──────────────────────────────────────────────
// Plain object — no React.CSSProperties import needed here.
// Consumers cast to React.CSSProperties locally if required.
export const ERROR_CARD_STYLE = Object.freeze({
  padding:      "8px 10px",
  background:   COLOR.errorSurface,
  border:       `1px solid ${COLOR.errorSurfaceBorder}`,
  borderRadius: "6px",
  color:        COLOR.errorText,
  fontFamily:   FONT.monoFamily,
  fontSize:     `${FONT.inputSize + 1}px`,
  minWidth:     "160px",
});

// ─── Global CSS string (injected once into <head>) ────────────────────────
export const GLOBAL_CSS = `
  /* ── Node run status ───────────────────────────────────────────────────
     Only the keyframes live here.  The ring itself is set inline on the node
     wrapper by nodeStatusStyle(), so it still shows even if this stylesheet
     never reaches the canvas.  Declared here rather than in a .css file
     because the esbuild bundle is built with --loader:.css=text, which makes
     CSS imports inert.

     Only the ring pulses, not the node — animating the wrapper's opacity would
     fade its contents too.  The ring holds its position: a fade in place reads
     as "working" without the node appearing to change size.

     It fades to translucent, not to a neighbouring shade.  An earlier version
     went accent -> accentLight, two adjacent indigos, which on a 3px line read
     as one static ring.  Alpha is what makes the fade legible at this size. */
  @keyframes aiflow-ring-pulse {
    0%, 100% { outline-color: ${COLOR.accent}; }
    50%      { outline-color: ${COLOR.accentGlowStrong}; }
  }

  .pf-sidebar ::-webkit-scrollbar       { width: 4px; height: 4px; }
  .pf-sidebar ::-webkit-scrollbar-track { background: ${COLOR.gray100}; }
  .pf-sidebar ::-webkit-scrollbar-thumb {
    background: ${COLOR.gray300}; border-radius: 2px;
  }
  .pf-sidebar ::-webkit-scrollbar-thumb:hover { background: ${COLOR.gray400}; }

  /* The tab strip scrolls horizontally inside a 44px bar, so the scrollbar has
     to be thin enough not to eat the tabs' own height — and tinted for the dark
     tab bar rather than the light sidebar. */
  .pf-tab-strip::-webkit-scrollbar       { height: 4px; }
  .pf-tab-strip::-webkit-scrollbar-track { background: transparent; }
  .pf-tab-strip::-webkit-scrollbar-thumb {
    background: rgba(255,255,255,0.18); border-radius: 2px;
  }
  .pf-tab-strip::-webkit-scrollbar-thumb:hover {
    background: rgba(255,255,255,0.32);
  }

  .react-flow__controls {
    background:      rgba(255,255,255,0.96) !important;
    backdrop-filter: blur(8px) !important;
    border:          1px solid ${COLOR.gray200} !important;
    border-radius:   10px !important;
    box-shadow:      0 2px 12px rgba(0,0,0,0.08) !important;
    padding:         5px !important;
    gap:             3px !important;
  }
  .react-flow__controls-button {
    background:    ${COLOR.white} !important;
    border:        1px solid ${COLOR.gray200} !important;
    border-radius: 6px !important;
    color:         ${COLOR.gray500} !important;
    fill:          ${COLOR.gray500} !important;
    width:         26px !important;
    height:        26px !important;
    transition:    background 0.15s, color 0.15s, border-color 0.15s !important;
  }
  .react-flow__controls-button:hover {
    background:   ${COLOR.accentGlow} !important;
    color:        ${COLOR.accent} !important;
    fill:         ${COLOR.accent} !important;
    border-color: rgba(99,102,241,0.40) !important;
  }
  /* Wider variant for a control button that shows a text label (e.g. the
     ON/OFF storage indicator) alongside its icon — the base rule above
     pins width to 26px !important, which an inline style can never beat,
     so this needs its own (more specific) !important rule instead. */
  .react-flow__controls-button.pf-labeled-control {
    width:   auto !important;
    padding: 0 8px !important;
    gap:     4px !important;
  }
  .react-flow__controls-button svg {
    width:  14px !important;
    height: 14px !important;
  }
  .react-flow__minimap {
    border-radius: 10px !important;
    overflow:      hidden !important;
    border:        1px solid ${COLOR.gray200} !important;
    box-shadow:    0 2px 12px rgba(0,0,0,0.08) !important;
  }
  .react-flow__attribution {
    opacity:   0.35 !important;
    font-size: 9px !important;
  }
  .pf-drag-h:hover { background: ${COLOR.accentGlowStrong} !important; }
  .pf-drag-v:hover { background: ${COLOR.accentGlowStrong} !important; }
  .pf-dragging * {
    user-select: none !important;
    cursor:      inherit !important;
  }
`;