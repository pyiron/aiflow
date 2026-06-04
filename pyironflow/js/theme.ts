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
  successLight:       "green",
  warning:            "#ca8a04",
  warningBg:          "yellow",

  canvas:             "#f1f5f9", 
  canvasDot:          "#cbd5e1",
  minimapMask:        "rgba(241,245,249,0.88)",
});

// ─── Node execution state → indicator color ───────────────────────────────
export const NODE_STATE_COLOR: Record<string, string> = {
  NotRun:          COLOR.gray300,
  Success:         COLOR.successLight,
  Failed:          COLOR.error,
  LoadedFromCache: COLOR.warningBg,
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
  .pf-sidebar ::-webkit-scrollbar       { width: 4px; height: 4px; }
  .pf-sidebar ::-webkit-scrollbar-track { background: ${COLOR.gray100}; }
  .pf-sidebar ::-webkit-scrollbar-thumb {
    background: ${COLOR.gray300}; border-radius: 2px;
  }
  .pf-sidebar ::-webkit-scrollbar-thumb:hover { background: ${COLOR.gray400}; }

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