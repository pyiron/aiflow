// src/OutputPanel.tsx

import React, { useEffect, useRef, useState } from "react";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
interface MimeOutput {
  mime_type: string;
  data:      string;
  metadata?: Record<string, unknown>;
}

interface OutputPanelProps {
  outputData:  string;
  outputMime?: string;
  onClear:     () => void;
  title?:      string;
  maxHeight?:  string;
}

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------
const S = {
  container: {
    display:       "flex",
    flexDirection: "column" as const,
    height:        "100%",
    background:    "#ffffff",
    fontFamily:    "'Inter', 'Segoe UI', system-ui, sans-serif",
  },
  header: {
    display:        "flex",
    alignItems:     "center",
    justifyContent: "space-between",
    padding:        "6px 10px",
    background:     "#f3f4f6",
    borderBottom:   "1px solid #e5e7eb",
    flexShrink:     0,
  },
  title: {
    fontSize:      "11px",
    fontWeight:    600,
    color:         "#374151",
    letterSpacing: "0.04em",
    textTransform: "uppercase" as const,
  },
  clearBtn: {
    padding:      "2px 8px",
    background:   "transparent",
    border:       "1px solid #d1d5db",
    borderRadius: "4px",
    fontSize:     "11px",
    color:        "#6b7280",
    cursor:       "pointer",
  },
  body: {
    flex:     1,
    overflow: "auto",
    padding:  "8px",
  },
  plainText: {
    margin:     0,
    fontSize:   "12px",
    fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
    color:      "#1f2937",
    whiteSpace: "pre-wrap" as const,
    wordBreak:  "break-all" as const,
  },
  empty: {
    color:     "#9ca3af",
    fontSize:  "12px",
    fontStyle: "italic" as const,
    padding:   "8px 0",
  },
  errorText: {
    margin:     0,
    color:      "#dc2626",
    fontSize:   "12px",
    fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
    whiteSpace: "pre-wrap" as const,
    wordBreak:  "break-all" as const,
  },
};

// ---------------------------------------------------------------------------
// Safe MIME parser
// ---------------------------------------------------------------------------
function parseMimeParts(raw: string | null | undefined): MimeOutput[] {
  if (!raw) return [];
  const trimmed = raw.trim();
  if (
    trimmed === "" || trimmed === "[]" || trimmed === "{}" ||
    trimmed === "null" || trimmed === "undefined"
  ) return [];
  try {
    const parsed = JSON.parse(trimmed);
    if (Array.isArray(parsed)) {
      return parsed.filter(
        (p): p is MimeOutput =>
          p !== null &&
          typeof p === "object" &&
          typeof p.mime_type === "string" &&
          typeof p.data === "string",
      );
    }
  } catch { /* ignore */ }
  return [];
}

// ---------------------------------------------------------------------------
// WidgetOutput — renders an ipywidget by model_id inside an iframe
// that hosts its own Jupyter widget manager context.
// ---------------------------------------------------------------------------
function WidgetOutput({ data }: { data: string }) {
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const [height, setHeight]   = useState(300);
  const [errored, setErrored] = useState(false);

  let modelId = "";
  try {
    const parsed = JSON.parse(data);
    modelId = parsed.model_id ?? "";
  } catch { /* ignore */ }

  useEffect(() => {
    if (!modelId) { setErrored(true); return; }

    const iframe = iframeRef.current;
    if (!iframe) return;

    // Build a minimal HTML page that:
    // 1. Loads the same require.js / widget manager that JupyterLab uses
    //    (available at the known Jupyter base URL paths)
    // 2. Renders the widget by model_id into a target div
    const html = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    body {
      margin: 0; padding: 4px;
      background: #ffffff;
      font-family: 'Inter', system-ui, sans-serif;
      font-size: 13px;
    }
    .widget-area { width: 100%; }
    .error {
      color: #dc2626; font-size: 12px; font-family: monospace;
      padding: 8px; background: rgba(239,68,68,0.08);
      border: 1px solid rgba(239,68,68,0.25); border-radius: 6px;
    }
  </style>
</head>
<body>
  <div id="widget-container" class="widget-area"></div>
  <script>
    (function() {
      var modelId = ${JSON.stringify(modelId)};

      function tryRender() {
        // JupyterLab widget manager is on the parent window
        var manager = null;
        try {
          // Try JupyterLab 3/4 widget manager
          var views = window.parent.document.querySelectorAll(
            '.jp-NotebookPanel'
          );
          if (views.length > 0) {
            var nb = views[0];
            manager = nb._model && nb._model.sharedModel
              ? null : null; // placeholder
          }
        } catch(e) {}

        // Primary approach: use requirejs to get the widget manager
        try {
          window.parent.require(
            ['@jupyter-widgets/base', '@jupyter-widgets/controls'],
            function(base, controls) {
              // find the manager on the parent kernel
              var kernel = window.parent.Jupyter
                && window.parent.Jupyter.notebook
                && window.parent.Jupyter.notebook.kernel;
              if (!kernel) {
                renderViaOutputArea();
                return;
              }
              // classic notebook path
              window.parent.require(
                ['jupyter-js-widgets/extension'],
                function(ext) {
                  var mgr = ext.WidgetManager._managers[0];
                  if (mgr) {
                    mgr.get_model(modelId).then(function(model) {
                      return mgr.create_view(model, {});
                    }).then(function(view) {
                      var container = document.getElementById(
                        'widget-container'
                      );
                      container.appendChild(view.el);
                      mgr.display_view(null, view, {el: container});
                      autoResize();
                    }).catch(renderViaOutputArea);
                  } else {
                    renderViaOutputArea();
                  }
                },
                renderViaOutputArea
              );
            },
            renderViaOutputArea
          );
        } catch(e) {
          renderViaOutputArea();
        }
      }

      function renderViaOutputArea() {
        // Fallback: embed the widget using the output area mechanism
        // by posting the model_id back to the parent and letting
        // the parent notebook cell handle it
        var container = document.getElementById('widget-container');
        container.innerHTML =
          '<div class="error">' +
          'Widget (model_id: ' + modelId + ') could not be embedded. ' +
          'It may already be visible in the notebook cell output.' +
          '</div>';
        // Notify parent to display the widget in the cell instead
        window.parent.postMessage(
          { type: 'pyironflow-widget-fallback', modelId: modelId },
          '*'
        );
      }

      function autoResize() {
        var body = document.body;
        var h = body.scrollHeight;
        if (h > 0) {
          window.parent.postMessage(
            { type: 'pyironflow-iframe-resize', height: h + 20 },
            '*'
          );
        }
      }

      // Start after a short delay to let the widget manager initialise
      setTimeout(tryRender, 200);
    })();
  </script>
</body>
</html>`;

    const doc = iframe.contentDocument ?? iframe.contentWindow?.document;
    if (!doc) { setErrored(true); return; }
    doc.open();
    doc.write(html);
    doc.close();

    // Listen for resize and fallback messages from the iframe
    const onMessage = (ev: MessageEvent) => {
      if (ev.data?.type === "pyironflow-iframe-resize") {
        setHeight(Math.min(ev.data.height, 800));
      }
      if (ev.data?.type === "pyironflow-widget-fallback") {
        setErrored(true);
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [modelId]);

  if (!modelId || errored) {
    return (
      <div style={{
        padding:      "10px",
        background:   "#f0f4ff",
        border:       "1px solid #c7d2fe",
        borderRadius: "8px",
        fontSize:     "12px",
        fontFamily:   "sans-serif",
        color:        "#374151",
      }}>
        <strong>🔬 Interactive widget</strong>
        <div style={{ color: "#6b7280", marginTop: "4px", fontSize: "11px" }}>
          {modelId
            ? `model_id: ${modelId} — widget manager not available in this context.`
            : "Widget model_id could not be parsed."
          }
        </div>
        <div style={{ color: "#374151", marginTop: "4px", fontSize: "11px" }}>
          The widget is visible in the notebook cell output below the GUI.
        </div>
      </div>
    );
  }

  return (
    <iframe
      ref={iframeRef}
      style={{
        width:   "100%",
        height:  `${height}px`,
        border:  "none",
        display: "block",
      }}
      sandbox="allow-scripts allow-same-origin"
      title="widget-output"
    />
  );
}

// ---------------------------------------------------------------------------
// HtmlOutput
// ---------------------------------------------------------------------------
function HtmlOutput({ html }: { html: string }) {
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const [height, setHeight] = useState(200);

  useEffect(() => {
    const iframe = iframeRef.current;
    if (!iframe) return;
    const doc = iframe.contentDocument ?? iframe.contentWindow?.document;
    if (!doc) return;
    doc.open();
    doc.write(`<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    body {
      margin: 0; padding: 6px;
      font-family: 'Inter', system-ui, sans-serif;
      font-size: 13px; color: #1f2937; background: #ffffff;
    }
    table { border-collapse: collapse; width: 100%; font-size: 12px; }
    th, td {
      border: 1px solid #e5e7eb; padding: 4px 8px; text-align: left;
    }
    th { background: #f9fafb; font-weight: 600; color: #374151; }
    tr:nth-child(even) { background: #f9fafb; }
    pre {
      background: #1e1e2e; color: #cdd6f4; padding: 10px;
      border-radius: 6px; overflow-x: auto; font-size: 12px;
    }
    img { max-width: 100%; height: auto; }
  </style>
</head>
<body>${html}</body>
</html>`);
    doc.close();
    const resize = () => {
      try {
        const h = iframe.contentDocument?.body?.scrollHeight ?? 0;
        if (h > 0) setHeight(Math.min(h + 20, 800));
      } catch { /* cross-origin */ }
    };
    iframe.onload = resize;
    const t = setTimeout(resize, 120);
    return () => clearTimeout(t);
  }, [html]);

  return (
    <iframe
      ref={iframeRef}
      style={{ width: "100%", height: `${height}px`,
               border: "none", display: "block" }}
      sandbox="allow-same-origin"
      title="html-output"
    />
  );
}

// ---------------------------------------------------------------------------
// ImageOutput
// ---------------------------------------------------------------------------
function ImageOutput({ data, mimeType }: { data: string; mimeType: string }) {
  const src =
    mimeType === "image/svg+xml"
      ? `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(data)))}`
      : `data:${mimeType};base64,${data}`;
  return (
    <img
      src={src}
      alt="output"
      style={{ maxWidth: "100%", height: "auto",
               display: "block", borderRadius: "4px" }}
    />
  );
}

// ---------------------------------------------------------------------------
// MimePart
// ---------------------------------------------------------------------------
function MimePart({ part }: { part: MimeOutput }) {
  const isError = part.metadata?.error === true;

  if (typeof part.data !== "string") {
    return (
      <pre style={S.errorText}>
        [OutputPanel] Invalid MIME part — data is not a string
        (mime_type={String(part.mime_type)})
      </pre>
    );
  }

  switch (part.mime_type) {
    case "application/vnd.jupyter.widget-view+json":
      return <WidgetOutput data={part.data} />;

    case "text/html":
      return <HtmlOutput html={part.data} />;

    case "image/png":
    case "image/jpeg":
    case "image/gif":
      return <ImageOutput data={part.data} mimeType={part.mime_type} />;

    case "image/svg+xml":
      return <ImageOutput data={part.data} mimeType={part.mime_type} />;

    case "text/plain":
    default:
      return (
        <pre style={isError ? S.errorText : S.plainText}>
          {part.data}
        </pre>
      );
  }
}

// ---------------------------------------------------------------------------
// OutputPanel
// ---------------------------------------------------------------------------
export default function OutputPanel({
  outputData,
  outputMime,
  onClear,
  title     = "Output",
  maxHeight = "100%",
}: OutputPanelProps) {
  const mimeParts = parseMimeParts(outputMime);
  const hasRich   = mimeParts.length > 0;
  const hasPlain  = typeof outputData === "string" && outputData.length > 0;
  const isEmpty   = !hasRich && !hasPlain;

  return (
    <div style={{ ...S.container, maxHeight }}>
      <div style={S.header}>
        <span style={S.title}>{title}</span>
        <button
          style={S.clearBtn}
          onClick={onClear}
          onMouseEnter={(e) => {
            (e.currentTarget as HTMLElement).style.borderColor = "#6366f1";
            (e.currentTarget as HTMLElement).style.color       = "#6366f1";
          }}
          onMouseLeave={(e) => {
            (e.currentTarget as HTMLElement).style.borderColor = "#d1d5db";
            (e.currentTarget as HTMLElement).style.color       = "#6b7280";
          }}
        >
          Clear
        </button>
      </div>

      <div style={S.body}>
        {isEmpty ? (
          <div style={S.empty}>No output yet…</div>
        ) : hasRich ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
            {mimeParts.map((part, i) => (
              <MimePart key={i} part={part} />
            ))}
          </div>
        ) : (
          <pre style={S.plainText}>{outputData}</pre>
        )}
      </div>
    </div>
  );
}