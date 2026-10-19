import React, { useEffect, useRef } from "react";

const injectedStyleIds = new Set<string>();

function hashStr(s: string): string {
  let h = 0;
  for (let i = 0; i < Math.min(s.length, 200); i++) {
    h = (Math.imul(31, h) + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h).toString(36);
}

const DataFrameView: React.FC<{
  html: string;
  onOpenPath?: (path: string) => void;
}> = ({ html, onOpenPath }) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!html) return;
    const parser = new DOMParser();
    const doc = parser.parseFromString(html, "text/html");

    Array.from(doc.querySelectorAll("style")).forEach((styleEl) => {
      const css = styleEl.textContent ?? "";
      if (!css.trim()) return;
      const id = `pf-df-style-${hashStr(css)}`;
      if (!document.getElementById(id)) {
        const tag = document.createElement("style");
        tag.id = id;
        tag.textContent = css;
        document.head.appendChild(tag);
        injectedStyleIds.add(id);
      }
      styleEl.remove();
    });

    const container = containerRef.current;
    if (!container) return;
    container.innerHTML = doc.body.innerHTML;

    const handleClick = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      const link = target?.closest?.("[data-pf-workflow]");
      if (!link) return;
      e.preventDefault();
      const path = link.getAttribute("data-pf-workflow") ?? "";
      if (path) onOpenPath?.(path);
    };
    container.addEventListener("click", handleClick);
    return () => container.removeEventListener("click", handleClick);
  }, [html, onOpenPath]);

  return (
    <div
      ref={containerRef}
      style={{
        overflow: "auto",
        background: "#ffffff",
        padding: "10px 14px",
        borderRadius: "4px",
        margin: "4px 0",
        fontSize: "13px",
        fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        color: "#111827",
        lineHeight: "1.4",
      }}
    />
  );
};

export default DataFrameView;
