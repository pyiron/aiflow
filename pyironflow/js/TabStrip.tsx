import React, { useCallback, useEffect, useRef } from "react";
import { Cross2Icon } from "@radix-ui/react-icons";

import { BORDER, COLOR, FONT, TEXT } from "./theme";
import { smallButton } from "./DirectoryPicker";
import { WorkflowTab } from "./types";

/**
 * The workflow tabs, and the list that reaches the ones the strip is clipping.
 *
 * The tabs used to sit directly in the tab bar, a fixed-height flex row with
 * `overflow: hidden` and every child at `flexShrink: 0`.  Past the right edge
 * they were simply cut off: adding a tab made the ones to its right — and often
 * the new tab itself — impossible to click.  They now live in their own
 * scrollable strip, with the active tab scrolled into view, and `TabMenuList`
 * as the route that needs no scrolling at all.
 *
 * Kept out of App.tsx so both halves can be rendered on their own in tests:
 * App pulls in ReactFlow, which needs a ResizeObserver jsdom does not have.
 */

export interface TabStripProps {
  tabs: WorkflowTab[];
  activeTabIndex: number;
  onSwitch: (tab: WorkflowTab) => void;
  onClose: (e: React.MouseEvent, tab: WorkflowTab) => void;
}

export function TabStrip({
  tabs,
  activeTabIndex,
  onSwitch,
  onClose,
}: TabStripProps) {
  const activeRef = useRef<HTMLButtonElement | null>(null);

  // Adding a tab, or being switched to one by the backend, has to land on a
  // tab that is actually visible — that is the complaint this fixes.
  useEffect(() => {
    activeRef.current?.scrollIntoView?.({
      block: "nearest",
      inline: "nearest",
    });
  }, [activeTabIndex, tabs.length]);

  // A vertical wheel over the strip means "move along the tabs"; left alone it
  // scrolls the notebook out from under the widget instead.
  const handleWheel = useCallback((e: React.WheelEvent<HTMLDivElement>) => {
    const strip = e.currentTarget;
    if (strip.scrollWidth <= strip.clientWidth) return;
    strip.scrollLeft += e.deltaY !== 0 ? e.deltaY : e.deltaX;
  }, []);

  return (
    <div
      className="pf-tab-strip"
      data-testid="tab-strip"
      onWheel={handleWheel}
      style={{
        display: "flex",
        alignItems: "center",
        gap: "5px",
        // `minWidth: 0` is what actually lets a flex child shrink below its
        // content width — without it the strip pushes + and ▾ off the bar
        // instead of scrolling.
        flex: "1 1 auto",
        minWidth: 0,
        overflowX: "auto",
        overflowY: "hidden",
        scrollbarWidth: "thin",
        height: "100%",
      }}
    >
      {tabs.map((tab, index) => {
        const active = index === activeTabIndex;
        return (
          <button
            key={tab.id}
            ref={active ? activeRef : undefined}
            onClick={() => onSwitch(tab)}
            title={tab.label}
            aria-current={active ? "true" : undefined}
            style={{
              padding: "3px 10px 3px 12px",
              border: `1px solid ${active ? COLOR.accent : BORDER.dark}`,
              borderRadius: "6px",
              background: active ? "rgba(99,102,241,0.22)" : "transparent",
              color: active ? COLOR.accentLight : TEXT.darkSecond,
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "5px",
              fontSize: `${FONT.baseUI}px`,
              fontWeight: active ? 500 : 400,
              flexShrink: 0,
              transition: "all 0.15s",
              whiteSpace: "nowrap",
            }}
          >
            {/* Only the label is ellipsised.  The ✕ sits outside it, so a long
                workflow name can never eat the way to close the tab. */}
            <span
              style={{
                maxWidth: "160px",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {tab.label}
            </span>
            <span
              onClick={(e) => onClose(e, tab)}
              title="Close tab"
              role="button"
              style={{
                display: "flex",
                alignItems: "center",
                opacity: 0.45,
                transition: "opacity 0.15s",
                cursor: "pointer",
                marginLeft: "2px",
              }}
              onMouseEnter={(e) =>
                ((e.currentTarget as HTMLElement).style.opacity = "1")
              }
              onMouseLeave={(e) =>
                ((e.currentTarget as HTMLElement).style.opacity = "0.45")
              }
            >
              <Cross2Icon />
            </span>
          </button>
        );
      })}
    </div>
  );
}

export interface TabMenuListProps {
  tabs: WorkflowTab[];
  activeTabIndex: number;
  /** The shared dropdown row style, so this menu matches the directory one. */
  rowStyle: (active: boolean) => React.CSSProperties;
  onPick: (tab: WorkflowTab) => void;
  onClose: (e: React.MouseEvent, tab: WorkflowTab) => void;
  onAddTab: () => void;
  onDismiss: () => void;
}

/** The rows of the tab list.  The positioned box around it lives in App. */
export function TabMenuList({
  tabs,
  activeTabIndex,
  rowStyle,
  onPick,
  onClose,
  onAddTab,
  onDismiss,
}: TabMenuListProps) {
  return (
    <>
      {tabs.map((tab, index) => {
        const active = index === activeTabIndex;
        return (
          <div key={tab.id} style={{ display: "flex", alignItems: "center" }}>
            <button
              onClick={() => onPick(tab)}
              title={tab.label}
              aria-current={active ? "true" : undefined}
              style={{
                ...rowStyle(active),
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {tab.label}
            </button>
            <button
              onClick={(e) => onClose(e, tab)}
              title={`Close ${tab.label}`}
              style={{ ...smallButton, marginLeft: "4px", flexShrink: 0 }}
            >
              <Cross2Icon />
            </button>
          </div>
        );
      })}

      <div
        style={{
          borderTop: `1px solid ${BORDER.light}`,
          marginTop: "6px",
          paddingTop: "6px",
          display: "flex",
          alignItems: "center",
          gap: "6px",
        }}
      >
        <button onClick={onAddTab} style={smallButton}>
          + New tab
        </button>
        <button
          onClick={onDismiss}
          style={{ ...smallButton, marginLeft: "auto" }}
        >
          Close
        </button>
      </div>
    </>
  );
}

export default TabStrip;
