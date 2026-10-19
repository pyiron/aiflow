import React, { useCallback, useEffect, useRef, useState } from "react";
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

/** How long a "Stop & close" offer stands before it reverts to a plain ✕. */
const CLOSE_CONFIRM_MS = 5000;

/**
 * The spin keyframe for `RunningMark`, rendered next to the marks that use it.
 *
 * Not in `GLOBAL_CSS`: that is injected into `document.head` once per document
 * behind an id guard, so a leftover tag from an earlier render of the widget
 * stops any newly added rule from ever reaching the page (see the note on
 * `groupCandidateStyle` in theme.ts).  A `<style>` rendered by the component
 * itself has no such gap.
 */
const SPIN_CSS = `@keyframes pf-tab-spin { to { transform: rotate(360deg); } }`;

/**
 * The marker on a tab whose workflow is running.
 *
 * Each tab runs its own workflow, so the tab in front is not necessarily the
 * one that is busy — without this there is nothing to say that the run you
 * started five minutes ago is still going.
 */
function RunningMark() {
  return (
    <svg
      data-testid="tab-running"
      aria-label="running"
      width="11"
      height="11"
      viewBox="0 0 24 24"
      style={{ animation: "pf-tab-spin 1s linear infinite", flexShrink: 0 }}
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        fill="none"
        stroke={COLOR.accent}
        strokeWidth="4"
        strokeDasharray="42 15"
      />
    </svg>
  );
}

/**
 * Whether closing *tab* throws work away, and so has to be confirmed.
 *
 * A run waiting on a queue does not: closing lets go of the driver thread and
 * leaves the submitted job running, check-pointed and recoverable.  A plain
 * local run has nowhere to carry on, so it dies with the tab.
 */
function needsCloseConfirm(tab: WorkflowTab): boolean {
  return !!tab.running && !tab.queued;
}

/**
 * Turn ✕ on a tab that is running into a two-step: offer, then close.
 *
 * In-app rather than a `window.confirm`, to match how the rest of the widget
 * asks before something irreversible (the database panel's delete plan).  The
 * offer times out so a stray click cannot leave a tab armed indefinitely.
 */
function useCloseConfirm(
  onClose: (e: React.MouseEvent, tab: WorkflowTab) => void,
) {
  const [armed, setArmed] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const disarm = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    setArmed(null);
  }, []);

  useEffect(() => disarm, [disarm]);

  /** What the ✕ click should do for *tab*, given what it is already showing. */
  const handleClick = useCallback(
    (e: React.MouseEvent, tab: WorkflowTab) => {
      e.stopPropagation();
      if (!needsCloseConfirm(tab) || armed === tab.id) {
        disarm();
        onClose(e, tab);
        return;
      }
      if (timer.current) clearTimeout(timer.current);
      setArmed(tab.id);
      timer.current = setTimeout(() => setArmed(null), CLOSE_CONFIRM_MS);
    },
    [armed, disarm, onClose],
  );

  return { armed, handleClick, disarm };
}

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

  const confirm = useCloseConfirm(onClose);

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
      <style>{SPIN_CSS}</style>
      {tabs.map((tab, index) => {
        const active = index === activeTabIndex;
        const arming = confirm.armed === tab.id;
        return (
          <button
            key={tab.id}
            ref={active ? activeRef : undefined}
            onClick={() => {
              confirm.disarm();
              onSwitch(tab);
            }}
            title={tab.running ? `${tab.label} — running` : tab.label}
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
            {tab.running && <RunningMark />}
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
            {arming ? (
              /* The tab is running something that only exists here.  Say what
                 the second click costs rather than quietly throwing it away. */
              <span
                onClick={(e) => confirm.handleClick(e, tab)}
                title={`Stop '${tab.label}' and close the tab`}
                role="button"
                style={{
                  display: "flex",
                  alignItems: "center",
                  marginLeft: "2px",
                  padding: "0 5px",
                  borderRadius: "4px",
                  background: COLOR.errorSurface,
                  border: `1px solid ${COLOR.errorSurfaceBorder}`,
                  color: COLOR.errorText,
                  fontSize: `${FONT.baseUI - 1}px`,
                  cursor: "pointer",
                }}
              >
                Stop &amp; close
              </span>
            ) : (
              <span
                onClick={(e) => confirm.handleClick(e, tab)}
                title={
                  needsCloseConfirm(tab) ? "Close tab (will ask)" : "Close tab"
                }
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
            )}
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
  const confirm = useCloseConfirm(onClose);
  return (
    <>
      <style>{SPIN_CSS}</style>
      {tabs.map((tab, index) => {
        const active = index === activeTabIndex;
        const arming = confirm.armed === tab.id;
        return (
          <div key={tab.id} style={{ display: "flex", alignItems: "center" }}>
            <button
              onClick={() => {
                confirm.disarm();
                onPick(tab);
              }}
              title={tab.running ? `${tab.label} — running` : tab.label}
              aria-current={active ? "true" : undefined}
              style={{
                ...rowStyle(active),
                display: "flex",
                alignItems: "center",
                gap: "5px",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {tab.running && <RunningMark />}
              {tab.label}
            </button>
            <button
              onClick={(e) => confirm.handleClick(e, tab)}
              title={
                arming
                  ? `Stop '${tab.label}' and close the tab`
                  : `Close ${tab.label}`
              }
              style={{
                ...smallButton,
                marginLeft: "4px",
                flexShrink: 0,
                ...(arming
                  ? {
                      background: COLOR.errorSurface,
                      border: `1px solid ${COLOR.errorSurfaceBorder}`,
                      color: COLOR.errorText,
                    }
                  : null),
              }}
            >
              {arming ? "Stop & close" : <Cross2Icon />}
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
