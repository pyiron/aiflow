import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import TabStrip, { TabMenuList } from "../TabStrip";
import { WorkflowTab } from "../types";

/**
 * Reaching a workflow tab once there are more of them than fit.
 *
 * The tabs used to sit directly in the tab bar: one fixed-height flex row with
 * `overflow: hidden` and every child at `flexShrink: 0`.  Tabs past the right
 * edge were clipped with no scrollbar and no overflow affordance, so adding a
 * tab quietly made the ones to its right unclickable — and with enough tabs,
 * the newly added one too.
 */

const tabs: WorkflowTab[] = [
  { id: "t1", label: "calphad" },
  { id: "t2", label: "relax" },
  { id: "t3", label: "scan_temperature" },
  { id: "t4", label: "bulk_modulus" },
  { id: "t5", label: "elastic_constants" },
];

function tabButton(label: string): HTMLElement {
  const el = screen.getByText(label).closest("button");
  if (!el) throw new Error(`no tab button for ${label}`);
  return el as HTMLElement;
}

describe("the tab strip", () => {
  it("keeps every tab in the DOM however many there are", () => {
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    for (const tab of tabs) expect(screen.getByText(tab.label)).toBeTruthy();
  });

  it("scrolls instead of clipping", () => {
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    const strip = screen.getByTestId("tab-strip");
    expect(strip.style.overflowX).toBe("auto");
    // Without minWidth:0 a flex child refuses to shrink below its content
    // width, and the strip pushes the + button off the bar instead of
    // scrolling — which is the bug, just moved one element along.
    expect(strip.style.minWidth).toBe("0");
  });

  it("brings the active tab into view when the selection changes", () => {
    const scrollIntoView = jest.fn();
    (Element.prototype as any).scrollIntoView = scrollIntoView;

    const { rerender } = render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );
    scrollIntoView.mockClear();

    rerender(
      <TabStrip
        tabs={tabs}
        activeTabIndex={4}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    // This is what makes "click +" land somewhere visible.
    expect(scrollIntoView).toHaveBeenCalled();
  });

  it("ellipsises a long label but keeps it in the tooltip", () => {
    const long = [{ id: "t1", label: "a_very_long_workflow_name_indeed" }];
    render(
      <TabStrip
        tabs={long}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    const label = screen.getByText(long[0].label);
    expect(label.style.textOverflow).toBe("ellipsis");
    expect(label.style.maxWidth).toBe("160px");
    expect(tabButton(long[0].label).getAttribute("title")).toBe(long[0].label);
  });

  it("switches on a click and closes on the ✕", () => {
    const onSwitch = jest.fn();
    const onClose = jest.fn();
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={onSwitch}
        onClose={onClose}
      />,
    );

    fireEvent.click(tabButton("relax"));
    expect(onSwitch).toHaveBeenCalledWith(tabs[1]);

    fireEvent.click(screen.getAllByTitle("Close tab")[2]);
    expect(onClose.mock.calls[0][1]).toEqual(tabs[2]);
  });
});

describe("the tab list", () => {
  const rowStyle = (active: boolean) => ({ fontWeight: active ? 600 : 400 });

  function renderMenu(activeTabIndex = 0) {
    const onPick = jest.fn();
    const onClose = jest.fn();
    const onAddTab = jest.fn();
    render(
      <TabMenuList
        tabs={tabs}
        activeTabIndex={activeTabIndex}
        rowStyle={rowStyle}
        onPick={onPick}
        onClose={onClose}
        onAddTab={onAddTab}
        onDismiss={jest.fn()}
      />,
    );
    return { onPick, onClose, onAddTab };
  }

  it("lists every tab, including the clipped ones", () => {
    renderMenu();
    for (const tab of tabs) expect(screen.getByText(tab.label)).toBeTruthy();
  });

  it("marks the active tab", () => {
    renderMenu(2);
    expect(
      tabButton("scan_temperature").getAttribute("aria-current"),
    ).toBe("true");
    expect(tabButton("calphad").getAttribute("aria-current")).toBeNull();
  });

  it("picks a tab that the strip is clipping", () => {
    const { onPick } = renderMenu();

    fireEvent.click(tabButton("elastic_constants"));

    expect(onPick).toHaveBeenCalledWith(tabs[4]);
  });

  it("closes a tab from the list without switching to it first", () => {
    const { onPick, onClose } = renderMenu();

    fireEvent.click(screen.getByTitle("Close relax"));

    expect(onClose.mock.calls[0][1]).toEqual(tabs[1]);
    expect(onPick).not.toHaveBeenCalled();
  });

  it("offers a new tab from the same menu", () => {
    const { onAddTab } = renderMenu();
    fireEvent.click(screen.getByText("+ New tab"));
    expect(onAddTab).toHaveBeenCalled();
  });
});
