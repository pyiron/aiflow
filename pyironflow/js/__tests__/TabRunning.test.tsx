import React from "react";
import { act, render, screen, fireEvent, within } from "@testing-library/react";

import TabStrip, { TabMenuList } from "../TabStrip";
import { WorkflowTab } from "../types";

/**
 * A tab that is running something, and what closing it costs.
 *
 * Each tab runs its own workflow now: starting one in `calphad`, switching to
 * `relax` and starting a second there is the point.  The tab bar is the only
 * place the first run is still visible once you have switched away from it, so
 * it has to say so — and closing that tab has to behave differently depending
 * on whether the work would survive it.  A run waiting on a cluster queue does
 * (the driver lets go, the job stays submitted); a plain local run does not,
 * so the ✕ asks first.
 */

const tabs: WorkflowTab[] = [
  { id: "t1", label: "calphad", running: true },
  { id: "t2", label: "relax" },
  { id: "t3", label: "scan_temperature", running: true, queued: true },
];

function tabButton(label: string): HTMLElement {
  const el = screen.getByText(label).closest("button");
  if (!el) throw new Error(`no tab button for ${label}`);
  return el as HTMLElement;
}

function closeControl(label: string): HTMLElement {
  const controls = within(tabButton(label)).getAllByRole("button");
  return controls[controls.length - 1];
}

describe("the running marker", () => {
  it("marks only the tabs with a run in flight", () => {
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={1}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    expect(within(tabButton("calphad")).queryByTestId("tab-running")).toBeTruthy();
    expect(within(tabButton("relax")).queryByTestId("tab-running")).toBeNull();
    expect(
      within(tabButton("scan_temperature")).queryByTestId("tab-running"),
    ).toBeTruthy();
  });

  it("says so in the tooltip, where the label is all that is visible", () => {
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={1}
        onSwitch={jest.fn()}
        onClose={jest.fn()}
      />,
    );

    expect(tabButton("calphad").getAttribute("title")).toBe("calphad — running");
    expect(tabButton("relax").getAttribute("title")).toBe("relax");
  });
});

describe("closing a tab", () => {
  it("closes an idle tab on one click", () => {
    const onClose = jest.fn();
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={onClose}
      />,
    );

    fireEvent.click(closeControl("relax"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("closes a queue-backed run on one click — the job outlives the tab", () => {
    const onClose = jest.fn();
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={onClose}
      />,
    );

    fireEvent.click(closeControl("scan_temperature"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("asks before throwing away a local run", () => {
    const onClose = jest.fn();
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={0}
        onSwitch={jest.fn()}
        onClose={onClose}
      />,
    );

    fireEvent.click(closeControl("calphad"));
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByText(/Stop & close/)).toBeTruthy();

    fireEvent.click(screen.getByText(/Stop & close/));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("takes the offer back when the tab is clicked instead", () => {
    const onClose = jest.fn();
    const onSwitch = jest.fn();
    render(
      <TabStrip
        tabs={tabs}
        activeTabIndex={1}
        onSwitch={onSwitch}
        onClose={onClose}
      />,
    );

    fireEvent.click(closeControl("calphad"));
    expect(screen.getByText(/Stop & close/)).toBeTruthy();

    fireEvent.click(tabButton("calphad"));
    expect(onSwitch).toHaveBeenCalled();
    expect(screen.queryByText(/Stop & close/)).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("times the offer out rather than leaving a tab armed", () => {
    jest.useFakeTimers();
    try {
      const onClose = jest.fn();
      render(
        <TabStrip
          tabs={tabs}
          activeTabIndex={0}
          onSwitch={jest.fn()}
          onClose={onClose}
        />,
      );

      fireEvent.click(closeControl("calphad"));
      expect(screen.getByText(/Stop & close/)).toBeTruthy();

      act(() => jest.advanceTimersByTime(6000));
      expect(screen.queryByText(/Stop & close/)).toBeNull();
      expect(onClose).not.toHaveBeenCalled();
    } finally {
      jest.useRealTimers();
    }
  });
});

describe("the tab list", () => {
  const rowStyle = () => ({});

  it("carries the same marker and the same two-step close", () => {
    const onClose = jest.fn();
    render(
      <TabMenuList
        tabs={tabs}
        activeTabIndex={0}
        rowStyle={rowStyle}
        onPick={jest.fn()}
        onClose={onClose}
        onAddTab={jest.fn()}
        onDismiss={jest.fn()}
      />,
    );

    expect(screen.getAllByTestId("tab-running")).toHaveLength(2);

    fireEvent.click(screen.getByTitle("Close calphad"));
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Stop & close"));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
