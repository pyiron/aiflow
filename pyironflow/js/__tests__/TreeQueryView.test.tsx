import React from "react";
import { render, screen, fireEvent, act } from "@testing-library/react";

import TreeView from "../TreeView";
import { SendCommandContext } from "../contexts";
import { TreeNode } from "../types";

/**
 * What the sidebar does while a query is typed.
 *
 * Matching moved into Python: `tree_data` arrives already pruned in filter
 * mode, or as the results list alone in search mode.  Two things follow that
 * the frontend still owns — it must send the mode with the query, and it must
 * honour the backend's `expanded` marks, which it deliberately ignores during
 * ordinary browsing (a one-way flag would stop the user collapsing a module
 * they had opened).
 */

const results: TreeNode[] = [
  {
    name: "🔍 Sim-Atlas Results",
    path: "remote::results",
    type: "directory",
    nodeType: "remote",
    expanded: true,
    children: [
      {
        name: "Multiply",
        path: "remote::a1",
        type: "function",
        nodeType: "remote",
        importPath: "pkg.ops.Multiply",
      },
    ],
  },
];

const browsing: TreeNode[] = [
  {
    name: "Nodes",
    path: "/nodes",
    type: "directory",
    section: "nodes",
    expanded: true,
    children: [
      {
        name: "ops.py",
        path: "/nodes/ops.py",
        type: "file",
        extension: ".py",
        expanded: true,
        functions: [
          {
            name: "Multiply",
            path: "/nodes/ops.py",
            type: "function",
            nodeType: "function",
            importPath: "pkg.ops.Multiply",
          },
        ],
      },
    ],
  },
];

function renderTree(treeData: TreeNode[], sendCommand = jest.fn()) {
  const utils = render(
    <SendCommandContext.Provider value={sendCommand}>
      <TreeView treeData={treeData} />
    </SendCommandContext.Provider>,
  );
  return { ...utils, sendCommand };
}

function type(value: string) {
  fireEvent.change(screen.getByPlaceholderText("Search nodes..."), {
    target: { value },
  });
}

describe("the query is sent to Python with its mode", () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  it("defaults to filter mode", () => {
    const { sendCommand } = renderTree(browsing);
    type("multiply");
    act(() => { jest.advanceTimersByTime(500); });

    const [command, payload] = sendCommand.mock.calls[sendCommand.mock.calls.length - 1];
    expect(command).toBe("search_catalog");
    expect(JSON.parse(payload)).toMatchObject({
      query: "multiply",
      mode: "filter",
    });
  });

  it("switches to search mode when the toggle is pressed", () => {
    const { sendCommand } = renderTree(browsing);
    type("multiply");
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    act(() => { jest.advanceTimersByTime(500); });

    const [, payload] = sendCommand.mock.calls[sendCommand.mock.calls.length - 1];
    expect(JSON.parse(payload)).toMatchObject({ mode: "search" });
  });

  it("sends an empty query too, which is what restores the tree", () => {
    const { sendCommand } = renderTree(browsing);
    type("multiply");
    act(() => { jest.advanceTimersByTime(500); });
    type("");
    act(() => { jest.advanceTimersByTime(500); });

    const [, payload] = sendCommand.mock.calls[sendCommand.mock.calls.length - 1];
    expect(JSON.parse(payload).query).toBe("");
  });
});

describe("expansion while a query is active", () => {
  it("opens what the backend marked, so results are not hidden behind a click", () => {
    const { rerender } = renderTree(browsing);
    type("multiply");

    rerender(
      <SendCommandContext.Provider value={jest.fn()}>
        <TreeView treeData={results} />
      </SendCommandContext.Provider>,
    );

    // The hit itself is on screen, not just its collapsed heading.
    expect(screen.getByText("Multiply")).toBeInTheDocument();
  });

  it("leaves ordinary browsing alone", () => {
    // No query typed: the backend's `expanded` must not drive the view, or a
    // single module expand would collapse everything else.
    renderTree(browsing);
    expect(screen.queryByText("Multiply")).not.toBeInTheDocument();
  });
});
