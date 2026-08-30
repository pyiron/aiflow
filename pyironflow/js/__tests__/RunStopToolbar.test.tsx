/**
 * The node toolbar's Run/Stop swap.
 *
 * While a run is in flight, only the node whose Run button started it offers
 * Stop; every other Run is disabled, matching the backend, which refuses graph
 * edits and a second run for the duration.
 */
import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

jest.mock("@xyflow/react", () => ({
  Handle: (props: any) => (
    <div data-testid={`handle-${props.position}-${props.index ?? ""}`} {...props} />
  ),
  NodeToolbar: ({ children }: any) => <div data-testid="toolbar">{children}</div>,
  Position: { Left: "left", Right: "right" },
  useUpdateNodeInternals: () => jest.fn(),
}));

jest.mock("@anywidget/react", () => ({
  useModel: () => ({ set: jest.fn(), save_changes: jest.fn() }),
}), { virtual: true });

import NodeComponent from "../CustomNode";
import {
  UpdateDataContext,
  SendCommandContext,
  RunStateContext,
} from "../contexts";
import type { RunState } from "../contexts";

const mockSendCommand = jest.fn();

function renderNode(label: string, runState: RunState, extraData?: any) {
  const data = {
    label,
    source_labels: ["out1", "self"],
    source_types: ["float", "str"],
    source_values: ["1.0", "NotRun"],
    target_labels: ["in1"],
    target_types: ["float"],
    target_values: ["1.0"],
    target_connected: [false],
    forceToolbarVisible: true,
    toolbarPosition: "top",
    expanded: false,
    is_group: false,
    ...extraData,
  };
  return render(
    <UpdateDataContext.Provider value={jest.fn()}>
      <SendCommandContext.Provider value={mockSendCommand}>
        <RunStateContext.Provider value={runState}>
          <NodeComponent data={data} />
        </RunStateContext.Provider>
      </SendCommandContext.Provider>
    </UpdateDataContext.Provider>,
  );
}

const IDLE: RunState = {
  running: false,
  node: null,
  executing: null,
  stopping: false,
};
// Run was pressed on "C"; "A" is the node upstream that is executing.
const RUNNING_A: RunState = {
  running: true,
  node: "C",
  executing: "A",
  stopping: false,
};
const STOPPING_A: RunState = { ...RUNNING_A, stopping: true };
// The window before the first status arrives: nothing is executing yet.
const STARTING_C: RunState = {
  running: true,
  node: "C",
  executing: null,
  stopping: false,
};

describe("node toolbar Run/Stop", () => {
  beforeEach(() => jest.clearAllMocks());

  it("shows an enabled Run when nothing is running", () => {
    renderNode("A", IDLE);

    const run = screen.getByText("Run") as HTMLButtonElement;
    expect(run.disabled).toBe(false);
    expect(screen.queryByText("Stop")).toBeNull();

    fireEvent.click(run);
    expect(mockSendCommand).toHaveBeenCalledWith("run", "A");
  });

  it("shows Stop on the node that was run", () => {
    renderNode("A", RUNNING_A);

    expect(screen.queryByText("Run")).toBeNull();
    fireEvent.click(screen.getByText("Stop"));
    expect(mockSendCommand).toHaveBeenCalledWith("stop", "A");
  });

  it("says Stopping… once the request has landed", () => {
    // The acknowledgement: nothing has actually stopped yet — the node
    // executing has to finish first — but the press is visibly registered.
    renderNode("A", STOPPING_A);

    const stop = screen.getByText("Stopping\u2026") as HTMLButtonElement;
    expect(stop.disabled).toBe(true);
    fireEvent.click(stop);
    expect(mockSendCommand).not.toHaveBeenCalled();
  });

  it("still greys out the other nodes while stopping", () => {
    renderNode("B", STOPPING_A);
    expect((screen.getByText("Run") as HTMLButtonElement).disabled).toBe(true);
  });

  it("puts Stop on the executing node, not the one Run was pressed on", () => {
    // Pressing Run on the far end of a chain runs everything upstream; the end
    // node may sit idle for the whole run, so the button belongs upstream.
    renderNode("C", RUNNING_A);
    expect(screen.queryByText("Stop")).toBeNull();
    expect((screen.getByText("Run") as HTMLButtonElement).disabled).toBe(true);
  });

  it("falls back to the node Run was pressed on before anything executes", () => {
    renderNode("C", STARTING_C);
    expect(screen.getByText("Stop")).toBeTruthy();
  });

  it("greys out Run on every other node", () => {
    renderNode("B", RUNNING_A);

    const run = screen.getByText("Run") as HTMLButtonElement;
    expect(run.disabled).toBe(true);
    expect(screen.queryByText("Stop")).toBeNull();

    fireEvent.click(run);
    expect(mockSendCommand).not.toHaveBeenCalled();
  });

  it("keeps Source available during a run", () => {
    // Reading is never blocked — that is the point of running off the IOLoop.
    renderNode("B", RUNNING_A);

    const source = screen.getByText("Source") as HTMLButtonElement;
    expect(source.disabled).toBe(false);
    fireEvent.click(source);
    expect(mockSendCommand).toHaveBeenCalledWith("source", "B");
  });

  it("disables the group buttons during a run", () => {
    renderNode("B", RUNNING_A, { is_group: true });

    expect((screen.getByText("Expand") as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByText("Ungroup") as HTMLButtonElement).disabled).toBe(true);
  });

  it("leaves the group buttons alone when idle", () => {
    renderNode("B", IDLE, { is_group: true });

    expect((screen.getByText("Expand") as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByText("Ungroup") as HTMLButtonElement).disabled).toBe(false);
  });
});
