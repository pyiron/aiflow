/**
 * The "Run isolated" toggle.
 *
 * Making one node stoppable used to cost three actions — drop a `ForkExecutor`
 * node, add the `executor` reserved port, draw an edge.  This checkbox replaces
 * all three, so the two things it has to get right are that it *reflects* the
 * backend flag (a node shipped `isolate=True` by its library must come up
 * ticked, or a user would tick it a second time and turn it off) and that it
 * sends its own command rather than borrowing a reserved port's.
 *
 * The header marker is the other half: the toggle lives inside a dropdown, so
 * without a mark on the node itself there is no way to tell at a glance which
 * nodes a Stop will actually reach.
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
import { UpdateDataContext, SendCommandContext } from "../contexts";

const CHECKBOX_LABEL = "Run isolated (stoppable)";
const MARKER_TITLE =
  "Run isolated: this node runs in a separate process, so Stop can cancel it";

const mockSendCommand = jest.fn();

function renderNode(extraData?: any) {
  const data = {
    label: "A",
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
        <NodeComponent data={data} />
      </SendCommandContext.Provider>
    </UpdateDataContext.Provider>,
  );
}

/** The toggle lives behind the toolbar's `Ports ▾` dropdown. */
function openPortsMenu() {
  fireEvent.click(screen.getByText("Ports ▾"));
}

describe("the Run isolated checkbox", () => {
  beforeEach(() => jest.clearAllMocks());

  it("comes up ticked for a node the backend already isolates", () => {
    // `@as_function_node(isolate=True)` on a slow library node such as
    // RunASEMD: the user never ticked it, so only `data.isolate` can say so.
    renderNode({ isolate: true });
    openPortsMenu();

    expect(
      (screen.getByLabelText(CHECKBOX_LABEL) as HTMLInputElement).checked,
    ).toBe(true);
  });

  it("comes up unticked for an ordinary node", () => {
    renderNode();
    openPortsMenu();

    expect(
      (screen.getByLabelText(CHECKBOX_LABEL) as HTMLInputElement).checked,
    ).toBe(false);
  });

  it("asks the backend to flip the flag", () => {
    // The checkbox is not local state: Python owns the flag, writes it into the
    // generated workflow code, and sends the new value back.
    renderNode();
    openPortsMenu();
    fireEvent.click(screen.getByLabelText(CHECKBOX_LABEL));

    expect(mockSendCommand).toHaveBeenCalledWith("toggle_isolate", "A");
  });

  it("does not disturb the reserved ports it shares a menu with", () => {
    renderNode();
    openPortsMenu();
    fireEvent.click(screen.getByLabelText("executor"));

    expect(mockSendCommand).toHaveBeenCalledWith(
      "toggle_reserved_port:executor",
      "A",
    );
    expect(mockSendCommand).not.toHaveBeenCalledWith("toggle_isolate", "A");
  });

  it("says what it does, since forking has a cost the user should know about", () => {
    renderNode();
    openPortsMenu();

    const tooltip = screen
      .getByLabelText(CHECKBOX_LABEL)
      .closest("label")!
      .getAttribute("title")!;
    expect(tooltip).toContain("separate process");
    expect(tooltip).toContain("picklable");
  });
});

describe("the header marker", () => {
  beforeEach(() => jest.clearAllMocks());

  it("marks an isolated node, so Stop's reach is visible without opening a menu", () => {
    renderNode({ isolate: true });
    expect(screen.getByTitle(MARKER_TITLE)).toBeInTheDocument();
  });

  it("leaves an ordinary node unmarked", () => {
    renderNode();
    expect(screen.queryByTitle(MARKER_TITLE)).toBeNull();
  });
});
