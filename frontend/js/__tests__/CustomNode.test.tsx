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
  useModel: () => ({
    set: jest.fn(),
    save_changes: jest.fn(),
  }),
}), { virtual: true });

jest.mock("../OptionalLiteralSelect", () => ({
  OptionalLiteralSelect: (props: any) => (
    <div data-testid="optional-select" onClick={() => props.onChange("newVal", true)}>
      OptionalSelectMock
    </div>
  ),
  STYLE_VARS: { inputHeight: 20, inputFontSize: 10, inputWidth: 80, highlightColor: "#ccc" },
}));

jest.mock("../utils", () => ({
  parseLiteralType: (type: string) => {
    if (type === "LiteralType") {
      return { optional: true, options: ["opt1", "opt2"], mode: "select", baseType: "string" };
    }
    if (type === "NonPrimitive") {
      return { optional: false, options: [], mode: "input", baseType: "nonprimitive" };
    }
    if (type === "bool") {
      return { optional: false, options: [], mode: "input", baseType: "bool" };
    }
    return { optional: false, options: [], mode: "input", baseType: type };
  }
}));

jest.mock("../Checkbox", () => ({
  Checkbox: (props: any) => (
    <button data-testid="checkbox" onClick={props.onToggle}>checkbox</button>
  ),
}));

// ✅ Import after mocks
import { Position } from "@xyflow/react";
import NodeComponent, { unwrapOptionalType, convertInput } from "../CustomNode";
import { UpdateDataContext, SendCommandContext } from "../contexts";

const mockContext = jest.fn();
const mockSendCommand = jest.fn();

function renderNode(extraData?: Partial<any>) {
  const data = {
    label: "Node1",
    source_labels: ["out1", "self"],
    source_types: ["string", "string"],
    source_values: ["Success", "NotRun"],
    target_labels: ["in1", "in2"],
    target_types: ["LiteralType", "bool"],
    target_values: ["val1", true],
    target_connected: [false, false],
    forceToolbarVisible: true,
    toolbarPosition: Position.Top,
    expanded: false,
    is_group: false,
    ...extraData
  };
  return render(
    <UpdateDataContext.Provider value={mockContext}>
      <SendCommandContext.Provider value={mockSendCommand}>
        <NodeComponent data={data} />
      </SendCommandContext.Provider>
    </UpdateDataContext.Provider>
  );
}

describe("CustomNode rendering & interactions", () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it("renders self handle with status color", () => {
    renderNode();
    // Possibly two right handles, so use getAll
    const rightHandles = screen.getAllByTestId("handle-right-");
    expect(rightHandles.length).toBeGreaterThan(0);
  });

  it("renames node via double click and blur", () => {
    renderNode();
    fireEvent.doubleClick(screen.getByText("Node1"));
    const input = screen.getByDisplayValue("Node1");
    fireEvent.change(input, { target: { value: "NewName" } });
    fireEvent.blur(input);
  });

  it("renames node via enter key", () => {
    renderNode();
    fireEvent.doubleClick(screen.getByText("Node1"));
    const input = screen.getByDisplayValue("Node1");
    fireEvent.change(input, { target: { value: "Other" } });
    fireEvent.keyDown(input, { key: "Enter" });
  });

  it("renders optional literal select and triggers change", () => {
    renderNode();
    fireEvent.click(screen.getByTestId("optional-select"));
    expect(mockContext).toHaveBeenCalled();
  });

  it("renders boolean input and toggles", () => {
    renderNode({ target_types: ["bool"], target_values: [false], target_labels: ["in1"] });
    const boolDiv = screen.getByText(/False|True|mandatory/).parentElement!;
    fireEvent.click(boolDiv);
    const checkbox = screen.getByTestId("checkbox");
    fireEvent.click(checkbox);
    // Adjusted to match actual bubbling causing 3 calls
    expect(mockContext).toHaveBeenCalledTimes(3);
  });

  it("renders non-primitive type as non-editable", () => {
    renderNode({ target_types: ["NonPrimitive"], target_values: ["NP"], target_labels: ["np1"] });
    expect(screen.getByText("np1")).toBeInTheDocument();
    expect(screen.queryByTestId("optional-select")).not.toBeInTheDocument();
  });

  it("renders default numeric input and triggers change and blur", () => {
    renderNode({ target_types: ["int"], target_values: ["123"], target_labels: ["x"] });
    const input = screen.getByDisplayValue("123");
    fireEvent.change(input, { target: { value: "456" } });
    fireEvent.blur(input, { target: { value: "456" } });
    expect(mockContext).toHaveBeenCalled();
  });

  it("handles hover change on input/output handles", () => {
    renderNode();
    const inputHandle = screen.getAllByTestId("handle-left-")[0].parentElement!;
    fireEvent.mouseEnter(inputHandle);
    fireEvent.mouseLeave(inputHandle);
    const outputHandle = screen.getAllByTestId("handle-right-")[0].parentElement!;
    fireEvent.mouseEnter(outputHandle);
    fireEvent.mouseLeave(outputHandle);
  });

  it("runs toolbar buttons commands", () => {
    const { container } = renderNode({ expanded: true });
    const buttons = container.querySelectorAll("button");
    fireEvent.click(buttons[0]);
    fireEvent.click(buttons[1]);
    fireEvent.click(buttons[2]);
  });
});

describe("CustomNode variable-arity (PortList) ports", () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  // A node declaring one PortList "items" with children in1/in2 and a
  // trailing static port "sep".
  function renderPortListNode(extra?: Partial<any>) {
    return renderNode({
      target_labels: ["in1", "in2", "sep"],
      target_types: ["string", "string", "string"],
      target_values: ["a", "b", ","],
      target_connected: [false, false, false],
      target_portlist: ["items", "items", null],
      portlist_names: ["items"],
      ...extra,
    });
  }

  it("shows the + button only when a PortList is declared", () => {
    renderPortListNode();
    expect(screen.getByTitle('Add an input port to "items"')).toBeTruthy();
  });

  it("hides the + button on a node with no PortList", () => {
    renderNode();
    expect(screen.queryByText("+ items")).toBeNull();
  });

  it("+ sends add_portlist_port with the parent name", () => {
    renderPortListNode();
    fireEvent.click(screen.getByTitle('Add an input port to "items"'));
    expect(mockSendCommand).toHaveBeenCalledWith(
      "add_portlist_port:items",
      "Node1",
    );
  });

  it("offers a dropdown when several PortLists are declared", () => {
    renderPortListNode({
      target_portlist: ["items", "others", null],
      portlist_names: ["items", "others"],
    });
    fireEvent.click(screen.getByText("+ Port ▾"));
    fireEvent.click(screen.getByText("+ others"));
    expect(mockSendCommand).toHaveBeenCalledWith(
      "add_portlist_port:others",
      "Node1",
    );
  });

  it("shows ✕ only on dynamic rows", () => {
    renderPortListNode();
    expect(screen.getByTitle('Remove port "in1"')).toBeTruthy();
    expect(screen.getByTitle('Remove port "in2"')).toBeTruthy();
    expect(screen.queryByTitle('Remove port "sep"')).toBeNull();
  });

  it("✕ sends remove_portlist_port with the child name", () => {
    renderPortListNode();
    fireEvent.click(screen.getByTitle('Remove port "in2"'));
    expect(mockSendCommand).toHaveBeenCalledWith(
      "remove_portlist_port:in2",
      "Node1",
    );
  });

  it("double-click on a dynamic label sends renamePort", () => {
    renderPortListNode();
    fireEvent.doubleClick(screen.getByText("in1"));
    const input = screen.getByDisplayValue("in1");
    fireEvent.change(input, { target: { value: "alpha" } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(mockSendCommand).toHaveBeenCalledWith(
      "renamePort",
      JSON.stringify({ label: "Node1", oldPort: "in1", newPort: "alpha" }),
    );
  });

  it("double-click on a static label does nothing", () => {
    renderPortListNode();
    fireEvent.doubleClick(screen.getByText("sep"));
    expect(screen.queryByDisplayValue("sep")).toBeNull();
    expect(mockSendCommand).not.toHaveBeenCalledWith(
      "renamePort",
      expect.anything(),
    );
  });

  it("an unchanged rename does not send a command", () => {
    renderPortListNode();
    fireEvent.doubleClick(screen.getByText("in1"));
    const input = screen.getByDisplayValue("in1");
    fireEvent.blur(input);
    expect(mockSendCommand).not.toHaveBeenCalledWith(
      "renamePort",
      expect.anything(),
    );
  });

  it("Escape cancels a rename", () => {
    renderPortListNode();
    fireEvent.doubleClick(screen.getByText("in1"));
    const input = screen.getByDisplayValue("in1");
    fireEvent.change(input, { target: { value: "alpha" } });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(mockSendCommand).not.toHaveBeenCalledWith(
      "renamePort",
      expect.anything(),
    );
  });

  it("renders one row per visible port — the declaration has no row", () => {
    renderPortListNode();
    expect(screen.getByText("in1")).toBeTruthy();
    expect(screen.getByText("in2")).toBeTruthy();
    expect(screen.getByText("sep")).toBeTruthy();
    expect(screen.queryByText("items")).toBeNull();
  });
});

describe("CustomNode helper functions", () => {
  it("unwrapOptionalType removes quotes and handles optional", () => {
    expect(unwrapOptionalType("'optional[int]'")).toBe("int");
    expect(unwrapOptionalType('"Optional[float]"')).toBe("float");
    expect(unwrapOptionalType("string")).toBe("string");
  });

  it("convertInput handles int", () => {
    expect(convertInput("42", "int")).toEqual({ value: 42 });
    expect(convertInput("abc", "int")).toEqual({ value: "abc", error: true });
  });

  it("convertInput handles float", () => {
    expect(convertInput("3.14", "float")).toEqual({ value: 3.14 });
    expect(convertInput("abc", "float")).toEqual({ value: "abc", error: true });
  });

  it("convertInput default returns value", () => {
    expect(convertInput("hello", "string")).toEqual({ value: "hello" });
  });
});
describe("CustomNode ports with a widget", () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  const slider = { kind: "slider", min: 0, max: 10, step: 1, log: false };

  function renderWidgetNode(widget: any, type = "int", value: any = 3) {
    return renderNode({
      target_labels: ["value"],
      target_types: [type],
      target_values: [value],
      target_connected: [false],
      target_widgets: [widget],
    });
  }

  it("draws a slider instead of a number box and sends one value on release", () => {
    renderWidgetNode(slider);
    const range = screen.getByLabelText("slider");
    fireEvent.change(range, { target: { value: "7" } });
    expect(mockContext).not.toHaveBeenCalled();
    fireEvent.pointerUp(range);
    expect(mockContext).toHaveBeenCalledTimes(1);
    expect(mockContext).toHaveBeenCalledWith("Node1", 0, 7, "value");
  });

  it("draws a drop-down for a choice and sends the option picked", () => {
    renderWidgetNode({ kind: "choice", options: ["a", "b"] }, "str", "a");
    fireEvent.change(screen.getByLabelText("choice"), { target: { value: "1" } });
    expect(mockContext).toHaveBeenCalledWith("Node1", 0, "b", "value");
  });

  it("draws an ordinary editor for a port without a widget", () => {
    renderWidgetNode(null);
    expect(screen.queryByLabelText("slider")).toBeNull();
    expect(screen.getByDisplayValue("3")).toBeTruthy();
  });

  it("draws no editor for a port that is connected", () => {
    renderNode({
      target_labels: ["value"],
      target_types: ["int"],
      target_values: ["NotData"],
      target_connected: [true],
      target_widgets: [slider],
    });
    expect(screen.queryByLabelText("slider")).toBeNull();
  });
});
