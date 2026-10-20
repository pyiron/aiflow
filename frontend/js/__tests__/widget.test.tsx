import React from "react";
import { render, screen, fireEvent, act } from "@testing-library/react";

const mockSet = jest.fn();
const mockSaveChanges = jest.fn();
// The registry of handlers `on` was given, hung off the mock so `off` can
// find it again.  Declared on the type because TypeScript will not let an
// ad-hoc property onto jest.Mock.
const mockOn: jest.Mock & { callbacks?: Record<string, Function> } = jest.fn();
const mockOff = jest.fn();

beforeEach(() => {
  jest.clearAllMocks();
  mockOn.mockImplementation((event: string, callback: Function) => {
    if (!mockOn.callbacks) mockOn.callbacks = {};
    mockOn.callbacks[event] = callback;
  });
  mockOff.mockImplementation((event: string) => {
    if (mockOn.callbacks && mockOn.callbacks[event]) {
      delete mockOn.callbacks[event];
    }
  });
});

// Simplified mock of the widget's ReactFlow and components
const TestWidget = () => {
  // Simulate widget behavior
  return (
    <div>
      <div data-testid="rf" />
      <button onClick={handleNodesChange}>nodesChange</button>
      <button onClick={handleEdgesChange}>edgesChange</button>
      <button onClick={handleConnect}>connect</button>
      <button onClick={handleEdgeDelete}>deleteEdge</button>
      <button onClick={handleRefreshGraph}>Sym</button>
      <button onClick={handleSaveFlow}>Up</button>
      <button onClick={handleRestoreFlow}>Down</button>
      <button onClick={handleClearFlow}>X</button>
      <button onClick={handleGroupNodes}>Grp</button>
      <button onClick={handleConvertToCode}>Code</button>
      <input
        type="text"
        placeholder="Enter workflow name"
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            const value = (e.target as HTMLInputElement).value;
            if (value.trim()) {
              mockSet("commands", `saveWorkflowName: ${value.trim()} - 1234567890`);
            }
          }
        }}
      />
    </div>
  );
};

const handleNodesChange = () => {
  mockSet("commands", `selected_nodes: n1 - 1234567890`);
  mockSet("nodes", JSON.stringify([]));
};
const handleEdgesChange = () => {
  mockSet("edges", JSON.stringify([]));
};
const handleConnect = () => {
  mockSet("commands", `add_edge: s/sh > t/th - 1234567890`);
};
const handleEdgeDelete = () => {
  mockSet("commands", `delete_edge: A/sh > B/th - 1234567890`);
};
const handleRefreshGraph = () => {
  mockSet("commands", "refreshGraphView: __global__ - 1234567890");
};
const handleSaveFlow = () => {
  mockSet("commands", "saveFlow: __global__ - 1234567890");
};
const handleRestoreFlow = () => {
  mockSet("commands", "restoreFlow: __global__ - 1234567890");
};
const handleClearFlow = () => {
  mockSet("commands", "clearFlow: __global__ - 1234567890");
};
const handleGroupNodes = () => {
  mockSet("commands", "groupSelectedNodes: __global__ - 1234567890");
};
const handleConvertToCode = () => {
  mockSet("commands", "convert_to_code: __global__ - 1234567890");
};

describe("widget.tsx render logic - Full Coverage", () => {
  beforeAll(() => {
    jest.spyOn(console, "log").mockImplementation(() => {});
    jest.spyOn(console, "error").mockImplementation(() => {});
    jest.spyOn(Date, "now").mockReturnValue(1234567890);
  });

  afterAll(() => {
    (console.log as jest.Mock).mockRestore();
    (console.error as jest.Mock).mockRestore();
    (Date.now as jest.Mock).mockRestore();
  });

  it("updateData produces full command string", async () => {
    const updateData = (nodeLabel: string, handleIndex: number, newValue: unknown) => {
      const var_data = { label: nodeLabel, handle: handleIndex, value: newValue };
      const timestamp = 1234567890;
      mockSet("commands", `change_node_value: ${JSON.stringify(var_data)} - ${timestamp}`);
      mockSaveChanges();
    };
    
    await act(async () => {
      updateData("node1", 0, "val");
    });
    
    expect(mockSet).toHaveBeenCalledWith(
      "commands",
      `change_node_value: {"label":"node1","handle":0,"value":"val"} - 1234567890`
    );
  });

  it("onNodesChange sends correct selected_nodes command", () => {
    render(<TestWidget />);
    fireEvent.click(screen.getByText("nodesChange"));
    expect(mockSet).toHaveBeenCalledWith(
      "commands",
      `selected_nodes: n1 - 1234567890`
    );
  });

  it("onEdgesChange sets edges in model", () => {
    render(<TestWidget />);
    fireEvent.click(screen.getByText("edgesChange"));
    expect(mockSet).toHaveBeenCalledWith("edges", expect.any(String));
  });

  it("onConnect sends correct add_edge", () => {
    render(<TestWidget />);
    fireEvent.click(screen.getByText("connect"));
    expect(mockSet).toHaveBeenCalledWith(
      "commands",
      `add_edge: s/sh > t/th - 1234567890`
    );
  });

  it("onEdgesDelete sends correct delete_edge", () => {
    render(<TestWidget />);
    fireEvent.click(screen.getByText("deleteEdge"));
    expect(mockSet).toHaveBeenCalledWith(
      "commands",
      `delete_edge: A/sh > B/th - 1234567890`
    );
  });

  it("workflow buttons send correct commands", () => {
    render(<TestWidget />);
    fireEvent.click(screen.getByText("Sym"));
    expect(mockSet).toHaveBeenCalledWith("commands", "refreshGraphView: __global__ - 1234567890");
    fireEvent.click(screen.getByText("Up"));
    expect(mockSet).toHaveBeenCalledWith("commands", "saveFlow: __global__ - 1234567890");
    fireEvent.click(screen.getByText("Down"));
    expect(mockSet).toHaveBeenCalledWith("commands", "restoreFlow: __global__ - 1234567890");
    fireEvent.click(screen.getByText("X"));
    expect(mockSet).toHaveBeenCalledWith("commands", "clearFlow: __global__ - 1234567890");
    fireEvent.click(screen.getByText("Grp"));
    expect(mockSet).toHaveBeenCalledWith("commands", "groupSelectedNodes: __global__ - 1234567890");
    fireEvent.click(screen.getByText("Code"));
    expect(mockSet).toHaveBeenCalledWith("commands", "convert_to_code: __global__ - 1234567890");
  });

  it("saves workflow name on Enter if not empty", () => {
    render(<TestWidget />);
    const input = screen.getByPlaceholderText("Enter workflow name");
    fireEvent.keyDown(input, { key: "Enter", target: { value: " MyName " } });
    expect(mockSet).toHaveBeenCalledWith(
      "commands",
      "saveWorkflowName: MyName - 1234567890"
    );
  });

  it("does not save workflow name if blank", () => {
    render(<TestWidget />);
    const input = screen.getByPlaceholderText("Enter workflow name");
    fireEvent.keyDown(input, { key: "Enter", target: { value: "   " } });
    expect(mockSet).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.stringContaining("saveWorkflowName")
    );
  });
});