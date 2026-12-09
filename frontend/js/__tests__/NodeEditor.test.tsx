import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

/**
 * The node editor saves only what Python says is writable.
 *
 * Python opens a module with `read_only` set unless it belongs to the
 * custom_nodes package (see `_cmd_edit_module_file`): an installed library's
 * source can be read, not saved.  The editor must then offer no save at all,
 * and the code must not be editable either — an edit that cannot be kept
 * only invites losing it.
 */

jest.mock("marked", () => ({ marked: (s: string) => s }));
// Monaco does not run in jsdom; stand in a textarea that shows its options.
jest.mock("monaco-editor", () => ({}), { virtual: true });
jest.mock("@monaco-editor/react", () => ({
  __esModule: true,
  loader: { config: () => {} },
  default: (props: { value?: string; options?: { readOnly?: boolean } }) => (
    <textarea
      data-testid="node-editor"
      readOnly={!!props.options?.readOnly}
      value={props.value ?? ""}
      onChange={() => {}}
    />
  ),
}));

import FlowPanel, { FlowPanelProps } from "../FlowPanel";
import { SendCommandContext } from "../contexts";

function nodeEditorMime(readOnly: boolean): string {
  return JSON.stringify([
    {
      mime_type: "text/plain",
      data: "@as_function_node\ndef Scale(x):\n    return x\n",
      metadata: {
        editor_mode: "node",
        file_path: "/site/lib/ops.py",
        locked_path: true,
        read_only: readOnly,
      },
    },
  ]);
}

function renderEditor(readOnly: boolean) {
  const sendCommand = jest.fn();
  const props = {
    outputData: "",
    outputMime: nodeEditorMime(readOnly),
    onClear: jest.fn(),
    onRegenerateCode: jest.fn(),
    groupStyle: "list",
    setGroupStyle: jest.fn(),
    inlineLocalNodes: false,
    setInlineLocalNodes: jest.fn(),
    logData: [],
    onClearLog: jest.fn(),
    logFilterLevel: "all",
    onLogFilterChange: jest.fn(),
    currentSettings: {},
    onSaveSettings: jest.fn(),
    dbPasswordStatus: null,
    dbDefaults: null,
    browseResult: null,
    settingsStatus: null,
    selectedSubTab: "source",
    onSelectSubTab: jest.fn(),
  } as unknown as FlowPanelProps;
  render(
    <SendCommandContext.Provider value={sendCommand}>
      <FlowPanel {...props} />
    </SendCommandContext.Provider>,
  );
  return sendCommand;
}

describe("the node editor", () => {
  it("saves a module of the custom package", () => {
    const sendCommand = renderEditor(false);

    expect(screen.getByTestId("node-editor")).not.toHaveAttribute("readonly");
    fireEvent.click(screen.getByText(/Save & Reload/));

    expect(sendCommand).toHaveBeenCalledWith(
      "saveNodeSource",
      expect.stringContaining('"file_path":"/site/lib/ops.py"'),
    );
  });

  it("cannot save or edit a module of an installed library", () => {
    const sendCommand = renderEditor(true);

    expect(screen.queryByText(/Save & Reload/)).toBeNull();
    expect(screen.getByText(/Read-only/)).toBeInTheDocument();
    expect(screen.getByTestId("node-editor")).toHaveAttribute("readonly");
    expect(sendCommand).not.toHaveBeenCalledWith(
      "saveNodeSource",
      expect.anything(),
    );
  });
});
