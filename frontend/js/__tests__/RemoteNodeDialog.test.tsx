import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import RemoteNodeDialog, {
  RemoteNode,
  dropAction,
  localUsePayload,
} from "../RemoteNodeDialog";
import TreeView from "../TreeView";
import { SendCommandContext } from "../contexts";
import { TreeNode } from "../types";

/**
 * A node a server holds that is not installed reaches the canvas only by the
 * user's choice: installing it (the hint), or "Use locally", which saves its
 * source into the custom package and runs it.  The sidebar never sends its
 * source to be run; it asks.
 */

const NODE: RemoteNode = {
  name: "Twice",
  importPath: "remote_pkg.tools.Twice",
  atlasId: "id-twice",
  server: "https://atlas.example/api/v1",
  installHint: "pip install remote-pkg==1.0",
  canUseLocally: true,
  source: "@as_function_node\ndef Twice(x: float = 1.0):\n    y = 2 * x\n    return y\n",
  sourceSha256: "f00d",
};

function renderDialog(node: Partial<RemoteNode> = {}) {
  const onUseLocally = jest.fn();
  const onClose = jest.fn();
  render(
    <RemoteNodeDialog
      node={{ ...NODE, ...node }}
      onUseLocally={onUseLocally}
      onClose={onClose}
    />,
  );
  return { onUseLocally, onClose };
}

describe("RemoteNodeDialog", () => {
  it("shows the install hint, the source with its origin, and what using it locally does", () => {
    renderDialog();

    expect(screen.getByTestId("install-hint").textContent).toBe(NODE.installHint);
    expect(document.body.textContent).toContain("def Twice");
    expect(screen.getAllByText(/atlas\.example/).length).toBeGreaterThan(0);
    expect(screen.getByText(/id-twice/)).toBeTruthy();
    expect(screen.getByText(/custom node package/).textContent).toMatch(/runs it/);
  });

  it("uses the node locally only when the user confirms", () => {
    const { onUseLocally, onClose } = renderDialog();

    fireEvent.click(screen.getByText("Cancel"));
    expect(onUseLocally).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalled();

    fireEvent.click(screen.getByText("Use locally"));
    expect(onUseLocally).toHaveBeenCalledTimes(1);
  });

  it("offers only the install hint without a custom package", () => {
    const { onUseLocally } = renderDialog({ canUseLocally: false });

    expect(screen.getByTestId("install-hint").textContent).toBe(NODE.installHint);
    expect(screen.queryByText("Use locally")).toBeNull();
    expect(document.body.textContent).not.toContain("def Twice");
    fireEvent.click(screen.getByText("Close"));
    expect(onUseLocally).not.toHaveBeenCalled();
  });

  it("offers no use without source to read", () => {
    renderDialog({ source: "", sourceSha256: "", canUseLocally: false });

    expect(screen.queryByText("Use locally")).toBeNull();
    expect(screen.getByText(/sent no source/)).toBeTruthy();
  });

  it("confirms the node the dialog showed by its source's hash, never its source", () => {
    const payload = JSON.parse(localUsePayload(NODE, 1, 2));

    expect(payload).toEqual({
      import_path: NODE.importPath,
      name: NODE.name,
      atlas_id: NODE.atlasId,
      server: NODE.server,
      source_sha256: "f00d",
      install_hint: NODE.installHint,
      x: 1,
      y: 2,
    });
  });

  it("says so when the server names no package", () => {
    renderDialog({ installHint: "", canUseLocally: false });

    expect(screen.queryByTestId("install-hint")).toBeNull();
    expect(screen.getByText(/names no package/)).toBeTruthy();
  });
});

describe("dragging a search hit", () => {
  const results: TreeNode[] = [
    {
      name: "🔍 Sim-Atlas Results",
      path: "remote::results",
      type: "directory",
      nodeType: "remote",
      expanded: true,
      children: [
        {
          name: "Twice",
          path: "remote::id-twice",
          type: "function",
          nodeType: "remote",
          importPath: NODE.importPath,
          atlasId: NODE.atlasId,
          installed: false,
          server: NODE.server,
          installHint: NODE.installHint,
          canUseLocally: true,
          source: NODE.source,
          sourceSha256: NODE.sourceSha256,
        },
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

  function dragged(name: string) {
    render(
      <SendCommandContext.Provider value={jest.fn()}>
        <TreeView treeData={results} />
      </SendCommandContext.Provider>,
    );
    // The backend's `expanded` mark is only honoured while a query is in the
    // box, so the results start closed.
    fireEvent.click(screen.getByText("🔍 Sim-Atlas Results"));
    const data: Record<string, string> = {};
    fireEvent.dragStart(screen.getByText(name), {
      dataTransfer: {
        setData: (type: string, value: string) => (data[type] = value),
        setDragImage: () => {},
      },
    });
    return JSON.parse(data["application/pyironflow-node"]);
  }

  it("carries a node not installed as one to ask about, never its source to run", () => {
    const payload = dragged("Twice");

    expect(payload.source).toBeUndefined();
    expect(payload.remote).toEqual(NODE);
    // Dropped, it only opens the dialog: nothing is sent to be added.
    expect(dropAction(payload)).toEqual({ ask: NODE });
  });

  it("carries an installed node by its import path alone", () => {
    const payload = dragged("Multiply");

    expect(payload.import_path).toBe("pkg.ops.Multiply");
    expect(payload.remote).toBeNull();
    expect(dropAction(payload)).toEqual({ add: "pkg.ops.Multiply" });
  });
});
