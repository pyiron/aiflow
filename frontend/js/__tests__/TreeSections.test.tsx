import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import TreeView from "../TreeView";
import { SendCommandContext } from "../contexts";
import { TreeNode } from "../types";

/**
 * Which folder actions a directory gets, and which command 📁 sends.
 *
 * The sidebar used to decide this by name: anything not literally called
 * "Workflows" counted as a node package.  So the Workflows root itself had no
 * actions at all — there was no way to create a top-level folder — while every
 * extra workflow root, named after its own directory, was offered "Add Python
 * module" and a 📁 that sent `createNodeDirectory`, which the backend refuses
 * outside the custom nodes package and which would have written an `__init__.py` into a
 * folder that is not a package.  Python now marks each section root and the
 * marker is inherited downwards.
 *
 * The Nodes section lists node libraries (see `_nodes_section`).  Only the
 * custom_nodes package is the user's to change: Python marks its entries
 * `writable`, and an installed library's entries offer nothing but viewing a
 * module's source.
 */

const tree: TreeNode[] = [
  {
    name: "Workflows",
    path: "/wf",
    type: "directory",
    section: "workflow",
    children: [
      { name: "project_a", path: "/wf/project_a", type: "directory", children: [] },
    ],
  },
  {
    // An extra workflow root: named after its own directory, which is exactly
    // what the old name test could not tell apart from a node package.
    name: "shared_workflows",
    path: "/shared",
    type: "directory",
    section: "workflow",
    children: [],
  },
  {
    name: "Nodes",
    path: "nodes::libraries",
    type: "directory",
    section: "nodes",
    writable: false,
    children: [
      {
        name: "my_custom",
        path: "/custom/my_custom",
        type: "directory",
        library: "my_custom",
        writable: true,
        children: [
          { name: "calphad", path: "/custom/my_custom/calphad", type: "directory",
            writable: true, children: [] },
          { name: "fits.py", path: "/custom/my_custom/fits.py", type: "file",
            extension: ".py", module: "my_custom.fits", writable: true },
        ],
      },
      {
        name: "lab_nodes",
        path: "/site/lab_nodes",
        type: "directory",
        library: "lab_nodes",
        writable: false,
        children: [
          { name: "structure", path: "/site/lab_nodes/structure", type: "directory",
            writable: false, children: [] },
          { name: "build.py", path: "/site/lab_nodes/build.py", type: "file",
            extension: ".py", module: "lab_nodes.build", writable: false },
        ],
      },
    ],
  },
  {
    // Remote catalog results have no directory on disk to act on.
    name: "🔍 Remote Results",
    path: "remote::results",
    type: "directory",
    children: [],
  },
];

function renderTree(sendCommand = jest.fn()) {
  render(
    <SendCommandContext.Provider value={sendCommand}>
      <TreeView treeData={tree} onFileClick={jest.fn()} />
    </SendCommandContext.Provider>,
  );
  return sendCommand;
}

/** Children are only rendered once their section root is expanded. */
function expand(name: string) {
  fireEvent.click(row(name));
}

/** The row for `name`, as the element the hover handlers are attached to. */
function row(name: string): HTMLElement {
  const label = screen.getByText(name);
  const el = label.closest(".tree-node");
  if (!el) throw new Error(`no tree row for ${name}`);
  return el as HTMLElement;
}

function actionsOn(name: string): string[] {
  const el = row(name);
  fireEvent.mouseEnter(el);
  return Array.from(el.querySelectorAll("button")).map((b) =>
    (b.getAttribute("title") ?? "").trim(),
  );
}

describe("folder actions per section", () => {
  beforeEach(() => {
    renderTree();
    expand("Workflows");
    expand("Nodes");
    expand("my_custom");
    expand("lab_nodes");
  });

  it("offers the Workflows root a way to create a folder", () => {
    // It had none at all: the one section the name test excluded was the one
    // the user most wants to organise.
    expect(actionsOn("Workflows")).toContain("Add subdirectory");
  });

  it("does not offer a Python module in a workflow folder", () => {
    expect(actionsOn("project_a")).not.toContain("Add Python module (.py)");
    expect(actionsOn("Workflows")).not.toContain("Add Python module (.py)");
  });

  it("treats an extra workflow root as a workflow folder, not a package", () => {
    const actions = actionsOn("shared_workflows");
    expect(actions).toContain("Add subdirectory");
    expect(actions).not.toContain("Add Python module (.py)");
  });

  it("offers a Python module and a folder in the custom package", () => {
    for (const name of ["my_custom", "calphad"]) {
      expect(actionsOn(name)).toEqual(
        expect.arrayContaining(["Add subdirectory", "Add Python module (.py)"]),
      );
    }
  });

  it("offers rename and delete in a workflow folder and the custom package", () => {
    for (const name of ["project_a", "calphad", "fits.py"]) {
      expect(actionsOn(name)).toEqual(
        expect.arrayContaining(["Rename", "Delete"]),
      );
    }
  });

  it("edits a custom module and adds nodes to it", () => {
    expect(actionsOn("fits.py")).toEqual(
      expect.arrayContaining([
        "Add new node function to this module",
        "Edit entire module",
      ]),
    );
  });

  it("does not rename or delete a library itself", () => {
    const actions = actionsOn("my_custom");
    expect(actions).not.toContain("Rename");
    expect(actions).not.toContain("Delete");
  });

  it("offers no file action on an installed library, only viewing a module", () => {
    for (const name of ["Nodes", "lab_nodes", "structure"]) {
      expect(actionsOn(name)).toEqual([]);
    }
    expect(actionsOn("build.py")).toEqual(["View module source (read-only)"]);
  });

  it("offers nothing on remote catalog results", () => {
    // Nothing on disk to rename or delete.
    expect(actionsOn("🔍 Remote Results")).toEqual([]);
  });
});

describe("the command 📁 sends", () => {
  it("creates a workflow directory in the workflow section", () => {
    const sendCommand = renderTree();
    expand("Workflows");

    fireEvent.mouseEnter(row("project_a"));
    fireEvent.click(screen.getByTitle("Add subdirectory"));
    fireEvent.change(screen.getByPlaceholderText("new_directory"), {
      target: { value: "run_01" },
    });
    fireEvent.keyDown(screen.getByPlaceholderText("new_directory"), {
      key: "Enter",
    });

    expect(sendCommand).toHaveBeenCalledWith(
      "createWorkflowDirectory",
      JSON.stringify({ parent_path: "/wf/project_a", name: "run_01" }),
    );
  });

  it("creates a node directory in the nodes section", () => {
    const sendCommand = renderTree();
    expand("Nodes");
    expand("my_custom");

    fireEvent.mouseEnter(row("calphad"));
    fireEvent.click(screen.getByTitle("Add subdirectory"));
    fireEvent.change(screen.getByPlaceholderText("new_directory"), {
      target: { value: "thermo" },
    });
    fireEvent.keyDown(screen.getByPlaceholderText("new_directory"), {
      key: "Enter",
    });

    // The node backend scaffolds an __init__.py — right here, wrong above.
    expect(sendCommand).toHaveBeenCalledWith(
      "createNodeDirectory",
      JSON.stringify({ parent_path: "/custom/my_custom/calphad", name: "thermo" }),
    );
  });
});
