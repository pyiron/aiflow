import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

import TreeView from "../TreeView";
import { SendCommandContext } from "../contexts";
import { TreeNode } from "../types";

/**
 * The pill at the end of a row saying which catalogs hold the node.
 *
 * The sidebar can query the local node library and a remote sim-atlas at once,
 * and it has always merged the two into one list without saying which was
 * which — a row could be something you have, something only published, or both
 * with your copy quietly out of step, and they all looked identical.
 *
 * Python decides the four states; the frontend only renders what it is told,
 * which is why the interesting cases here are the ones where it must render
 * *nothing*.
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
        availability: "synced",
        availabilityDetail: "In your node library and in atlas — identical.",
      },
      {
        name: "Divide",
        path: "remote::a2",
        type: "function",
        nodeType: "remote",
        importPath: "pkg.ops.Divide",
        availability: "differs",
        availabilityDetail: "In both, but the two copies differ.",
      },
      {
        name: "Subtract",
        path: "remote::a3",
        type: "function",
        nodeType: "remote",
        importPath: "pkg.ops.Subtract",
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
            name: "Negate",
            path: "/nodes/ops.py",
            type: "function",
            nodeType: "function",
            importPath: "pkg.ops.Negate",
            availability: "local",
          },
          {
            name: "Broken",
            path: "/nodes/ops.py",
            type: "function",
            nodeType: "error",
            importPath: "pkg.ops.Broken",
            error: "SyntaxError: bad",
            availability: "synced",
          },
        ],
      },
    ],
  },
];

function renderTree(treeData: TreeNode[]) {
  return render(
    <SendCommandContext.Provider value={jest.fn()}>
      <TreeView treeData={treeData} />
    </SendCommandContext.Provider>,
  );
}

/** The row for `name`, as the element the row styling is attached to. */
function row(name: string): HTMLElement {
  const label = screen.getByText(name);
  const el = label.closest(".tree-node");
  if (!el) throw new Error(`no tree row for ${name}`);
  return el as HTMLElement;
}

/** Open `name`.  The backend's `expanded` mark is only honoured while a query
 *  is in the box, so a fixture rendered on its own starts closed. */
function expand(name: string) {
  fireEvent.click(row(name));
}

/** The badge text inside `name`'s row, or null when it has none. */
function badge(name: string): string | null {
  const el = row(name);
  const texts = Array.from(el.querySelectorAll("span"))
    .map((s) => (s.textContent ?? "").trim())
    .filter((t) => ["local", "remote", "synced", "differs"].includes(t));
  return texts[0] ?? null;
}

describe("availability badge", () => {
  it("marks a search result both catalogs hold", () => {
    renderTree(results);
    expand("🔍 Sim-Atlas Results");
    expect(badge("Multiply")).toBe("synced");
  });

  it("marks a result whose copies deviate, and says so on hover", () => {
    renderTree(results);
    expand("🔍 Sim-Atlas Results");
    expect(badge("Divide")).toBe("differs");

    const pill = Array.from(row("Divide").querySelectorAll("span")).find(
      (s) => s.textContent?.trim() === "differs",
    );
    expect(pill).toHaveAttribute("title", "In both, but the two copies differ.");
  });

  it("renders no badge for a result Python did not classify", () => {
    renderTree(results);
    expand("🔍 Sim-Atlas Results");
    expect(badge("Subtract")).toBeNull();
  });

  it("marks a function nested under a module", () => {
    renderTree(browsing);
    expand("Nodes");
    expand("ops.py");
    expect(badge("Negate")).toBe("local");
  });

  it("leaves a broken node showing its error alone", () => {
    // One pill per row: where an unusable node is published is noise.
    renderTree(browsing);
    expand("Nodes");
    expand("ops.py");
    expect(badge("Broken")).toBeNull();
    expect(row("Broken").textContent).toContain("error");
  });

  it("shows a result's import path on hover, not its synthetic key", () => {
    // Every search result's `path` is `remote::<id>`, which is how the results
    // section keys its rows and says nothing about where the node came from.
    // Shown raw it reads as "remote" beside a badge that says otherwise.
    renderTree(results);
    expand("🔍 Sim-Atlas Results");
    const label = screen.getByText("Multiply");
    expect(label).toHaveAttribute("title", "pkg.ops.Multiply");
  });

  it("renders nothing for a value it does not know, rather than throwing", () => {
    // `tree_data` is cast, never validated, so a newer backend must not
    // take the sidebar down with it.
    const future = [
      {
        ...results[0],
        children: [
          { ...results[0].children![0], availability: "quarantined" as any },
        ],
      },
    ];
    expect(() => renderTree(future)).not.toThrow();
    expand("🔍 Sim-Atlas Results");
    expect(badge("Multiply")).toBeNull();
  });
});
