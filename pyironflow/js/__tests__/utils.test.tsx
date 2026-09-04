import {
  parseLiteralType,
  shouldDeferToNativeUndo,
  computeGroupCandidateUpdate,
  SelectionDelta,
} from "../utils";

describe("parseLiteralType", () => {
  test("plain Literal with several items", () => {
    expect(parseLiteralType("Literal[fcc, bcc, hcp]")).toEqual({
      optional: false,
      options: ["fcc", "bcc", "hcp"],
      mode: "select"
    });
  });

  test("Optional[Literal] with irregular whitespace", () => {
    expect(parseLiteralType("  Optional[ Literal[ a , b ] ] ")).toEqual({
      optional: true,
      options: ["a", "b"],
      mode: "select"
    });
  });

  test("Literal with a single item", () => {
    expect(parseLiteralType("Literal[one]")).toEqual({
      optional: false,
      options: ["one"],
      mode: "select"
    });
  });

  test("non‑Literal string returns empty options", () => {
    expect(parseLiteralType("Foo[bar]")).toEqual({
      optional: false,
      options: [],
      mode: "input",
      baseType: "foo[bar]"
    });
  });

  test("malformed Literal (missing closing bracket) → empty options", () => {
    expect(parseLiteralType("Literal[fcc, bcc")).toEqual({
      optional: false,
      options: [],
      mode: "select"
    });
  });

  test("empty Literal list → empty options", () => {
    expect(parseLiteralType("Literal[   ]")).toEqual({
      optional: false,
      options: [],
      mode: "select"
    });
  });

  // Numeric optionals
  test("Optional[float] is optional input mode number", () => {
    expect(parseLiteralType("Optional[float]")).toEqual({
      optional: true,
      options: [],
      mode: "input",
      baseType: "float"
    });
  });

  test("Optional[int] is optional input mode number", () => {
    expect(parseLiteralType("Optional[int]")).toEqual({
      optional: true,
      options: [],
      mode: "input",
      baseType: "int"
    });
  });

  // Numeric non-optionals
  test("float is non-optional input mode number", () => {
    expect(parseLiteralType("float")).toEqual({
      optional: false,
      options: [],
      mode: "input",
      baseType: "float"
    });
  });

  test("int is non-optional input mode number", () => {
    expect(parseLiteralType("int")).toEqual({
      optional: false,
      options: [],
      mode: "input",
      baseType: "int"
    });
  });

  // Boolean non-optionals
  test("bool is non-optional input mode", () => {
    expect(parseLiteralType("bool")).toEqual({
      optional: false,
      options: [],
      mode: "input",
      baseType: "bool"
    });
  });

  // Boolean optionals
  test("Optional[bool] is optional input mode", () => {
    expect(parseLiteralType("Optional[bool]")).toEqual({
      optional: true,
      options: [],
      mode: "input",
      baseType: "bool"
    });
  });
});

describe("shouldDeferToNativeUndo", () => {
  function el(tag: string, attrs: Record<string, string> = {}): HTMLElement {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    return node;
  }

  test("a port value input (data-node-port) never defers, even though it's an <input>", () => {
    expect(
      shouldDeferToNativeUndo(el("input", { "data-node-port": "a::x" })),
    ).toBe(false);
  });

  test("a port value input still doesn't defer inside the code editor's DOM", () => {
    const editor = el("div", { class: "monaco-editor" });
    const input = el("input", { "data-node-port": "a::x" });
    editor.appendChild(input);
    expect(shouldDeferToNativeUndo(input)).toBe(false);
  });

  test("a plain <input> without data-node-port defers (e.g. the workflow name field)", () => {
    expect(shouldDeferToNativeUndo(el("input"))).toBe(true);
  });

  test("a <textarea> defers", () => {
    expect(shouldDeferToNativeUndo(el("textarea"))).toBe(true);
  });

  test("a contentEditable element defers", () => {
    const node = el("div");
    Object.defineProperty(node, "isContentEditable", { value: true });
    expect(shouldDeferToNativeUndo(node)).toBe(true);
  });

  test("inside the monaco code editor defers", () => {
    const editor = el("div", { class: "monaco-editor" });
    const child = el("span");
    editor.appendChild(child);
    expect(shouldDeferToNativeUndo(child)).toBe(true);
  });

  test("inside the tree sidebar defers", () => {
    const sidebar = el("div", { class: "pf-sidebar" });
    const child = el("span");
    sidebar.appendChild(child);
    expect(shouldDeferToNativeUndo(child)).toBe(true);
  });

  test("a plain canvas element (e.g. the pane background) does not defer", () => {
    expect(shouldDeferToNativeUndo(el("div"))).toBe(false);
  });
});

describe("computeGroupCandidateUpdate", () => {
  const sel = (
    ...pairs: [string, boolean][]
  ): SelectionDelta[] => pairs.map(([id, selected]) => ({ id, selected }));

  test("not eligible (a plain click) always clears candidacy, even if the batch selects nodes", () => {
    // A plain click's own change batch can still carry selected: true (for
    // the node it just selected) — eligibility, not the batch content, is
    // what decides candidacy.
    const result = computeGroupCandidateUpdate(
      sel(["a", false], ["c", true]),
      new Set(["a", "b"]),
      false,
    );
    expect(result.candidateIds).toEqual(new Set());
    expect(result.reselectIds).toEqual(new Set());
  });

  test("Ctrl+click a single node with nothing selected before: it becomes a candidate", () => {
    const result = computeGroupCandidateUpdate(
      sel(["a", true]),
      new Set(),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["a"]));
    expect(result.reselectIds).toEqual(new Set());
  });

  test("Ctrl+click a second node: it's added alongside the existing candidate", () => {
    const result = computeGroupCandidateUpdate(
      sel(["b", true]),
      new Set(["a"]),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["a", "b"]));
    expect(result.reselectIds).toEqual(new Set());
  });

  test("Ctrl+click an existing candidate again: genuine toggle-off, no reselect", () => {
    const result = computeGroupCandidateUpdate(
      sel(["a", false]),
      new Set(["a", "b"]),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["b"]));
    expect(result.reselectIds).toEqual(new Set());
  });

  test("drag-select box catching two nodes at once: both become candidates in one batch", () => {
    const result = computeGroupCandidateUpdate(
      sel(["a", true], ["b", true]),
      new Set(),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["a", "b"]));
    expect(result.reselectIds).toEqual(new Set());
  });

  test("pane click (deselect-all) is not eligible: clears every prior candidate", () => {
    const result = computeGroupCandidateUpdate(
      sel(["a", false], ["b", false]),
      new Set(["a", "b"]),
      false,
    );
    expect(result.candidateIds).toEqual(new Set());
  });

  test("a mixed eligible batch removes a real candidate and adds a new one in the same update", () => {
    // e.g. a drag-select box that moved off "a" (a real candidate) and onto
    // "b" in the same gesture.
    const result = computeGroupCandidateUpdate(
      sel(["a", false], ["b", true]),
      new Set(["a"]),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["b"]));
    expect(result.reselectIds).toEqual(new Set());
  });

  test("stale-selection misread: Ctrl+clicking a plain-clicked-earlier node reads as deselect, corrected to add", () => {
    // "a" was plain-clicked earlier (so it's still React Flow-selected, for
    // Delete/Copy) but was never a group candidate. Ctrl+clicking it now,
    // React Flow's own click handler sees .selected === true and takes its
    // "already selected + multi-select held -> toggle off" branch, so the
    // change batch says selected: false — even though the user's intent was
    // clearly to add it.
    const result = computeGroupCandidateUpdate(
      sel(["a", false]),
      new Set(["b"]),
      true,
    );
    expect(result.candidateIds).toEqual(new Set(["a", "b"]));
    expect(result.reselectIds).toEqual(new Set(["a"]));
  });

  test("the reselect fix-up doesn't disturb an unrelated genuine toggle-off in the same batch", () => {
    const result = computeGroupCandidateUpdate(
      sel(["a", false], ["c", false]),
      new Set(["a", "b"]),
      true,
    );
    // "a" is a real candidate being removed; "c" is the stale-selection case
    // and gets added back.
    expect(result.candidateIds).toEqual(new Set(["b", "c"]));
    expect(result.reselectIds).toEqual(new Set(["c"]));
  });

  test("no selection changes in the batch: candidacy is untouched (empty in, empty out)", () => {
    const result = computeGroupCandidateUpdate([], new Set(["a"]), true);
    expect(result.candidateIds).toEqual(new Set(["a"]));
    expect(result.reselectIds).toEqual(new Set());
  });
});