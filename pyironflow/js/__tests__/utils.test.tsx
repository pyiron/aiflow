import { parseLiteralType, shouldDeferToNativeUndo } from "../utils";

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