import React from "react";
import { render, screen, fireEvent, act } from "@testing-library/react";

import CodeBlock, {
  COLLAPSED_LINES,
  tokenizePython,
  tokenizePythonLines,
} from "../CodeBlock";

/** The kinds assigned to each occurrence of *text*, for terse assertions. */
const kindsOf = (source: string, text: string) =>
  tokenizePython(source)
    .filter((t) => t.text === text)
    .map((t) => t.kind);

describe("the Python scanner", () => {
  it("tells keywords, names and calls apart", () => {
    expect(kindsOf("def build(n):", "def")).toEqual(["keyword"]);
    expect(kindsOf("def build(n):", "build")).toEqual(["def"]);
    expect(kindsOf("import numpy", "import")).toEqual(["keyword"]);
    expect(kindsOf("x = len(y)", "len")).toEqual(["builtin"]);
    expect(kindsOf("x = None", "None")).toEqual(["constant"]);
  });

  it("colours a decorator including its dotted path", () => {
    const decorators = tokenizePython("@core.as_function_node\ndef f(): pass").filter(
      (t) => t.kind === "decorator",
    );
    expect(decorators.map((t) => t.text)).toEqual(["@core.as_function_node"]);
  });

  it("keeps a comment out of the code around it", () => {
    const tokens = tokenizePython("x = 1  # def not a keyword\ny = 2");
    const comment = tokens.find((t) => t.kind === "comment");
    expect(comment?.text).toBe("# def not a keyword");
    // The line after the comment is scanned normally again.
    expect(kindsOf("x = 1  # def\ny = 2", "2")).toEqual(["number"]);
  });

  it("handles the string flavours a workflow actually contains", () => {
    const strings = (src: string) =>
      tokenizePython(src)
        .filter((t) => t.kind === "string")
        .map((t) => t.text);

    expect(strings('wf = Workflow("demo")')).toEqual(['"demo"']);
    expect(strings("s = f'{a} and {b}'")).toEqual(["f'{a} and {b}'"]);
    expect(strings('s = "he said \\"hi\\""')).toEqual(['"he said \\"hi\\""']);
    expect(strings('"""doc\nover lines"""')).toEqual(['"""doc\nover lines"""']);
  });

  it("does not let one stray quote swallow the rest of the file", () => {
    const tokens = tokenizePython("s = 'unclosed\nimport numpy");
    // The string stops at the newline, so `import` is still a keyword.
    expect(kindsOf("s = 'unclosed\nimport numpy", "import")).toEqual(["keyword"]);
    expect(tokens.some((t) => t.kind === "string")).toBe(true);
  });

  it("loses no character of the source", () => {
    const source =
      "@as_function_node('x')\ndef f(a: int = 3, b='s'):  # note\n    return a + b\n";
    expect(tokenizePython(source).map((t) => t.text).join("")).toBe(source);
  });

  it("splits a multi-line string across the lines it spans", () => {
    const lines = tokenizePythonLines('a = 1\ns = """one\ntwo"""\nb = 2');
    expect(lines).toHaveLength(4);
    expect(lines[1].map((t) => t.text).join("")).toBe('s = """one');
    expect(lines[2].map((t) => t.text).join("")).toBe('two"""');
  });
});

describe("the listing", () => {
  const long = Array.from({ length: 40 }, (_, i) => `x${i} = ${i}`).join("\n");

  it("shows the whole workflow by default, with its length", () => {
    render(<CodeBlock code={long} title="Workflow v1" />);

    expect(screen.getByText("Workflow v1")).toBeInTheDocument();
    expect(screen.getByText("40 lines")).toBeInTheDocument();
    expect(screen.getByText("x39")).toBeInTheDocument();
  });

  it("folds a long listing only when asked, and opens back up", () => {
    render(<CodeBlock code={long} initiallyCollapsed />);

    expect(screen.queryByText("x39")).toBeNull();
    expect(
      screen.getByText(`… ${40 - COLLAPSED_LINES} more lines — click to show`),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByText("▸ Expand"));
    expect(screen.getByText("x39")).toBeInTheDocument();
  });

  it("offers to put the listing back on the canvas", () => {
    const onApply = jest.fn();
    render(<CodeBlock code="wf = 1" onApply={onApply} />);

    fireEvent.click(screen.getByText("↺ Restore this version"));
    expect(onApply).toHaveBeenCalledTimes(1);
  });

  it("has no apply button when there is nowhere to apply it", () => {
    render(<CodeBlock code="wf = 1" />);

    expect(screen.queryByText("↺ Restore this version")).toBeNull();
  });

  it("copies the code as it was given, not as it is drawn", async () => {
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });

    render(<CodeBlock code={'wf = Workflow("demo")\n'} />);
    await act(async () => {
      fireEvent.click(screen.getByText("⧉ Copy"));
    });

    expect(writeText).toHaveBeenCalledWith('wf = Workflow("demo")\n');
    expect(screen.getByText("✓ Copied")).toBeInTheDocument();
  });
});
