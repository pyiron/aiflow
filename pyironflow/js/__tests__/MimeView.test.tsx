import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";

jest.mock("marked", () => ({ marked: (s: string) => s }));

jest.mock("../DataFrameView", () => ({
  __esModule: true,
  default: ({ html }: { html: string }) => <div data-testid="df">{html}</div>,
}));

import MimeView, { groupPartsByPort, partsToText, MimePart } from "../MimeView";

const text = (data: string, port?: string): MimePart => ({
  mime_type: "text/plain",
  data,
  metadata: port ? { port } : {},
});

const twoPorts: MimePart[] = [
  text("3.0", "low"),
  text("7.0", "high"),
  { mime_type: "text/plain", data: "⏱️ Execution time: 0.01s", metadata: { exec_time: true } },
];

// --------------------------------------------------------------------------
// groupPartsByPort
// --------------------------------------------------------------------------

describe("groupPartsByPort", () => {
  it("splits ported parts from the un-ported footer", () => {
    const { ports, footer } = groupPartsByPort(twoPorts);

    expect(ports.map((g) => g.port)).toEqual(["low", "high"]);
    expect(footer).toHaveLength(1);
    expect(footer[0].data).toContain("Execution time");
  });

  it("keeps the node's port order rather than sorting", () => {
    const { ports } = groupPartsByPort([text("b", "zeta"), text("a", "alpha")]);
    expect(ports.map((g) => g.port)).toEqual(["zeta", "alpha"]);
  });

  it("collects every part belonging to the same port", () => {
    const { ports } = groupPartsByPort([
      text("first", "out"),
      text("second", "out"),
    ]);
    expect(ports).toHaveLength(1);
    expect(ports[0].parts.map((p) => p.data)).toEqual(["first", "second"]);
  });

  it("treats a bundle with no ports as all footer", () => {
    const { ports, footer } = groupPartsByPort([text("plain")]);
    expect(ports).toEqual([]);
    expect(footer).toHaveLength(1);
  });
});

// --------------------------------------------------------------------------
// Rendering
// --------------------------------------------------------------------------

describe("MimeView port tabs", () => {
  it("shows an All tab plus one per port and stacks everything under All", () => {
    render(<MimeView outputMime={JSON.stringify(twoPorts)} outputData="" />);

    expect(screen.getByRole("tab", { name: "All" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "low" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "high" })).toBeTruthy();

    expect(screen.getByText("3.0")).toBeTruthy();
    expect(screen.getByText("7.0")).toBeTruthy();
  });

  it("shows only the selected port's parts", () => {
    render(
      <MimeView outputMime={JSON.stringify(twoPorts)} outputData="" activePort="high" />,
    );

    expect(screen.queryByText("3.0")).toBeNull();
    expect(screen.getByText("7.0")).toBeTruthy();
  });

  it("reports the clicked port to its owner", () => {
    const onSelectPort = jest.fn();
    render(
      <MimeView outputMime={JSON.stringify(twoPorts)} outputData=""
        activePort={null} onSelectPort={onSelectPort} />,
    );

    fireEvent.click(screen.getByRole("tab", { name: "low" }));
    expect(onSelectPort).toHaveBeenCalledWith("low");

    fireEvent.click(screen.getByRole("tab", { name: "All" }));
    expect(onSelectPort).toHaveBeenCalledWith(null);
  });

  it("keeps the execution time out of the tabs", () => {
    render(
      <MimeView outputMime={JSON.stringify(twoPorts)} outputData="" activePort="low" />,
    );
    // Visible even though the "low" tab is selected — it belongs to no port.
    expect(screen.getByText(/Execution time/)).toBeTruthy();
  });

  it("falls back to All when the selected port is gone from a new result", () => {
    render(
      <MimeView outputMime={JSON.stringify(twoPorts)} outputData="" activePort="stale" />,
    );
    expect(screen.getByText("3.0")).toBeTruthy();
    expect(screen.getByText("7.0")).toBeTruthy();
  });

  it("draws no tab strip for a single-output bundle", () => {
    render(<MimeView outputMime={JSON.stringify([text("42")])} outputData="" />);

    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.getByText("42")).toBeTruthy();
  });

  it("still says so when there is nothing to show", () => {
    render(<MimeView outputMime="[]" outputData="" />);
    expect(screen.getByText(/No output yet/)).toBeTruthy();
  });
});

// --------------------------------------------------------------------------
// partsToText — what Copy hands over
// --------------------------------------------------------------------------

describe("partsToText", () => {
  it("joins the text of a run of parts", () => {
    expect(partsToText([text("a"), text("b")])).toBe("a\nb");
  });

  it("skips images, which have no text to copy", () => {
    expect(
      partsToText([{ mime_type: "image/png", data: "b64", metadata: {} }, text("a")]),
    ).toBe("a");
  });

  it("flattens html to its text content", () => {
    expect(
      partsToText([{ mime_type: "text/html", data: "<b>hi</b>", metadata: {} }]),
    ).toBe("hi");
  });
});
