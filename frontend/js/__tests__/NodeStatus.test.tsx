/**
 * The run-status indicators on a node.
 *
 * Two things are driven by the status: a coloured ring around the node, and a
 * badge at the left of its header.  The ring is what a user reads when zoomed
 * out; the badge is what they read when zoomed in and what carries the tooltip.
 *
 * The ring is an `outline` on the React Flow *wrapper* — the element that owns
 * the node's border — so that the two roundings agree.  That split is the point
 * of the first describe block below: the ring is a class, not something
 * CustomNode draws.
 */

import React from "react";
import { render, screen } from "@testing-library/react";

jest.mock("@xyflow/react", () => ({
  Handle: (props: any) => (
    <div data-testid={`handle-${props.position}-${props.index ?? ""}`} {...props} />
  ),
  NodeToolbar: ({ children }: any) => <div data-testid="toolbar">{children}</div>,
  Position: { Left: "left", Right: "right" },
  useUpdateNodeInternals: () => jest.fn(),
}));

jest.mock(
  "@anywidget/react",
  () => ({ useModel: () => ({ set: jest.fn(), save_changes: jest.fn() }) }),
  { virtual: true },
);

jest.mock("../OptionalLiteralSelect", () => ({
  OptionalLiteralSelect: () => <div />,
  STYLE_VARS: {
    inputHeight: 20,
    inputFontSize: 10,
    inputWidth: 80,
    highlightColor: "#ccc",
  },
}));

jest.mock("../utils", () => ({
  parseLiteralType: (type: string) => ({
    optional: false,
    options: [],
    mode: "input",
    baseType: type,
  }),
}));

jest.mock("../Checkbox", () => ({ Checkbox: () => <button /> }));

import NodeComponent from "../CustomNode";
import { UpdateDataContext, SendCommandContext } from "../contexts";
import {
  GLOBAL_CSS,
  NODE_STATE_COLOR,
  NODE_STATE_RING_WIDTH,
  nodeStatusStyle,
} from "../theme";

const RINGED = ["Running", "Success", "LoadedFromCache", "Failed"];

/**
 * The hues gui_utilities.py already uses for the node *border*, by node kind:
 * amber for a GroupNode, emerald for an output dataclass, blue for an input
 * dataclass.  A ring drawn flush in one of these would vanish into the border.
 */
const NODE_KIND_BORDER_HUES = ["251,191,36", "52,211,153", "59,130,246"];

// --------------------------------------------------------------------------- //
//  The ring                                                                     //
// --------------------------------------------------------------------------- //

describe("the status ring", () => {
  it.each([["NotRun"], ["Queued"]])(
    "gives %s no ring, so an idle graph stays quiet",
    (status) => {
      expect(nodeStatusStyle(status).outline).toBeUndefined();
    },
  );

  it("gives a node with no status at all no ring", () => {
    expect(nodeStatusStyle(undefined).outline).toBeUndefined();
    expect(nodeStatusStyle("SomethingUnknown").outline).toBeUndefined();
  });

  it("clears a previous ring rather than leaving it behind", () => {
    // App.tsx spreads the result over the node's existing style, so every key
    // the ring owns must be present even when there is no ring to draw.
    const idle = nodeStatusStyle("NotRun");
    expect(Object.keys(idle).sort()).toEqual(
      Object.keys(nodeStatusStyle("Running")).sort(),
    );
    expect(idle.animation).toBeUndefined();
    expect(idle.outlineOffset).toBeUndefined();
  });

  it.each(RINGED.map((s) => [s]))(
    "draws %s as an outline on the wrapper, in its own colour",
    (status) => {
      const { outline } = nodeStatusStyle(status);
      // An outline, not a box-shadow inside the node: it follows the wrapper's
      // own border-radius, so the two roundings agree.
      expect(outline).toContain(`${NODE_STATE_RING_WIDTH[status]}px`);
      expect(outline).toContain(NODE_STATE_COLOR[status]);
    },
  );

  it.each(RINGED.map((s) => [s]))(
    "holds %s clear of the node border so it cannot merge into it",
    (status) => {
      // The bug this guards: a status ring sitting flush against a border of a
      // similar colour reads as one slightly thicker border, i.e. as nothing.
      const offset = nodeStatusStyle(status).outlineOffset!;
      expect(parseFloat(offset)).toBeGreaterThan(0);
    },
  );

  it("keeps the ring out of the hues already used for node kinds", () => {
    for (const status of RINGED) {
      for (const hue of NODE_KIND_BORDER_HUES) {
        expect(NODE_STATE_COLOR[status]).not.toContain(hue);
      }
    }
    // Amber in particular: every GroupNode already has an amber border.
    expect(Object.values(NODE_STATE_COLOR)).not.toContain("#f59e0b");
  });

  it("separates a cached result from a recomputed one by stroke, not hue", () => {
    // Both mean "this output is valid", so they share the green; the dashes are
    // what say the result was reused.
    expect(NODE_STATE_COLOR.LoadedFromCache).toBe(NODE_STATE_COLOR.Success);
    expect(nodeStatusStyle("LoadedFromCache").outline).toContain("dashed");
    expect(nodeStatusStyle("Success").outline).toContain("solid");
  });

  it("pulses the ring, not the node, while running", () => {
    expect(nodeStatusStyle("Running").animation).toContain("aiflow-ring-pulse");
    expect(nodeStatusStyle("Success").animation).toBeUndefined();

    const body = GLOBAL_CSS.match(
      /@keyframes aiflow-ring-pulse\s*{([\s\S]*?)}\s*}/,
    )?.[1];
    expect(body).toBeDefined();
    // The ring is what pulses — animating opacity would fade the node's
    // contents along with it.
    expect(body).not.toContain("opacity");
  });

  it("fades the ring by alpha, not to a neighbouring shade", () => {
    // Regression guard: the first version interpolated #6366f1 -> #818cf8, two
    // adjacent indigos, which on a 3px line read as a static ring.  Alpha is
    // what carries a fade at this size.
    const body = GLOBAL_CSS.match(
      /@keyframes aiflow-ring-pulse\s*{([\s\S]*?)}\s*}/,
    )![1];

    const alphas = [...body.matchAll(/rgba\([^)]*?,\s*([\d.]+)\s*\)/g)].map(
      (m) => Number(m[1]),
    );
    // One frame opaque (a bare hex, alpha 1), one translucent.
    expect(alphas.length).toBeGreaterThan(0);
    expect(Math.min(...alphas)).toBeLessThan(0.6);
    expect(body).toContain(NODE_STATE_COLOR.Running);
  });

  it("fades in place, so a running node does not appear to change size", () => {
    const body = GLOBAL_CSS.match(
      /@keyframes aiflow-ring-pulse\s*{([\s\S]*?)}\s*}/,
    )![1];
    expect(body).not.toContain("outline-offset");
    expect(body).not.toContain("outline-width");
  });

  it("leaves every ringed state a colour and a width", () => {
    for (const status of RINGED) {
      expect(NODE_STATE_COLOR[status]).toMatch(/^#[0-9a-f]{6}$/i);
      expect(NODE_STATE_RING_WIDTH[status]).toBeGreaterThan(0);
    }
  });
});

// --------------------------------------------------------------------------- //
//  The header badge                                                             //
// --------------------------------------------------------------------------- //

function renderNode(status?: string) {
  const data = {
    label: "Node1",
    source_labels: ["out1", "self"],
    source_types: ["string", "string"],
    source_values: ["result", "NotRun"],
    target_labels: ["in1"],
    target_types: ["string"],
    target_values: ["v"],
    target_connected: [false],
    forceToolbarVisible: false,
    expanded: false,
    is_group: false,
    ...(status === undefined ? {} : { status }),
  };
  return render(
    <UpdateDataContext.Provider value={jest.fn()}>
      <SendCommandContext.Provider value={jest.fn()}>
        <NodeComponent data={data} />
      </SendCommandContext.Provider>
    </UpdateDataContext.Provider>,
  );
}

/** jsdom normalises inline colours to rgb(). */
function hexToRgb(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgb(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255})`;
}

describe("the header badge", () => {
  it("labels the state so it is readable without decoding the colour", () => {
    renderNode("Failed");
    expect(screen.getByTitle("Failed — see the Log panel")).toBeInTheDocument();
  });

  it("spins while running, so a slow node is not mistaken for a finished one", () => {
    const { container } = renderNode("Running");
    const svg = container.querySelector("svg");
    expect(svg).not.toBeNull();

    // SMIL, not a CSS animation: a frozen spinner reads as a settled state, so
    // this one indicator must not depend on a stylesheet reaching the canvas.
    const anim = svg!.querySelector("animateTransform");
    expect(anim).not.toBeNull();
    expect(anim!.getAttribute("type")).toBe("rotate");
    expect(anim!.getAttribute("repeatCount")).toBe("indefinite");
    // Rotating about the viewBox centre, so the arc turns in place.
    expect(anim!.getAttribute("from")).toBe("0 12 12");
    expect(anim!.getAttribute("to")).toBe("360 12 12");
    expect(svg!.getAttribute("style") ?? "").not.toContain("animation");
  });

  it("is a plain dot once the node has settled", () => {
    const { container } = renderNode("Success");
    expect(container.querySelector("svg")).toBeNull();
    expect(screen.getByTitle("Finished successfully")).toBeInTheDocument();
  });

  it("draws Queued hollow — scheduled, but nothing has happened yet", () => {
    renderNode("Queued");
    const el = screen.getByTitle("Queued") as HTMLElement;
    expect(el.style.background).toBe("transparent");
    expect(el.style.border).toContain(hexToRgb(NODE_STATE_COLOR.Queued));
  });

  it("draws LoadedFromCache hollow, so it is not read as a fresh result", () => {
    // The ring shares Success's green; the badge is what carries the difference
    // when the user is zoomed in on one node.
    renderNode("LoadedFromCache");
    const el = screen.getByTitle("Loaded from cache — not recomputed");
    expect((el as HTMLElement).style.background).toBe("transparent");
    expect((el as HTMLElement).style.border).toContain(
      hexToRgb(NODE_STATE_COLOR.LoadedFromCache),
    );
  });

  it("draws Success filled", () => {
    renderNode("Success");
    const el = screen.getByTitle("Finished successfully") as HTMLElement;
    expect(el.style.background).toBe(hexToRgb(NODE_STATE_COLOR.Success));
  });

  it("does not draw the ring inside the node", () => {
    // Regression guard: an overlay here would round differently from the
    // wrapper's border and the two would visibly disagree.  Handles carry a
    // box-shadow of their own, so it is the absolutely-positioned overlay that
    // must be absent.
    const { container } = renderNode("Failed");
    const overlays = Array.from(container.querySelectorAll("div")).filter(
      (d) =>
        (d as HTMLDivElement).style.position === "absolute" &&
        (d as HTMLDivElement).style.boxShadow,
    );
    expect(overlays).toHaveLength(0);
  });
});

// --------------------------------------------------------------------------- //
//  The self handle                                                              //
// --------------------------------------------------------------------------- //

describe("the self-handle dot", () => {
  it("takes its colour from the same status", () => {
    const { container } = renderNode("Failed");
    const dots = Array.from(container.querySelectorAll("div")).filter(
      (d) => (d as HTMLDivElement).style.borderRadius === "50%",
    ) as HTMLDivElement[];
    expect(
      dots.some(
        (d) => d.style.backgroundColor === hexToRgb(NODE_STATE_COLOR.Failed),
      ),
    ).toBe(true);
  });

  it("falls back to the self port value when the payload predates the field", () => {
    // Older mydata payloads smuggled the status through source_values.
    renderNode(undefined);
    expect(screen.getByTitle("Not run")).toBeInTheDocument();
  });
});
