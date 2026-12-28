import {
  SliderSpec,
  canvasWidget,
  fromPosition,
  isIntegerSlider,
  sliderValue,
  snapToSlider,
  toPosition,
} from "../widgets";

const slider = (over: Partial<SliderSpec> = {}): SliderSpec => ({
  kind: "slider",
  min: 0,
  max: 10,
  step: null,
  log: false,
  ...over,
});

describe("canvasWidget", () => {
  it("draws sliders and choices on the row, and leaves the rest to the editor", () => {
    expect(canvasWidget(slider())?.kind).toBe("slider");
    expect(canvasWidget({ kind: "choice", options: ["a"] })?.kind).toBe("choice");
    expect(canvasWidget({ kind: "text", multiline: true })).toBeNull();
    expect(canvasWidget({ kind: "checkbox" })).toBeNull();
    expect(canvasWidget(null)).toBeNull();
    expect(canvasWidget(undefined)).toBeNull();
  });
});

describe("isIntegerSlider", () => {
  it("is true when the limits and the step are whole", () => {
    expect(isIntegerSlider(slider())).toBe(true);
    expect(isIntegerSlider(slider({ step: 2 }))).toBe(true);
  });
  it("is false when any of them is not", () => {
    expect(isIntegerSlider(slider({ max: 1.5 }))).toBe(false);
    expect(isIntegerSlider(slider({ step: 0.5 }))).toBe(false);
  });
});

describe("snapToSlider", () => {
  it("keeps the value inside the limits", () => {
    expect(snapToSlider(slider(), 11)).toBe(10);
    expect(snapToSlider(slider(), -3)).toBe(0);
  });
  it("rounds an integer slider to its step, counted from the minimum", () => {
    expect(snapToSlider(slider({ min: 1, max: 9, step: 2 }), 4.2)).toBe(5);
    expect(snapToSlider(slider({ min: 1, max: 9, step: 2 }), 9)).toBe(9);
  });
  it("rounds a float slider to its step without float noise", () => {
    expect(snapToSlider(slider({ max: 1, step: 0.1 }), 0.30000000000000004)).toBe(0.3);
    expect(snapToSlider(slider({ max: 1, step: 0.01 }), 0.123)).toBe(0.12);
  });
  it("leaves a float slider without a step alone", () => {
    expect(snapToSlider(slider({ max: 1.5 }), 0.123456)).toBe(0.123456);
  });
});

describe("a log slider", () => {
  const log = slider({ min: 1, max: 1000, log: true });
  it("sits on the log of its value and gives the value back", () => {
    expect(toPosition(log, 100)).toBeCloseTo(Math.log(100));
    expect(fromPosition(log, toPosition(log, 100))).toBeCloseTo(100);
  });
  it("is linear when it is not log", () => {
    expect(toPosition(slider(), 4)).toBe(4);
    expect(fromPosition(slider(), 4)).toBe(4);
  });
});

describe("sliderValue", () => {
  it("reads a number, and falls back to the minimum for an unset port", () => {
    expect(sliderValue(slider({ min: 2 }), 7)).toBe(7);
    expect(sliderValue(slider({ min: 2 }), "NotData")).toBe(2);
    expect(sliderValue(slider({ min: 2 }), null)).toBe(2);
    expect(sliderValue(slider({ min: 2 }), "")).toBe(2);
  });
});
