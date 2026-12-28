import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { ChoiceInput, SliderInput } from "../WidgetInput";
import type { SliderSpec } from "../widgets";

const spec: SliderSpec = { kind: "slider", min: 0, max: 100, step: 1, log: false };

describe("SliderInput", () => {
  it("shows the value of the port", () => {
    render(<SliderInput spec={spec} value={40} onCommit={jest.fn()} />);
    expect(screen.getByLabelText("value")).toHaveValue(40);
    expect(screen.getByLabelText("slider")).toHaveValue("40");
  });

  it("follows a drag locally and sends one value when the slider is released", () => {
    const onCommit = jest.fn();
    render(<SliderInput spec={spec} value={40} onCommit={onCommit} />);
    const range = screen.getByLabelText("slider");
    fireEvent.change(range, { target: { value: "55" } });
    fireEvent.change(range, { target: { value: "60" } });
    expect(onCommit).not.toHaveBeenCalled();
    expect(screen.getByLabelText("value")).toHaveValue(60);
    fireEvent.pointerUp(range);
    expect(onCommit).toHaveBeenCalledTimes(1);
    expect(onCommit).toHaveBeenCalledWith(60);
  });

  it("does not send a release that left the value where it was", () => {
    const onCommit = jest.fn();
    render(<SliderInput spec={spec} value={40} onCommit={onCommit} />);
    fireEvent.pointerUp(screen.getByLabelText("slider"));
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("sends a typed value, held to the limits, when the box is left", () => {
    const onCommit = jest.fn();
    render(<SliderInput spec={spec} value={40} onCommit={onCommit} />);
    const box = screen.getByLabelText("value");
    fireEvent.change(box, { target: { value: "500" } });
    fireEvent.blur(box);
    expect(onCommit).toHaveBeenCalledWith(100);
  });

  it("puts the value back when what was typed is not a number", () => {
    const onCommit = jest.fn();
    render(<SliderInput spec={spec} value={40} onCommit={onCommit} />);
    const box = screen.getByLabelText("value");
    fireEvent.change(box, { target: { value: "" } });
    fireEvent.blur(box);
    expect(onCommit).not.toHaveBeenCalled();
    expect(box).toHaveValue(40);
  });

  it("takes a new value from the port when it changes", () => {
    const { rerender } = render(
      <SliderInput spec={spec} value={40} onCommit={jest.fn()} />,
    );
    rerender(<SliderInput spec={spec} value={70} onCommit={jest.fn()} />);
    expect(screen.getByLabelText("value")).toHaveValue(70);
  });
});

describe("ChoiceInput", () => {
  it("shows the option the port holds", () => {
    render(
      <ChoiceInput
        spec={{ kind: "choice", options: ["a", "b", "c"] }}
        value="b"
        onCommit={jest.fn()}
      />,
    );
    expect(screen.getByLabelText("choice")).toHaveDisplayValue("b");
  });

  it("commits the option itself, not its text", () => {
    const onCommit = jest.fn();
    render(
      <ChoiceInput
        spec={{ kind: "choice", options: [1, 2, 3] }}
        value={1}
        onCommit={onCommit}
      />,
    );
    fireEvent.change(screen.getByLabelText("choice"), { target: { value: "2" } });
    expect(onCommit).toHaveBeenCalledWith(3);
  });

  it("shows nothing chosen when the port holds none of the options", () => {
    render(
      <ChoiceInput
        spec={{ kind: "choice", options: ["a", "b"] }}
        value="zzz"
        onCommit={jest.fn()}
      />,
    );
    expect(screen.getByLabelText("choice")).toHaveDisplayValue("");
  });
});
