import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import InteractionDialog, { InteractionRequest } from "../InteractionDialog";

const ask = (over: Partial<InteractionRequest> = {}): InteractionRequest => ({
  id: "q1",
  prompt: "Continue?",
  widget: { kind: "checkbox" },
  payload: null,
  node: "ask",
  error: null,
  ...over,
});

const mount = (request: InteractionRequest) => {
  const onAnswer = jest.fn();
  const onStop = jest.fn();
  render(<InteractionDialog request={request} onAnswer={onAnswer} onStop={onStop} />);
  return { onAnswer, onStop };
};

describe("InteractionDialog", () => {
  it("names the node and the question, and shows the value to decide on", () => {
    mount(ask({ payload: { energy: -3.2 } }));
    expect(screen.getByText("ask asks")).toBeInTheDocument();
    expect(screen.getByText("Continue?")).toBeInTheDocument();
    expect(screen.getByLabelText("value").textContent).toContain('"energy": -3.2');
  });

  it("answers a yes/no question with one click", () => {
    const { onAnswer } = mount(ask());
    fireEvent.click(screen.getByText("Yes"));
    expect(onAnswer).toHaveBeenCalledWith(true);
  });

  it("answers no", () => {
    const { onAnswer } = mount(ask());
    fireEvent.click(screen.getByText("No"));
    expect(onAnswer).toHaveBeenCalledWith(false);
  });

  it("answers a choice with the option, not its text", () => {
    const { onAnswer } = mount(ask({ widget: { kind: "choice", options: [10, 20] } }));
    fireEvent.change(screen.getByLabelText("choice"), { target: { value: "1" } });
    fireEvent.click(screen.getByText("OK"));
    expect(onAnswer).toHaveBeenCalledWith(20);
  });

  it("answers a number held to the limits", () => {
    const { onAnswer } = mount(
      ask({ widget: { kind: "slider", min: 0, max: 10, step: null, log: false } }),
    );
    fireEvent.change(screen.getByLabelText("number"), { target: { value: "42" } });
    fireEvent.click(screen.getByText("OK"));
    expect(onAnswer).toHaveBeenCalledWith(10);
  });

  it("answers text, on Enter or with OK", () => {
    const { onAnswer } = mount(ask({ widget: { kind: "text", multiline: false } }));
    const box = screen.getByLabelText("text");
    fireEvent.change(box, { target: { value: "hello" } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onAnswer).toHaveBeenCalledWith("hello");
  });

  it("asks for text when the question names no widget", () => {
    mount(ask({ widget: null }));
    expect(screen.getByLabelText("text")).toBeInTheDocument();
  });

  it("says why the last answer was refused", () => {
    mount(ask({ error: "11 is outside [0, 10]" }));
    expect(screen.getByRole("alert")).toHaveTextContent("outside [0, 10]");
  });

  it("stops the run instead of answering", () => {
    const { onAnswer, onStop } = mount(ask());
    fireEvent.click(screen.getByText("Stop the run"));
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(onAnswer).not.toHaveBeenCalled();
  });
});
