import React, { useState } from "react";
import { COLOR } from "./theme";
import { WidgetSpec, WidgetValue, isIntegerSlider, snapToSlider } from "./widgets";

/** What `run_state.interaction` carries: a node of the running workflow asks. */
export interface InteractionRequest {
  id: string;
  prompt: string;
  widget: WidgetSpec | null;
  /** What to decide on, from upstream: JSON, or the `repr` of what is not. */
  payload: unknown;
  node: string | null;
  /** Why the last answer was refused, if it was. */
  error: string | null;
}

export interface InteractionDialogProps {
  request: InteractionRequest;
  onAnswer: (value: WidgetValue) => void;
  /** Stop the run instead of answering. */
  onStop: () => void;
}

const button: React.CSSProperties = {
  fontSize: "12px",
  padding: "4px 14px",
  borderRadius: "4px",
  cursor: "pointer",
  border: `1px solid ${COLOR.gray300}`,
  background: COLOR.white,
  color: COLOR.gray700,
};

function show(payload: unknown): string {
  return typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
}

/**
 * The question an interactive node asks while the workflow runs.  The run waits
 * until it is answered or stopped; an answer the widget refuses comes back
 * with `error`, and the question stays.
 */
export default function InteractionDialog({
  request,
  onAnswer,
  onStop,
}: InteractionDialogProps) {
  const { widget } = request;
  const [text, setText] = useState("");
  const [choice, setChoice] = useState(0);
  const [slider, setSlider] = useState<number | null>(null);

  let control: React.ReactNode;
  let submit: (() => WidgetValue) | null = null;
  if (widget?.kind === "checkbox") {
    control = (
      <>
        <button style={button} onClick={() => onAnswer(true)}>
          Yes
        </button>
        <button style={button} onClick={() => onAnswer(false)}>
          No
        </button>
      </>
    );
  } else if (widget?.kind === "choice") {
    control = (
      <select
        aria-label="choice"
        value={choice}
        onChange={(e) => setChoice(Number(e.target.value))}
      >
        {widget.options.map((option, i) => (
          <option key={i} value={i}>
            {String(option)}
          </option>
        ))}
      </select>
    );
    submit = () => widget.options[choice];
  } else if (widget?.kind === "slider") {
    const current = slider ?? widget.min;
    control = (
      <input
        type="number"
        aria-label="number"
        min={widget.min}
        max={widget.max}
        step={widget.step ?? (isIntegerSlider(widget) ? 1 : "any")}
        value={current}
        onChange={(e) => setSlider(Number(e.target.value))}
      />
    );
    submit = () => snapToSlider(widget, current);
  } else if (widget?.kind === "text" && widget.multiline) {
    control = (
      <textarea
        aria-label="text"
        rows={4}
        value={text}
        onChange={(e) => setText(e.target.value)}
        style={{ width: "100%" }}
      />
    );
    submit = () => text;
  } else {
    control = (
      <input
        aria-label="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") onAnswer(text);
        }}
        style={{ width: "100%" }}
      />
    );
    submit = () => text;
  }

  return (
    <div
      role="dialog"
      aria-label={request.prompt}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 1000,
        background: "rgba(17,24,39,0.35)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <div
        style={{
          background: COLOR.white,
          borderRadius: "8px",
          boxShadow: "0 8px 32px rgba(0,0,0,0.22)",
          padding: "16px 18px",
          width: "min(480px, 90vw)",
          maxHeight: "85vh",
          overflow: "auto",
          fontSize: "12px",
          color: COLOR.gray700,
          lineHeight: 1.5,
        }}
      >
        {request.node && (
          <div style={{ color: COLOR.gray500 }}>{request.node} asks</div>
        )}
        <div style={{ fontSize: "14px", fontWeight: 600, color: COLOR.gray900 }}>
          {request.prompt}
        </div>
        {request.payload !== null && request.payload !== undefined && (
          <pre
            aria-label="value"
            style={{
              background: COLOR.gray50,
              padding: "6px 8px",
              borderRadius: "4px",
              overflow: "auto",
              maxHeight: "30vh",
            }}
          >
            {show(request.payload)}
          </pre>
        )}
        <div style={{ display: "flex", gap: 8, alignItems: "center", margin: "8px 0" }}>
          {control}
        </div>
        {request.error && (
          <div role="alert" style={{ color: "#b91c1c", marginBottom: 8 }}>
            {request.error}
          </div>
        )}
        <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
          <button style={button} onClick={onStop}>
            Stop the run
          </button>
          {submit && (
            <button
              style={{ ...button, background: COLOR.accent, color: COLOR.white }}
              onClick={() => onAnswer(submit!())}
            >
              OK
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
