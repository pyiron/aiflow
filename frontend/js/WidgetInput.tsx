import React, { useEffect, useState } from "react";
import {
  ChoiceSpec,
  SliderSpec,
  WidgetValue,
  fromPosition,
  isIntegerSlider,
  sliderValue,
  snapToSlider,
  toPosition,
} from "./widgets";

/**
 * A slider with a number box beside it.  Dragging only moves a local draft;
 * releasing the slider, or leaving the box, commits once, because a commit
 * is a command to Python that invalidates everything downstream.
 */
export interface SliderInputProps {
  spec: SliderSpec;
  value: unknown;
  onCommit: (value: number) => void;
  style?: React.CSSProperties;
}

export function SliderInput({ spec, value, onCommit, style }: SliderInputProps) {
  const held = sliderValue(spec, value);
  const [draft, setDraft] = useState<number>(held);
  const [typed, setTyped] = useState<string | null>(null);
  useEffect(() => setDraft(held), [held]);

  const range = (target: HTMLInputElement) =>
    snapToSlider(spec, fromPosition(spec, Number(target.value)));
  const commitTyped = (text: string) => {
    setTyped(null);
    const n = Number(text);
    if (text.trim() === "" || Number.isNaN(n)) return setDraft(held);
    const next = snapToSlider(spec, n);
    setDraft(next);
    if (next !== held) onCommit(next);
  };

  return (
    <div
      className="nodrag"
      draggable={false}
      style={{ ...style, display: "flex", alignItems: "center", gap: 4 }}
    >
      <input
        type="range"
        aria-label="slider"
        min={toPosition(spec, spec.min)}
        max={toPosition(spec, spec.max)}
        step={
          spec.log ? "any" : (spec.step ?? (isIntegerSlider(spec) ? 1 : "any"))
        }
        value={toPosition(spec, draft)}
        onChange={(e) => setDraft(range(e.currentTarget))}
        onPointerUp={(e) => {
          const next = range(e.currentTarget);
          if (next !== held) onCommit(next);
        }}
        onKeyUp={(e) => {
          const next = range(e.currentTarget);
          if (next !== held) onCommit(next);
        }}
        style={{ flex: 1, minWidth: 0, margin: 0 }}
      />
      <input
        type="number"
        aria-label="value"
        min={spec.min}
        max={spec.max}
        step={spec.step ?? (isIntegerSlider(spec) ? 1 : "any")}
        value={typed ?? String(draft)}
        onChange={(e) => setTyped(e.target.value)}
        onBlur={(e) => commitTyped(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") commitTyped(e.currentTarget.value);
        }}
        style={{ width: 46, boxSizing: "border-box", fontSize: "inherit" }}
      />
    </div>
  );
}

/** A drop-down over the options of a choice; the value committed is the option
 *  itself, not its text. */
export interface ChoiceInputProps {
  spec: ChoiceSpec;
  value: unknown;
  onCommit: (value: WidgetValue) => void;
  style?: React.CSSProperties;
}

export function ChoiceInput({ spec, value, onCommit, style }: ChoiceInputProps) {
  const index = spec.options.findIndex((o) => o === value);
  return (
    <select
      className="nodrag"
      aria-label="choice"
      value={index < 0 ? "" : String(index)}
      onChange={(e) => onCommit(spec.options[Number(e.target.value)])}
      style={style}
    >
      {index < 0 && <option value="" disabled />}
      {spec.options.map((option, i) => (
        <option key={i} value={String(i)}>
          {String(option)}
        </option>
      ))}
    </select>
  );
}
