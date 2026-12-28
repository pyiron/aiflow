/**
 * Port widgets: the controls a port can be drawn as, as the backend describes
 * them (`aiflow.core.widgets`, sent per input port as `target_widgets`).
 *
 * The limits arrive already read from the node's other ports, so nothing here
 * resolves a name; a port whose limits make no range arrives as `null` and is
 * drawn as an ordinary editor.
 */

export type WidgetValue = string | number | boolean;

export interface SliderSpec {
  kind: "slider";
  min: number;
  max: number;
  step: number | null;
  log: boolean;
}
export interface ChoiceSpec {
  kind: "choice";
  options: WidgetValue[];
}
export interface TextSpec {
  kind: "text";
  multiline: boolean;
}
export interface CheckboxSpec {
  kind: "checkbox";
}
export type WidgetSpec = SliderSpec | ChoiceSpec | TextSpec | CheckboxSpec;

/** The widgets a row of the canvas can draw: a row has one line of height, so
 *  a text box is left to the ordinary editor. */
export function canvasWidget(
  spec: WidgetSpec | null | undefined,
): SliderSpec | ChoiceSpec | null {
  return spec && (spec.kind === "slider" || spec.kind === "choice") ? spec : null;
}

/** Whether a slider yields integers: whole limits and a whole (or no) step. */
export function isIntegerSlider(spec: SliderSpec): boolean {
  return [spec.min, spec.max, spec.step ?? 1].every(Number.isInteger);
}

function decimals(x: number): number {
  const text = String(x);
  const e = text.match(/e-(\d+)$/);
  if (e) return Number(e[1]);
  const dot = text.indexOf(".");
  return dot < 0 ? 0 : text.length - dot - 1;
}

/** *value* on the slider's grid and inside its limits. */
export function snapToSlider(spec: SliderSpec, value: number): number {
  const clamped = Math.min(spec.max, Math.max(spec.min, value));
  if (isIntegerSlider(spec)) {
    const step = spec.step ?? 1;
    const snapped = spec.min + Math.round((clamped - spec.min) / step) * step;
    return Math.min(spec.max, snapped);
  }
  if (spec.step === null || spec.log) return clamped;
  const places = Math.max(decimals(spec.step), decimals(spec.min));
  const snapped = spec.min + Math.round((clamped - spec.min) / spec.step) * spec.step;
  return Math.min(spec.max, Number(snapped.toFixed(places)));
}

/** Where on the range input (which is linear) a slider *value* sits. */
export function toPosition(spec: SliderSpec, value: number): number {
  return spec.log ? Math.log(value) : value;
}

/** The slider value at a position of the range input. */
export function fromPosition(spec: SliderSpec, position: number): number {
  return spec.log ? Math.exp(position) : position;
}

/** The value of a port as a number, or the slider's minimum when it holds none
 *  (an unset port arrives as "NotData"). */
export function sliderValue(spec: SliderSpec, raw: unknown): number {
  const n = typeof raw === "number" ? raw : Number(raw);
  return raw === null || raw === "" || Number.isNaN(n) ? spec.min : n;
}
