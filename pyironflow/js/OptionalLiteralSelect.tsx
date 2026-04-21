import React, { useState, useEffect } from "react";
import { Checkbox } from "./Checkbox";

export interface OptionalLiteralSelectProps {
  value:          string | null;
  options:        readonly string[];
  onChange:       (v: string | null, commit?: boolean) => void;
  highlighted?:   boolean;
  onHoverChange?: (state: boolean) => void;
  showCheckbox?:  boolean;
  mode?:          "select" | "input";
  inputType?:     string;
  style?:         React.CSSProperties;
  placeholder?:   string;
}

export const STYLE_VARS = {
  inputWidth:    80,
  inputHeight:   20,
  inputFontSize: 10,
  highlightColor:"#d0ebff",
};

// Strip surrounding quotes from a stored option value
const stripQ = (s: string): string =>
  s ? s.replace(/^(['"])(.*)\1$/, "$2") : s;

export const OptionalLiteralSelect: React.FC<OptionalLiteralSelectProps> = ({
  value,
  options,
  onChange,
  highlighted   = false,
  onHoverChange,
  showCheckbox  = true,
  mode          = "select",
  inputType     = "text",
  style,
  placeholder,
}) => {
  // Checkbox checked state: true when a value is actively set (not None)
  const [useValue, setUseValue] = useState(value !== null);

  // The currently selected / typed value (quotes stripped)
  const [selected, setSelected] = useState<string>(
    value !== null
      ? stripQ(value)
      : options.length > 0 ? stripQ(options[0]) : "",
  );

  // Sync with incoming prop changes
  useEffect(() => {
    setUseValue(value !== null);
    if (value !== null) {
      setSelected(stripQ(value));
    }
  }, [value]);

  // ── Checkbox toggle ───────────────────────────────────────────────
  const handleToggle = () => {
    const newChecked = !useValue;
    setUseValue(newChecked);
    if (!newChecked) {
      // Unchecked → send None
      onChange(null, true);
    } else {
      // Checked → send current selection
      const val = selected || stripQ(options[0] ?? "");
      setSelected(val);
      onChange(val, true);
    }
  };

  // ── Select change ─────────────────────────────────────────────────
  const handleSelectChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const newVal = e.target.value;
    if (newVal === "__default__") return; // placeholder — ignore
    setSelected(newVal);
    if (!showCheckbox || useValue) {
      onChange(newVal, true);
    }
  };

  // ── Text input change ─────────────────────────────────────────────
  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const newVal = e.target.value;
    setSelected(newVal);
    if (!showCheckbox || useValue) {
      onChange(newVal, false); // no commit yet — wait for blur/Enter
    }
  };

  const handleInputCommit = (val: string) => {
    const trimmed = val.trim();
    setSelected(trimmed);
    if (!showCheckbox || useValue) {
      onChange(trimmed, true);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      handleInputCommit((e.target as HTMLInputElement).value);
    }
  };

  const handleBlur = (e: React.FocusEvent<HTMLInputElement>) => {
    handleInputCommit(e.target.value);
  };

  // When unchecked, show the placeholder option in the select
  const selectValue =
    showCheckbox && !useValue ? "__default__" : stripQ(selected);

  return (
    <div
      onMouseEnter={() => onHoverChange?.(true)}
      onMouseLeave={() => onHoverChange?.(false)}
      style={{
        width:           STYLE_VARS.inputWidth,
        height:          STYLE_VARS.inputHeight,
        display:         "flex",
        alignItems:      "center",
        backgroundColor: highlighted ? STYLE_VARS.highlightColor : "white",
        border:          "1px solid #ccc",
        boxSizing:       "border-box",
        fontSize:        STYLE_VARS.inputFontSize,
        ...style,
      }}
    >
      {mode === "select" ? (
        <div style={{ position: "relative", flexGrow: 1, height: "100%" }}>
          <select
            className="nodrag"
            draggable={false}
            value={selectValue}
            onChange={handleSelectChange}
            disabled={showCheckbox && !useValue}
            style={{
              width:             "100%",
              height:            "100%",
              border:            "none",
              background:        "none",
              outline:           "none",
              padding:           "0 16px 0 4px",
              margin:            0,
              appearance:        "none",
              WebkitAppearance:  "none",
              MozAppearance:     "none",
              color:             showCheckbox && !useValue ? "#888" : "inherit",
              fontSize:          "inherit",
              cursor:            showCheckbox && !useValue ? "default" : "pointer",
            }}
          >
            {/* Placeholder shown when checkbox is unchecked */}
            {showCheckbox && (
              <option value="__default__" disabled>
                None
              </option>
            )}
            {options.map((opt) => {
              const clean = stripQ(opt);
              return (
                <option key={clean} value={clean}>
                  {clean}
                </option>
              );
            })}
          </select>
        </div>
      ) : (
        <input
          type={inputType}
          step={inputType === "number" ? "any" : undefined}
          className="nodrag"
          draggable={false}
          value={useValue ? stripQ(selected) : ""}
          placeholder={
            showCheckbox && !useValue
              ? (placeholder ?? "None")
              : (placeholder ?? "")
          }
          onChange={handleInputChange}
          onKeyDown={handleKeyDown}
          onBlur={handleBlur}
          style={{
            width:      "100%",
            height:     "100%",
            border:     "none",
            outline:    "none",
            padding:    "0 4px",
            margin:     0,
            background: "none",
            color:      showCheckbox && !useValue ? "#888" : "inherit",
            fontSize:   "inherit",
          }}
          disabled={showCheckbox && !useValue}
        />
      )}

      {/* Checkbox — only rendered when showCheckbox=true */}
      {showCheckbox && (
        <>
          <div style={{
            width:           "1px",
            height:          "100%",
            backgroundColor: "#ccc",
          }} />
          <Checkbox
            checked={useValue}
            inputHeight={STYLE_VARS.inputHeight}
            onToggle={handleToggle}
          />
        </>
      )}
    </div>
  );
};