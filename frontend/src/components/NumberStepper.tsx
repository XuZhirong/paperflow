import { Minus, Plus } from "lucide-react";
import { useEffect, useRef, useState } from "react";

export interface NumberStepperProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  ariaLabel?: string;
  disabled?: boolean;
}

function clamp(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, n));
}

export function NumberStepper({
  value,
  min,
  max,
  step = 1,
  onChange,
  ariaLabel,
  disabled = false,
}: NumberStepperProps) {
  const [textValue, setTextValue] = useState<string>(String(value));
  const [focused, setFocused] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!focused) {
      setTextValue(String(value));
    }
  }, [value, focused]);

  const parsedCurrent = Number.parseInt(textValue, 10);
  const effectiveNum = Number.isNaN(parsedCurrent) ? value : parsedCurrent;

  const commit = (raw: string = textValue) => {
    const parsed = Number.parseInt(raw, 10);
    const next = Number.isNaN(parsed) ? clamp(value, min, max) : clamp(parsed, min, max);
    setTextValue(String(next));
    if (next !== value) {
      onChange(next);
    }
  };

  const stepBy = (delta: number) => {
    if (disabled) return;
    const base = Number.isNaN(parsedCurrent) ? value : parsedCurrent;
    const next = clamp(base + delta, min, max);
    setTextValue(String(next));
    if (next !== value) {
      onChange(next);
    }
  };

  const canDecrement = !disabled && effectiveNum > min;
  const canIncrement = !disabled && effectiveNum < max;

  return (
    <div className={`pf-stepper ${disabled ? "disabled" : ""}`}>
      <button
        type="button"
        className="pf-stepper-btn"
        disabled={!canDecrement}
        aria-label={ariaLabel ? `减少${ariaLabel}` : "减少"}
        onClick={() => stepBy(-step)}
      >
        <Minus size={13} strokeWidth={2} />
      </button>

      <input
        ref={inputRef}
        type="text"
        inputMode="numeric"
        pattern="[0-9]*"
        aria-label={ariaLabel}
        disabled={disabled}
        className="pf-stepper-input"
        value={textValue}
        onFocus={(e) => {
          setFocused(true);
          e.currentTarget.select();
        }}
        onChange={(e) => {
          const raw = e.target.value;
          // Strictly reject non-integer characters/pastes (e.g. "1.5", "-2", "abc")
          if (!/^\d*$/.test(raw)) return;
          setTextValue(raw);
          if (raw !== "") {
            const parsed = Number.parseInt(raw, 10);
            if (!Number.isNaN(parsed) && parsed >= min && parsed <= max && parsed !== value) {
              onChange(parsed);
            }
          }
        }}
        onBlur={() => {
          setFocused(false);
          commit();
        }}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === "Enter") {
            e.preventDefault();
            commit();
            inputRef.current?.blur();
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            stepBy(step);
          } else if (e.key === "ArrowDown") {
            e.preventDefault();
            stepBy(-step);
          }
        }}
      />

      <button
        type="button"
        className="pf-stepper-btn"
        disabled={!canIncrement}
        aria-label={ariaLabel ? `增加${ariaLabel}` : "增加"}
        onClick={() => stepBy(step)}
      >
        <Plus size={13} strokeWidth={2} />
      </button>
    </div>
  );
}
