import { m } from "motion/react";
import { blurPointerClick } from "../lib/domUtils";

import { MOTION, usePrefersReducedMotion } from "../lib/motion";

export function SegmentedControl<T extends string>({
  id, label, options, value, onChange, className = "", tabs = false,
}: {
  id: string;
  label: string;
  options: ReadonlyArray<{
    value: T; label: string; disabled?: boolean; title?: string; panelId?: string; badge?: string | number;
  }>;
  value: T;
  onChange: (value: T) => void;
  className?: string;
  tabs?: boolean;
}) {
  const reduced = usePrefersReducedMotion();
  return (
    <div className={`pf-liquid-seg pf-motion-seg ${className}`} role={tabs ? "tablist" : "group"} aria-label={label}
      onKeyDown={tabs ? (event) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
        const buttons = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>("button:enabled"));
        const index = buttons.indexOf(event.target as HTMLButtonElement);
        if (index === -1) return;
        event.preventDefault();
        const step = event.key === "ArrowLeft" ? -1 : 1;
        const next = event.key === "Home" ? 0 : event.key === "End" ? buttons.length - 1 :
          (index + step + buttons.length) % buttons.length;
        buttons[next]?.focus();
        buttons[next]?.click();
      } : undefined}>
      {options.map((option) => (
        <button
          key={option.value}
          id={tabs ? `${id}-${option.value}` : undefined}
          aria-controls={option.panelId}
          type="button"
          className={`pf-liquid-seg-btn ${value === option.value ? "active" : ""}`}
          role={tabs ? "tab" : undefined}
          aria-selected={tabs ? value === option.value : undefined}
          aria-pressed={tabs ? undefined : value === option.value}
          tabIndex={tabs && value !== option.value ? -1 : undefined}
          disabled={option.disabled}
          title={option.title}
          onClick={(event) => {
            blurPointerClick(event);
            onChange(option.value);
          }}
        >
          {value === option.value && (
            <m.span className="pf-motion-seg-thumb" layoutId={reduced ? undefined : id} transition={MOTION.spatialSpring} />
          )}
          <span className="pf-motion-seg-label">{option.label}</span>
          {option.badge != null && <span className="pf-motion-seg-badge" aria-hidden="true">{option.badge}</span>}
        </button>
      ))}
    </div>
  );
}
