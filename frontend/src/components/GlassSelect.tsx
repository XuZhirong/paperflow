import { Check, ChevronDown } from "lucide-react";
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";

const MAX_POPUP_HEIGHT = 320;

export function GlassSelect<T extends string>({ label, placeholder, value, options, onChange, align = "right", className, appearance = "glass" }: {
  label: string;
  placeholder?: string;
  value: T | null;
  options: ReadonlyArray<{ value: T; label: string; count?: number }>;
  onChange: (value: T) => void;
  align?: "left" | "right";
  className?: string;
  appearance?: "glass" | "paper";
}) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(0);
  const [position, setPosition] = useState<CSSProperties | null>(null);
  const [open, setOpen] = useState(false);
  const selected = options.findIndex((option) => option.value === value);
  const triggerLabel = options[selected]?.label ?? placeholder ?? options[0]?.label ?? "";
  const dismiss = (restore: boolean) => {
    setOpen(false);
    if (restore) trigger.current?.focus({ preventScroll: true });
  };

  useLayoutEffect(() => {
    const popup = list.current;
    if (!open || !popup) return;
    const dialog = popup.closest("dialog");
    popup.setAttribute("popover", "manual");
    try {
      popup.showPopover();
    } catch {
      // Keep the fallback in the modal's focus scope, but lift its clipping and fixed containing block.
      popup.removeAttribute("popover");
      dialog?.classList.add("pf-dialog-menu-fallback");
    }
    popup.focus({ preventScroll: true });
    return () => {
      if (popup.hasAttribute("popover") && popup.matches(":popover-open")) popup.hidePopover();
      dialog?.classList.remove("pf-dialog-menu-fallback");
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!list.current?.contains(event.target as Node) && !trigger.current?.contains(event.target as Node)) {
        dismiss(false);
      }
    };
    const scroll = (event: Event) => {
      const target = event.target;
      if (event.type === "resize" || target === window ||
        (target instanceof Node && target.contains(trigger.current))) dismiss(false);
    };
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("resize", scroll);
    window.addEventListener("scroll", scroll, true);
    return () => {
      window.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("resize", scroll);
      window.removeEventListener("scroll", scroll, true);
    };
  }, [open]);

  useEffect(() => {
    if (open) list.current?.children[active]?.scrollIntoView?.({ block: "nearest" });
  }, [open, active]);

  const show = () => {
    const rect = trigger.current?.getBoundingClientRect();
    if (!rect || !options.length) return;
    const width = Math.min(window.innerWidth - 16, Math.max(rect.width, 138));
    const anchor = align === "left" ? rect.left : rect.right - width;
    const left = Math.max(8, Math.min(anchor, window.innerWidth - width - 8));
    const spaceAbove = rect.top - 13;
    const spaceBelow = window.innerHeight - rect.bottom - 13;
    const estimatedHeight = Math.min(MAX_POPUP_HEIGHT, 50 * options.length + 10);
    const above = spaceBelow < estimatedHeight && spaceAbove > spaceBelow;
    setActive(Math.max(0, selected));
    setOpen(true);
    setPosition({
      left, width, maxHeight: Math.max(0, Math.min(MAX_POPUP_HEIGHT, above ? spaceAbove : spaceBelow)),
      ...(above ? { bottom: window.innerHeight - rect.top + 5 } : { top: rect.bottom + 5 }),
    });
  };

  const choose = (index: number) => {
    const option = options[index];
    if (option) onChange(option.value);
    dismiss(true);
  };
  // Keep the popup above clipped forms and inside a native dialog's top layer.
  const portal = trigger.current?.closest("dialog") ?? document.body;
  return (
    <>
      <button ref={trigger} type="button" className={`pf-glass-select${className ? ` ${className}` : ""}`}
        aria-label={`${label}：${triggerLabel}`}
        aria-haspopup="listbox" aria-expanded={open} aria-controls={open ? id : undefined} disabled={!options.length}
        onClick={() => open ? dismiss(true) : show()} onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            show();
          }
        }}>
        <span>{triggerLabel}</span><ChevronDown size={12} />
      </button>
      {position && createPortal(
        <div ref={list} id={id} popover="manual" inert={!open}
          data-open={open || undefined} data-placement={position.bottom === undefined ? "below" : "above"}
          data-align={align}
          className={`pf-glass-select-list ${appearance === "paper" ? "pf-select-paper-list" : "pf-optical-glass"}`}
          style={position}
          role="listbox" aria-label={label} tabIndex={-1} aria-activedescendant={`${id}-${active}`}
          onBlur={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget) && event.relatedTarget !== trigger.current) dismiss(false);
          }}
          onKeyDown={(event) => {
            const key = event.key;
            if (key === "Tab") { dismiss(true); return; }
            if (["Escape", "ArrowUp", "ArrowDown", "Home", "End", "Enter", " "].includes(key)) {
              event.preventDefault();
              event.stopPropagation();
              if (key === "Escape") dismiss(true);
              else if (key === "Enter" || key === " ") choose(active);
              else if (key === "Home" || key === "End") setActive(key === "Home" ? 0 : options.length - 1);
              else setActive((index) => (index + (key === "ArrowDown" ? 1 : -1) + options.length) % options.length);
            }
          }}>
          {options.map((option, index) => (
            <div id={`${id}-${index}`} key={option.value} role="option" aria-selected={value === option.value}
              className={index === active ? "active" : ""} onPointerMove={() => setActive(index)} onClick={() => choose(index)}>
              <span>{option.label}</span>
              {option.count !== undefined && <small className="pf-select-option-count">{option.count}</small>}
              {value === option.value && <Check size={12} aria-hidden="true" />}
            </div>
          ))}
        </div>, portal,
      )}
    </>
  );
}
