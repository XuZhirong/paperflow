import { PopoverSurface } from "./MotionSurfaces";
import { AnimatePresence } from "motion/react";
import { Check, ChevronDown, X } from "lucide-react";
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import type { ModelInfo } from "../types/api";

export interface ModelComboboxProps {
  value: string;
  onChange: (value: string) => void;
  models: ModelInfo[];
  placeholder?: string;
  allowInherit?: boolean;
  inheritLabel?: string;
  id?: string;
  ariaLabel?: string;
  disabled?: boolean;
}

interface ComboboxOption {
  key: string;
  kind: "inherit" | "model" | "custom";
  value: string;
  label: string;
  ownedBy?: string;
}

interface MenuCoords {
  left: number;
  top?: number;
  bottom?: number;
  width: number;
  maxHeight: number;
  placement: "bottom" | "top";
}

export function ModelCombobox({
  value,
  onChange,
  models,
  placeholder = "选择或输入模型名称",
  allowInherit = false,
  inheritLabel = "沿用主力模型（默认）",
  id,
  ariaLabel,
  disabled = false,
}: ModelComboboxProps) {
  const [open, setOpen] = useState(false);
  const [filterActive, setFilterActive] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const [coords, setCoords] = useState<MenuCoords | null>(null);

  const listboxId = useId();
  const triggerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const trimmedValue = value.trim();
  const query = filterActive ? trimmedValue.toLowerCase() : "";

  const options = useMemo<ComboboxOption[]>(() => {
    const list: ComboboxOption[] = [];

    if (
      allowInherit &&
      (!query ||
        inheritLabel.toLowerCase().includes(query) ||
        "默认".includes(query) ||
        "沿用".includes(query))
    ) {
      list.push({
        key: "__inherit__",
        kind: "inherit",
        value: "",
        label: inheritLabel,
      });
    }

    const filteredModels = query
      ? models.filter(
          (m) =>
            m.id.toLowerCase().includes(query) ||
            (m.owned_by && m.owned_by.toLowerCase().includes(query)),
        )
      : models;

    for (const m of filteredModels) {
      list.push({
        key: `model:${m.id}`,
        kind: "model",
        value: m.id,
        label: m.id,
        ownedBy: m.owned_by || undefined,
      });
    }

    const exactInModels = models.some((m) => m.id === trimmedValue);
    if (trimmedValue && !exactInModels) {
      list.push({
        key: `custom:${trimmedValue}`,
        kind: "custom",
        value: trimmedValue,
        label: `使用自定义模型：「${trimmedValue}」`,
      });
    }

    return list;
  }, [allowInherit, inheritLabel, models, query, trimmedValue]);

  const updateCoords = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const gap = 6;
    const margin = 12;

    const maxAllowedWidth = Math.max(140, vw - margin * 2);
    const width = Math.min(rect.width, maxAllowedWidth);
    const left = Math.round(Math.max(margin, Math.min(rect.left, vw - width - margin)));

    const spaceBelow = Math.max(0, vh - rect.bottom - gap - margin);
    const spaceAbove = Math.max(0, rect.top - gap - margin);
    const maxViewportHeight = Math.max(80, vh - margin * 2);
    const capMax = Math.min(280, maxViewportHeight);

    const measuredContentHeight = menuRef.current
      ? menuRef.current.scrollHeight + 2
      : Math.min(capMax, Math.max(72, options.length * 36 + (models.length === 0 ? 52 : 16)));
    const desiredHeight = Math.min(capMax, measuredContentHeight);

    const preferTop = spaceBelow < desiredHeight && spaceAbove > spaceBelow;

    let next: MenuCoords;
    if (preferTop) {
      const avail = Math.min(capMax, spaceAbove);
      if (avail >= 80) {
        next = {
          left,
          bottom: Math.round(Math.max(margin, vh - rect.top + gap)),
          width: Math.round(width),
          maxHeight: Math.floor(avail),
          placement: "top",
        };
      } else {
        const clampedMax = Math.floor(Math.min(capMax, maxViewportHeight));
        next = {
          left,
          top: margin,
          width: Math.round(width),
          maxHeight: clampedMax,
          placement: "top",
        };
      }
    } else {
      const avail = Math.min(capMax, spaceBelow);
      if (avail >= 80) {
        next = {
          left,
          top: Math.round(Math.max(margin, rect.bottom + gap)),
          width: Math.round(width),
          maxHeight: Math.floor(avail),
          placement: "bottom",
        };
      } else {
        const clampedMax = Math.floor(Math.min(capMax, maxViewportHeight));
        next = {
          left,
          top: Math.round(Math.max(margin, vh - clampedMax - margin)),
          width: Math.round(width),
          maxHeight: clampedMax,
          placement: "bottom",
        };
      }
    }

    setCoords((prev) =>
      prev &&
      prev.left === next.left &&
      prev.top === next.top &&
      prev.bottom === next.bottom &&
      prev.width === next.width &&
      prev.maxHeight === next.maxHeight &&
      prev.placement === next.placement
        ? prev
        : next,
    );
  }, [options.length, models.length]);

  const hasMountedCoords = Boolean(coords);
  useLayoutEffect(() => {
    if (!open) return;
    updateCoords();
  }, [open, updateCoords, options.length, hasMountedCoords]);

  // Reposition smoothly on scroll (closing if scrolled outside clipping modal container or viewport)
  useEffect(() => {
    if (!open) return;
    const handleReposition = () => {
      const el = triggerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.bottom <= 0 || rect.top >= window.innerHeight) {
        setOpen(false);
        setFilterActive(false);
        return;
      }
      const clipContainer = el.closest(".pf-modal-body") as HTMLElement | null;
      if (clipContainer) {
        const clipRect = clipContainer.getBoundingClientRect();
        if (rect.bottom <= clipRect.top || rect.top >= clipRect.bottom) {
          setOpen(false);
          setFilterActive(false);
          return;
        }
      }
      updateCoords();
    };
    window.addEventListener("scroll", handleReposition, true);
    window.addEventListener("resize", handleReposition);
    return () => {
      window.removeEventListener("scroll", handleReposition, true);
      window.removeEventListener("resize", handleReposition);
    };
  }, [open, updateCoords]);

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !triggerRef.current?.contains(target) &&
        !menuRef.current?.contains(target)
      ) {
        setOpen(false);
        setFilterActive(false);
      }
    };
    document.addEventListener("mousedown", onMouseDown);
    return () => document.removeEventListener("mousedown", onMouseDown);
  }, [open]);

  // Capture-phase ESC closes ONLY this combobox, never the enclosing Settings modal
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        setOpen(false);
        setFilterActive(false);
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open]);

  // Keep activeIndex in sync when opening or when filtered options change
  useEffect(() => {
    if (!open) return;
    if (options.length === 0) {
      setActiveIndex(-1);
      return;
    }
    if (!filterActive) {
      const selectedIdx = options.findIndex((o) =>
        o.kind === "inherit" ? trimmedValue === "" : o.value === trimmedValue,
      );
      setActiveIndex(selectedIdx >= 0 ? selectedIdx : 0);
    } else {
      setActiveIndex(0);
    }
  }, [open, filterActive, options, trimmedValue]);

  // Scroll highlighted option into view during keyboard navigation
  useEffect(() => {
    if (!open || activeIndex < 0 || !menuRef.current) return;
    const item = menuRef.current.querySelector(
      `[data-combobox-idx="${activeIndex}"]`,
    ) as HTMLElement | null;
    item?.scrollIntoView({ block: "nearest" });
  }, [open, activeIndex]);

  const selectOption = useCallback(
    (opt: ComboboxOption) => {
      onChange(opt.value);
      setOpen(false);
      setFilterActive(false);
      inputRef.current?.focus();
    },
    [onChange],
  );

  const handleInputKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setFilterActive(false);
      } else if (options.length > 0) {
        setActiveIndex((prev) => (prev + 1) % options.length);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setFilterActive(false);
      } else if (options.length > 0) {
        setActiveIndex((prev) => (prev <= 0 ? options.length - 1 : prev - 1));
      }
    } else if (e.key === "Enter") {
      if (open && activeIndex >= 0 && options[activeIndex]) {
        e.preventDefault();
        selectOption(options[activeIndex]);
      } else if (open) {
        e.preventDefault();
        setOpen(false);
        setFilterActive(false);
      }
    } else if (e.key === "Tab" && open) {
      setOpen(false);
      setFilterActive(false);
    }
  };

  const activeOptionId =
    open && activeIndex >= 0 && options[activeIndex]
      ? `${listboxId}-opt-${activeIndex}`
      : undefined;

  return (
    <div className={`pf-combobox ${open ? "open" : ""}`} ref={triggerRef}>
      <input
        ref={inputRef}
        id={id}
        type="text"
        role="combobox"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-autocomplete="list"
        aria-controls={open ? listboxId : undefined}
        aria-activedescendant={activeOptionId}
        autoComplete="off"
        spellCheck={false}
        disabled={disabled}
        className={`pf-input pf-combobox-input ${value ? "has-clear" : ""}`}
        value={value}
        placeholder={placeholder}
        onFocus={() => {
          if (!disabled) {
            setOpen(true);
            setFilterActive(false);
          }
        }}
        onClick={() => {
          if (!disabled && !open) {
            setOpen(true);
            setFilterActive(false);
          }
        }}
        onBlur={(e) => {
          const nextFocused = e.relatedTarget as Node | null;
          if (
            nextFocused &&
            (triggerRef.current?.contains(nextFocused) || menuRef.current?.contains(nextFocused))
          ) {
            return;
          }
          setOpen(false);
          setFilterActive(false);
        }}
        onChange={(e) => {
          onChange(e.target.value);
          setOpen(true);
          setFilterActive(true);
        }}
        onKeyDown={handleInputKeyDown}
      />

      <div className="pf-combobox-controls">
        {value && !disabled && (
          <button
            type="button"
            className="pf-combobox-clear"
            tabIndex={-1}
            aria-label="清空模型输入"
            title="清空"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => {
              onChange("");
              setFilterActive(false);
              setOpen(true);
              inputRef.current?.focus();
            }}
          >
            <X size={12.5} />
          </button>
        )}
        <button
          type="button"
          className="pf-combobox-toggle"
          tabIndex={-1}
          disabled={disabled}
          aria-label={open ? "收起模型列表" : "展开模型列表"}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => {
            if (open) {
              setOpen(false);
              setFilterActive(false);
            } else {
              setOpen(true);
              setFilterActive(false);
              inputRef.current?.focus();
            }
          }}
        >
          <ChevronDown
            size={14}
            className={`pf-combobox-chevron ${open ? "open" : ""}`}
          />
        </button>
      </div>

      {createPortal(
        <AnimatePresence>
        {open && coords && <PopoverSurface offsetY={coords.placement === "top" ? 5 : -5}
            ref={menuRef}
            id={listboxId}
            role="listbox"
            data-pf-combobox-open="true"
            className={`pf-combobox-menu placement-${coords.placement}`}
            onClick={(e) => e.stopPropagation()}
            style={{
              transformOrigin: coords.placement === "top" ? "bottom center" : "top center",
              left: coords.left,
              top: coords.top,
              bottom: coords.bottom,
              width: coords.width,
              maxHeight: coords.maxHeight,
            }}
          >
            {options.map((opt, idx) => {
              const isSelected =
                opt.kind === "inherit"
                  ? trimmedValue === ""
                  : opt.kind === "model" && trimmedValue === opt.value;
              const isHighlighted = idx === activeIndex;

              return (
                <button
                  key={opt.key}
                  id={`${listboxId}-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  data-combobox-idx={idx}
                  className={`pf-combobox-option ${isHighlighted ? "highlighted" : ""} ${isSelected ? "selected" : ""} ${opt.kind === "inherit" ? "is-inherit" : ""} ${opt.kind === "custom" ? "is-custom" : ""}`}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => selectOption(opt)}
                >
                  <span className="pf-combobox-option-check" aria-hidden="true">
                    {isSelected && <Check size={13} strokeWidth={2.2} />}
                  </span>
                  <span className="pf-combobox-option-label" title={opt.label}>
                    {opt.label}
                  </span>
                  {opt.ownedBy && (
                    <span className="pf-combobox-option-owner">{opt.ownedBy}</span>
                  )}
                </button>
              );
            })}

            {models.length === 0 && (
              <div className="pf-combobox-hint">
                点击右上角「测试连接并获取模型」自动拉取，或直接输入模型名
              </div>
            )}
          </PopoverSurface>}
        </AnimatePresence>,
        document.body,
        )}
    </div>
  );
}
