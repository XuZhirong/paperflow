import { isPublicMode } from "../lib/runtime";
import { PopoverSurface } from "./MotionSurfaces";
import { RefreshGlyph } from "./CopyFeedbackButton";
import { ChevronDown, ChevronUp, X } from "lucide-react";
import { useId } from "react";
import { blurPointerClick } from "../lib/domUtils";
import { FOCUS_CATEGORY_LABELS } from "../lib/labels";
import type { FocusBlockItem, FocusCategory } from "../types/api";

export type FocusFilter = FocusCategory | "all";
const FILTERS: ReadonlyArray<{ value: FocusFilter; label: string }> = [
  { value: "all", label: "全部" },
  { value: "core_innovation", label: "创新" },
  { value: "key_method", label: "方法" },
  { value: "key_result", label: "结果" },
  { value: "limitation", label: "局限" },
];

export function FocusHud({ items, allItems, index, filter, loading, onFilter, onPick, onStep, onRefresh, onExit }: {
  items: FocusBlockItem[];
  allItems: FocusBlockItem[];
  index: number;
  filter: FocusFilter;
  loading: boolean;
  onFilter: (value: FocusFilter) => void;
  onPick: (blockId: string) => void;
  onStep: (delta: -1 | 1) => void;
  onRefresh: () => void;
  onExit: () => void;
}) {
  const filterId = useId();
  return (
    <PopoverSurface offsetY={5} className="pf-focus-hud-wrap" role="region" aria-label="重点聚光灯导航">
      <div className="pf-focus-hud pf-optical-glass">
        <output className="pf-focus-count" aria-label="当前重点">{index + 1} / {items.length}</output>
        <div className="pf-focus-filters" role="group" aria-label="重点类别">
          {FILTERS.map(({ value, label }) => (
            <button key={value} type="button" aria-pressed={value === filter}
              className={`pf-micro-action pf-pigment-${value}`} title={value === "all" ? "全部重点" : FOCUS_CATEGORY_LABELS[value]}
              disabled={value !== "all" && !allItems.some((item) => item.category === value)}
              onClick={(event) => { blurPointerClick(event); onFilter(value); }}>
              {value !== "all" && <span aria-hidden="true" />}<span>{label}</span>
            </button>
          ))}
        </div>
        <label className="pf-focus-heat" htmlFor={filterId} title="定位重点">
          <span aria-hidden="true" className="pf-focus-heat-segments">
            {items.map((item, i) => (
              <i key={item.block_id} className={`pf-pigment-${item.category}${i === index ? " current" : ""}`} />
            ))}
          </span>
          <input id={filterId} type="range" min={0} max={Math.max(0, items.length - 1)} value={Math.max(0, index)}
            aria-label="定位重点" aria-valuetext={`${index + 1} / ${items.length}`}
            onChange={(event) => {
              const item = items[Number(event.target.value)];
              if (item) onPick(item.block_id);
            }} />
        </label>
        <div className="pf-focus-nav">
          <button type="button" className="pf-icon-btn" title="上一处重点 (K)" aria-label="上一处重点" onClick={() => onStep(-1)}><ChevronUp size={14} /></button>
          <button type="button" className="pf-icon-btn" title="下一处重点 (J)" aria-label="下一处重点" onClick={() => onStep(1)}><ChevronDown size={14} /></button>
          {!isPublicMode() && <button type="button" className="pf-icon-btn" title="重新提炼重点" aria-label="重新提炼重点" disabled={loading} onClick={onRefresh}><RefreshGlyph loading={loading} size={12} /></button>}
          <button type="button" className="pf-icon-btn" aria-label="退出重点聚光灯" onClick={onExit}><X size={13} /><kbd>Esc</kbd></button>
        </div>
      </div>
    </PopoverSurface>
  );
}
