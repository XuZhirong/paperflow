import { m } from "motion/react";
import { MOTION, usePrefersReducedMotion } from "../lib/motion";
import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { splitSectionLabel } from "../lib/labels";
import type { TocItem } from "../types/api";

export const READER_TOC_ID = "reader-toc";

export function useReaderTocLayout(centerPane: HTMLElement | null) {
  const [layout, setLayout] = useState<{ docked: boolean; override: boolean | null }>({
    docked: false,
    override: null,
  });

  useLayoutEffect(() => {
    if (!centerPane) return;
    function update(width: number) {
      setLayout((current) => {
        const docked = width >= (current.docked ? 1160 : 1180);
        return current.docked === docked ? current : { docked, override: null };
      });
    }

    update(centerPane.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) update(entry.contentRect.width);
    });
    observer.observe(centerPane);
    return () => observer.disconnect();
  }, [centerPane]);

  const setTocOpen = useCallback((open: boolean | null) => {
    setLayout((current) => current.override === open ? current : { ...current, override: open });
  }, []);

  return { tocDocked: layout.docked, tocOpen: layout.override ?? layout.docked, setTocOpen };
}

interface ReaderTocNavProps {
  items: readonly TocItem[];
  activeSectionId: string | null;
  docked: boolean;
  open: boolean;
  onJumpToBlock: (blockId: string) => void;
  onClose: () => void;
}

export function ReaderTocNav({ items, activeSectionId, docked, open, onJumpToBlock, onClose }: ReaderTocNavProps) {
  const navRef = useRef<HTMLElement>(null);
  const reduced = usePrefersReducedMotion();

  useLayoutEffect(() => {
    if (docked || !open) return;
    const nav = navRef.current;
    const first = nav?.querySelector<HTMLButtonElement>("button:enabled");
    const active = nav?.querySelector<HTMLButtonElement>('[aria-current="location"]:enabled');
    (active ?? first ?? nav)?.focus({ preventScroll: true });
  }, [docked, open]);

  useLayoutEffect(() => {
    if (!open) return;
    const nav = navRef.current;
    const active = nav?.querySelector<HTMLElement>('[aria-current="location"]');
    if (!nav || !active) return;
    const viewport = nav.getBoundingClientRect();
    const item = active.getBoundingClientRect();
    if (item.top < viewport.top + 6) nav.scrollTop += item.top - viewport.top - 6;
    else if (item.bottom > viewport.bottom - 6) nav.scrollTop += item.bottom - viewport.bottom + 6;
  }, [activeSectionId, open, docked, items]);

  return (
    <>
      {!docked && <button type="button" className="pf-toc-scrim pf-transition-scrim" tabIndex={-1}
        aria-label="关闭目录" data-open={open || undefined} inert={!open} onClick={onClose} />}
      <div className={`pf-toc-slot ${docked ? "is-docked" : "is-drawer"}${open ? " is-open" : ""}`} inert={!open}>
        <div className="pf-toc-surface">
        <nav id={READER_TOC_ID} aria-label="论文目录" className="pf-reader-toc" ref={navRef} tabIndex={-1}>
          {items.map((item) => {
            const heading = splitSectionLabel(item.title_zh || item.title_en);
            const number = heading.number || splitSectionLabel(item.title_en).number;
            const level = Math.max(1, Math.min(4, item.level));
            return (
              <button key={item.section_id} type="button" className={`pf-toc-item level-${level}`}
                aria-current={item.section_id === activeSectionId ? "location" : undefined}
                title={item.title_zh || item.title_en}
                disabled={!item.first_block_id}
                onClick={() => {
                  if (!item.first_block_id) return;
                  onJumpToBlock(item.first_block_id);
                  if (!docked) onClose();
                }}>
                {item.section_id === activeSectionId && <m.span aria-hidden="true" className="pf-toc-active-rule"
                  layoutId={reduced ? undefined : "reader-toc-active"} transition={MOTION.spatialSpring} />}
                {number && <span className="pf-toc-num">{number}</span>}
                <span>{heading.title}</span>
              </button>
            );
          })}
        </nav>
        </div>
      </div>
    </>
  );
}
