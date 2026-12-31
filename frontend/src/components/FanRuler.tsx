import { useSyncExternalStore, type CSSProperties } from "react";
import type { FanFocus } from "../hooks/useOverlapFan";

export function FanRuler({ papers, focus, onMove }: {
  papers: readonly { id: string; title: string }[];
  focus: FanFocus;
  onMove: (index: number) => void;
}) {
  const focalIndex = useSyncExternalStore(focus.subscribe, focus.getIndex);
  if (papers.length < 5) return null;
  const count = Math.min(24, papers.length);
  const sampled = Array.from({ length: count }, (_, i) => Math.round(i * (papers.length - 1) / (count - 1)));
  const activeTick = sampled.reduce((nearest, index) => Math.abs(index - focalIndex) < Math.abs(nearest - focalIndex) ? index : nearest);
  return (
    <nav className="pf-fan-ruler" aria-label="论文位置索引" style={{ "--pf-fan-tick-count": count } as CSSProperties}>
      {sampled.map((index) => {
        const { id, title } = papers[index]!;
        return (
          <button key={id} type="button" aria-label={`定位论文：${title}`}
            aria-current={index === activeTick ? "location" : undefined} onClick={() => onMove(index)}>
            <span className="pf-fan-tick" aria-hidden="true" />
            <span className="pf-fan-ruler-label" aria-hidden="true">{title}</span>
          </button>
        );
      })}
    </nav>
  );
}
