import { Check } from "lucide-react";
import { useId, useRef } from "react";
import { useFolioMotion } from "../hooks/useFolioMotion";
import type { FolioPhase } from "../lib/folioField";
import { formatFullEta } from "../lib/progressEta";

interface PaperProcessingCanvasProps {
  title: string;
  titleLang: "en" | "zh-CN";
  seedKey?: string;
  pct: number;
  compactEta: string;
  phase: FolioPhase;
  onFinish?: () => void;
}

export default function PaperProcessingCanvas({ title, titleLang, seedKey, pct, compactEta, phase, onFinish }: PaperProcessingCanvasProps) {
  const id = useId();
  const canvas = useRef<HTMLCanvasElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const index = useRef<HTMLDivElement>(null);
  const colophon = useRef<HTMLDivElement>(null);
  const completing = phase === "completing";
  const titleParts = titleLang === "zh-CN" ? title.split(/(\uFF1A)/) : [title];
  const progress = completing ? 100 : Math.max(0, Math.min(99, Number.isFinite(pct) ? pct : 0));
  const rounded = Math.round(progress);
  const digits = String(rounded);
  const timing = compactEta.replace(/^约 (\d+) 秒$/, (label, value: string) => {
    const seconds = Number(value), remainder = seconds % 60;
    return seconds < 60 ? label : `约 ${Math.floor(seconds / 60)} 分${remainder ? ` ${remainder} 秒` : "钟"}`;
  });
  const eta = progress >= 95 ? "即将呈现\u2026" : formatFullEta(timing) || "正在为您准备精读";
  useFolioMotion(canvas, heading, index, colophon, { progress, phase, seedKey: seedKey ?? title });

  return (
    <section
      className={`pf-processing-canvas${completing ? " is-completing" : ""}`}
      aria-labelledby={`${id}-title`}
      onClick={onFinish}
    >
      <canvas className="pf-folio-field" ref={canvas} aria-hidden="true" />
      <h1 ref={heading} className="pf-folio-title" id={`${id}-title`} lang={titleLang} title={title}>
        {titleParts.map((part, i) => part === "\uFF1A"
          ? <span key={i} className="pf-folio-title-colon">{part}</span>
          : part)}
      </h1>
      <div ref={index} className="pf-folio-percent" role="progressbar" aria-label="论文准备进度"
        aria-valuenow={rounded} aria-valuemin={0} aria-valuemax={100}>
        <span className="pf-folio-dot" aria-hidden="true" />
        <span className="pf-folio-reading" aria-hidden="true">
          {Array.from(digits, (digit, i) => (
            <span className="pf-folio-digit" key={digits.length - i}><span key={digit}>{digit}</span></span>
          ))}
          <span className="pf-folio-unit">%</span>
        </span>
      </div>
      <div ref={colophon} className="pf-folio-eta">
        <span className="pf-folio-eta-wait" aria-hidden={completing}>{eta}</span>
        <span className="pf-folio-eta-ready" role="status">
          {completing && <><Check size={13} aria-hidden="true" />精读已就绪</>}
        </span>
      </div>
    </section>
  );
}
