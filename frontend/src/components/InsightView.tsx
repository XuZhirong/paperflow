import { ArrowUpRight, BookmarkPlus, MessageSquare } from "lucide-react";
import { memo, useEffect, useState, type CSSProperties, type ReactNode } from "react";
import { renderInlineMathText, renderMarkdownWithMath } from "../lib/markdown";
import type {
  InsightAnchor, InsightReadingPointer, InsightRealityItem, InsightVisual, PaperInsight,
} from "../types/api";

interface InsightViewProps {
  insight: PaperInsight;
  diagram: ReactNode;
  resolveAnchorBlock: (anchor: InsightAnchor) => string | null;
  onJumpToBlock: (blockId: string) => void;
  onAsk?: (question: string, anchors: InsightAnchor[]) => void;
  asking: boolean;
  onSave: (quote: string, noteMd: string, anchors: InsightAnchor[]) => void;
  savingNote: boolean;
  animateAblation?: boolean;
  onAblationShown?: () => void;
}

const REALITY_LABELS: Record<InsightRealityItem["kind"], string> = {
  strength: "成立",
  caveat: "存疑",
};
const READING_ADVICE = "阅读建议";
const chartNumber = new Intl.NumberFormat("en", { maximumSignificantDigits: 8, useGrouping: false });

function headingText(text: string) {
  return text.trim().replace(/。+$/, "");
}

const Inline = memo(function Inline({ text }: { text: string }) {
  return <span dangerouslySetInnerHTML={{ __html: renderInlineMathText(text) }} />;
});

const Prose = memo(function Prose({ text }: { text: string }) {
  return text.trim() ? <div className="pf-ix-prose" dangerouslySetInnerHTML={{ __html: renderMarkdownWithMath(text) }} /> : null;
});

type JumpProps = Pick<InsightViewProps, "resolveAnchorBlock" | "onJumpToBlock">;

function anchorLabel(anchor: InsightAnchor, blockId: string | null) {
  return anchor.label.trim() || anchor.section_id?.trim() || (blockId ? "查看原文" : "");
}

function Anchor({ anchor, compact, resolveAnchorBlock, onJumpToBlock }: JumpProps & { anchor: InsightAnchor; compact?: boolean }) {
  const id = resolveAnchorBlock(anchor);
  const label = anchorLabel(anchor, id);
  if (!label) return null;
  if (compact) return id ? (
    <button type="button" className="pf-ix-chip pf-ix-anchor pf-ix-inline-cite"
      title={label} aria-label={label} onClick={() => onJumpToBlock(id)}>§</button>
  ) : <span className="pf-ix-chip pf-ix-inline-cite" title={label} aria-label={label}>§</span>;
  return id ? (
    <button type="button" className="pf-ix-chip pf-ix-anchor" onClick={() => onJumpToBlock(id)}>
      <Inline text={label} /><ArrowUpRight size={11} aria-hidden="true" />
    </button>
  ) : <span className="pf-ix-chip"><Inline text={label} /></span>;
}

function Anchors({ anchors, ...jump }: JumpProps & { anchors: InsightAnchor[] }) {
  const visible = anchors.filter((anchor) => anchorLabel(anchor, jump.resolveAnchorBlock(anchor)));
  return visible.length > 0 && (
    <div className="pf-ix-anchors">
      {visible.map((anchor, index) => <Anchor key={index} anchor={anchor} {...jump} />)}
    </div>
  );
}

function InsightActions({ onAsk, onSave, asking, saving }: {
  onAsk?: () => void;
  onSave: () => void;
  asking?: boolean;
  saving: boolean;
}) {
  return (
    <div className="pf-ix-actions">
      {onAsk && <button type="button" className="pf-micro-action" onClick={onAsk} disabled={asking}>
        <MessageSquare size={12} aria-hidden="true" /> 追问
      </button>}
      <button type="button" className="pf-micro-action" onClick={onSave} disabled={saving}>
        <BookmarkPlus size={12} aria-hidden="true" /> 入笔记
      </button>
    </div>
  );
}

function AblationChart({ visual, animateWhenVisible, onShown, ...jump }: JumpProps & {
  visual: InsightVisual;
  animateWhenVisible?: boolean;
  onShown?: () => void;
}) {
  const [animate, setAnimate] = useState(false);
  useEffect(() => {
    if (!animateWhenVisible || animate) return;
    setAnimate(true);
    onShown?.();
  }, [animateWhenVisible, animate, onShown]);
  const items = visual.ablation_data;
  const baseline = visual.baseline_value;
  const deltas = items.map((item) => item.delta ?? (item.value !== null && baseline !== null ? item.value - baseline : null));
  // A single scale must not mix absolute values with changes from the baseline.
  const useDelta = deltas.filter((delta) => delta !== null).length >= 2;
  const series = useDelta ? deltas : items.map((item) => item.value);
  const values = series.filter((value): value is number => value !== null);
  const reference = useDelta ? 0 : baseline ?? 0;
  const min = Math.min(0, reference, ...values);
  const max = Math.max(0, reference, ...values);
  const span = max - min || 1;
  const baselinePosition = (reference - min) / span * 100;
  const number = (value: number) => chartNumber.format(value);
  const sign = (value: number) => `${value > 0 ? "+" : ""}${number(value)}`;

  return (
    <figure className="pf-ix-gallery pf-ix-ablation" data-animate={animate || undefined}>
      <figcaption>
        <h2><Inline text={visual.title || "消融结果"} /></h2>
        <div className="pf-ix-chart-meta">
          {visual.metric_name && <><Inline text={visual.metric_name} /> · </>}
          {visual.unit && <><Inline text={visual.unit} /> · </>}
          {visual.higher_is_better ? "越高越好" : "越低越好"}
          {(visual.baseline_label || baseline !== null) && (
            <> · 基线{baseline !== null && ` ${number(baseline)}`}
              {visual.baseline_label && <>（<Inline text={visual.baseline_label} />）</>}
            </>
          )}
        </div>
        <Prose text={visual.caption} />
        <div className="pf-ix-axis-label">{useDelta ? "相对基线差值" : "指标值"}</div>
      </figcaption>
      <ul className="pf-ix-bars" role="list" style={{
        "--pf-ix-bar-count": items.length,
        "--pf-ix-baseline-position": `${baselinePosition}%`,
      } as CSSProperties}>
        {items.map((item, index) => {
          const delta = deltas[index] ?? null;
          const value = series[index] ?? null;
          const impact = delta === null ? null : visual.higher_is_better ? delta : -delta;
          const tone = item.role === "marginal" ? "marginal" : item.role === "regression" || (impact !== null && impact < 0)
            ? "regression"
            : impact === 0 ? "marginal" : impact === null ? "core_driver" : "gain";
          const magnitude = value === null ? 0 : Math.abs(value) / span * 100;
          const from = value === null ? 0 : (Math.min(0, value) - min) / span * 100;
          return (
            <li key={index} data-tone={tone}>
              <div className="pf-ix-bar-name">
                <strong><Inline text={item.component} /></strong>
                <Anchor anchor={item} compact {...jump} />
              </div>
              <div className="pf-ix-bar-track" aria-hidden="true">
                {value !== null && (
                  <span className="pf-ix-bar-fill" data-negative={value < 0 || undefined}
                    style={{ left: `${from}%`, width: `${magnitude}%` }} />
                )}
              </div>
              <div className="pf-ix-bar-value">
                {item.value !== null && <span>{number(item.value)}</span>}
                {delta !== null ? (
                  <span className={`pf-ix-delta${delta === 0 ? " pf-ix-delta-base" : ""}`}
                    title={item.delta_label || undefined}>{delta === 0 ? "基线" : sign(delta)}</span>
                ) : item.delta_label && <span className="pf-ix-delta"><Inline text={item.delta_label} /></span>}
              </div>
            </li>
          );
        })}
      </ul>
    </figure>
  );
}

function ReadingPointers({ pointers, ...jump }: JumpProps & { pointers: InsightReadingPointer[] }) {
  if (!pointers.length) return null;
  return (
    <nav aria-label="重点章节">
      <h3 className="pf-ix-subheading">重点章节</h3>
      <ul className="pf-ix-pointers" role="list">
        {pointers.map((pointer, index) => (
          <li key={index}>
            <Anchor anchor={pointer} {...jump} />
            {pointer.why.trim() && <span className="pf-ix-pointer-why"><Inline text={pointer.why} /></span>}
          </li>
        ))}
      </ul>
    </nav>
  );
}

export function InsightView({
  insight, diagram, resolveAnchorBlock, onJumpToBlock, onAsk, onSave, asking, savingNote, animateAblation, onAblationShown,
}: InsightViewProps) {
  const { verdict, visual, insights, reality_check: realityCheck, action } = insight;
  const jump = { resolveAnchorBlock, onJumpToBlock };
  const headline = verdict.headline.trim();
  const summary = ([
    ["改动", verdict.change], ["实测", verdict.result], ["代价", verdict.cost],
  ] as const).filter(([, text]) => text.trim());
  const visibleInsights = insights.filter((item) => headingText(item.title) || item.body_md.trim());
  const realityGroups = (["strength", "caveat"] as const).map((kind) => ({
    kind,
    items: realityCheck.filter((item) => item.kind === kind &&
      (headingText(item.point) || item.detail.trim() || item.verify.trim())),
  })).filter(({ items }) => items.length > 0);
  const takeaway = action.takeaway.trim();

  return (
    <article className="pf-md-prose pf-insight" lang="zh-CN">
      {(headline || summary.length > 0 || verdict.anchors.length > 0) && (
        <section className="pf-ix-verdict">
          <h2 className="pf-ix-kicker">要点</h2>
          {headline && <p className="pf-ix-headline"><Inline text={headline} /></p>}
          {summary.length > 0 && (
            <dl className="pf-ix-summary">
              {summary.map(([label, text]) => (
                <div key={label}><dt>{label}</dt><dd><Prose text={text} /></dd></div>
              ))}
            </dl>
          )}
          <Anchors anchors={verdict.anchors} {...jump} />
        </section>
      )}

      {visual.mode === "ablation_chart" && visual.ablation_data.length >= 2 && <AblationChart visual={visual} animateWhenVisible={animateAblation} onShown={onAblationShown} {...jump} />}
      {visual.mode === "mechanism_diagram" && diagram}

      {visibleInsights.length > 0 && (
        <section className="pf-ix-section">
          <h2>关键机制</h2>
          <ol className="pf-ix-list" role="list">
            {visibleInsights.map((item, index) => {
              const topic = headingText(item.title);
              return (
                <li className="pf-ix-entry" key={`${item.id}:${index}`}>
                  {topic && <h3><Inline text={topic} /></h3>}
                  <Prose text={item.body_md} />
                  <div className="pf-ix-entry-foot">
                    <Anchors anchors={item.anchors} {...jump} />
                    <InsightActions
                      onAsk={topic && onAsk ? () => onAsk?.(item.title.trim(), item.anchors) : undefined}
                      onSave={() => onSave(item.title, item.body_md, item.anchors)}
                      asking={asking}
                      saving={savingNote}
                    />
                  </div>
                </li>
              );
            })}
          </ol>
        </section>
      )}

      {realityGroups.length > 0 && (
        <section className="pf-ix-section">
          <h2>实验评估</h2>
          <div className="pf-ix-reality-groups">
            {realityGroups.map(({ kind, items }) => (
              <div className="pf-ix-reality-group" data-kind={kind} key={kind}>
                <h3 className="pf-ix-subheading">{REALITY_LABELS[kind]}</h3>
                <ul className="pf-ix-list" role="list">
                  {items.map((item, index) => {
                    const topic = headingText(item.point);
                    const verify = item.verify.trim();
                    return (
                      <li className="pf-ix-entry" key={`${item.id}:${index}`}>
                        {topic && <h4><Inline text={topic} /></h4>}
                        <Prose text={item.detail} />
                        {kind === "caveat" && verify && (
                          <p className="pf-ix-verify">
                            <span className="pf-ix-verify-label">验证 · </span><Inline text={verify} />
                          </p>
                        )}
                        <div className="pf-ix-entry-foot">
                          <Anchors anchors={item.anchors} {...jump} />
                          <InsightActions
                            onAsk={topic && onAsk ? () => onAsk?.(item.point.trim(), item.anchors) : undefined}
                            onSave={() => onSave(item.point,
                              [item.detail.trim(), verify && "验证：" + verify].filter(Boolean).join("\n\n"),
                              item.anchors)}
                            asking={asking}
                            saving={savingNote}
                          />
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </div>
        </section>
      )}

      {(takeaway || action.must_read.length > 0) && (
        <section className="pf-ix-section">
          <h2>{READING_ADVICE}</h2>
          <div className="pf-ix-action-content">
            {takeaway && (
              <div className="pf-ix-entry pf-ix-takeaway">
                <p><Inline text={takeaway} /></p>
                <div className="pf-ix-entry-foot">
                  <InsightActions onSave={() => onSave(READING_ADVICE, takeaway, [])} saving={savingNote} />
                </div>
              </div>
            )}
            <ReadingPointers pointers={action.must_read} {...jump} />
          </div>
        </section>
      )}
    </article>
  );
}
