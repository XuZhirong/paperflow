import { MOTION, usePrefersReducedMotion } from "../lib/motion";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { PaperSummary } from "../types/api";

const VALUES = Array.from({ length: 10 }, (_, i) => (i + 1) / 2);
const STARS = [1, 2, 3, 4, 5];
const STAR_PATH = "M12 2.7l2.77 5.61 6.19.9-4.48 4.37 1.06 6.17L12 16.84l-5.54 2.91 1.06-6.17-4.48-4.37 6.19-.9L12 2.7Z";

function RatingStar({ rating, star, children }: { rating: number | null; star: number; children?: ReactNode }) {
  const clipId = useId();
  const fill = Math.max(0, Math.min(1, (rating ?? 0) - star + 1));

  return (
    <span className="pf-rating-star">
      <svg width="12" height="12" viewBox="0 0 24 24" aria-hidden="true"
        strokeWidth="1.6" strokeLinejoin="round">
        <defs><clipPath id={clipId}><rect className="pf-rating-mask" width={24 * fill} height="24" /></clipPath></defs>
        <path d={STAR_PATH} className="pf-rating-empty" />
        <path d={STAR_PATH} className="pf-rating-fill" clipPath={`url(#${clipId})`} />
      </svg>
      {children}
    </span>
  );
}

export function ReadOnlyStarRating({ rating }: { rating: number }) {
  const score = rating.toFixed(1);
  const label = `AI 推荐 ${score} / 5`;

  return (
    <span className="pf-paper-rating is-read-only" role="img" aria-label={label} title={label}>
      {STARS.map((star) => <RatingStar key={star} rating={rating} star={star} />)}
      <span className="pf-rating-score" aria-hidden="true">{score}</span>
    </span>
  );
}

export function HalfStarRating({
  paper, saving, onChange,
}: {
  paper: PaperSummary;
  saving: boolean;
  onChange: (value: number | null) => void;
}) {
  const [hovered, setHovered] = useState<number | null>(null);
  const reduced = usePrefersReducedMotion();
  const pulse = useRef<Animation | null>(null);
  useEffect(() => () => pulse.current?.cancel(), [reduced]);
  const buttons = useRef<Array<HTMLButtonElement | null>>([]);
  const rating = paper.user_rating ?? paper.ai_rating ?? null;
  const displayed = hovered ?? rating;
  const tabStop = hovered ?? Math.max(0.5, Math.min(5, Math.round((rating ?? 0) * 2) / 2));
  const title = paper.user_rating != null
    ? `我的评分 ${paper.user_rating.toFixed(1)} / 5.0（再点当前分恢复 AI 评分）`
    : `${paper.ai_rating == null ? "暂无 AI 评分" : `AI 推荐 ${paper.ai_rating.toFixed(1)} / 5.0`}` +
      `${paper.ai_rating_reason ? ` · ${paper.ai_rating_reason}` : ""}（点击半星可自定义）`;

  return (
    <div className={`pf-paper-rating${paper.user_rating != null ? " is-custom" : ""}`}
      role="group" aria-label={title} aria-busy={saving} title={title}
      onPointerLeave={() => setHovered(null)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setHovered(null);
      }}
      onClick={(event) => event.stopPropagation()}>
      {STARS.map((star) => (
        <RatingStar key={star} rating={displayed} star={star}>
          {VALUES.slice((star - 1) * 2, star * 2).map((value) => {
            const pressed = paper.user_rating === value;
            return (
              <button key={value} type="button"
                ref={(el) => { buttons.current[value * 2 - 1] = el; }}
                tabIndex={value === tabStop ? 0 : -1}
                aria-pressed={pressed}
                aria-disabled={saving}
                aria-label={`${value.toFixed(1)} 分${pressed ? "，点击恢复 AI 评分" : ""}`}
                onFocus={(event) => {
                  if (event.currentTarget.matches(":focus-visible")) setHovered(value);
                }}
                onPointerEnter={(event) => {
                  if (event.pointerType !== "touch") setHovered(value);
                }}
                onKeyDown={(event) => {
                  let next: number;
                  switch (event.key) {
                    case "ArrowRight": case "ArrowUp": next = value + 0.5; break;
                    case "ArrowLeft": case "ArrowDown": next = value - 0.5; break;
                    case "Home": next = 0.5; break;
                    case "End": next = 5; break;
                    default: return;
                  }
                  event.preventDefault();
                  const target = Math.max(0.5, Math.min(5, next));
                  setHovered(target);
                  buttons.current[target * 2 - 1]?.focus();
                }}
                onClick={(event) => {
                  event.stopPropagation();
                  if (event.detail > 0) event.currentTarget.blur();
                  setHovered(null);
                  if (saving) return;
                  const icon = event.currentTarget.parentElement?.querySelector("svg");
                  if (!reduced && icon) {
                    pulse.current?.cancel();
                    pulse.current = icon.animate?.([
                      { scale: "1" }, { scale: "1.16", offset: MOTION.iconPop.times[1] }, { scale: "1" },
                    ], { duration: MOTION.iconPop.duration * 1000 }) ?? null;
                  }
                  onChange(pressed ? null : value);
                }}
              />
            );
          })}
        </RatingStar>
      ))}
      <span className="pf-rating-score" aria-hidden="true">{displayed?.toFixed(1) ?? "—"}</span>
    </div>
  );
}
