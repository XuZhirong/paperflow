import { useState } from "react";
import { isSafeOrgIconUrl } from "../lib/api";
import { isAllowedPaperAssetUrl } from "../lib/assetUrl";
import { isGithubLogin, isPublicMode } from "../lib/runtime";
import type { PaperSummary, ReadingStatus } from "../types/api";

const ORG_STOP_WORDS = new Set(["of", "the", "for", "and", "in", "at", "de", "la", "van", "von"]);

const standaloneSvgPaint = new Map<string, Promise<boolean>>();

async function readStandaloneSvgPaint(url: string) {
  try {
    const response = await fetch(url, {
      credentials: isPublicMode() ? "omit" : "same-origin",
      redirect: "error",
      referrerPolicy: "no-referrer",
    });
    if (!response.ok) return true;
    const svg = new DOMParser().parseFromString(await response.text(), "image/svg+xml").documentElement;
    // Some sites style their crests from the page stylesheet. As images, the unstyled paths merge into a solid silhouette.
    const styled = svg.matches("[fill], [stroke], [style]") || svg.querySelector("style, [fill], [stroke], [style]");
    return Boolean(styled) || svg.querySelectorAll("path[class], polygon[class]").length < 2;
  } catch {
    return true;
  }
}

function hasStandaloneSvgPaint(url: string): Promise<boolean> {
  let paint = standaloneSvgPaint.get(url);
  if (!paint) {
    paint = readStandaloneSvgPaint(url);
    standaloneSvgPaint.set(url, paint);
  }
  return paint;
}

export function paperOrgIconUrl(paper: PaperSummary | null | undefined): string | null {
  const url = paper?.icon_kind === "emblem" ? null : paper?.icon_url;
  return url && (isAllowedPaperAssetUrl(url) || (!isPublicMode() && paper?.source_origin !== "community" && isSafeOrgIconUrl(url))) ? url : null;
}

export function PaperOrgMark({ paper }: { paper: PaperSummary }) {
  const [image, setImage] = useState<{ url: string; loaded: boolean } | null>(null);
  const iconUrl = paperOrgIconUrl(paper);
  const loaded = image?.url === iconUrl ? image?.loaded : undefined;
  const org = paper.primary_org?.trim() ?? "";
  const words = (org || paper.title.trim() || paper.title_zh?.trim() || paper.input_raw)
    .replace(/(\p{Ll})(\p{Lu})/gu, "$1 $2").match(/[\p{L}\p{N}]+/gu) ?? [];
  const significantWords = org ? words.filter((word) => !ORG_STOP_WORDS.has(word.toLowerCase())) : words;
  const initials = significantWords.length ? significantWords : words;
  const monogram = (initials.length > 1
    ? initials.slice(0, 2).map((word) => Array.from(word)[0]).join("")
    : Array.from(initials[0] ?? "").slice(0, 2).join("")).toUpperCase();
  return (
    <span className={`pf-library-org-mark${loaded ? " is-loaded" : ""}`} aria-hidden="true">
      {!loaded && <span>{monogram || "PF"}</span>}
      {iconUrl && loaded !== false && (
        <img key={iconUrl} src={iconUrl} alt="" loading="lazy" referrerPolicy="no-referrer"
          onLoad={async ({ currentTarget }) => {
            const { naturalWidth, naturalHeight } = currentTarget;
            const isSvg = /^[^?#]*\.svg(?:[?#]|$)/i.test(iconUrl);
            const validSize = isSvg || Math.min(naturalWidth, naturalHeight) >= 32;
            const hasPaint = !isSvg || !isAllowedPaperAssetUrl(iconUrl) || await hasStandaloneSvgPaint(iconUrl);
            if (currentTarget.isConnected) setImage({ url: iconUrl, loaded: validSize && hasPaint });
          }}
          onError={() => setImage({ url: iconUrl, loaded: false })} />
      )}
    </span>
  );
}

export function PaperSpecimenPlate({ paper, domains }: {
  paper: PaperSummary;
  domains: readonly string[];
}) {
  const url = paper.cover_image_url?.trim() || null;
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const hasFigure = isAllowedPaperAssetUrl(url) && failedUrl !== url;
  const imprint = [paper.primary_org?.trim() || paper.venue?.trim(), ...domains.slice(0, 2)].filter(Boolean).join(" · ");
  return (
    <span className={`pf-specimen-plate ${hasFigure ? "pf-specimen-mat" : "pf-specimen-colophon"}`}>
      {hasFigure ? (
        <img key={url} src={url} alt="" loading="lazy"
          data-raster={/\.(?:avif|gif|jpe?g|png|webp)(?:[?#]|$)/i.test(url) || undefined}
          referrerPolicy="no-referrer" onError={() => setFailedUrl(url)} />
      ) : (
        <span className="pf-specimen-imprint-content" aria-hidden="true">
          <PaperOrgMark paper={paper} />
          {paper.year && <span className="pf-specimen-year">{paper.year}</span>}
          <span className="pf-specimen-imprint">{imprint || "论文库"}</span>
        </span>
      )}
    </span>
  );
}

export function pipelineDotColor(state: PaperSummary["pipeline_state"]): string {
  switch (state) {
    case "failed":
      return "var(--pf-danger)";
    case "interrupted":
      return "var(--pf-warn)";
    default:
      return "var(--pf-accent)";
  }
}

export const READING_STARTED_PROGRESS = 0.05;
export const READING_COMPLETE_PROGRESS = 0.92;

export function effectiveReadingStatus(progress: number, status: ReadingStatus): ReadingStatus {
  if (status === "archived") return "archived";
  const ratio = Number.isFinite(progress) ? progress : 0;
  if (status === "read" || ratio >= READING_COMPLETE_PROGRESS) return "read";
  if (status === "reading" || ratio >= READING_STARTED_PROGRESS) return "reading";
  return "unread";
}

export function readingProgressPercent(progress: number, status: ReadingStatus): number {
  const effectiveStatus = effectiveReadingStatus(progress, status);
  if (effectiveStatus === "read") return 100;
  if (effectiveStatus !== "reading" || !Number.isFinite(progress) || progress <= 0) return 0;
  return Math.max(1, Math.min(91, Math.round(progress * 100)));
}

export function ReadingProgressRing({ percent, size = 14 }: { percent: number; size?: number }) {
  return (
    <svg className={`pf-reading-ring${percent === 100 ? " is-complete" : percent === 0 ? " is-unread" : ""}`}
      width={size} height={size} viewBox="0 0 16 16" aria-hidden="true"
      fill="none" strokeWidth="2.1" strokeLinecap="round">
      <circle className="pf-reading-ring-track" cx="8" cy="8" r="6" />
      <circle className="pf-reading-ring-fill" cx="8" cy="8" r="6" pathLength="100"
        transform="rotate(-90 8 8)" strokeDasharray="100" strokeDashoffset={100 - percent}
        opacity={percent === 0 ? 0 : 1} />
    </svg>
  );
}

export function CommunityAttribution({ handle, className }: { handle?: string | null; className?: string }) {
  if (!isGithubLogin(handle)) return null;
  return <a className={className ? `pf-community-attribution ${className}` : "pf-community-attribution"} href={`https://github.com/${handle}`}
    target="_blank" rel="noopener noreferrer">由 @{handle} 共享</a>;
}
