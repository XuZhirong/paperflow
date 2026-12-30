import { useLayoutEffect, useRef, useState } from "react";
import { getPrimaryJob, isActiveJob, isLibraryPaperProcessing, isPrimaryProcessing, isSupplementalPdfJob } from "../lib/labels";
import {
  clearPrimaryProgressKey,
  clearProgressTracker,
  computeSmoothDisplayProgress,
  computeSmoothedEta,
  libraryOverallProgress,
  primaryProgressKey,
  sampleProgressPct,
} from "../lib/progressEta";
import type { JobState, PaperSummary } from "../types/api";

export interface ProcessingProgress {
  paperId: string;
  scope: "primary" | "supplemental-pdf";
  pct: number;
  compactEta: string;
}

interface ProgressSnapshot {
  current: ProcessingProgress | null;
  library: Readonly<Record<string, number>>;
}

const EMPTY: ProgressSnapshot = { current: null, library: {} };

function sameSnapshot(a: ProgressSnapshot, b: ProgressSnapshot): boolean {
  return a.current?.paperId === b.current?.paperId && a.current?.scope === b.current?.scope &&
    a.current?.pct === b.current?.pct && a.current?.compactEta === b.current?.compactEta &&
    Object.keys(a.library).length === Object.keys(b.library).length &&
    Object.keys(b.library).every((id) => a.library[id] === b.library[id]);
}

// One clock and one rounded percentage for all visible progress surfaces.
export function useProcessingProgress(
  paper: PaperSummary | null,
  activeJob: JobState | null,
  papers: readonly PaperSummary[],
): ProgressSnapshot {
  const [snapshot, setSnapshot] = useState<ProgressSnapshot>(EMPTY);
  const last = useRef(snapshot);
  const lastSupplementalKey = useRef<string | null>(null);

  useLayoutEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const primary = paper && isPrimaryProcessing(paper, activeJob);
    const supplementalKey = paper && isActiveJob(activeJob) && isSupplementalPdfJob(paper, activeJob)
      ? `job:${paper.id}:${activeJob.id}` : null;
    if (lastSupplementalKey.current && lastSupplementalKey.current !== supplementalKey) {
      clearProgressTracker(lastSupplementalKey.current);
    }
    lastSupplementalKey.current = supplementalKey;
    const runningRows = papers.filter((item) => {
      if ((item.id === paper?.id && primary) || isLibraryPaperProcessing(item)) return true;
      clearPrimaryProgressKey(item.id);
      return false;
    });
    if (paper && !primary && !isLibraryPaperProcessing(paper)) clearPrimaryProgressKey(paper.id);

    const update = () => {
      const now = Date.now();
      let settling = false;
      const getPct = (key: string, target: number) => {
        const pct = sampleProgressPct(key, target, now, reducedMotion.matches);
        settling ||= pct < Math.floor(target * 100 + 1e-8);
        return pct;
      };
      let current: ProcessingProgress | null = null;
      if (paper && (primary || supplementalKey)) {
        const job = isActiveJob(activeJob) ? (primary ? getPrimaryJob(paper, activeJob) : activeJob) : null;
        const key = primary ? primaryProgressKey(paper.id, job?.id) : supplementalKey!;
        const target = computeSmoothDisplayProgress(key, job?.progress ?? libraryOverallProgress(paper), job, now);
        current = {
          paperId: paper.id,
          scope: primary ? "primary" : "supplemental-pdf",
          pct: getPct(key, target),
          compactEta: job ? computeSmoothedEta(key, job, paper, now) : "",
        };
      }
      const library: Record<string, number> = {};
      for (const item of runningRows) {
        if (current?.paperId === item.id) {
          library[item.id] = current.pct;
        } else {
          const key = primaryProgressKey(item.id);
          const target = computeSmoothDisplayProgress(key, libraryOverallProgress(item), null, now);
          library[item.id] = getPct(key, target);
        }
      }
      const next = { current, library };
      if (!sameSnapshot(last.current, next)) {
        last.current = next;
        setSnapshot(next);
      }
      return settling;
    };

    let settling = update();
    if (!primary && !supplementalKey && !runningRows.length) return;
    let frame = 0;
    let timer = 0;
    const tick = () => {
      settling = update();
      schedule();
    };
    const schedule = () => {
      if (settling) frame = window.requestAnimationFrame(tick);
      else timer = window.setTimeout(tick, 100);
    };
    const onMotionChange = () => {
      window.cancelAnimationFrame(frame);
      window.clearTimeout(timer);
      tick();
    };
    reducedMotion.addEventListener?.("change", onMotionChange);
    schedule();
    return () => {
      reducedMotion.removeEventListener?.("change", onMotionChange);
      window.cancelAnimationFrame(frame);
      window.clearTimeout(timer);
    };
  }, [paper, activeJob, papers]);

  return snapshot;
}
