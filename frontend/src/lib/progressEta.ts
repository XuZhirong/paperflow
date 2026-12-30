import type { JobState, PaperSummary } from "../types/api";

interface WorkSample {
  units: number;
  at: number;
}

interface EtaTracker {
  backend: number;
  target: number;
  advancedAt: number;
  progressStage?: string;
  progressSteps?: number;
  shown: number | null;
  shownAt: number;
  shownVelocity: number;
  stage?: string;
  stageAt: number;
  probe?: WorkSample;
  step?: WorkSample;
  stepRate: number;
  pdf?: WorkSample;
  pdfRate: number;
  translateSeconds: number;
  etaAt: number;
  etaSeconds: number | null;
  upwardTicks: number;
  compactEta: string;
}

const trackers = new Map<string, EtaTracker>();
const primaryKeys = new Map<string, string>();
const MAX_TRACKERS = 256;
const ETA_INTERVAL_MS = 2500;
const RUNNING_LIMIT = 0.98;

const POLISH_START = 0.76;
const PDF_START = 0.28;
const PDF_END = 0.99;

// Next scheduler checkpoints aligned with backend/scheduler.py, not limits on real updates.
function stallCeiling(stage: string, backend: number): number | undefined {
  switch (stage) {
    case "vlm_parse":
      return 0.32;
    case "prescan":
      return backend >= 0.30 ? 0.40 : 0.22;
    case "translate":
      return backend >= 0.38 ? 0.78 : POLISH_START;
    case "polish":
    case "babeldoc":
      return 0.99;
    default:
      return undefined;
  }
}

function trackerFor(key: string, now: number): EtaTracker {
  let tracker = trackers.get(key);
  if (tracker) {
    trackers.delete(key);
  } else {
    tracker = {
      backend: 0, target: 0, advancedAt: now, shown: null, shownAt: now, shownVelocity: 0,
      stageAt: now, stepRate: 0, pdfRate: 0, translateSeconds: 0,
      etaAt: -Infinity, etaSeconds: null, upwardTicks: 0, compactEta: "",
    };
    if (trackers.size >= MAX_TRACKERS) {
      const oldest = trackers.keys().next();
      if (!oldest.done) trackers.delete(oldest.value);
    }
  }
  trackers.set(key, tracker);
  return tracker;
}

export function normalizeJobProgress(value: number | null | undefined): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value > 1 ? value / 100 : value));
}

function stageName(stage: string): string {
  if (stage === "translating") return "translate";
  if (stage === "polishing") return "polish";
  return stage;
}

function polishStart(job: Pick<JobState, "job_type">): number {
  return job.job_type === "polish_only" ? 0.0 : POLISH_START;
}

export function jobOverallProgress(job: JobState): number {
  return normalizeJobProgress(job.progress);
}

export function libraryOverallProgress(paper: PaperSummary): number {
  return normalizeJobProgress(paper.job_progress);
}

export function computeSmoothDisplayProgress(
  key: string,
  backendProgress: number | null | undefined,
  job?: Pick<JobState, "stage" | "status" | "completed_steps"> | null,
  now = Date.now(),
): number {
  if (job?.status === "completed") {
    clearProgressTracker(key);
    return 1;
  }
  const tracker = trackerFor(key, now);
  const backend = normalizeJobProgress(backendProgress);
  const stage = job && stageName(job.stage);
  const newStage = stage && stage !== tracker.progressStage;
  const advancedStep = job && job.completed_steps > (tracker.progressSteps ?? 0);
  if (backend > tracker.backend || newStage || advancedStep) {
    tracker.advancedAt = now;
  }
  if (job) {
    tracker.progressStage = stageName(job.stage);
    if (newStage || advancedStep) tracker.progressSteps = job.completed_steps;
  }
  tracker.backend = Math.max(tracker.backend, backend);

  const ceiling = job?.status === "running" && stage ? stallCeiling(stage, tracker.backend) : undefined;
  const stallSeconds = Math.max(0, now - tracker.advancedAt) / 1000;
  const creep = ceiling === undefined ? 0 : Math.max(0, Math.min(
    ceiling - 0.001 - tracker.backend,
    0.06 * -Math.expm1(-stallSeconds / 18),
  ));
  tracker.target = Math.max(tracker.target, Math.min(RUNNING_LIMIT, tracker.backend + creep));
  return tracker.target;
}

function secondsSince(at: number, now: number): number {
  return Math.max(0, now - at) / 1000;
}

function sampleTime(value: string, now: number): number {
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? Math.min(timestamp, now) : now;
}

function pdfWorkProgress(job: JobState): number {
  return Math.max(0, Math.min(1, (normalizeJobProgress(job.progress) - PDF_START) / (PDF_END - PDF_START)));
}

function completedUnits(job: JobState): number {
  // The opening polish checkpoint can still contain the previous stage's counters.
  if (job.stage === "polish" && job.progress <= polishStart(job)) return 0;
  return Math.max(0, job.completed_steps);
}

function observeStage(tracker: EtaTracker, job: JobState, now: number): void {
  const at = sampleTime(job.updated_at, now);
  const stage = stageName(job.stage);
  const units = completedUnits(job);
  if (tracker.stage !== stage) {
    if (tracker.stage === "translate") {
      tracker.translateSeconds = Math.max(1, secondsSince(tracker.stageAt, at));
    }
    tracker.stage = stage;
    tracker.stageAt = at;
    tracker.probe = undefined;
    tracker.step = undefined;
    tracker.stepRate = 0;
    tracker.pdf = undefined;
    tracker.pdfRate = 0;
  }

  if (stage === "babeldoc") {
    const progress = pdfWorkProgress(job);
    // Start measuring only once the PDF engine is past its initial load.
    if (progress < 0.10) return;
    const previous = tracker.pdf;
    if (!previous) {
      tracker.pdf = { units: progress, at };
    } else if (progress > previous.units && at > previous.at) {
      const rate = (progress - previous.units) / secondsSince(previous.at, at);
      tracker.pdfRate = tracker.pdfRate ? 0.75 * tracker.pdfRate + 0.25 * rate : rate;
      tracker.pdf = { units: progress, at };
    }
    return;
  }

  const probeUnits = stage === "vlm_parse" || stage === "translate" ? 1 : 0;
  if (units < probeUnits) return;
  if (!tracker.probe) tracker.probe = tracker.step = { units, at };
  const previous = tracker.step;
  const rateStart = stage === "translate" ? 4 : probeUnits + 1;
  if (previous && units >= rateStart && units > previous.units && at > previous.at) {
    const rate = (units - previous.units) / secondsSince(previous.at, at);
    tracker.stepRate = tracker.stepRate ? 0.75 * tracker.stepRate + 0.25 * rate : rate;
    tracker.step = { units, at };
  }
}

function estimateWork(tracker: EtaTracker, job: JobState, paper: PaperSummary, now: number): number {
  const stageElapsed = secondsSince(tracker.stageAt, now);
  const done = Math.max(completedUnits(job), tracker.step?.units ?? 0);
  const total = Math.max(done, job.total_steps);
  const remaining = total - done;
  const draftPrior = Math.max(15, (paper.total_blocks || 40) * 0.45);
  const probe = tracker.probe;

  switch (stageName(job.stage)) {
    case "vlm_parse": {
      const observed = done >= 2 && probe && tracker.step && done > probe.units
        ? (done - probe.units) / Math.max(0.1, secondsSince(probe.at, tracker.step.at))
        : 0;
      return remaining / (observed || 0.25) + 22 + total * 3.5;
    }
    case "prescan":
      return Math.max(5, 24 - stageElapsed) + draftPrior;
    case "translate": {
      const rate = done >= 4 ? tracker.stepRate : 0;
      const totalTranslation = rate ? Math.max(1, total - 1) / rate : draftPrior;
      const remainingTranslation = rate ? remaining / rate : Math.max(5, draftPrior - stageElapsed);
      return remainingTranslation + 0.60 * totalTranslation;
    }
    case "polish": {
      const budget = 0.60 * (tracker.translateSeconds || draftPrior);
      const prior = total ? budget * remaining / total : Math.max(0, budget - stageElapsed);
      if (!tracker.stepRate) return prior;
      const weight = Math.min(0.85, done / 6);
      return (1 - weight) * prior + weight * remaining / tracker.stepRate;
    }
    case "babeldoc": {
      const remainingPdf = 1 - pdfWorkProgress(job);
      return remainingPdf / (tracker.pdfRate || 1 / 120);
    }
    default:
      return Math.max(5, 24 - stageElapsed) + draftPrior;
  }
}

export function formatCompactEta(seconds: number, progress: number): string {
  if (progress >= 0.96 || seconds < 6) return "即将完成";
  if (seconds < 20) return `约 ${Math.round(seconds / 5) * 5} 秒`;
  if (seconds < 85) return `约 ${Math.round(seconds / 10) * 10} 秒`;
  if (seconds < 120) return "约 1.5 分钟";
  const minutes = seconds / 60;
  return `约 ${minutes < 5 ? Math.round(minutes * 2) / 2 : Math.round(minutes)} 分钟`;
}

export function formatFullEta(compact: string): string {
  return !compact || compact === "即将完成" ? compact : `预计还需${compact}`;
}

export function computeSmoothedEta(
  key: string,
  job: JobState,
  paper: PaperSummary,
  now = Date.now(),
): string {
  if (job.status !== "running") return "";
  const tracker = trackerFor(key, now);
  observeStage(tracker, job, now);
  const elapsed = secondsSince(sampleTime(job.started_at ?? job.created_at, now), now);
  const realProgress = Math.max(tracker.backend, normalizeJobProgress(job.progress));
  if (elapsed < 4 || realProgress < 0.08) return "";
  if (tracker.target >= 0.96 || realProgress >= 0.96) return "即将完成";
  if (now - tracker.etaAt < ETA_INTERVAL_MS) return tracker.compactEta;

  const estimate = estimateWork(tracker, job, paper, now);
  tracker.etaAt = now;
  const previous = tracker.etaSeconds;
  if (previous === null) {
    tracker.etaSeconds = estimate;
  } else if (estimate <= previous) {
    tracker.upwardTicks = 0;
    tracker.etaSeconds = previous + 0.25 * (estimate - previous);
  } else {
    tracker.upwardTicks = estimate > previous * 1.25 ? tracker.upwardTicks + 1 : 0;
    if (tracker.upwardTicks >= 2) tracker.etaSeconds = previous + 0.08 * (estimate - previous);
  }
  tracker.compactEta = formatCompactEta(tracker.etaSeconds ?? estimate, realProgress);
  return tracker.compactEta;
}

export function primaryProgressKey(paperId: string, jobId?: string): string {
  const previous = primaryKeys.get(paperId) ?? `paper:${paperId}`;
  if (!jobId) return previous;
  const key = `job:${paperId}:${jobId}`;
  if (previous === `paper:${paperId}` && !trackers.has(key)) {
    const fallback = trackers.get(previous);
    if (fallback) {
      // The library summary can arrive before the job ID; preserve its visible floor.
      const tracker = trackerFor(key, fallback.shownAt);
      tracker.target = fallback.target;
      tracker.shown = fallback.shown;
    }
  }
  if (previous !== key) clearProgressTracker(previous);
  if (!primaryKeys.has(paperId) && primaryKeys.size >= MAX_TRACKERS) {
    const oldest = primaryKeys.keys().next();
    if (!oldest.done) clearPrimaryProgressKey(oldest.value);
  }
  primaryKeys.set(paperId, key);
  return key;
}

export function clearPrimaryProgressKey(paperId: string): void {
  const key = primaryKeys.get(paperId);
  if (key) clearProgressTracker(key);
  primaryKeys.delete(paperId);
  clearProgressTracker(`paper:${paperId}`);
}

export function clearProgressTracker(key: string): void {
  trackers.delete(key);
}

export function sampleProgressPct(key: string, target: number, now: number, reducedMotion: boolean): number {
  if (target === 1) {
    clearProgressTracker(key);
    return 100;
  }
  const tracker = trackerFor(key, now);
  const previous = tracker.shown;
  if (previous === null || reducedMotion) {
    tracker.shown = target;
    tracker.shownVelocity = 0;
  } else {
    // Critically damped spring response, without a rebound or a late frame overshooting.
    const dt = secondsSince(tracker.shownAt, now);
    const displacement = previous - target;
    const frequency = 12;
    const impulse = tracker.shownVelocity + frequency * displacement;
    const decay = Math.exp(-frequency * dt);
    tracker.shown = Math.max(previous, Math.min(target, target + (displacement + impulse * dt) * decay));
    tracker.shownVelocity = Math.max(0, (tracker.shownVelocity - frequency * impulse * dt) * decay);
    if (target - tracker.shown < 0.0001) {
      tracker.shown = target;
      tracker.shownVelocity = 0;
    }
  }
  tracker.shownAt = now;
  return Math.floor(tracker.shown * 100 + 1e-8);
}
