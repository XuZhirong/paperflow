import { isPublicMode } from "../lib/runtime";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { restorePlaceholderText } from "../lib/domUtils";
import { isActiveJob, isSupplementalPdfJob } from "../lib/labels";
import { jobOverallProgress } from "../lib/progressEta";
import type {
  Annotation,
  JobState,
  PaperBlock,
  PaperDetail,
  PaperOverview,
  PaperPipelineState,
  RenderMode,
  SSEEvent,
  SSEEventType,
  TranslationBrief,
} from "../types/api";

interface UsePaperSyncOptions {
  paperId: string | null;
  captureReadingPosition?: () => (paper: PaperDetail) => PaperDetail;
  onPaperUpdated?: (paper: PaperDetail) => void;
  onLayoutReady?: (paperId: string) => void;
  onFocusReady?: (paperId: string) => void;
  onDiagramReady?: (paperId: string) => void;
  onBlogReady?: (paperId: string) => void;
  onToast?: (kind: "info" | "success" | "error", text: string) => void;
}

export interface UsePaperSyncReturn {
  loading: boolean;
  error: string | null;
  paper: PaperDetail | null;
  activeJob: JobState | null;
  blocks: PaperBlock[];
  annotations: Annotation[];
  refreshState: () => Promise<void>;
  setPaper: React.Dispatch<React.SetStateAction<PaperDetail | null>>;
  setAnnotations: React.Dispatch<React.SetStateAction<Annotation[]>>;
  replaceSingleBlock: (updated: PaperBlock) => void;
}

const SSE_EVENTS = [
  "snapshot",
  "job_progress",
  "stage_changed",
  "overview_ready",
  "brief_ready",
  "paper_meta_ready",
  "block_translated",
  "block_polished",
  "block_failed",
  "polish_ready",
  "layout_ready",
  "focus_ready",
  "diagram_ready",
  "blog_ready",
  "paper_ready",
  "paper_failed",
  "resync",
  "heartbeat",
] as const satisfies readonly SSEEventType[];

function cleanTitleZh(raw: string, placeholders?: PaperBlock["placeholders"]): string {
  const text = restorePlaceholderText(raw, placeholders, true);
  // Metadata can arrive before the title block that resolves its placeholders.
  return /<ph\b/i.test(text) ? "" : text.replace(/\s+/g, " ").trim();
}

function nullableString<T extends string | null | undefined>(value: unknown, fallback: T): string | null | T {
  return typeof value === "string" || value === null ? value : fallback;
}

function nullableNumber<T extends number | null | undefined>(value: unknown, fallback: T): number | null | T {
  return (typeof value === "number" && Number.isFinite(value)) || value === null ? value : fallback;
}

function retranslationCount(job: JobState | null): number | undefined {
  if (!isActiveJob(job) || job.job_type !== "retranslate_html") return;
  if (job.status === "queued" || job.stage === "prescan") return 0;
  if (job.stage === "translate" || job.stage === "translating") {
    return Math.max(0, job.completed_steps - job.failed_steps);
  }
}

export function usePaperSync({
  paperId,
  captureReadingPosition,
  onPaperUpdated,
  onLayoutReady,
  onFocusReady,
  onDiagramReady,
  onBlogReady,
  onToast,
}: UsePaperSyncOptions): UsePaperSyncReturn {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [paper, setPaper] = useState<PaperDetail | null>(null);
  const [activeJob, setActiveJob] = useState<JobState | null>(null);
  const [blocks, setBlocks] = useState<PaperBlock[]>([]);
  const [annotations, setAnnotations] = useState<Annotation[]>([]);

  const captureReadingPositionRef = useRef(captureReadingPosition);
  captureReadingPositionRef.current = captureReadingPosition;
  const onPaperUpdatedRef = useRef(onPaperUpdated);
  onPaperUpdatedRef.current = onPaperUpdated;
  const onLayoutReadyRef = useRef(onLayoutReady);
  onLayoutReadyRef.current = onLayoutReady;
  const onArtifactReadyRef = useRef({ onFocusReady, onDiagramReady, onBlogReady });
  onArtifactReadyRef.current = { onFocusReady, onDiagramReady, onBlogReady };
  const onToastRef = useRef(onToast);
  onToastRef.current = onToast;

  const abortRef = useRef<AbortController | null>(null);
  const hasSnapshotRef = useRef(false);
  const hasErroredOnceRef = useRef(false);
  const blocksRef = useRef(blocks);
  const activeJobRef = useRef<JobState | null>(null);
  const jobProgressRef = useRef(new Map<string, number>());
  const jobRevisionRef = useRef(0);
  const lastFetchedJobIdRef = useRef<string | null>(null);

  // Monotonic generation + active paperId guard so stale responses/events NEVER cross-contaminate
  const generationRef = useRef(0);
  const activePaperIdRef = useRef<string | null>(paperId);
  activePaperIdRef.current = paperId;

  // Update the ref immediately so batched SSE events and snapshots see the latest blocks.
  const updateBlocks = useCallback((update: (prev: PaperBlock[]) => PaperBlock[]) => {
    const prev = blocksRef.current;
    const next = update(prev);
    if (next === prev) return;
    blocksRef.current = next;
    setBlocks(next);
  }, []);

  const replaceSingleBlock = useCallback((updated: PaperBlock) => {
    if (updated.paper_id !== activePaperIdRef.current) return;
    updateBlocks((prev) => {
      const idx = prev.findIndex((b) => b.block_id === updated.block_id);
      if (idx === -1) {
        return [...prev, updated].sort((a, b) => a.order_index - b.order_index);
      }
      const next = prev.slice();
      next[idx] = updated;
      return next;
    });
  }, [updateBlocks]);

  const applyActiveJob = useCallback((incoming: JobState | null, fromWire = true) => {
    let next = incoming;
    if (incoming) {
      const key = `${incoming.paper_id}:${incoming.id}`;
      const progress = Math.max(
        jobProgressRef.current.get(key) ?? 0,
        incoming.status === "completed" ? 1 : fromWire ? jobOverallProgress(incoming) : incoming.progress,
      );
      jobProgressRef.current.set(key, progress);
      next = { ...incoming, progress };
    }
    activeJobRef.current = next;
    setActiveJob(next);
  }, []);

  const refreshState = useCallback(async (background = false, expectedJobId?: string) => {
    const targetPaperId = activePaperIdRef.current;
    const expectedGen = generationRef.current;
    const jobRevision = jobRevisionRef.current;
    const blocksAtRequest = blocksRef.current;
    if (!targetPaperId) return;
    const reconcilePosition = captureReadingPositionRef.current?.();

    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;

    try {
      const snapshot = await api.getPaperState(targetPaperId, ac.signal);
      if (
        ac.signal.aborted ||
        generationRef.current !== expectedGen ||
        activePaperIdRef.current !== targetPaperId
      ) {
        return;
      }
      hasSnapshotRef.current = true;
      const liveJob = activeJobRef.current;
      const storedJob = snapshot.active_job;
      const receivedLiveUpdate = jobRevisionRef.current !== jobRevision;
      if (liveJob && storedJob?.id === liveJob.id &&
          (receivedLiveUpdate || Date.parse(liveJob.updated_at) > Date.parse(storedJob.updated_at))) {
        applyActiveJob({
          ...liveJob,
          job_type: storedJob.job_type,
          progress: Math.max(liveJob.progress, jobOverallProgress(storedJob)),
          started_at: storedJob.started_at ?? liveJob.started_at,
          payload: storedJob.payload,
        }, false);
      } else if (!receivedLiveUpdate && (storedJob === null || !expectedJobId || storedJob.id === expectedJobId)) {
        applyActiveJob(storedJob);
      }
      const translatedCount = retranslationCount(activeJobRef.current);
      const detail = reconcilePosition?.(snapshot.paper) ?? snapshot.paper;
      const nextPaper = translatedCount === undefined ? detail : { ...detail, translated_blocks: translatedCount };
      setPaper(nextPaper);
      updateBlocks((current) => {
        if (current === blocksAtRequest) return snapshot.blocks;
        // A streamed update can land while the structured snapshot is in flight.
        const before = new Map(blocksAtRequest.map((block) => [block.block_id, block]));
        const merged = new Map(snapshot.blocks.map((block) => [block.block_id, block]));
        for (const block of current) {
          if (before.get(block.block_id) !== block && block.version >= (merged.get(block.block_id)?.version ?? 0)) {
            merged.set(block.block_id, block);
          }
        }
        return [...merged.values()].sort((a, b) => a.order_index - b.order_index);
      });
      setAnnotations(snapshot.annotations);
      setError(null);
      onPaperUpdatedRef.current?.(nextPaper);
    } catch (err) {
      if (ac.signal.aborted || generationRef.current !== expectedGen) return;
      const msg = err instanceof Error ? err.message : "加载论文内容失败";
      if (!background || !hasSnapshotRef.current) setError(msg);
    } finally {
      if (!ac.signal.aborted && generationRef.current === expectedGen) {
        setLoading(false);
      }
    }
  }, [applyActiveJob, updateBlocks]);

  useEffect(() => {
    generationRef.current += 1;
    const currentGen = generationRef.current;
    activePaperIdRef.current = paperId;

    abortRef.current?.abort();
    hasSnapshotRef.current = false;
    hasErroredOnceRef.current = false;

    // Immediately clear previous paper's state so switching papers never flashes stale content
    setPaper(null);
    lastFetchedJobIdRef.current = null;
    applyActiveJob(null);
    updateBlocks(() => []);
    setAnnotations([]);
    setError(null);

    if (!paperId) {
      setLoading(false);
      return;
    }

    setLoading(true);

    // 1. Immediately fetch authoritative DB state snapshot
    void refreshState();

    if (isPublicMode()) return () => abortRef.current?.abort();

    // 2. Open EventSource stream for incremental updates
    const es = new EventSource(api.eventsUrl(paperId));

    const isStale = () =>
      generationRef.current !== currentGen || activePaperIdRef.current !== paperId;

    es.onopen = () => {
      if (isStale()) return;
      if (hasErroredOnceRef.current) {
        hasErroredOnceRef.current = false;
        void refreshState();
        onArtifactReadyRef.current.onFocusReady?.(paperId);
        onArtifactReadyRef.current.onDiagramReady?.(paperId);
      }
    };

    es.onerror = () => {
      if (isStale()) return;
      hasErroredOnceRef.current = true;
    };

    const handlePayload = (raw: string, fallbackType?: string) => {
      if (isStale()) return;
      let evt: SSEEvent;
      try {
        evt = JSON.parse(raw) as SSEEvent;
      } catch {
        return;
      }
      if (evt.paper_id && evt.paper_id !== paperId) return;
      const eventType = evt.event || fallbackType;
      const data = evt.data ?? {};

      switch (eventType) {
        case "heartbeat":
          return;

        case "resync":
          onArtifactReadyRef.current.onFocusReady?.(paperId);
          onArtifactReadyRef.current.onDiagramReady?.(paperId);
          void refreshState();
          return;

        case "snapshot":
          void refreshState();
          return;

        case "job_progress": {
          const incomingJobId = evt.job_id || null;
          const prevJob = activeJobRef.current;
          const isDifferentJob = Boolean(
            incomingJobId && (!prevJob || prevJob.id !== incomingJobId),
          );
          const stageStr = typeof data.stage === "string" ? data.stage : "";
          const inferredJobType: JobState["job_type"] =
            typeof data.job_type === "string"
              ? (data.job_type as JobState["job_type"])
              : !isDifferentJob && prevJob
                ? prevJob.job_type
                : stageStr === "babeldoc" || stageStr === "ensure_pdf"
                  ? "fallback_babeldoc"
                  : "ingest_and_translate";

          const now = evt.timestamp || new Date().toISOString();
          const previous = isDifferentJob ? null : prevJob;
          if (previous && Date.parse(now) < Date.parse(previous.updated_at)) return;
          const status = (data.status as JobState["status"]) ?? previous?.status ?? "running";
          jobRevisionRef.current += 1;
          applyActiveJob({
            id: incomingJobId || previous?.id || "active",
            paper_id: paperId,
            job_type: inferredJobType,
            status,
            stage: stageStr || previous?.stage || "",
            stage_label: typeof data.stage_label === "string" ? data.stage_label : previous?.stage_label ?? "",
            progress: typeof data.progress === "number" ? data.progress : previous?.progress ?? 0,
            total_steps: typeof data.total_steps === "number" ? data.total_steps : previous?.total_steps ?? 0,
            completed_steps: typeof data.completed_steps === "number" ? data.completed_steps : previous?.completed_steps ?? 0,
            failed_steps: typeof data.failed_steps === "number" ? data.failed_steps : previous?.failed_steps ?? 0,
            error_message: previous?.error_message ?? null,
            payload: previous?.payload ?? {},
            created_at: previous?.created_at ?? now,
            started_at: previous?.started_at ?? (status === "running" ? now : null),
            finished_at: previous?.finished_at ?? null,
            updated_at: now,
          }, typeof data.progress === "number");
          const translatedCount = retranslationCount(activeJobRef.current);
          if (translatedCount !== undefined) {
            setPaper((prev) => prev?.id === paperId && prev.translated_blocks !== translatedCount
              ? { ...prev, translated_blocks: translatedCount } : prev);
          }
          // When an unseen job_id starts, refresh authoritative job metadata once
          if (isDifferentJob && incomingJobId && lastFetchedJobIdRef.current !== incomingJobId) {
            lastFetchedJobIdRef.current = incomingJobId;
            void refreshState(true, incomingJobId);
          }
          return;
        }

        case "stage_changed": {
          const nextState = data.pipeline_state as PaperPipelineState | undefined;
          const nextLabel = data.stage_label as string | undefined;
          const job = activeJobRef.current;
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            if (evt.job_id === job?.id && isSupplementalPdfJob(prev, job)) return prev;
            const updated: PaperDetail = {
              ...prev,
              pipeline_state: nextState ?? prev.pipeline_state,
              stage_label: nextLabel ?? prev.stage_label,
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          if (nextState === "prescanning" || nextState === "translating") {
            if (blocksRef.current.length === 0) {
              void refreshState();
            }
          }
          return;
        }

        case "brief_ready": {
          const brief = data.brief as TranslationBrief | undefined;
          const questions = Array.isArray(data.suggested_questions)
            ? data.suggested_questions.filter((question): question is string => typeof question === "string" && Boolean(question.trim()))
            : brief?.suggested_questions;
          if (!brief && !questions) return;
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const updated: PaperDetail = {
              ...prev,
              brief: brief ?? prev.brief,
              suggested_questions: questions?.length ? questions : prev.suggested_questions,
              one_line_summary: brief?.one_line_summary_zh || prev.one_line_summary,
              tags: prev.tags.length > 0 ? prev.tags : brief?.suggested_tags ?? prev.tags,
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          return;
        }

        case "overview_ready": {
          const overview = data.overview as PaperOverview | undefined;
          if (!overview) return;
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const updated: PaperDetail = {
              ...prev,
              overview,
              one_line_summary: overview.one_line_summary || prev.one_line_summary,
              tags: overview.tags?.length ? overview.tags : prev.tags,
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          return;
        }

        case "block_translated": {
          const block = data.block as PaperBlock | undefined;
          if (!block || block.paper_id !== paperId) return;
          replaceSingleBlock(block);

          const job = activeJobRef.current;
          const retranslating = isActiveJob(job) && job.job_type === "retranslate_html";
          const translatedCount = blocksRef.current.filter(
            (b) => b.translatable && (b.status === "draft" || b.status === "polished"),
          ).length;
          const cleanedTitle =
            block.kind === "title" && block.draft_zh ? cleanTitleZh(block.draft_zh, block.placeholders) : null;

          setPaper((p) => {
            if (!p || p.id !== paperId) return p;
            return {
              ...p,
              title_zh: cleanedTitle || p.title_zh,
              // A retranslation can still have old drafts in memory. Use its job counters.
              translated_blocks: retranslating ? p.translated_blocks : Math.max(p.translated_blocks, translatedCount),
            };
          });
          return;
        }

        case "block_polished": {
          const block = data.block as PaperBlock | undefined;
          if (!block || block.paper_id !== paperId) return;
          replaceSingleBlock(block);
          return;
        }

        case "block_failed": {
          const blockId = data.block_id as string | undefined;
          if (!blockId) return;
          updateBlocks((prev) => {
            const idx = prev.findIndex((b) => b.block_id === blockId);
            const target = prev[idx];
            if (!target) return prev;
            const next = prev.slice();
            next[idx] = {
              ...target,
              status: "failed",
              qa_flags: Array.isArray(data.qa_flags) ? (data.qa_flags as string[]) : target.qa_flags,
              retry_count:
                typeof data.retry_count === "number" ? data.retry_count : target.retry_count,
            };
            return next;
          });
          return;
        }

        case "polish_ready": {
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const updated: PaperDetail = {
              ...prev,
              polish_ready: true,
              polish_applied: data.auto_applied ? true : prev.polish_applied,
              polished_blocks:
                typeof data.polished_blocks === "number"
                  ? data.polished_blocks
                  : prev.polished_blocks,
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          void refreshState();
          return;
        }

        case "layout_ready": {
          onLayoutReadyRef.current?.(paperId);
          return;
        }

        case "paper_meta_ready": {
          const titleBlock = blocksRef.current.find((block) => block.kind === "title");
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const { icon_kind: iconKind } = data;
            const titleZh = nullableString(data.title_zh, prev.title_zh);
            const updated: PaperDetail = {
              ...prev,
              primary_org: nullableString(data.primary_org, prev.primary_org),
              org_domain: nullableString(data.org_domain, prev.org_domain),
              icon_url: nullableString(data.icon_url, prev.icon_url),
              icon_kind: iconKind === "emblem" || iconKind === "org" || iconKind === null ? iconKind : prev.icon_kind,
              ai_rating: nullableNumber(data.ai_rating, prev.ai_rating),
              ai_rating_reason: nullableString(data.ai_rating_reason, prev.ai_rating_reason),
              user_rating: nullableNumber(data.user_rating, prev.user_rating),
              year: nullableNumber(data.year, prev.year),
              venue: nullableString(data.venue, prev.venue),
              title_zh: titleZh === null ? null : cleanTitleZh(titleZh, titleBlock?.placeholders) || prev.title_zh,
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          return;
        }

        case "focus_ready":
          onArtifactReadyRef.current.onFocusReady?.(paperId);
          return;

        case "diagram_ready":
          onArtifactReadyRef.current.onDiagramReady?.(paperId);
          return;

        case "blog_ready":
          onArtifactReadyRef.current.onBlogReady?.(paperId);
          void refreshState(true);
          return;

        case "paper_ready": {
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const updated: PaperDetail = {
              ...prev,
              active_mode: (data.active_mode as RenderMode) ?? prev.active_mode,
              available_modes: Array.isArray(data.available_modes)
                ? (data.available_modes as RenderMode[])
                : prev.available_modes,
              pipeline_state: (data.pipeline_state as PaperPipelineState) ?? "completed",
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          if (!evt.job_id || evt.job_id === activeJobRef.current?.id) {
            jobRevisionRef.current += 1;
            applyActiveJob(null);
          }
          void refreshState();
          return;
        }

        case "paper_failed": {
          setPaper((prev) => {
            if (!prev || prev.id !== paperId) return prev;
            const updated: PaperDetail = {
              ...prev,
              pipeline_state: "failed",
              error_message:
                typeof data.error_message === "string" ? data.error_message : "未能完成翻译",
            };
            onPaperUpdatedRef.current?.(updated);
            return updated;
          });
          if (!evt.job_id || evt.job_id === activeJobRef.current?.id) {
            jobRevisionRef.current += 1;
            applyActiveJob(null);
          }
          onToastRef.current?.("error", "翻译中断，可点击顶部「继续翻译」重试");
          return;
        }
      }
    };

    const listeners: Array<[string, (e: MessageEvent) => void]> = [];
    for (const evName of SSE_EVENTS) {
      const fn = (e: MessageEvent) => handlePayload(String(e.data ?? ""), evName);
      es.addEventListener(evName, fn as EventListener);
      listeners.push([evName, fn]);
    }
    es.onmessage = (e) => handlePayload(String(e.data ?? ""));

    return () => {
      for (const [evName, fn] of listeners) {
        es.removeEventListener(evName, fn as EventListener);
      }
      es.close();
      abortRef.current?.abort();
    };
  }, [paperId, applyActiveJob, refreshState, replaceSingleBlock, updateBlocks]);

  return {
    loading,
    error,
    paper,
    activeJob,
    blocks,
    annotations,
    refreshState,
    setPaper,
    setAnnotations,
    replaceSingleBlock,
  };
}
