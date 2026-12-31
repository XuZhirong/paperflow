import { isPublicMode } from "../lib/runtime";
import { AnimatePresence, m, useIsPresent } from "motion/react";
import { useNativeDialog } from "../hooks/useNativeDialog";
import { viewVariants, usePrefersReducedMotion } from "../lib/motion";
import {
  ArrowLeft,
  ArrowUp,
  BookMarked,
  CornerDownRight,
  FileText,
  FileUp,
  Focus,
  Moon,
  ListTree,
  PanelRight,
  Search,
  Settings,
  Sparkles,
  Sun,
} from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useCommunityHits } from "../hooks/useCommunityHits";
import { api, PAPER_INGEST_LIMIT } from "../lib/api";
import { citationExcerpt, inlineCitationBlock, renderAnswerCitations, sectionCitationLabel } from "../lib/answerCitations";
import { communityVersion, type CommunityImported } from "../lib/community";
import { SEARCH_FIELD_LABELS } from "../lib/labels";
import { formatIngestError } from "../lib/llmErrors";
import { renderInlineMathText, renderMarkdownWithMath } from "../lib/markdown";
import { classifyOmniInput, indexPaperInputs, ingestPaperLinks, matchPaperInput } from "../lib/paperOmni";
import type { AskLibraryResponse, InlineTurn, LibraryCitation, PaperIngestResultItem, PaperSummary, SearchHit } from "../types/api";
import type { CommunityCheckItem } from "../types/community";
import type { ReaderViewMode } from "../types/ui";
import {
  IconModeInterleaved,
  IconModeOriginal,
} from "./Icons";

interface CommandPaletteProps {
  open: boolean;
  initialQuestion?: string;
  discoverMode?: boolean;
  hasDiscoverPreview?: boolean;
  papers: PaperSummary[];
  currentPaperId: string | null;
  readerLocked: boolean;
  canToggleToc: boolean;
  canUseFocus: boolean;
  focusActive: boolean;
  resolvedTheme: "light" | "dark";
  onClose: () => void;
  onSelectPaper: (paperId: string, blockId?: string | null) => void;
  onViewModeChange: (mode: ReaderViewMode) => void;
  onToggleToc: () => void;
  onToggleRight: () => void;
  onToggleFocus: () => void;
  onOpenInterpretation: () => void;
  onOpenBatchIngest: () => void;
  checkCommunityEnabled?: boolean;
  onCommunityImported?: CommunityImported;
  onIngested: (items: PaperIngestResultItem[]) => Promise<void>;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
  onOpenSettings: (tab: "settings" | "glossary") => void;
  onToggleTheme: () => void;
}

interface PaletteItem {
  id: string;
  group: string;
  title: string;
  subtitle?: string;
  shortcut?: string;
  icon: React.ReactNode;
  keepOpen?: boolean;
  run: () => void;
}

export function CommandPalette(props: CommandPaletteProps) {
  return (
    <AnimatePresence>
      {props.open && <CommandPaletteDialog key={props.initialQuestion ?? ""} {...props} />}
    </AnimatePresence>
  );
}

function PaletteBody({ children }: { children: React.ReactNode }) {
  const present = useIsPresent();
  const reduced = usePrefersReducedMotion();
  return <m.div className="pf-cmdk-mode" data-exiting={present ? undefined : ""} inert={!present}
    variants={viewVariants(reduced)} initial="initial" animate="animate" exit="exit">{children}</m.div>;
}

function CommandPaletteDialog({
  open,
  initialQuestion,
  discoverMode = false,
  hasDiscoverPreview = false,
  papers,
  currentPaperId,
  readerLocked,
  canToggleToc,
  canUseFocus,
  focusActive,
  resolvedTheme,
  onClose,
  onSelectPaper,
  onViewModeChange,
  onToggleToc,
  onToggleRight,
  onToggleFocus,
  onOpenInterpretation,
  onOpenBatchIngest,
  checkCommunityEnabled = false,
  onCommunityImported,
  onIngested,
  onToast,
  onOpenSettings,
  onToggleTheme,
}: CommandPaletteProps) {
  const [query, setQuery] = useState(initialQuestion ?? "");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const omniInputRef = useRef<HTMLInputElement | null>(null);

  // Omni-Ask state with bounded multi-turn history
  const [omniMode, setOmniMode] = useState(!isPublicMode() && Boolean(initialQuestion));
  const [omniQuestion, setOmniQuestion] = useState(initialQuestion ?? "");
  const [omniHistory, setOmniHistory] = useState<InlineTurn[]>([]);
  const [omniFollowUpInput, setOmniFollowUpInput] = useState("");
  const [omniLoading, setOmniLoading] = useState(!isPublicMode() && Boolean(initialQuestion));
  const [omniError, setOmniError] = useState<string | null>(null);
  const [omniResult, setOmniResult] = useState<AskLibraryResponse | null>(null);
  const omniAbortRef = useRef<AbortController | null>(null);
  const omniHistoryRef = useRef<InlineTurn[]>([]);
  omniHistoryRef.current = omniHistory;
  const [importing, setImporting] = useState(false);
  const importPending = useRef(false);
  const [communityImporting, setCommunityImporting] = useState(false);
  const communityImportPending = useRef(false);
  const intent = useMemo(() => classifyOmniInput(query), [query]);
  const inputIndex = useMemo(() => indexPaperInputs(papers), [papers]);
  const lookupInputs = useMemo(
    () => (!isPublicMode() && intent.kind === "import"
      ? intent.inputs.filter((value) => !matchPaperInput(value, inputIndex))
      : []),
    [intent, inputIndex],
  );
  const community = useCommunityHits(
    lookupInputs,
    Boolean(!isPublicMode() && checkCommunityEnabled && onCommunityImported && lookupInputs.length <= PAPER_INGEST_LIMIT),
  );
  const communityHits = useMemo(
    () => community.items.filter((item): item is CommunityCheckItem & { slug: string } =>
      item.status === "community_hit" && Boolean(item.slug)),
    [community.items],
  );

  const paperTitleMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const p of papers) {
      m.set(p.id, p.title_zh || p.title || p.input_raw);
    }
    return m;
  }, [papers]);

  const present = useNativeDialog(dialogRef, inputRef);
  useLayoutEffect(() => {
    if (present) (omniMode ? omniInputRef : inputRef).current?.focus({ preventScroll: true });
  }, [omniMode, present]);
  useEffect(() => {
    if (!present) omniAbortRef.current?.abort();
    return () => omniAbortRef.current?.abort();
  }, [present]);

  useEffect(() => {
    if (!open || omniMode) return;
    if (intent.kind === "empty" || (!isPublicMode() && intent.kind === "import")) {
      setSearchHits([]);
      return;
    }
    const q = isPublicMode() ? query.trim() : "query" in intent ? intent.query : "";
    const ac = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const res = await api.search(q, { limit: 8, signal: ac.signal });
        if (!ac.signal.aborted) setSearchHits(res.hits);
      } catch {
        if (!ac.signal.aborted) setSearchHits([]);
      }
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ac.abort();
    };
  }, [open, omniMode, intent, query]);

  const runOmniAsk = useCallback(
    async (rawQuestion: string, resetHistory = false) => {
      const q = rawQuestion.trim();
      if (!q) return;
      omniAbortRef.current?.abort();
      const ac = new AbortController();
      omniAbortRef.current = ac;

      const priorHistory = resetHistory ? [] : omniHistoryRef.current;

      setOmniMode(true);
      setOmniQuestion(q);
      setOmniFollowUpInput("");
      setOmniLoading(true);
      setOmniError(null);
      if (resetHistory) {
        setOmniHistory([]);
      }



      try {
        const res = await api.askLibrary(
          {
            question: q,
            current_paper_id: currentPaperId,
            limit_papers: 6,
            history: priorHistory,
          },
          ac.signal,
        );
        if (!ac.signal.aborted) {
          setOmniResult(res);
          const nextHist: InlineTurn[] = [
            ...priorHistory,
            { role: "user", content: q },
            { role: "assistant", content: res.answer_md },
          ];
          setOmniHistory(nextHist);
        }
      } catch (err) {
        if (!ac.signal.aborted) {
          setOmniError(err instanceof Error ? err.message : "问答请求失败，请稍后重试");
        }
      } finally {
        if (!ac.signal.aborted) setOmniLoading(false);
      }
    },
    [currentPaperId],
  );

  useEffect(() => {
    if (!isPublicMode() && present && initialQuestion) void runOmniAsk(initialQuestion, true);
  }, [present, initialQuestion, runOmniAsk]);

  const importLinks = useCallback(async (inputs: readonly string[], closeOnSuccess = true) => {
    if (importPending.current) return;
    importPending.current = true;
    setImporting(true);
    try {
      const results = await ingestPaperLinks(inputs, inputIndex);
      const failures = results.filter((item) => item.status === "error" || !item.paper_id);
      if (failures.length) {
        setQuery([...new Set(failures.map(({ input_raw }) => input_raw))].join("\n"));
        const firstError = formatIngestError(failures[0]?.error).message;
        onToast("error", `${failures.length} 篇导入失败：${firstError}`);
      } else if (closeOnSuccess) onClose();
      await onIngested(results);
    } catch (error) {
      const msg = formatIngestError(error instanceof Error ? error.message : null).message;
      onToast("error", msg);
    } finally {
      importPending.current = false;
      setImporting(false);
    }
  }, [inputIndex, onClose, onIngested, onToast]);

  const importCommunityHits = useCallback(async (
    hits: ReadonlyArray<CommunityCheckItem & { slug: string }>,
    allInputs: readonly string[],
  ) => {
    if (!onCommunityImported || communityImportPending.current || importPending.current || !hits.length) return;
    communityImportPending.current = true;
    setCommunityImporting(true);
    const hitInputSet = new Set(hits.map((hit) => hit.input));
    const remainingInputs = allInputs.filter((value) => !hitInputSet.has(value));
    const failedInputs: string[] = [];
    let firstError = "";
    try {
      const openSingle = allInputs.length === 1 && hits.length === 1;
      for (const hit of hits) {
        try {
          const result = await api.importCommunity(hit.slug);
          await onCommunityImported(result, openSingle);
        } catch (err) {
          failedInputs.push(hit.input);
          if (!firstError) firstError = err instanceof Error ? err.message : "社区导入失败";
        }
      }
      if (failedInputs.length) {
        onToast("error", `${failedInputs.length} 篇社区精读导入失败：${firstError}`);
      }
      if (remainingInputs.length > 0) {
        communityImportPending.current = false;
        setCommunityImporting(false);
        await importLinks(remainingInputs, failedInputs.length === 0);
        if (failedInputs.length) {
          setQuery((prev) => [...new Set([...failedInputs, ...prev.split(/\r?\n/).filter(Boolean)])].join("\n"));
        }
        return;
      }
      if (failedInputs.length) {
        setQuery(failedInputs.join("\n"));
      } else {
        onClose();
      }
    } finally {
      communityImportPending.current = false;
      setCommunityImporting(false);
    }
  }, [importLinks, onClose, onCommunityImported, onToast]);

  const items = useMemo<PaletteItem[]>(() => {
    const trimmed = query.trim();
    const q = trimmed.toLowerCase();
    const batchImport: PaletteItem = {
      id: "act-import",
      group: "导入",
      title: "导入链接或 PDF",
      shortcut: "N",
      icon: <FileUp size={14} />,
      run: onOpenBatchIngest,
    };
    if (!isPublicMode() && intent.kind === "import") {
      const { inputs } = intent;
      const existing = inputs.length === 1 ? matchPaperInput(inputs[0]!, inputIndex) : null;
      if (!existing && communityHits.length > 0 && onCommunityImported) {
        const hitInputSet = new Set(communityHits.map((hit) => hit.input));
        const remainingCount = inputs.filter((value) => !hitInputSet.has(value)).length;
        const primaryHit = communityHits[0]!;
        const hitDetails = [
          communityVersion(primaryHit.arxiv_version),
          primaryHit.contributor ? `@${primaryHit.contributor}` : "匿名提交",
        ].filter(Boolean).join(" · ");
        return [
          {
            id: "quick-community-import",
            group: "社区精读",
            title: communityImporting
              ? "正在导入社区精读…"
              : inputs.length === 1
                ? "1 秒免费导入社区精读版"
                : `1 秒导入 ${communityHits.length} 篇社区精读${remainingCount ? `（其余 ${remainingCount} 篇自行解析）` : ""}`,
            subtitle: inputs.length === 1
              ? `社区已有精读版${hitDetails ? `（${hitDetails}）` : ""}，无需重新翻译`
              : "优先使用社区已有精读版，省去重复解析",
            icon: <Sparkles size={14} color="var(--pf-accent)" />,
            keepOpen: true,
            run: () => void importCommunityHits(communityHits, inputs),
          },
          {
            id: "quick-import",
            group: "导入",
            title: importing ? "正在导入…" : inputs.length === 1 ? "仍要自行解析翻译" : `全部自行解析（${inputs.length} 篇）`,
            subtitle: "不使用社区版本，由本地模型从头解析",
            icon: <FileUp size={14} />,
            keepOpen: true,
            run: () => void importLinks(inputs),
          },
          batchImport,
        ];
      }
      return [{
        id: "quick-import",
        group: "导入",
        title: existing ? "已在书库 · 打开" : importing ? "正在导入…" :
          community.checking ? "正在查找社区精读…" :
          inputs.length === 1 ? "开始导入" : `导入 ${inputs.length} 篇`,
        subtitle: existing ? paperTitleMap.get(existing.id) :
          community.checking ? "命中社区精读可直接 1 秒免费导入" : undefined,
        icon: <FileUp size={14} />,
        keepOpen: !existing,
        run: () => {
          if (existing) onSelectPaper(existing.id);
          else if (!community.checking) void importLinks(inputs);
        },
      }, batchImport];
    }

    const omniItems: PaletteItem[] =
      !isPublicMode() && trimmed.length >= 2
        ? [
            {
              id: "omni-ask-library",
              group: "全库问答",
              title: `问整个论文库：「${trimmed}」`,
              subtitle: "跨论文检索并综合回答，附可跳转引用来源",
              shortcut: "⌘↵",
              icon: <Sparkles size={14} color="var(--pf-accent)" />,
              keepOpen: true,
              run: () => void runOmniAsk(trimmed, true),
            },
          ]
        : [];

    const actions: PaletteItem[] = [
      ...(canUseFocus
        ? [
            {
              id: "act-focus",
              group: "快捷操作",
              title: focusActive ? "关闭重点聚光灯" : "开启重点聚光灯",
              shortcut: "F",
              icon: <Focus size={14} />,
              run: () => onToggleFocus(),
            },
          ]
        : []),
      ...(currentPaperId
        ? [
            {
              id: "act-interpretation",
              group: "快捷操作",
              title: "打开论文解读",
              icon: <BookMarked size={14} />,
              run: onOpenInterpretation,
            },
          ]
        : []),
      ...(currentPaperId && !readerLocked && !discoverMode
        ? [
            {
              id: "act-view-1",
              group: "快捷操作",
              title: "切换视图：精读",
              shortcut: "1",
              icon: <IconModeInterleaved size={14} />,
              run: () => onViewModeChange("interleaved"),
            },
            {
              id: "act-view-2",
              group: "快捷操作",
              title: "切换视图：PDF",
              shortcut: "2",
              icon: <IconModeOriginal size={14} />,
              run: () => onViewModeChange("pdf"),
            },
          ]
        : []),
      ...(canToggleToc ? [{
        id: "act-toc",
        group: "快捷操作",
        title: "切换目录",
        shortcut: "[",
        icon: <ListTree size={14} />,
        run: onToggleToc,
      }] : []),
      ...(currentPaperId || (discoverMode && hasDiscoverPreview)
        ? [
            {
              id: "act-right",
              group: "快捷操作",
              title: discoverMode ? "关闭论文预览" : "切换右侧面板",
              shortcut: "]",
              icon: <PanelRight size={14} />,
              run: () => onToggleRight(),
            },
          ]
        : []),
      {
        id: "act-settings",
        group: "快捷操作",
        title: "打开常规设置",
        shortcut: ",",
        icon: <Settings size={14} />,
        run: () => onOpenSettings("settings"),
      },
      {
        id: "act-glossary",
        group: "快捷操作",
        title: "管理专有名词",
        shortcut: "G",
        icon: <BookMarked size={14} />,
        run: () => onOpenSettings("glossary"),
      },
      {
        id: "act-theme",
        group: "快捷操作",
        title: resolvedTheme === "dark" ? "切换到浅色外观" : "切换到深色外观",
        icon: resolvedTheme === "dark" ? <Sun size={14} /> : <Moon size={14} />,
        run: () => onToggleTheme(),
      },
    ];

    const currentPaper = isPublicMode() ? papers.find(({ id }) => id === currentPaperId) : null;
    const availableActions = isPublicMode() ? actions.filter(({ id }) =>
      id !== "act-glossary" && (id !== "act-view-2" || currentPaper?.has_origin_pdf || currentPaper?.has_dual_pdf)) : actions;
    const filteredActions = q
      ? availableActions.filter(
          (a) =>
            a.title.toLowerCase().includes(q) ||
            (a.shortcut && a.shortcut.toLowerCase() === q),
        )
      : availableActions;

    const matchedPapers: PaletteItem[] = papers
      .filter((p) => {
        if (!q) return true;
        return (
          p.title.toLowerCase().includes(q) ||
          (p.title_zh ?? "").toLowerCase().includes(q) ||
          (p.arxiv_id ?? "").toLowerCase().includes(q) ||
          p.tags.some((t) => t.toLowerCase().includes(q))
        );
      })
      .slice(0, 8)
      .map((p) => ({
        id: `paper-${p.id}`,
        group: "论文",
        title: p.title_zh || p.title || p.input_raw,
        subtitle: p.arxiv_id || p.title,
        icon: <FileText size={14} />,
        run: () => onSelectPaper(p.id),
      }));

    const contentHits: PaletteItem[] = searchHits.map((hit, idx) => ({
      id: `hit-${hit.paper_id}-${hit.block_id ?? idx}-${idx}`,
      group: "正文与笔记",
      title: hit.paper_title_zh || hit.paper_title,
      subtitle: `${SEARCH_FIELD_LABELS[hit.field] ?? hit.field} · ${hit.snippet}`,
      icon: <Search size={14} />,
      run: () => onSelectPaper(hit.paper_id, hit.block_id),
    }));

    const importItems = !isPublicMode() && (!q || batchImport.title.toLowerCase().includes(q) || q === "n") ? [batchImport] : [];
    return [...importItems, ...omniItems, ...filteredActions, ...matchedPapers, ...contentHits];
  }, [
    query,
    intent,
    inputIndex,
    importing,
    communityImporting,
    community.checking,
    communityHits,
    importLinks,
    importCommunityHits,
    onCommunityImported,
    paperTitleMap,
    discoverMode,
    hasDiscoverPreview,
    papers,
    currentPaperId,
    readerLocked,
    canToggleToc,
    searchHits,
    canUseFocus,
    focusActive,
    resolvedTheme,
    runOmniAsk,
    onOpenBatchIngest,
    onToggleFocus,
    onOpenInterpretation,
    onViewModeChange,
    onToggleToc,
    onToggleRight,
    onOpenSettings,
    onToggleTheme,
    onSelectPaper,
  ]);

  // Preserve selection by stable ID across async search results
  const selectedIdx = useMemo(() => {
    if (items.length === 0) return -1;
    if (selectedId) {
      const found = items.findIndex((it) => it.id === selectedId);
      if (found !== -1) return found;
    }
    return 0;
  }, [items, selectedId]);

  const executeItem = (item: PaletteItem | undefined) => {
    if (!item) return;
    if (!item.keepOpen) onClose();
    item.run();
  };

  const refCount = omniResult
    ? (omniResult.context_paper_count ?? omniResult.matched_paper_count)
    : 0;
  const omniCitations = useMemo(() => {
    const byBlock = new Map<string, LibraryCitation | null>();
    for (const cite of omniResult?.citations ?? []) {
      if (!cite.block_id) continue;
      // A block ID is local to its paper. Ambiguous references remain accessible in the source list.
      const previous = byBlock.get(cite.block_id);
      byBlock.set(cite.block_id, previous === undefined ? cite : previous?.paper_id === cite.paper_id ? previous : null);
    }
    return byBlock;
  }, [omniResult]);
  const omniAnswerHtml = useMemo(() => renderAnswerCitations(renderMarkdownWithMath(omniResult?.answer_md ?? ""), (id) => {
    const cite = omniCitations.get(id);
    if (!cite) return;
    const label = sectionCitationLabel(cite.section_title);
    return { label, excerpt: citationExcerpt(cite.excerpt), group: `${cite.paper_id}:${label}` };
  }), [omniResult, omniCitations]);

  let lastGroup = "";

  return (
    <dialog
      ref={dialogRef}
      className="pf-rail-dialog pf-cmdk-dialog"
      inert={!present}
      aria-label="快捷搜索与全库问答"
      onCancel={(event) => {
        event.preventDefault();
        event.stopPropagation();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
        <div className="pf-cmdk-modes">
        <AnimatePresence initial={false}>
        {omniMode ? (
          <PaletteBody key="ask">
            {/* Omni-Answer Header */}
            <div className="pf-cmdk-input-wrap" style={{ justifyContent: "space-between" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
                <button
                  type="button"
                  className="pf-micro-action"
                  onClick={() => {
                    omniAbortRef.current?.abort();
                    setOmniMode(false);
                    setOmniLoading(false);

                  }}
                >
                  <ArrowLeft size={13} />
                  <span>返回搜索</span>
                </button>
                <span
                  style={{
                    fontSize: 13.5,
                    fontWeight: 560,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                  title={omniQuestion}
                >
                  {omniQuestion}
                </span>
              </div>
              <div style={{ display: "inline-flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                {omniResult && refCount > 0 && (
                  <span className="pf-badge pf-badge-accent">已参考 {refCount} 篇论文</span>
                )}
                <span className="pf-kbd">ESC</span>
              </div>
            </div>

            {/* Omni-Answer Body — Compact Citations Keep Follow-up Chips Above the Fold */}
            <div className="pf-omni-body">
              {omniLoading ? (
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 9,
                    padding: "40px 12px",
                    color: "var(--pf-text-secondary)",
                    fontSize: 13,
                  }}
                >
                  <span className="pf-filament" aria-hidden="true" />
                  <span>正在检索整个论文库并综合解答…</span>
                </div>
              ) : omniError ? (
                <div style={{ padding: "24px 8px", textAlign: "center" }}>
                  <div style={{ color: "var(--pf-danger)", fontSize: 13, marginBottom: 12 }}>
                    {omniError}
                  </div>
                  <button
                    type="button"
                    className="pf-btn pf-btn-primary pf-btn-xs"
                    onClick={() => void runOmniAsk(omniQuestion, false)}
                  >
                    重试提问
                  </button>
                </div>
              ) : omniResult ? (
                <>
                  <div
                    className="pf-md-prose pf-editorial-prose"
                    style={{ fontSize: 13 }}
                    onClick={(event) => {
                      const id = inlineCitationBlock(event.target);
                      const cite = id && omniCitations.get(id);
                      if (!cite) return;
                      onClose();
                      onSelectPaper(cite.paper_id, cite.block_id);
                    }}
                    dangerouslySetInnerHTML={{ __html: omniAnswerHtml }}
                  />

                  {omniResult.citations.length > 0 && (
                    <div style={{ marginTop: 14 }}>
                      <div className="pf-editorial-heading" style={{ marginBottom: 5 }}>
                        引用来源
                      </div>
                      <div className="pf-omni-citations">
                        {omniResult.citations.map((cit, idx) => (
                          <button
                            key={`${cit.paper_id}-${cit.block_id ?? idx}-${idx}`}
                            type="button"
                            className="pf-omni-citation-card"
                            onClick={() => {
                              onClose();
                              onSelectPaper(cit.paper_id, cit.block_id);
                            }}
                          >
                            <div
                              style={{
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "space-between",
                                gap: 8,
                                marginBottom: cit.excerpt ? 2 : 0,
                              }}
                            >
                              <span
                                style={{
                                  fontSize: 12.25,
                                  fontWeight: 600,
                                  color: "var(--pf-text-primary)",
                                  overflow: "hidden",
                                  textOverflow: "ellipsis",
                                  whiteSpace: "nowrap",
                                }}
                              >
                                {paperTitleMap.get(cit.paper_id) || cit.paper_title}
                              </span>
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: 3,
                                  fontSize: 11,
                                  color: "var(--pf-accent)",
                                  flexShrink: 0,
                                }}
                              >
                                <CornerDownRight size={11} />
                                <span>{cit.section_title || "查看原文"}</span>
                              </span>
                            </div>
                            {cit.excerpt && (
                              <div
                                style={{
                                  fontSize: 11.5,
                                  color: "var(--pf-text-secondary)",
                                  lineHeight: 1.45,
                                  overflow: "hidden",
                                  textOverflow: "ellipsis",
                                  whiteSpace: "nowrap",
                                }}
                              >
                                {cit.excerpt}
                              </div>
                            )}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {omniResult.followups.length > 0 && (
                    <div style={{ marginTop: 14 }}>
                      <div className="pf-editorial-heading" style={{ marginBottom: 6 }}>
                        延伸追问
                      </div>
                      <div className="pf-inline-chip-list">
                        {omniResult.followups.map((fq, idx) => (
                          <button
                            key={`${idx}-${fq}`}
                            type="button"
                            className="pf-inline-chip"
                            onClick={() => void runOmniAsk(fq, false)}
                          >
                            <CornerDownRight size={11.5} style={{ flexShrink: 0 }} />
                            <span dangerouslySetInnerHTML={{ __html: renderInlineMathText(fq) }} />
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              ) : null}
            </div>

            {/* Inline Omni Follow-up Bar */}
            <div className="pf-chat-composer" style={{ padding: "9px 14px" }}>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void runOmniAsk(omniFollowUpInput, false);
                }}
                className="pf-composer-pill"
              >
                <input
                  ref={omniInputRef}
                  className="pf-composer-input"
                  placeholder="继续追问整个论文库…"
                  aria-label="继续追问论文库"
                  value={omniFollowUpInput}
                  onChange={(e) => setOmniFollowUpInput(e.target.value)}
                  disabled={omniLoading}
                />
                <button
                  type="submit"
                  className="pf-composer-send"
                  disabled={!omniFollowUpInput.trim() || omniLoading}
                  aria-label="发送全库提问"
                >
                  <ArrowUp size={15} strokeWidth={2.2} />
                </button>
              </form>
            </div>
          </PaletteBody>
        ) : (
          <PaletteBody key="search">
            <div className="pf-cmdk-input-wrap">
              <Search size={18} className="pf-cmdk-search-icon" aria-hidden="true" />
              <textarea
                ref={inputRef}
                rows={1}
                readOnly={importing || communityImporting}
                className="pf-cmdk-input"
                placeholder={isPublicMode() ? "搜索论文、正文或笔记" : "搜索论文、提问或粘贴链接导入"}
                aria-label={isPublicMode() ? "搜索论文、正文或笔记" : "搜索论文、提问或粘贴链接导入"}
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setSelectedId(null);
                  if (listRef.current) listRef.current.scrollTop = 0;
                }}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing) return;
                  if (!isPublicMode() && (e.metaKey || e.ctrlKey) && e.key === "Enter" && intent.kind !== "import" && query.trim().length >= 2) {
                    e.preventDefault();
                    void runOmniAsk(query.trim(), true);
                  } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                    e.preventDefault();
                    const delta = e.key === "ArrowDown" ? 1 : -1;
                    const nextIdx = Math.max(0, Math.min(items.length - 1, selectedIdx + delta));
                    setSelectedId(items[nextIdx]?.id ?? null);
                    listRef.current?.querySelectorAll(".pf-cmdk-item")[nextIdx]
                      ?.scrollIntoView({ block: "nearest", behavior: "instant" });
                  } else if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    executeItem(items[selectedIdx]);
                  }
                }}
              />
              <kbd className="pf-kbd">Esc</kbd>
            </div>

            <div className="pf-cmdk-list" ref={listRef}>
              {items.length === 0 ? (
                <div
                  style={{
                    padding: "28px 12px",
                    textAlign: "center",
                    color: "var(--pf-text-muted)",
                  }}
                >
                  没有匹配的结果
                </div>
              ) : (
                items.map((item, idx) => {
                  const showGroup = item.group !== lastGroup;
                  lastGroup = item.group;
                  return (
                    <div key={item.id}>
                      {showGroup && <div className="pf-cmdk-group">{item.group}</div>}
                      <button
                        type="button"
                        className={`pf-cmdk-item ${idx === selectedIdx ? "selected" : ""}`}
                        aria-current={idx === selectedIdx ? "true" : undefined}
                        onPointerMove={() => setSelectedId(item.id)}
                        onFocus={() => setSelectedId(item.id)}
                        onClick={() => executeItem(item)}
                      >
                        <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
                          <span className="pf-cmdk-item-icon">
                            {item.icon}
                          </span>
                          <div style={{ minWidth: 0 }}>
                            <div
                              style={{
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                                fontWeight: 500,
                              }}
                            >
                              {item.title}
                            </div>
                            {item.subtitle && (
                              <div
                                style={{
                                  fontSize: 11.5,
                                  color: "var(--pf-text-muted)",
                                  overflow: "hidden",
                                  textOverflow: "ellipsis",
                                  whiteSpace: "nowrap",
                                }}
                              >
                                {item.subtitle}
                              </div>
                            )}
                          </div>
                        </div>
                        {item.shortcut && <kbd className="pf-kbd">{item.shortcut}</kbd>}
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </PaletteBody>
        )}
        </AnimatePresence>
        </div>
    </dialog>
  );
}
