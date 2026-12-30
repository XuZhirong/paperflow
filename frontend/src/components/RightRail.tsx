import { isPublicMode } from "../lib/runtime";
import { AnimatePresence, m, useIsPresent } from "motion/react";
import { viewVariants, usePrefersReducedMotion } from "../lib/motion";
import { CopyFeedbackButton, RefreshGlyph } from "./CopyFeedbackButton";
import {
  ArrowUp,
  ArrowUpRight,
  Check,
  Download,
  Edit3,
  Expand,
  Loader2,
  MapPin,
  PanelRightClose,
  PenLine,
  Plus,
  Sigma,
  Trash2,
  X,
} from "lucide-react";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import { citationExcerpt, inlineCitationBlock, renderAnswerCitations, sectionCitationLabel } from "../lib/answerCitations";
import {
  renderEditorialMarkdown, renderInlineMathText, renderLatexInline, renderMarkdownWithMath, renderMonograph,
} from "../lib/markdown";
import { isPaperReady } from "../lib/labels";
import type {
  Annotation,
  AnnotationColor,
  AnnotationCreate,
  ChatMessage,
  ChatSendRequest,
  ChatThread,
  DiagramResponse,
  InsightAnchor,
  PaperBlock,
  PaperDetail,
  PaperInsight,
} from "../types/api";
import type {
  ChatContextSeed,
  FormulaCardEntry,
  RightRailTab,
} from "../types/ui";
import { hasPaperVisual, MethodDiagramPanel } from "./MethodDiagramPanel";
import { RailDialog } from "./RailDialog";
import { GlassSelect } from "./GlassSelect";
import { SegmentedControl } from "./SegmentedControl";
import { InsightView } from "./InsightView";

interface RightRailProps {
  collapsed: boolean;
  activeTab: RightRailTab;
  onTabChange: (tab: RightRailTab) => void;
  onCollapse: () => void;
  paper: PaperDetail | null;
  primaryProcessing: boolean;
  activeSectionTitle: string | null;
  blocks: PaperBlock[];
  annotations: Annotation[];
  unanchoredIds: Set<string>;
  relocatedNotes?: ReadonlyMap<string, string>;
  chatSeed: ChatContextSeed | null;
  formulaCards: FormulaCardEntry[];
  formulaLoading: boolean;
  onDismissFormulaCard: (id: string) => void;
  diagramRefreshKey: number;
  onClearChatSeed: () => void;
  onJumpToBlock: (blockId: string) => void;
  onJumpToSection: (section: string) => boolean;
  onCreateAnnotation: (payload: AnnotationCreate) => Promise<Annotation | null>;
  onUpdateAnnotation: (
    annotationId: string,
    patch: { color?: AnnotationColor; note_md?: string },
  ) => Promise<void>;
  onDeleteAnnotation: (annotationId: string) => Promise<void>;
  onExportNotes: () => void;
  onBlogGenerated: (paperId: string, blogMd: string, insight: PaperInsight | null) => void;
  onModalOpenChange: (open: boolean) => void;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
}

const HL_COLORS = { yellow: "黄色", blue: "蓝色", green: "绿色", pink: "粉色", purple: "紫色" } satisfies Record<AnnotationColor, string>;
const annotationColors = Object.keys(HL_COLORS) as AnnotationColor[];

type SendQuestionOptions = Pick<ChatSendRequest, "ref_block_ids"> & {
  newThread?: boolean;
};

const RIGHT_TABS = [
  { value: "overview", label: "解读", panelId: "pf-right-panel-overview" },
  { value: "chat", label: "助手", panelId: "pf-right-panel-chat" },
  { value: "annotations", label: "笔记", panelId: "pf-right-panel-annotations" },
] as const;

const animatedAblations = new Set<string>();

const ChatTurn = memo(function ChatTurn({
  message, paperId, blocksById, comparing, onJumpToBlock, onJumpToSection,
}: {
  message: ChatMessage;
  paperId: string | null;
  blocksById: ReadonlyMap<string, PaperBlock>;
  comparing: boolean;
  onJumpToBlock: (id: string) => void;
  onJumpToSection: (title: string) => void;
}) {
  const citations = message.citations ?? [];
  const localCitations = citations.filter((cite) => cite.paper_id === paperId);
  const citationsByBlock = new Map(localCitations.map((cite) => [cite.block_id, cite]));
  const externalBlocks = new Set(citations.filter((cite) => cite.paper_id !== paperId).map((cite) => cite.block_id));
  const resolve = (id: string) => {
    const block = blocksById.get(id);
    const cite = citationsByBlock.get(id);
    if (!block || externalBlocks.has(id) || (comparing && !cite)) return;
    return {
      label: sectionCitationLabel(cite?.section_title || block.section_title),
      excerpt: citationExcerpt(cite?.excerpt || block.en_plain || block.en_text || ""),
    };
  };

  const sections = new Map<string, { blockId: string | null; title: string; excerpts: Set<string> }>();
  for (const cite of localCitations) {
    const block = cite.block_id ? blocksById.get(cite.block_id) : undefined;
    if (cite.block_id ? !block : !cite.section_title || !blocksById.size) continue;
    const title = cite.section_title || block?.section_title || "";
    const label = sectionCitationLabel(title);
    const section = sections.get(label) ?? { blockId: null, title, excerpts: new Set<string>() };
    section.blockId ??= cite.block_id;
    const excerpt = citationExcerpt(cite.excerpt || block?.en_plain || block?.en_text || "");
    if (excerpt) section.excerpts.add(excerpt);
    sections.set(label, section);
  }

  const html = renderEditorialMarkdown(message.content_md);
  return (
    <div className={`pf-chat-msg ${message.role}`}>
      {message.role === "system" && <div className="pf-editorial-kicker">系统</div>}
      <div className="pf-md-prose pf-editorial-prose pf-chat-prose"
        onClick={message.role === "assistant" ? (event) => {
          const id = inlineCitationBlock(event.target);
          if (id) onJumpToBlock(id);
        } : undefined}
        dangerouslySetInnerHTML={{ __html: message.role === "assistant" ? renderAnswerCitations(html, resolve) : html }}
      />
      {sections.size > 0 && (
        <div className="pf-chat-citations">
          {Array.from(sections, ([label, { blockId, title, excerpts }]) => (
            <button key={label} type="button" className="pf-chip pf-section-chip"
              onClick={() => blockId ? onJumpToBlock(blockId) : onJumpToSection(title)}
              title={[...excerpts].join("\n\n") || title}>
              <span>{label}</span><ArrowUpRight size={10} aria-hidden="true" />
            </button>
          ))}
        </div>
      )}
    </div>
  );
});

function RailTabPanel({ tab, children }: { tab: RightRailProps["activeTab"]; children: React.ReactNode }) {
  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  return <m.div className="pf-right-body" id={`pf-right-panel-${tab}`} role="tabpanel"
    aria-labelledby={`pf-right-tab-${tab}`} inert={!present} data-exiting={present ? undefined : ""}
    variants={viewVariants(reduced, 4)} initial="initial" animate="animate" exit="exit">
    {children}
  </m.div>;
}

export function RightRail({
  collapsed,
  activeTab: requestedTab,
  onTabChange,
  onCollapse,
  paper,
  primaryProcessing,
  activeSectionTitle,
  blocks,
  annotations,
  unanchoredIds,
  relocatedNotes,
  chatSeed,
  formulaCards,
  formulaLoading,
  onDismissFormulaCard,
  diagramRefreshKey,
  onClearChatSeed,
  onJumpToBlock,
  onJumpToSection,
  onCreateAnnotation,
  onUpdateAnnotation,
  onDeleteAnnotation,
  onExportNotes,
  onBlogGenerated,
  onModalOpenChange,
  onToast,
}: RightRailProps) {
  const publicMode = isPublicMode();
  const activeTab = publicMode && requestedTab === "chat" ? "overview" : requestedTab;
  const [blogStatus, setBlogStatus] = useState<{ paperId: string; state: "loading" | "failed" } | null>(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const [visualExpanded, setVisualExpanded] = useState(false);
  const overviewScrollRef = useRef<HTMLDivElement>(null);
  const overviewScrollTopRef = useRef(new Map<string, number>());
  const blogRequestRef = useRef<{ paperId: string } | null>(null);
  const autoDiagramRequested = useRef(new Set<string>());

  const [cachedDiagram, setCachedDiagram] = useState<DiagramResponse | null>(null);
  const [diagramCache, setDiagramCache] = useState<{ paperId: string; missing: boolean } | null>(null);
  const [diagramLoading, setDiagramLoading] = useState(false);
  const [diagramError, setDiagramError] = useState(false);
  const [diagramRenderFailed, setDiagramRenderFailed] = useState(false);
  const diagramReqIdRef = useRef(0);
  const paperId = paper?.id ?? null;
  const activePaperIdRef = useRef(paperId);
  activePaperIdRef.current = paperId;
  const insight = paper?.insight;
  const incompatibleInsight = Boolean(insight && insight.schema_version !== 3);
  const blogMd = paper?.blog_md?.trim();
  const generatingBlog = blogStatus?.paperId === paperId && blogStatus.state === "loading";
  const blogFailed = blogStatus?.paperId === paperId && blogStatus.state === "failed";
  const ready = !primaryProcessing && isPaperReady(paper?.pipeline_state);
  const readyRef = useRef(ready);
  readyRef.current = ready;
  const usesMechanismDiagram = ready && !incompatibleInsight &&
    (insight ? insight.visual.mode === "mechanism_diagram" : Boolean(blogMd));
  const mechanismEnabledRef = useRef(usesMechanismDiagram);
  mechanismEnabledRef.current = usesMechanismDiagram;
  const diagram = cachedDiagram?.paper_id === paperId ? cachedDiagram : null;
  const checkingDiagram = diagramCache?.paperId !== paperId;

  // Chat state
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [threadsLoadedFor, setThreadsLoadedFor] = useState<string | null>(null);
  const [fetchedQuestions, setFetchedQuestions] = useState<Record<string, string[]>>({});
  const requestedQuestions = useRef(new Set<string>());
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const comparingThread = threads.some((thread) => thread.id === activeThreadId && thread.scope === "compare");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const sendingChat = pendingQuestion !== null;
  const [chatInput, setChatInput] = useState("");
  const composerInputRef = useRef<HTMLTextAreaElement>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const latestFormulaRef = useRef<HTMLElement>(null);
  const lastFormulaScroll = useRef<{ paperId: string | null; createdAt: number } | null>(null);
  const latestFormulaTime = formulaCards[0]?.createdAt;
  const activeThreadIdRef = useRef<string | null>(null);
  const loadedThreadIdRef = useRef<string | null>(null);
  const chatRequestIdRef = useRef(0);
  const chatBusyRef = useRef(false);
  const deletingThreadRef = useRef(false);
  const [deletingThread, setDeletingThread] = useState(false);

  // Annotations filter & inline editing
  const [annColorFilter, setAnnColorFilter] = useState<"all" | AnnotationColor>("all");
  const [annNotesOnly, setAnnNotesOnly] = useState(false);
  const [editingAnnId, setEditingAnnId] = useState<string | null>(null);
  const [editingNoteText, setEditingNoteText] = useState("");
  const [savingInsightNote, setSavingInsightNote] = useState(false);
  const pendingInsightNoteRef = useRef<symbol | null>(null);

  const blocksById = useMemo(() => new Map(blocks.map((block) => [block.block_id, block])), [blocks]);
  const resolveAnchorBlock = ({ block_id, section_id }: InsightAnchor) => {
    if (block_id && blocksById.has(block_id)) return block_id;
    if (!section_id) return null;
    const firstBlockId = paper?.toc.find((entry) => entry.section_id === section_id)?.first_block_id;
    return firstBlockId && blocksById.has(firstBlockId) ? firstBlockId : null;
  };

  useEffect(() => {
    if (!ready || blogRequestRef.current?.paperId !== paperId) blogRequestRef.current = null;
    setBlogStatus((current) => ready && current?.paperId === paperId ? current : null);
    setGuideOpen(false);
    setEditingAnnId(null);
    pendingInsightNoteRef.current = null;
    setSavingInsightNote(false);
  }, [paperId, ready]);

  useEffect(() => {
    if (paperId && !usesMechanismDiagram) autoDiagramRequested.current.delete(paperId);
    diagramReqIdRef.current += 1;
    setCachedDiagram(null);
    setDiagramCache(null);
    setDiagramLoading(false);
    setDiagramError(false);
    setDiagramRenderFailed(false);
    setVisualExpanded(false);
  }, [paperId, usesMechanismDiagram]);

  useLayoutEffect(() => {
    if (!collapsed) return;
    setGuideOpen(false);
    setVisualExpanded(false);
  }, [collapsed]);

  const modalOpen = ready && !collapsed && activeTab === "overview" && (guideOpen || (usesMechanismDiagram && visualExpanded));
  useLayoutEffect(() => {
    onModalOpenChange(modalOpen);
    return () => onModalOpenChange(false);
  }, [modalOpen, onModalOpenChange]);

  useEffect(() => {
    if (!paperId || !usesMechanismDiagram) return;
    const controller = new AbortController();
    const isCurrent = () => !controller.signal.aborted && activePaperIdRef.current === paperId && mechanismEnabledRef.current;
    void api
      .getDiagram(paperId, controller.signal)
      .then((res) => {
        if (!isCurrent()) return;
        const available = res.paper_id === paperId && hasPaperVisual(res);
        if (available) {
          setCachedDiagram((cached) =>
            cached?.paper_id === paperId && Date.parse(cached.generated_at) > Date.parse(res.generated_at)
              ? cached : res,
          );
        }
        setDiagramCache({ paperId, missing: res.paper_id === paperId && !available });
      })
      .catch((error: unknown) => {
        if (!isCurrent()) return;
        const missing = error instanceof ApiError && error.status === 404;
        setDiagramCache({ paperId, missing });
        if (!missing) setDiagramError(true);
      });
    return () => controller.abort();
  }, [paperId, usesMechanismDiagram, diagramRefreshKey]);

  useLayoutEffect(() => {
    if (paperId && activeTab === "overview" && overviewScrollRef.current) {
      overviewScrollRef.current.scrollTop = overviewScrollTopRef.current.get(paperId) ?? 0;
    }
  }, [paperId, activeTab, guideOpen, collapsed]);

  const selectThread = useCallback((id: string | null) => {
    if (id && id === activeThreadIdRef.current) return;
    chatRequestIdRef.current++;
    chatBusyRef.current = false;
    activeThreadIdRef.current = id;
    loadedThreadIdRef.current = null;
    setActiveThreadId(id);
    setMessages([]);
    setLoadingMessages(Boolean(id));
    setPendingQuestion(null);
    setChatInput("");
  }, []);

  // Load chat threads whenever paper changes
  useLayoutEffect(() => {
    selectThread(null);
    setThreads([]);
    setThreadsLoadedFor(null);
  }, [paperId, selectThread]);

  useEffect(() => {
    if (publicMode || !paperId) return;
    let cancelled = false;
    const requestId = chatRequestIdRef.current;
    const isCurrentPaper = () => !cancelled && activePaperIdRef.current === paperId;
    api
      .listChatThreads(paperId)
      .then((list) => {
        if (!isCurrentPaper()) return;
        setThreads((prev) => [...prev, ...list.filter((thread) => !prev.some((t) => t.id === thread.id))]);
        if (chatRequestIdRef.current === requestId && list[0]) selectThread(list[0].id);
      })
      .catch(() => {
        // A failed history read does not clear a conversation the reader already started.
      })
      .finally(() => {
        if (isCurrentPaper()) setThreadsLoadedFor(paperId);
      });
    return () => {
      cancelled = true;
    };
  }, [publicMode, paperId, selectThread]);

  // Load messages when activeThreadId changes
  useEffect(() => {
    if (publicMode || !activeThreadId || activeThreadId !== activeThreadIdRef.current || loadedThreadIdRef.current === activeThreadId) return;
    let cancelled = false;
    const isCurrent = () => !cancelled && activePaperIdRef.current === paperId && activeThreadIdRef.current === activeThreadId;
    setLoadingMessages(true);
    api
      .listChatMessages(activeThreadId)
      .then((msgs) => {
        if (!isCurrent()) return;
        loadedThreadIdRef.current = activeThreadId;
        setMessages(msgs);
      })
      .catch(() => {
        if (isCurrent()) onToast("error", "无法读取当前对话");
      })
      .finally(() => {
        if (isCurrent()) setLoadingMessages(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeThreadId, paperId, onToast]);

  const briefQuestions = paper?.suggested_questions?.length ? paper.suggested_questions : paper?.brief?.suggested_questions;
  const starterQuestions = briefQuestions?.length ? briefQuestions : paperId ? fetchedQuestions[paperId] : undefined;
  useEffect(() => {
    if (!ready || !paperId || collapsed || activeTab !== "chat" || starterQuestions || sendingChat ||
        threadsLoadedFor !== paperId || activeThreadId || messages.length > 0 || formulaCards.length > 0 ||
        requestedQuestions.current.has(paperId)) return;
    requestedQuestions.current.add(paperId);
    void api.ensureSuggestedQuestions(paperId)
      .then(({ questions }) => {
        if (questions.length) setFetchedQuestions((prev) => ({ ...prev, [paperId]: questions }));
      })
      .catch(() => { /* Retry on the next visit to the assistant. */ })
      .finally(() => requestedQuestions.current.delete(paperId));
  }, [ready, paperId, collapsed, activeTab, starterQuestions, threadsLoadedFor, activeThreadId, messages.length, formulaCards.length, sendingChat]);

  useEffect(() => {
    if (messages.length || pendingQuestion) chatEndRef.current?.scrollIntoView({ block: "nearest" });
  }, [messages.length, pendingQuestion]);

  useEffect(() => {
    const last = lastFormulaScroll.current;
    const card = latestFormulaRef.current;
    if (!card || collapsed || activeTab !== "chat" || latestFormulaTime === undefined ||
        (last?.paperId === paperId && last.createdAt >= latestFormulaTime)) return;
    card.scrollIntoView({ block: "start" });
    lastFormulaScroll.current = { paperId, createdAt: latestFormulaTime };
  }, [activeTab, collapsed, latestFormulaTime, paperId, ready]);

  useLayoutEffect(() => {
    const input = composerInputRef.current;
    if (!input || CSS.supports("field-sizing", "content")) return;
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  }, [activeTab, chatInput]);

  useEffect(() => {
    if (!chatSeed) return;
    if (chatSeed.autoQuestion) {
      setChatInput(chatSeed.autoQuestion);
    }
  }, [chatSeed]);

  const handleGenerateDeepDive = useCallback(async (force: boolean) => {
    if (publicMode || !paperId || !ready || blogRequestRef.current?.paperId === paperId) return;
    const targetPaperId = paperId;
    const request = { paperId: targetPaperId };
    blogRequestRef.current = request;
    const isCurrent = () =>
      blogRequestRef.current === request && activePaperIdRef.current === targetPaperId && readyRef.current;
    setBlogStatus({ paperId: targetPaperId, state: "loading" });
    try {
      const res = await api.generateBlog(targetPaperId, force);
      if (!isCurrent()) return;
      if (!res.insight && !res.blog_md?.trim()) throw new Error("未收到解读内容");
      onBlogGenerated(targetPaperId, res.blog_md, res.insight ?? null);
      setBlogStatus(null);
      if (force) onToast("success", "解读已重新生成");
    } catch (err) {
      if (!isCurrent()) return;
      setBlogStatus({ paperId: targetPaperId, state: "failed" });
      if (force) onToast("error", `生成失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      if (blogRequestRef.current === request) blogRequestRef.current = null;
    }
  }, [publicMode, paperId, ready, onBlogGenerated, onToast]);

  const handleGenerateDiagram = useCallback(async (force: boolean) => {
    if (publicMode || !paperId || !usesMechanismDiagram || diagramLoading) return;
    const targetPaperId = paperId;
    diagramReqIdRef.current += 1;
    const reqId = diagramReqIdRef.current;

    setDiagramLoading(true);
    setDiagramError(false);
    try {
      const res = await api.generateDiagram(targetPaperId, force);
      if (diagramReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId || !mechanismEnabledRef.current) {
        return;
      }
      if (res.paper_id !== targetPaperId || !hasPaperVisual(res)) {
        setDiagramError(true);
        if (force) onToast("info", "当前论文暂无可用的可视化");
        return;
      }
      setCachedDiagram(res);
      if (force) {
        onToast("success", "可视化已重新生成");
      }
    } catch (err) {
      if (diagramReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) {
        return;
      }
      setDiagramError(true);
      if (force && mechanismEnabledRef.current) {
        onToast("error", `生成可视化失败：${err instanceof Error ? err.message : "请稍后重试"}`);
      }
    } finally {
      if (diagramReqIdRef.current === reqId && activePaperIdRef.current === targetPaperId) {
        setDiagramLoading(false);
      }
    }
  }, [publicMode, paperId, usesMechanismDiagram, diagramLoading, onToast]);

  useEffect(() => {
    if (publicMode || !paperId || !ready || insight || blogMd || generatingBlog || blogFailed) return;
    void handleGenerateDeepDive(false);
  }, [paperId, ready, insight, blogMd, generatingBlog, blogFailed, handleGenerateDeepDive]);

  useEffect(() => {
    if (publicMode || !paperId || !usesMechanismDiagram || generatingBlog || diagramLoading || diagram ||
      diagramCache?.paperId !== paperId || !diagramCache.missing || autoDiagramRequested.current.has(paperId)) return;
    autoDiagramRequested.current.add(paperId);
    void handleGenerateDiagram(false);
  }, [paperId, usesMechanismDiagram, generatingBlog, diagramLoading, diagram, diagramCache, handleGenerateDiagram]);

  const sendQuestion = async (rawQuestion: string, options: SendQuestionOptions = {}) => {
    const question = rawQuestion.trim();
    const { newThread, ...context } = options;
    if (!paperId || !question || chatBusyRef.current || deletingThreadRef.current || (!newThread && loadingMessages)) return;

    if (newThread) {
      selectThread(null);
      onClearChatSeed();
    }
    const requestId = ++chatRequestIdRef.current;
    const threadId = activeThreadIdRef.current;
    const isCurrent = () => activePaperIdRef.current === paperId && chatRequestIdRef.current === requestId;
    const seed = newThread ? null : chatSeed;
    chatBusyRef.current = true;
    setPendingQuestion(question);
    setChatInput("");
    try {
      const res = await api.sendChatMessage({
        thread_id: threadId,
        paper_id: paperId,
        scope: seed?.scope ?? "paper",
        block_id: seed?.blockId ?? null,
        selected_text: seed?.selectedText ?? null,
        formula_latex: seed?.formulaLatex ?? null,
        question,
        current_section_title: activeSectionTitle,
        ...context,
      });

      if (activePaperIdRef.current !== paperId) return;
      // Keep a newly created thread in history without taking over another conversation.
      if (isCurrent() || !threadId) {
        setThreads((prev) => prev.some((t) => t.id === res.thread.id)
          ? prev.map((t) => t.id === res.thread.id ? res.thread : t)
          : [res.thread, ...prev]);
      }
      if (!isCurrent()) return;
      activeThreadIdRef.current = res.thread.id;
      loadedThreadIdRef.current = res.thread.id;
      setActiveThreadId(res.thread.id);
      setMessages((prev) => [
        ...(threadId === res.thread.id ? prev : []), res.user_message, res.assistant_message,
      ]);
      if (seed) onClearChatSeed();
    } catch (err) {
      if (!isCurrent()) return;
      setChatInput(question);
      onToast("error", `发送失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      if (isCurrent()) {
        chatBusyRef.current = false;
        setPendingQuestion(null);
      }
    }
  };

  const handleDeleteThread = async () => {
    if (publicMode || !activeThreadId || activeThreadId !== activeThreadIdRef.current ||
        chatBusyRef.current || deletingThreadRef.current) return;
    deletingThreadRef.current = true;
    setDeletingThread(true);
    try {
      await api.deleteChatThread(activeThreadId);
      if (activePaperIdRef.current !== paperId) return;
      setThreads((prev) => prev.filter((t) => t.id !== activeThreadId));
      if (activeThreadIdRef.current === activeThreadId) {
        selectThread(threads.find((t) => t.id !== activeThreadId)?.id ?? null);
      }
      onToast("info", "已删除当前对话");
    } catch (err) {
      if (activePaperIdRef.current === paperId) {
        onToast("error", `删除失败：${err instanceof Error ? err.message : "请稍后重试"}`);
      }
    } finally {
      deletingThreadRef.current = false;
      setDeletingThread(false);
    }
  };

  const filteredAnnotations = useMemo(() => {
    return annotations.filter((a) => {
      if (annColorFilter !== "all" && a.color !== annColorFilter) return false;
      if (annNotesOnly && a.kind !== "insight" && !a.note_md.trim()) return false;
      return true;
    });
  }, [annotations, annColorFilter, annNotesOnly]);

  const brief = paper?.brief;
  const briefMd = brief?.summary_zh || brief?.one_line_summary_zh || paper?.overview?.one_line_summary || "";
  const essay = useMemo(
    () => insight ? null : renderMonograph(blogMd || briefMd, blogMd ? "核心脉络" : "论文速览"),
    [blogMd, briefMd, insight],
  );
  const starterMarkup = useMemo(() => starterQuestions?.map((question) => renderInlineMathText(question)), [starterQuestions]);

  const closeReadingModals = useCallback(() => {
    setVisualExpanded(false);
    setGuideOpen(false);
  }, []);
  const jumpFromGuide = useCallback((section: string) => {
    if (onJumpToSection(section)) closeReadingModals();
    else onToast("info", `未在正文中定位到「${section}」`);
  }, [onJumpToSection, closeReadingModals, onToast]);

  const askFromInsight = (question: string, anchors: InsightAnchor[]) => {
    if (!question.trim() || chatBusyRef.current) return;
    const ref_block_ids = Array.from(new Set(anchors.map(resolveAnchorBlock).filter((id) => id !== null)));
    closeReadingModals();
    onTabChange("chat");
    void sendQuestion(question, {
      newThread: true,
      ref_block_ids,
    });
  };

  const saveInsightNote = async (quote: string, noteMd: string, anchors: InsightAnchor[]) => {
    if (!paperId || pendingInsightNoteRef.current) return;
    const request = Symbol();
    pendingInsightNoteRef.current = request;
    setSavingInsightNote(true);
    const blockId = anchors.map(resolveAnchorBlock).find((id) => id !== null) ?? "";
    try {
      const created = await onCreateAnnotation({
        kind: "insight", block_id: blockId, target_lang: "zh", text_version: blocksById.get(blockId)?.version ?? 1,
        start_offset: 0, end_offset: 0, color: "blue", prefix: "", suffix: "",
        selected_text: quote, note_md: noteMd || quote,
      });
      if (!created || activePaperIdRef.current !== paperId || pendingInsightNoteRef.current !== request) return;
      closeReadingModals();
      setAnnColorFilter("all");
      setAnnNotesOnly(false);
      setEditingAnnId(created.id);
      setEditingNoteText(created.note_md);
      onTabChange("annotations");
    } finally {
      if (pendingInsightNoteRef.current === request) {
        pendingInsightNoteRef.current = null;
        setSavingInsightNote(false);
      }
    }
  };

  const reduceMotion = usePrefersReducedMotion();
  const itemMotion = viewVariants(reduceMotion, 3);
  const renderGuide = (wide: boolean) => {
    const diagramPanel = usesMechanismDiagram && (
      <MethodDiagramPanel
        key={paperId}
        diagram={diagram}
        embedded={Boolean(insight)}
        compact={!wide}
        figureTitle={insight?.visual.title}
        caption={insight?.visual.caption}
        diagramError={diagramError}
        renderFailed={diagramRenderFailed}
        onRenderFailedChange={setDiagramRenderFailed}
        loading={diagramLoading}
        checkingCache={checkingDiagram}
        expanded={!collapsed && activeTab === "overview" && visualExpanded}
        interactiveActive={!collapsed && activeTab === "overview"}
        onEscape={wide ? closeReadingModals : undefined}
        onExpandedChange={setVisualExpanded}
        sourceOrigin={paper?.source_origin}
        onRefresh={publicMode ? undefined : () => void handleGenerateDiagram(true)}
        jumpToNode={(node) => {
          const id = node.block_id;
          if (id && blocksById.has(id)) return () => { closeReadingModals(); onJumpToBlock(id); };
          const section = node.section_title;
          const match = section && paper?.toc.find((item) => item.section_id === section ||
            item.title_en === section || item.title_zh === section)?.first_block_id;
          return match && blocksById.has(match) ? () => { closeReadingModals(); onJumpToBlock(match); } : undefined;
        }}
        onJumpToSection={jumpFromGuide}
        onToast={onToast}
      />
    );
    return insight ? (
      <InsightView key={paperId}
        animateAblation={Boolean(!collapsed && paperId && !animatedAblations.has(paperId))}
        onAblationShown={() => { if (paperId) animatedAblations.add(paperId); }}
        insight={insight} diagram={diagramPanel}
        resolveAnchorBlock={resolveAnchorBlock}
        onJumpToBlock={(id) => { onJumpToBlock(id); closeReadingModals(); }}
        onAsk={publicMode ? undefined : askFromInsight}
        asking={sendingChat}
        onSave={(quote, note, anchors) => void saveInsightNote(quote, note, anchors)}
        savingNote={savingInsightNote}
      />
    ) : (
      <article className="pf-md-prose pf-deepdive-body pf-editorial-prose" lang="zh-CN">
        {essay?.lead && <div dangerouslySetInnerHTML={{ __html: essay.lead }} />}
        {!blogMd && (publicMode ? (!briefMd && <p className="pf-rail-empty">暂无解读</p>) : !blogFailed ? (
          <p className="pf-thinking" role="status"><span className="pf-filament" />正在准备深度解读…</p>
        ) : !briefMd && <p className="pf-rail-empty">暂未能生成深度解读</p>)}
        {diagramPanel}
        {essay?.continuation && <div dangerouslySetInnerHTML={{ __html: essay.continuation }} />}
      </article>
    );
  };

  return (
    <aside
      className={`pf-right-rail${activeTab === "overview" ? " is-overview" : ""}${collapsed ? " collapsed" : ""}`}
      aria-label={publicMode ? "解读与笔记" : "解读、助手与笔记"}
      inert={collapsed}
    >
      <div className="pf-right-header">
        <SegmentedControl id="pf-right-tab" label="右侧功能切换" className="pf-right-tabs"
          tabs value={activeTab} onChange={onTabChange} options={publicMode ? RIGHT_TABS.filter(({ value }) => value !== "chat") : RIGHT_TABS} />
        {activeTab === "overview" && ready && !incompatibleInsight && (insight || blogMd || blogFailed) && (
          <div className="pf-right-actions pf-guide-tools">
            {(insight || blogMd) && <button type="button" className="pf-icon-btn" title="全宽阅读" aria-label="全宽阅读"
              onClick={() => setGuideOpen(true)}>
              <Expand size={14} />
            </button>}
            {!publicMode && <button type="button" className="pf-icon-btn" disabled={generatingBlog}
              onClick={() => {
                if (usesMechanismDiagram && (!diagram || diagramError || diagramRenderFailed)) {
                  if (paperId) autoDiagramRequested.current.add(paperId);
                  void handleGenerateDiagram(true);
                }
                void handleGenerateDeepDive(true);
              }}
              aria-label={insight || blogMd ? "刷新解读" : "重试解读"}
              title={insight || blogMd ? "刷新解读" : "重试解读"}>
              <RefreshGlyph loading={generatingBlog} />
            </button>}
            {(publicMode ? blogMd || briefMd : insight || blogMd) && <CopyFeedbackButton className="pf-icon-btn" title="复制解读" disabled={!blogMd && !briefMd}
              aria-label="复制解读" size={14} text={(blogMd || briefMd).replace(/<!--\s*INTERACTIVE_VISUAL\s*-->/gi, "")}
              onCopied={() => onToast("success", "已复制解读")} onCopyError={() => onToast("error", "无法写入剪贴板")} />}
          </div>
        )}
        <button
          type="button"
          className="pf-icon-btn"
          onClick={onCollapse}
          title="收起右侧边栏 (])"
          aria-label="收起右侧边栏"
        >
          <PanelRightClose size={15.5} strokeWidth={1.7} />
        </button>
      </div>

      <div className="pf-right-panels">
      <AnimatePresence initial={false}>
      <RailTabPanel key={activeTab} tab={activeTab}>
      {!paper ? (
        <div
          style={{
            flex: 1,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 24,
            color: "var(--pf-text-muted)",
            fontSize: 12.5,
            textAlign: "center",
            lineHeight: 1.6,
          }}
        >
          尚未打开论文
        </div>
      ) : !ready ? (
        <div className="pf-reader-waiting" role="status">
          {primaryProcessing ? "精读完成后自动呈现" : "精读尚未就绪"}
        </div>
      ) : activeTab === "overview" && incompatibleInsight ? (
        <div className="pf-reader-waiting" role="status">{publicMode ? "当前版本无法显示此解读" : "解读格式不兼容，请更新 PaperFlow 服务后重试。"}</div>
      ) : activeTab === "overview" ? (
        <>
          {!guideOpen && (
            <div className="pf-right-scroll" key={paperId} ref={overviewScrollRef}
              onScroll={(event) => {
                if (paperId) overviewScrollTopRef.current.set(paperId, event.currentTarget.scrollTop);
              }}>
              {renderGuide(false)}
            </div>
          )}
          <AnimatePresence>{guideOpen && !collapsed && (
            <RailDialog className="pf-guide-dialog" label="全宽阅读" onDismiss={closeReadingModals}>
              <div className="pf-modal-head">
                <h2 className="pf-modal-title">解读</h2>
                <button type="button" className="pf-micro-action" autoFocus
                  onClick={closeReadingModals} title="关闭" aria-label="关闭全宽阅读">
                  <X size={17} />
                </button>
              </div>
              <div className="pf-modal-body" tabIndex={0}>{renderGuide(true)}</div>
            </RailDialog>
          )}</AnimatePresence>
        </>
      ) : activeTab === "chat" ? (
        <div className="pf-right-body">
          <div className="pf-right-subbar pf-chat-subbar">
            {threads.length ? (
              <GlassSelect label="切换历史对话" placeholder={`历史对话 (${threads.length})`}
                align="left" className="pf-chat-thread-select" value={activeThreadId ?? ""} onChange={selectThread}
                options={threads.map(({ id, title }) => ({ value: id, label: title || "论文对话" }))} />
            ) : (
              <span className="pf-chat-thread-label">新对话</span>
            )}
            <div className="pf-thread-actions">
              <button
                type="button"
                className="pf-icon-btn"
                title="新建对话"
                aria-label="新建对话"
                disabled={deletingThread || (!activeThreadId && !chatInput.trim() && !sendingChat)}
                onClick={() => selectThread(null)}
              >
                <Plus size={14} />
              </button>
              {activeThreadId && (
                <button
                  type="button"
                  className="pf-icon-btn"
                  title="删除当前对话"
                  aria-label="删除当前对话"
                  disabled={sendingChat || deletingThread}
                  onClick={() => void handleDeleteThread()}
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          </div>

          <div className="pf-right-scroll">
            {formulaLoading && (
              <div className="pf-rail-status">
                <Loader2 size={14} className="pf-spin" color="var(--pf-accent)" />
                <span style={{ fontSize: 12.5 }}>正在拆解公式与变量含义…</span>
              </div>
            )}

            <AnimatePresence initial={false}>
            {formulaCards.map((card, index) => (
              <m.section variants={itemMotion} initial="initial" animate="animate" exit="exit" key={card.id} ref={index === 0 ? latestFormulaRef : undefined} className="pf-rail-formula">
                <div className="pf-rail-formula-head">
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <Sigma size={13.5} />
                    公式拆解
                  </span>
                  <div style={{ display: "flex", gap: 4 }}>
                    {card.blockId && (
                      <button
                        type="button"
                        className="pf-btn pf-btn-ghost pf-btn-xs"
                        onClick={() => onJumpToBlock(card.blockId!)}
                      >
                        定位
                      </button>
                    )}
                    <CopyFeedbackButton className="pf-icon-btn" style={{ height: 24, minWidth: 24 }}
                      title="复制公式" aria-label="复制公式" text={card.result.latex}
                      onCopied={() => onToast("success", "已复制公式")}
                      onCopyError={() => onToast("error", "无法写入剪贴板")} />
                    <button type="button" className="pf-micro-action" title="关闭公式卡片"
                      aria-label="关闭公式卡片" onClick={() => onDismissFormulaCard(card.id)}>
                      <X size={13} />
                    </button>
                  </div>
                </div>

                <div
                  className="pf-rail-formula-expression"
                  dangerouslySetInnerHTML={{
                    __html: renderLatexInline(card.result.latex, true),
                  }}
                />

                <div
                  className="pf-md-prose"
                  dangerouslySetInnerHTML={{
                    __html: renderMarkdownWithMath(card.result.explanation_md),
                  }}
                />

                {card.result.symbols.length > 0 && (
                  <div style={{ marginTop: 10 }}>
                    <div className="pf-editorial-heading" style={{ marginBottom: 6 }}>
                      变量说明
                    </div>
                    <table className="pf-clean-table" style={{ fontSize: 12 }}>
                      <tbody>
                        {card.result.symbols.map((sym, i) => {
                          const symbolText = sym.symbol || sym.name || Object.keys(sym)[0] || "";
                          const meaningText =
                            sym.meaning || sym.description || sym.role || Object.values(sym)[1] || "";
                          return (
                            <tr key={i}>
                              <td
                                style={{
                                  fontFamily: "var(--pf-font-mono)",
                                  whiteSpace: "nowrap",
                                  paddingLeft: 4,
                                }}
                                dangerouslySetInnerHTML={{
                                  __html: renderLatexInline(symbolText, false),
                                }}
                              />
                              <td style={{ paddingRight: 4 }}>
                                <div
                                  className="pf-md-prose"
                                  style={{ fontSize: 12, lineHeight: 1.5 }}
                                  dangerouslySetInnerHTML={{
                                    __html: renderMarkdownWithMath(meaningText),
                                  }}
                                />
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </m.section>
            ))}
            </AnimatePresence>

            {loadingMessages ? (
              <div style={{ padding: 24, textAlign: "center", color: "var(--pf-text-muted)" }}>
                <Loader2 size={15} className="pf-spin" />
              </div>
            ) : messages.length === 0 && formulaCards.length === 0 && !sendingChat ? (
              <div className="pf-starter-questions">
                <h3 className="pf-editorial-heading">从这篇论文开始</h3>
                <div className="pf-artifact-links">
                  {starterQuestions === undefined ? (
                    <div className="pf-starter-ghosts" role="status" aria-label="正在准备论文相关问题">
                      <span /><span /><span />
                    </div>
                  ) : starterQuestions.length === 0 ? (
                    <p className="pf-guide-empty">暂无推荐问题</p>
                  ) : starterQuestions.map((q, idx) => (
                    <button
                      key={`${q}-${idx}`}
                      type="button"
                      className="pf-rail-link"
                      disabled={sendingChat || loadingMessages}
                      onClick={() => void sendQuestion(q)}
                    >
                      <span className="pf-reading-index" aria-hidden="true">{String(idx + 1).padStart(2, "0")}</span>
                      <span className="pf-rail-link-text" dangerouslySetInnerHTML={{ __html: starterMarkup?.[idx] ?? "" }} />
                      <ArrowUpRight size={13} aria-hidden="true" />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message) => (
                <ChatTurn key={message.id} message={message} paperId={paperId} blocksById={blocksById}
                  comparing={comparingThread} onJumpToBlock={onJumpToBlock} onJumpToSection={jumpFromGuide} />
              ))
            )}
            {pendingQuestion && <>
              <div className="pf-chat-msg user">
                <div className="pf-md-prose pf-editorial-prose pf-chat-prose pending">{pendingQuestion}</div>
              </div>
              <div className="pf-thinking" role="status"><span className="pf-filament" />正在研读论文</div>
            </>}
            <div ref={chatEndRef} />
          </div>

          {activeSectionTitle && (
            <div className="pf-chat-tools">
              <span className="pf-chat-location" title={activeSectionTitle}>
                <MapPin size={11} aria-hidden="true" />
                <span>{activeSectionTitle}</span>
              </span>
            </div>
          )}
          <div className="pf-chat-composer">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void sendQuestion(chatInput);
              }}
              className="pf-composer-card"
            >
              {chatSeed && (
                <div className="pf-composer-quote">
                  <span>引用：{chatSeed.selectedText || chatSeed.formulaLatex || "当前段落"}</span>
                  <button type="button" className="pf-icon-btn" onClick={onClearChatSeed} aria-label="移除引用内容">
                    <X size={12} />
                  </button>
                </div>
              )}
              <div className="pf-composer-pill">
                <textarea
                  ref={composerInputRef}
                  className="pf-composer-input"
                  rows={1}
                  placeholder="向助手提问…"
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      void sendQuestion(chatInput);
                    }
                  }}
                  disabled={sendingChat || loadingMessages}
                  aria-label="输入问题"
                />
                <button
                  type="submit"
                  className="pf-composer-send"
                  disabled={!chatInput.trim() || sendingChat || loadingMessages}
                  aria-label="发送问题"
                >
                  {sendingChat ? (
                    <Loader2 size={14} className="pf-spin" />
                  ) : (
                    <ArrowUp size={15} strokeWidth={2.2} />
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      ) : (
        /* Tab 3: 笔记 */
        <div className="pf-right-body">
          <div className="pf-right-subbar pf-notes-subbar">
            <div className="pf-note-filters">
              <button
                type="button"
                className={`pf-micro-action ${annColorFilter === "all" && !annNotesOnly ? "active" : ""}`}
                aria-pressed={annColorFilter === "all" && !annNotesOnly}
                onClick={() => {
                  setAnnColorFilter("all");
                  setAnnNotesOnly(false);
                }}
              >
                全部
              </button>
              <div className="pf-note-palette" role="group" aria-label="按高亮颜色筛选">
                {annotationColors.map((c) => (
                  <button
                    key={c}
                    type="button"
                    className="pf-note-swatch"
                    style={{ "--pf-note-pigment": `var(--pf-hl-swatch-${c})` } as React.CSSProperties}
                    onClick={() => setAnnColorFilter(annColorFilter === c ? "all" : c)}
                    aria-label={`筛选${HL_COLORS[c]}笔记`}
                    aria-pressed={annColorFilter === c}
                  />
                ))}
              </div>
              <button
                type="button"
                className={`pf-micro-action ${annNotesOnly ? "active" : ""}`}
                aria-pressed={annNotesOnly}
                onClick={() => setAnnNotesOnly((v) => !v)}
              >
                仅笔记
              </button>
            </div>

            {annotations.length > 0 && (
              <button
                type="button"
                className="pf-micro-action"
                onClick={onExportNotes}
                title="导出笔记 (.md)"
              >
                <Download size={12} />
                <span>导出笔记</span>
              </button>
            )}
          </div>

          <div className="pf-right-scroll pf-notes-scroll">
            <AnimatePresence initial={false}>
            {filteredAnnotations.length === 0 ? (
              <m.div key="empty" variants={itemMotion} initial="initial" animate="animate" exit="exit"
                className="pf-marginalia-empty">
                <PenLine size={24} strokeWidth={1.4} aria-hidden="true" />
                <h3>{annotations.length ? "没有符合筛选条件的笔记" : "暂无笔记与划线"}</h3>
                {!annotations.length && <p>选中正文或解读中的任意句子，即可高亮或写下批注</p>}
              </m.div>
            ) : (
              filteredAnnotations.map((ann) => {
                const relocatedBlock = relocatedNotes?.get(ann.id);
                const origin = blocksById.get(relocatedBlock ?? ann.block_id);
                const currentVer = origin?.version;
                const isInsight = ann.kind === "insight";
                const versionStale = !isInsight && (
                  (!relocatedBlock && ann.target_lang === "zh" &&
                    currentVer !== undefined &&
                    ann.text_version !== currentVer) ||
                  unanchoredIds.has(ann.id));
                const isEditing = editingAnnId === ann.id;
                const Quote = origin ? "button" : "blockquote";

                return (
                  <m.article key={ann.id} className="pf-ann-item" variants={itemMotion} initial="initial" animate="animate" exit="exit">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        marginBottom: 7,
                      }}
                    >
                      <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: "50%",
                            background: `var(--pf-hl-swatch-${ann.color})`,
                            flexShrink: 0,
                          }}
                        />
                        <span style={{ fontSize: 11.5, color: "var(--pf-text-muted)" }}>
                          {isInsight ? "解读笔记" : ann.target_lang === "zh" ? "中文" : "英文"}
                        </span>
                        {versionStale && (
                          <span
                            className="pf-badge pf-badge-warn"
                            style={{ height: 18, fontSize: 10.5 }}
                            title="译文更新后高亮位置略有变化，点击仍可跳转至该段"
                          >
                            译文已更新
                          </span>
                        )}
                      </div>

                      <div className="pf-ann-actions">
                        {origin && (
                          <button type="button" className="pf-chip pf-section-chip" title={origin.section_title || "跳转原文"}
                            onClick={() => onJumpToBlock(relocatedBlock ?? ann.block_id)}>
                            <span>{sectionCitationLabel(origin.section_title)}</span><ArrowUpRight size={10} />
                          </button>
                        )}
                        <button
                          type="button"
                          className="pf-icon-btn"
                          style={{ height: 24, minWidth: 24, padding: 0 }}
                          title="编辑笔记"
                          aria-label="编辑笔记"
                          onClick={() => {
                            setEditingAnnId(ann.id);
                            setEditingNoteText(ann.note_md);
                          }}
                        >
                          <Edit3 size={12.5} />
                        </button>
                        <button
                          type="button"
                          className="pf-icon-btn"
                          style={{ height: 24, minWidth: 24, padding: 0 }}
                          title="删除"
                          aria-label="删除高亮与笔记"
                          onClick={() => void onDeleteAnnotation(ann.id)}
                        >
                          <Trash2 size={12.5} />
                        </button>
                      </div>
                    </div>

                    {ann.selected_text.trim() && (
                      <Quote
                        type={origin ? "button" : undefined}
                        className="pf-ann-quote"
                        lang={ann.target_lang === "en" ? "en" : "zh-CN"}
                        style={{ marginBottom: ann.note_md || isEditing ? 8 : 0, borderColor: `var(--pf-hl-swatch-${ann.color})` }}
                        onClick={origin ? () => onJumpToBlock(relocatedBlock ?? ann.block_id) : undefined}
                        dangerouslySetInnerHTML={{ __html: renderInlineMathText(`“${ann.selected_text}”`) }}
                      />
                    )}

                    {isEditing ? (
                      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                        <div style={{ display: "flex", gap: 6 }}>
                          {annotationColors.map((c) => (
                            <button
                              key={c}
                              type="button"
                              className="pf-hl-swatch"
                              style={{
                                background: `var(--pf-hl-swatch-${c})`,
                                borderColor: ann.color === c ? "var(--pf-text-primary)" : "transparent",
                              }}
                              aria-label={`更改为${HL_COLORS[c]}`}
                              aria-pressed={ann.color === c}
                              onClick={() => void onUpdateAnnotation(ann.id, { color: c })}
                            />
                          ))}
                        </div>
                        <textarea
                          className="pf-textarea"
                          rows={3}
                          placeholder="写下你的想法…"
                          aria-label="编辑笔记内容"
                          value={editingNoteText}
                          onChange={(e) => setEditingNoteText(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key !== "Escape" || e.nativeEvent.isComposing) return;
                            e.preventDefault();
                            e.stopPropagation();
                            setEditingAnnId(null);
                          }}
                          autoFocus
                        />
                        <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
                          <button
                            type="button"
                            className="pf-btn pf-btn-ghost pf-btn-xs"
                            onClick={() => setEditingAnnId(null)}
                          >
                            取消
                          </button>
                          <button
                            type="button"
                            className="pf-btn pf-btn-primary pf-btn-xs"
                            onClick={async () => {
                              await onUpdateAnnotation(ann.id, { note_md: editingNoteText });
                              setEditingAnnId(null);
                            }}
                          >
                            <Check size={12} />
                            保存
                          </button>
                        </div>
                      </div>
                    ) : ann.note_md ? (
                      <div
                        className="pf-md-prose pf-editorial-prose"
                        dangerouslySetInnerHTML={{
                          __html: renderMarkdownWithMath(ann.note_md),
                        }}
                      />
                    ) : null}
                  </m.article>
                );
              })
            )}
            </AnimatePresence>
          </div>
        </div>
      )}
      </RailTabPanel>
      </AnimatePresence>
      </div>
    </aside>
  );
}
