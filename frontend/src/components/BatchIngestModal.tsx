import { useCommunityHits } from "../hooks/useCommunityHits";
import type { CommunityImported } from "../lib/community";
import { CommunityCatalogBrowser } from "./CommunityCatalogBrowser";
import { CommunityHitPrompt } from "./CommunityHitPrompt";
import { SegmentedControl } from "./SegmentedControl";
import { AnimatePresence, m } from "motion/react";
import { useNativeDialog } from "../hooks/useNativeDialog";
import { viewVariants, usePrefersReducedMotion } from "../lib/motion";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronRight,
  FilePlus2,
  FileText,
  FileUp,
  Loader2,
  Paperclip,
  X,
} from "lucide-react";
import { useLayoutEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { api, PAPER_INGEST_LIMIT } from "../lib/api";
import { isExistingIngest } from "../lib/paperOmni";
import type { PaperIngestResultItem, PaperSummary } from "../types/api";

interface BatchIngestModalProps {
  open: boolean;
  onClose: () => void;
  onOpenCommunitySettings: () => void;
  papers: readonly PaperSummary[];
  checkCommunityEnabled: boolean;
  onCommunityImported: CommunityImported;
  onIngested: (items: PaperIngestResultItem[], tagsRequested: boolean) => Promise<void>;
  onOpenPaper: (paperId: string) => void;
}

function fileKey(file: File): string {
  return JSON.stringify([file.name, file.size, file.lastModified]);
}

function fileSize(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function isFileDrag(event: DragEvent): boolean {
  return event.dataTransfer.types.includes("Files");
}

function failedImport(input: string, err: unknown): PaperIngestResultItem {
  return {
    input_raw: input,
    paper_id: null,
    job_id: null,
    deduplicated: false,
    status: "error",
    error: err instanceof Error ? err.message : "导入失败",
  };
}

export function BatchIngestModal({ open, onOpenCommunitySettings, ...props }: BatchIngestModalProps) {
  const openSettingsAfterExit = useRef(false);
  return <AnimatePresence onExitComplete={() => {
    if (openSettingsAfterExit.current) {
      openSettingsAfterExit.current = false;
      onOpenCommunitySettings();
    }
  }}>
    {open && <BatchIngestDialog {...props} onOpenCommunitySettings={() => {
      openSettingsAfterExit.current = true;
      props.onClose();
    }} />}
  </AnimatePresence>;
}

function BatchIngestDialog({
  onClose,
  onOpenCommunitySettings,
  onIngested,
  onOpenPaper,
  papers,
  checkCommunityEnabled,
  onCommunityImported,
}: Omit<BatchIngestModalProps, "open">) {
  const [tab, setTab] = useState<"links" | "community">("links");
  const [parseInputs, setParseInputs] = useState<string[]>([]);
  const [rawLines, setRawLines] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [moreOpen, setMoreOpen] = useState(false);
  const [tagsRaw, setTagsRaw] = useState("");
  const [forceRetranslate, setForceRetranslate] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [fileNotice, setFileNotice] = useState("");
  const [results, setResults] = useState<PaperIngestResultItem[]>([]);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const dragDepth = useRef(0);
  const submittingRef = useRef(false);
  const submitShortcut = /Mac|iPhone|iPad/i.test(navigator.platform) ? "⌘↵" : "Ctrl+↵";
  const inputs = rawLines.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const count = [
    inputs.length > 0 && `${inputs.length} 条链接`,
    files.length > 0 && `${files.length} 份 PDF`,
  ].filter(Boolean).join(" · ");
  const total = inputs.length + files.length;
  const overLimit = total > PAPER_INGEST_LIMIT;
  const community = useCommunityHits(inputs, checkCommunityEnabled && !overLimit && !forceRetranslate && tab === "links");
  const hits = community.items.filter((item) => item.status === "community_hit" && item.slug && !parseInputs.includes(item.input));
  const canSubmit = !submitting && Boolean(count) && !overLimit && !community.checking;
  const dismiss = () => {
    if (!submittingRef.current) onClose();
  };

  const present = useNativeDialog(dialogRef, composerRef);
  const reduced = usePrefersReducedMotion();

  useLayoutEffect(() => {
    const textarea = composerRef.current;
    if (!textarea || CSS.supports("field-sizing", "content")) return;
    textarea.style.height = "auto";
    textarea.style.height = `${textarea.scrollHeight}px`;
  }, [rawLines]);

  const addPdfFiles = (list: FileList | null) => {
    if (tab !== "links" || !list?.length || submittingRef.current) return;
    const next = Array.from(list).filter(
      (file) => file.type === "application/pdf" || /\.pdf$/i.test(file.name),
    );
    setFileNotice(next.length < list.length ? "已跳过非 PDF 文件" : "");
    setFiles((previous) => {
      const unique = new Map(previous.map((file) => [fileKey(file), file]));
      for (const file of next) unique.set(fileKey(file), file);
      return [...unique.values()];
    });
  };

  const handleSubmit = async (event?: FormEvent<HTMLFormElement>, parsed = false) => {
    event?.preventDefault();
    if (!canSubmit || submittingRef.current || (!parsed && hits.length)) return;
    submittingRef.current = true;
    setSubmitting(true);
    setFileNotice("");
    setResults([]);

    const tags = tagsRaw.split(/[,，\s]+/).map((tag) => tag.trim()).filter(Boolean);
    const items: PaperIngestResultItem[] = [];
    try {
      if (inputs.length > 0) {
        try {
          const response = await api.ingestPapers({
            inputs,
            tags,
            force_retranslate: forceRetranslate,
          });
          items.push(...response.items);
        } catch (err) {
          items.push(...inputs.map((input) => failedImport(input, err)));
        }
      }

      const retryFiles: File[] = [];
      for (const file of files) {
        try {
          const item = await api.uploadPaperPdf(file, { tags });
          items.push(item);
          if (item.status === "error") retryFiles.push(file);
        } catch (err) {
          items.push(failedImport(file.name, err));
          retryFiles.push(file);
        }
      }

      const failedInputs = new Set(items.slice(0, items.length - files.length)
        .filter((item) => item.status === "error").map((item) => item.input_raw));
      setResults(items);
      setRawLines(inputs.filter((input) => failedInputs.has(input)).join("\n"));
      setFiles(retryFiles);
      if (items.length > 0 && items.every((item) => item.status !== "error" && item.paper_id)) {
        setForceRetranslate(false);
        setTagsRaw("");
        setMoreOpen(false);
      }
      await onIngested(items, tags.length > 0);
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="pf-rail-dialog pf-import-dialog"
      inert={!present}
      aria-labelledby="pf-import-title"
      onCancel={(event) => {
        event.preventDefault();
        event.stopPropagation();
        dismiss();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) dismiss();
      }}
      onKeyDown={(event) => {
        if (
          event.key === "Enter" && (event.metaKey || event.ctrlKey) &&
          !event.nativeEvent.isComposing
        ) {
          event.preventDefault();
          event.stopPropagation();
          if (canSubmit && !event.repeat) formRef.current?.requestSubmit();
        }
      }}
      onDragEnter={(event) => {
        if (tab !== "links" || !isFileDrag(event)) return;
        event.preventDefault();
        dragDepth.current += 1;
        if (!submitting) setDragging(true);
      }}
      onDragOver={(event) => {
        if (tab !== "links" || !isFileDrag(event)) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = submitting ? "none" : "copy";
      }}
      onDragLeave={(event) => {
        if (tab !== "links" || !isFileDrag(event)) return;
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (!dragDepth.current) setDragging(false);
      }}
      onDrop={(event) => {
        if (tab !== "links" || !isFileDrag(event)) return;
        event.preventDefault();
        dragDepth.current = 0;
        setDragging(false);
        addPdfFiles(event.dataTransfer.files);
      }}
    >
      <header className="pf-import-head">
        <h2 className="pf-modal-title" id="pf-import-title">
          <FilePlus2 size={18} strokeWidth={1.7} aria-hidden="true" />
          导入论文
        </h2>
        <button type="button" className="pf-icon-btn" disabled={submitting} onClick={dismiss} aria-label="关闭">
          <X size={16} aria-hidden="true" />
        </button>
      </header>

      <div className="pf-community-import-tabs">
        <SegmentedControl id="community-import-tab" label="导入来源" value={tab} onChange={setTab}
          options={[{ value: "links", label: "链接 / PDF", disabled: submitting },
            { value: "community", label: "社区精读库", disabled: submitting }]} />
      </div>
      {tab === "community" ? <div className="pf-modal-body pf-community-fields">
        <CommunityCatalogBrowser papers={papers} onImported={onCommunityImported} onOpenCommunitySettings={onOpenCommunitySettings}
          onOpenPaper={(paperId) => { onOpenPaper(paperId); dismiss(); }} />
      </div> : <form ref={formRef} className="pf-import-form" onSubmit={handleSubmit} aria-busy={submitting}>
        <div className="pf-modal-body pf-import-body">
          <div className="pf-import-composer">
            <label htmlFor="pf-ingest-lines">论文链接或 PDF</label>
            <textarea
              id="pf-ingest-lines"
              ref={composerRef}
              rows={2}
              placeholder={"粘贴 arXiv 链接、编号、DOI 或 PDF 链接\n每行一条，也可拖入 PDF"}
              value={rawLines}
              onChange={(event) => { setRawLines(event.target.value); setParseInputs([]); }}
              disabled={submitting}
              aria-invalid={overLimit}
              spellCheck={false}
            />
            <ul className="pf-import-files" aria-label="已选 PDF">
                <AnimatePresence>
                {files.map((file) => (
                  <m.li key={fileKey(file)} className="pf-import-file" variants={viewVariants(reduced, 3)}
                    initial="initial" animate="animate" exit="exit">
                    <FileText size={14} aria-hidden="true" />
                    <span className="pf-import-file-name" title={file.name}>{file.name}</span>
                    <span className="pf-import-file-size">{fileSize(file.size)}</span>
                    <button type="button" className="pf-icon-btn" disabled={submitting}
                      onClick={() => setFiles((previous) => previous.filter((item) => item !== file))}
                      aria-label={`移除 ${file.name}`}>
                      <X size={12} aria-hidden="true" />
                    </button>
                  </m.li>
                ))}
                </AnimatePresence>
              </ul>
            <div className="pf-import-tools">
              <button type="button" className="pf-btn pf-import-attach" disabled={submitting}
                onClick={() => fileInputRef.current?.click()}>
                <Paperclip size={14} aria-hidden="true" />
                选择本地 PDF
              </button>
              <input
                hidden
                ref={fileInputRef}
                type="file"
                accept="application/pdf,.pdf"
                multiple
                onChange={(event) => {
                  addPdfFiles(event.target.files);
                  event.target.value = "";
                }}
              />
              <span className="pf-import-count" data-near-limit={total >= PAPER_INGEST_LIMIT * 0.9 || undefined} role="status">
                {count ? `已识别 ${count} · 最多 ${PAPER_INGEST_LIMIT} 篇` : `链接和 PDF 合计最多 ${PAPER_INGEST_LIMIT} 篇`}
              </span>
            </div>
          </div>
          {(overLimit || fileNotice) && <p className="pf-import-notice" role="status">
            {overLimit ? `已超过单次 ${PAPER_INGEST_LIMIT} 篇上限，请分批导入。` : fileNotice}
          </p>}

          <div className="pf-import-disclosure">
            <button type="button" className="pf-disclosure-trigger"
              aria-expanded={moreOpen} aria-controls="pf-import-options"
              onClick={() => setMoreOpen((value) => !value)}>
              <ChevronRight size={14} aria-hidden="true" />
              更多选项
            </button>
            <div id="pf-import-options" className={`pf-collapse${moreOpen ? " open" : ""}`} inert={!moreOpen}>
              <div className="pf-collapse-inner">
              <fieldset className="pf-import-options" disabled={submitting}>
              <div className="pf-import-fields">
                <label>
                  标签
                  <input className="pf-input" placeholder="基座与架构, 智能体" value={tagsRaw}
                    onChange={(event) => setTagsRaw(event.target.value)} />
                </label>
              </div>
              <label className="pf-import-checkbox">
                <input type="checkbox" checked={forceRetranslate} onChange={(event) => setForceRetranslate(event.target.checked)} />
                若已在论文库中，重新翻译
              </label>
              </fieldset>
              </div>
            </div>
          </div>

          {hits.map((hit) => <CommunityHitPrompt key={hit.input} hit={hit}
            onImported={async (result) => {
              const single = total === 1;
              await onCommunityImported(result, single);
              if (single) dismiss();
              else setRawLines((value) => value.split(/\r?\n/).filter((line) => line.trim() !== hit.input).join("\n"));
            }}
            onParse={() => {
              setParseInputs((items) => [...items, hit.input]);
              if (total === 1) void handleSubmit(undefined, true);
            }} />)}
          {results.length > 0 && (
            <ul className="pf-import-results" aria-label="导入结果" aria-live="polite">
              {results.map((item, index) => {
                const { paper_id: paperId } = item;
                const failed = item.status === "error";
                return (
                  <li key={`${item.input_raw}-${index}`} className={`pf-import-result${failed ? " is-error" : ""}`}>
                    {failed ? <AlertCircle size={15} aria-hidden="true" /> : <CheckCircle2 size={15} aria-hidden="true" />}
                    <div className="pf-import-result-copy">
                      <strong title={item.input_raw}>{item.input_raw}</strong>
                      <span>{failed ? item.error || "导入失败" : isExistingIngest(item) ? "已在论文库中" :
                        item.deduplicated ? "已加入重新翻译队列" : "已加入解析队列"}</span>
                    </div>
                    {paperId && (
                      <button type="button" className="pf-btn pf-btn-ghost pf-btn-xs"
                        disabled={submitting} onClick={() => { onOpenPaper(paperId); dismiss(); }}>
                        打开阅读
                        <ArrowRight size={13} aria-hidden="true" />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <footer className="pf-modal-foot pf-import-foot">
          <button type="button" className="pf-btn pf-btn-ghost" disabled={submitting} onClick={dismiss}>
            {results.length > 0 && !count ? "完成" : "取消"}
          </button>
          <button type="submit" className="pf-btn pf-btn-primary pf-import-submit" disabled={!canSubmit || Boolean(hits.length)}
            aria-keyshortcuts="Meta+Enter Control+Enter">
            <span>{submitting ? "正在导入…" : community.checking ? "正在查找…" : "开始导入并解析"}</span>
            {submitting ? <Loader2 size={14} className="pf-spin" aria-hidden="true" /> : (
              <kbd className="pf-kbd" aria-hidden="true">{submitShortcut}</kbd>
            )}
          </button>
        </footer>
      </form>}

      <div className={`pf-import-drop${tab === "links" && dragging ? " is-active" : ""}`} aria-hidden="true">
        <span className="pf-import-drop-icon"><FileUp size={24} strokeWidth={1.7} /></span>
        松开以添加 PDF 论文
      </div>
    </dialog>
  );
}
