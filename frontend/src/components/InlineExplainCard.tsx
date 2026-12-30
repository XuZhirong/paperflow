import { m, useIsPresent } from "motion/react";
import { usePrefersReducedMotion, viewVariants } from "../lib/motion";
import {
  ArrowUp,
  BookmarkCheck,
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  CornerDownRight,
  Loader2,
  RotateCcw,
  X,
} from "lucide-react";
import { useState } from "react";
import { renderAnswerCitations } from "../lib/answerCitations";
import { renderInlineMathText, renderLatexInline, renderMarkdownWithMath } from "../lib/markdown";
import type { InlineExplainEntry } from "../types/ui";

interface InlineExplainCardProps {
  entry: InlineExplainEntry;
  onAskQuestion: (question: string) => void;
  onRetry: () => void;
  onSaveAsNote: () => void;
  onToggleCollapse: () => void;
  onClose: () => void;
}

export function InlineExplainCard({
  entry,
  onAskQuestion,
  onRetry,
  onSaveAsNote,
  onToggleCollapse,
  onClose,
}: InlineExplainCardProps) {
  const [input, setInput] = useState("");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || entry.loading) return;
    setInput("");
    onAskQuestion(q);
  };

  // Earlier turns: when the last turn is the latest assistant answer, omit it (rendered richly below);
  // when the last turn is a pending/failed user follow-up, keep it visible above loader/error!
  const lastTurn = entry.history[entry.history.length - 1];
  const earlierTurns =
    entry.latestResponse && lastTurn?.role === "assistant"
      ? entry.history.slice(0, -1)
      : entry.history;

  const hasAnswer = Boolean(entry.latestResponse);
  const titleText = entry.formulaLatex ? "公式拆解" : "就地解读";

  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  return (
    <m.div
      className="pf-inline-card"
      inert={!present}
      variants={viewVariants(reduced, 3)} initial="initial" animate="animate" exit="exit"
      onClick={(e) => e.stopPropagation()}
      onMouseUp={(e) => e.stopPropagation()}
      role="region"
      aria-label={titleText}
    >
      {/* Compact Header */}
      <div className="pf-inline-card-head">
        <div className="pf-inline-card-title-wrap">
          <span
            className={`pf-ai-dot ${entry.loading || entry.suggestLoading ? "thinking" : ""}`}
            aria-hidden="true"
          />
          <span className="pf-inline-card-title">{titleText}</span>
          {entry.anchorLabel && (
            <span className="pf-inline-anchor-chip" title={entry.anchorLabel}>
              {entry.anchorLabel}
            </span>
          )}
        </div>

        <div className="pf-inline-card-actions">
          {hasAnswer && (
            <button
              type="button"
              className={`pf-micro-action ${entry.savedNote ? "active" : ""}`}
              disabled={entry.savedNote || entry.savingNote}
              onClick={onSaveAsNote}
              title={entry.savedNote ? "已保存为本段笔记" : "将解读存为本段笔记"}
            >
              {entry.savingNote ? (
                <Loader2 size={12} className="pf-spin" />
              ) : entry.savedNote ? (
                <BookmarkCheck size={12} />
              ) : (
                <BookmarkPlus size={12} />
              )}
              <span>
                {entry.savingNote ? "保存中…" : entry.savedNote ? "已存笔记" : "存为笔记"}
              </span>
            </button>
          )}
          <button
            type="button"
            className="pf-icon-btn"
            style={{ height: 24, minWidth: 24, padding: 0 }}
            onClick={onToggleCollapse}
            title={entry.collapsed ? "展开" : "收起"}
            aria-label={entry.collapsed ? "展开就地解读" : "收起就地解读"}
            aria-expanded={!entry.collapsed}
          >
            {entry.collapsed ? <ChevronDown size={13.5} /> : <ChevronUp size={13.5} />}
          </button>
          <button
            type="button"
            className="pf-icon-btn"
            style={{ height: 24, minWidth: 24, padding: 0 }}
            onClick={onClose}
            title="关闭"
            aria-label="关闭就地解读"
          >
            <X size={13} />
          </button>
        </div>
      </div>

      <div className={`pf-collapse${entry.collapsed ? "" : " open"}`} inert={entry.collapsed}>
        <div className="pf-collapse-inner">
        <div className="pf-inline-card-body">
          {entry.formulaLatex && (
            <div
              className="pf-inline-formula-box"
              dangerouslySetInnerHTML={{
                __html: renderLatexInline(entry.formulaLatex, true),
              }}
            />
          )}

          {/* Zero-Prompt Contextual Question Chips (before first answer) */}
          {!hasAnswer && entry.suggestLoading && !entry.loading && (
            <div className="pf-ghost-shimmer-wrap" role="status" aria-label="正在结合上下文准备思考问题">
              <div className="pf-inline-loading" style={{ padding: 0, marginBottom: 4 }}>
                <span className="pf-ai-dot thinking" aria-hidden="true" />
                <span>正在结合上下文准备思考问题…</span>
              </div>
              <div className="pf-ghost-shimmer-line" style={{ width: "84%" }} />
              <div className="pf-ghost-shimmer-line" style={{ width: "68%" }} />
              <div className="pf-ghost-shimmer-line" style={{ width: "48%" }} />
            </div>
          )}

          {!hasAnswer && !entry.loading && entry.suggestedQuestions.length > 0 && (
            <div className="pf-inline-suggestions">
              <div className="pf-inline-section-label">点选问题，立刻解读</div>
              <div className="pf-inline-chip-list">
                {entry.suggestedQuestions.map((q, idx) => (
                  <button
                    key={`${idx}-${q}`}
                    type="button"
                    className="pf-inline-chip"
                    onClick={() => onAskQuestion(q)}
                  >
                    <CornerDownRight size={11.5} style={{ flexShrink: 0 }} />
                    <span dangerouslySetInnerHTML={{ __html: renderInlineMathText(q) }} />
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Earlier Multi-turn History (and pending/failed user follow-up) */}
          {earlierTurns.length > 0 && (
            <div className="pf-inline-history">
              {earlierTurns.map((turn, idx) => (
                <div key={`${turn.role}-${idx}`} className={`pf-inline-turn ${turn.role}`}>
                  {turn.role === "user" ? (
                    <div className="pf-inline-turn-q" dangerouslySetInnerHTML={{ __html: renderInlineMathText(turn.content) }} />
                  ) : (
                    <div
                      className="pf-md-prose pf-editorial-prose"
                      dangerouslySetInnerHTML={{
                        __html: renderAnswerCitations(renderMarkdownWithMath(turn.content)),
                      }}
                    />
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Latest Structured Explanation (shown when last turn was assistant) */}
          {entry.latestResponse && lastTurn?.role === "assistant" && (
            <div>
              {entry.latestResponse.key_takeaway && (
                <div className="pf-inline-takeaway">
                  <span className="pf-inline-takeaway-tag">核心结论</span>
                  <span dangerouslySetInnerHTML={{ __html: renderAnswerCitations(renderInlineMathText(entry.latestResponse.key_takeaway)) }} />
                </div>
              )}

              <div
                className="pf-md-prose pf-editorial-prose"
                dangerouslySetInnerHTML={{
                  __html: renderAnswerCitations(renderMarkdownWithMath(entry.latestResponse.answer_md)),
                }}
              />

              {entry.latestResponse.symbols.length > 0 && (
                <div style={{ marginTop: 8 }}>
                  <div className="pf-inline-section-label">变量说明</div>
                  <table className="pf-clean-table" style={{ fontSize: 12 }}>
                    <tbody>
                      {entry.latestResponse.symbols.map((sym, i) => {
                        const symbolText = sym.symbol || sym.name || Object.keys(sym)[0] || "";
                        const meaningText =
                          sym.meaning ||
                          sym.description ||
                          sym.role ||
                          Object.values(sym)[1] ||
                          "";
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
                                  __html: renderAnswerCitations(renderMarkdownWithMath(meaningText)),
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

              {/* Zero-Prompt Follow-up Chips */}
              {!entry.loading && entry.latestResponse.followups.length > 0 && (
                <div style={{ marginTop: 10 }}>
                  <div className="pf-inline-chip-list">
                    {entry.latestResponse.followups.map((fq, idx) => (
                      <button
                        key={`${idx}-${fq}`}
                        type="button"
                        className="pf-inline-chip"
                        onClick={() => onAskQuestion(fq)}
                      >
                        <CornerDownRight size={11} style={{ flexShrink: 0 }} />
                        <span dangerouslySetInnerHTML={{ __html: renderInlineMathText(fq) }} />
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Loading State — Calm Ghost-Line Editorial Shimmer */}
          {entry.loading && (
            <div
              className="pf-ghost-shimmer-wrap"
              style={{ marginTop: hasAnswer ? 8 : 0 }}
              role="status"
              aria-label="正在结合上下文解读"
            >
              <div className="pf-inline-loading" style={{ padding: 0, marginBottom: 4 }}>
                <span className="pf-ai-dot thinking" aria-hidden="true" />
                <span>正在结合上下文解读…</span>
              </div>
              <div className="pf-ghost-shimmer-line" style={{ width: "88%" }} />
              <div className="pf-ghost-shimmer-line" style={{ width: "74%" }} />
              <div className="pf-ghost-shimmer-line" style={{ width: "52%" }} />
            </div>
          )}

          {/* Error State with 1-Click Retry */}
          {entry.error && !entry.loading && (
            <div className="pf-inline-error">
              <span>{entry.error}</span>
              <button type="button" className="pf-btn pf-btn-xs" onClick={onRetry}>
                <RotateCcw size={11} />
                <span>重试</span>
              </button>
            </div>
          )}

          {/* Compact Follow-up Composer */}
          <form onSubmit={handleSubmit} className="pf-inline-composer">
            <input
              className="pf-inline-composer-input"
              placeholder="继续追问…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={entry.loading}
              aria-label="继续追问本段"
            />
            <button
              type="submit"
              className="pf-composer-send"
              style={{ width: 26, height: 26 }}
              disabled={!input.trim() || entry.loading}
              aria-label="发送追问"
            >
              {entry.loading ? (
                <Loader2 size={12.5} className="pf-spin" />
              ) : (
                <ArrowUp size={13.5} strokeWidth={2.2} />
              )}
            </button>
          </form>
        </div>
        </div>
      </div>
    </m.div>
  );
}
