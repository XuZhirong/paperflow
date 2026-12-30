import { ModalSurface } from "./MotionSurfaces";
import { useIsPresent } from "motion/react";
import { ShieldAlert, X } from "lucide-react";
import { useEffect } from "react";

interface BookmarkletConfirmModalProps {
  url: string;
  submitting: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function BookmarkletConfirmModal({
  url,
  submitting,
  onConfirm,
  onCancel,
}: BookmarkletConfirmModalProps) {
  const present = useIsPresent();
  useEffect(() => {
    if (!present) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onCancel, present]);

  return (
    <ModalSurface
      className="pf-modal" panelStyle={{ maxWidth: 480 }}
      role="dialog"
      aria-modal="true"
      aria-label="确认打开外部论文链接"
    >
        <div className="pf-modal-head">
          <h2 className="pf-modal-title">
            <ShieldAlert size={16} color="var(--pf-warn)" />
            <span>确认打开外部论文链接</span>
          </h2>
          <button type="button" className="pf-icon-btn" onClick={onCancel} aria-label="关闭">
            <X size={15} />
          </button>
        </div>

        <div className="pf-modal-body">
          <p
            style={{
              marginTop: 0,
              fontSize: 13,
              color: "var(--pf-text-secondary)",
              lineHeight: 1.65,
            }}
          >
            检测到有外部页面请求打开以下论文链接，但未通过当前书签栏快捷按钮验证。为防止误触发翻译消耗接口额度，请确认是否添加并开始翻译：
          </p>

          <div
            style={{
              padding: "10px 12px",
              borderRadius: 8,
              background: "var(--pf-bg-code)",
              border: "1px solid var(--pf-border)",
              fontFamily: "var(--pf-font-mono)",
              fontSize: 12,
              wordBreak: "break-all",
              color: "var(--pf-text-primary)",
            }}
          >
            {url}
          </div>

          <p
            style={{
              marginBottom: 0,
              marginTop: 12,
              fontSize: 12,
              color: "var(--pf-text-muted)",
              lineHeight: 1.55,
            }}
          >
            提示：在「设置 → 浏览器快捷按钮」中重新将按钮拖到书签栏后，从论文网页点击即可直接打开。
          </p>
        </div>

        <div className="pf-modal-foot">
          <button
            type="button"
            className="pf-btn pf-btn-ghost"
            onClick={onCancel}
            disabled={submitting}
          >
            取消
          </button>
          <button
            type="button"
            className="pf-btn pf-btn-primary"
            onClick={onConfirm}
            disabled={submitting}
          >
            {submitting ? "正在添加…" : "确认打开并翻译"}
          </button>
        </div>
    </ModalSurface>
  );
}
