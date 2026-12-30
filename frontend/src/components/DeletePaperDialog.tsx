import { Loader2, Trash2 } from "lucide-react";
import { RailDialog } from "./RailDialog";

interface DeletePaperDialogProps {
  title: string;
  submitting: boolean;
  onDismiss: () => void;
  onConfirm: () => void;
}

export function DeletePaperDialog({ title, submitting, onDismiss, onConfirm }: DeletePaperDialogProps) {
  return (
    <RailDialog className="pf-delete-paper-dialog" label="删除论文" locked={submitting} onDismiss={onDismiss}>
      <header className="pf-modal-head">
        <h2 className="pf-modal-title"><Trash2 size={15} aria-hidden="true" />删除论文</h2>
      </header>
      <div className="pf-modal-body" aria-busy={submitting}>
        <p className="pf-delete-paper-title">{title}</p>
        <p className="pf-delete-paper-note">这会永久移除本地原文、译文与笔记，无法撤销。</p>
      </div>
      <footer className="pf-modal-foot">
        <button type="button" className="pf-btn pf-btn-ghost" autoFocus
          disabled={submitting} onClick={onDismiss}>取消</button>
        <button type="button" className="pf-btn pf-delete-paper-confirm"
          disabled={submitting} onClick={onConfirm}>
          {submitting && <Loader2 size={14} className="pf-spin" aria-hidden="true" />}
          {submitting ? "正在删除…" : "删除论文"}
        </button>
      </footer>
    </RailDialog>
  );
}
