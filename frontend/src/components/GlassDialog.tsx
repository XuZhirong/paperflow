import { X } from "lucide-react";
import { useIsPresent } from "motion/react";
import { useEffect, useId, useRef, type ReactNode } from "react";
import { ChromeButton, ModalSurface } from "./MotionSurfaces";

export function GlassDialog({ title, close, busy, children, footer, className, footerClassName }: {
  title: string;
  close: () => void;
  busy?: boolean;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
  footerClassName?: string;
}) {
  const titleId = useId();
  const dialog = useRef<HTMLDivElement>(null);
  const present = useIsPresent();
  const closeRef = useRef(close);
  const busyRef = useRef(busy);
  closeRef.current = close;
  busyRef.current = busy;
  useEffect(() => {
    if (!present) return;
    const previous = document.activeElement as HTMLElement | null;
    const node = dialog.current;
    node?.focus({ preventScroll: true });
    const keydown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      if (event.key === "Escape" && !busyRef.current) {
        if (document.querySelector(".pf-combobox-menu")) return;
        event.preventDefault();
        closeRef.current();
      }
      if (event.key !== "Tab" || !node) return;
      const controls = Array.from(node.querySelectorAll<HTMLElement>(
        'a[href], button, input:not([type="hidden"]), select, textarea, [tabindex="0"]',
      )).filter((el) => !el.matches(":disabled") && !el.closest("[hidden], [inert]") && el.getClientRects().length > 0);
      const first = controls[0];
      const last = controls.at(-1);
      if (!first || (event.shiftKey && (document.activeElement === first || document.activeElement === node)) ||
          (!event.shiftKey && document.activeElement === last)) {
        event.preventDefault();
        (event.shiftKey ? last : first)?.focus();
      }
    };
    document.addEventListener("keydown", keydown);
    return () => {
      document.removeEventListener("keydown", keydown);
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, [present]);

  return <ModalSurface className={["pf-modal pf-community-modal", className].filter(Boolean).join(" ")}
    onClick={() => { if (!busy) close(); }}>
    <div ref={dialog} className="pf-community-dialog-content" role="dialog" aria-modal="true"
      aria-labelledby={titleId} tabIndex={-1}>
      <header className="pf-modal-head">
        <h2 className="pf-modal-title" id={titleId}>{title}</h2>
        <ChromeButton type="button" className="pf-icon-btn" aria-label="关闭" onClick={close} disabled={busy}><X size={16} /></ChromeButton>
      </header>
      <div className="pf-modal-body pf-community-fields">{children}</div>
      {footer && <footer className={["pf-modal-foot pf-community-actions", footerClassName].filter(Boolean).join(" ")}>{footer}</footer>}
    </div>
  </ModalSurface>;
}
