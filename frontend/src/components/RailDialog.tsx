import { useNativeDialog } from "../hooks/useNativeDialog";
import { useRef, type ReactNode } from "react";

interface RailDialogProps {
  className: string;
  label: string;
  locked?: boolean;
  onDismiss: () => void;
  children: ReactNode;
}

export function RailDialog({ className, label, locked = false, onDismiss, children }: RailDialogProps) {
  const ref = useRef<HTMLDialogElement>(null);

  const present = useNativeDialog(ref);


  return (
    <dialog
      ref={ref}
      className={`pf-rail-dialog ${className}`}
      aria-label={label}
      inert={!present}
      onCancel={(event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!locked) onDismiss();
      }}
      onClose={(event) => {
        const dialog = event.currentTarget;
        if (!present || dialog.open || !dialog.isConnected) return;
        if (locked) dialog.showModal();
        else onDismiss();
      }}
      onClick={(event) => {
        if (!locked && event.target === event.currentTarget) onDismiss();
      }}
    >
      {children}
    </dialog>
  );
}
