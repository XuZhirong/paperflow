import { usePresence } from "motion/react";
import { useLayoutEffect, useRef, type RefObject } from "react";

export function useNativeDialog(
  ref: RefObject<HTMLDialogElement | null>,
  initialFocus?: RefObject<HTMLElement | null>,
) {
  const [present, remove] = usePresence();
  const removeRef = useRef(remove);
  useLayoutEffect(() => { removeRef.current = remove; }, [remove]);

  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (present) {
      delete dialog.dataset.closing;
      if (!dialog.open) dialog.showModal();
      initialFocus?.current?.focus({ preventScroll: true });
      return;
    }

    // Closing the top layer restores focus and reactivates the document. Do that
    // after the fade so a large reader does not block the first frame of the exit.
    dialog.dataset.closing = "";
    const finish = () => {
      if (dialog.open) dialog.close();
      removeRef.current?.();
    };
    const transitions = dialog.getAnimations?.() ?? [];
    if (!transitions.length) {
      finish();
      return;
    }

    let cancelled = false;
    void Promise.allSettled(transitions.map((transition) => transition.finished)).then(() => {
      if (!cancelled) finish();
    });
    return () => { cancelled = true; };
  }, [ref, present, initialFocus]);

  useLayoutEffect(() => {
    const dialog = ref.current;
    return () => { if (dialog?.open) dialog.close(); };
  }, [ref]);

  return present;
}
