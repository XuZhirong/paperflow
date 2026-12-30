import { useLayoutEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Toaster } from "sonner";

const toastSelector = "[data-sonner-toast]";

export function ToastHost({ theme }: { theme: "light" | "dark" }) {
  const [layer] = useState(() => document.createElement("div"));

  useLayoutEffect(() => {
    layer.className = "pf-toast-layer";
    document.body.append(layer);
    let fallbackDialog: HTMLDialogElement | null = null;
    let firstToast: Element | null = null;

    const updateLayer = (dialogChanged = false) => {
      const toast = layer.querySelector(toastSelector);
      if (toast === firstToast && !dialogChanged) return;
      firstToast = toast;

      // A top-layer element outside the active modal is still inert. Move the container
      // rather than remounting Sonner, so active toasts retain their timers and controls.
      const dialogs = toast ? Array.from(document.querySelectorAll<HTMLDialogElement>("dialog:modal")) : [];
      const focusedDialog = document.activeElement?.closest("dialog:modal");
      const dialog = dialogs.find((item) => item === focusedDialog)
        ?? dialogs.find((item) => item === layer.parentElement)
        ?? dialogs.at(-1);
      const parent = dialog ?? document.body;
      if (layer.hasAttribute("popover") && layer.matches(":popover-open")) layer.hidePopover();
      if (layer.parentElement !== parent) parent.append(layer);
      fallbackDialog?.classList.remove("pf-dialog-toast-fallback");
      fallbackDialog = null;

      if (!toast) return;
      layer.setAttribute("popover", "manual");
      try {
        layer.showPopover();
      } catch {
        layer.removeAttribute("popover");
        fallbackDialog = dialog ?? null;
        fallbackDialog?.classList.add("pf-dialog-toast-fallback");
      }
    };

    const toasts = new MutationObserver(() => updateLayer());
    toasts.observe(layer, { childList: true, subtree: true });
    const dialogs = new MutationObserver((records) => {
      if (firstToast && records.some(({ target }) => target instanceof HTMLDialogElement)) updateLayer(true);
    });
    dialogs.observe(document.body, { attributes: true, attributeFilter: ["open"], subtree: true });
    updateLayer();
    return () => {
      toasts.disconnect();
      dialogs.disconnect();
      fallbackDialog?.classList.remove("pf-dialog-toast-fallback");
      layer.remove();
    };
  }, [layer]);

  return createPortal(
    <Toaster className="pf-notifications" theme={theme} position="top-center" visibleToasts={3} duration={3600}
      offset="calc(var(--pf-topbar-h) + 20px)" mobileOffset={{ top: "calc(var(--pf-topbar-h) + 20px)", left: 12, right: 12 }}
      containerAriaLabel="通知" />,
    layer,
  );
}
