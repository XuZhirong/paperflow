import { Check, Copy, Loader2, RefreshCw } from "lucide-react";
import { AnimatePresence, m } from "motion/react";
import { useEffect, useRef, useState, type ComponentProps, type ReactNode } from "react";
import { fadeVariants, MOTION, usePrefersReducedMotion } from "../lib/motion";

const COPY_FEEDBACK_MS = 1400;

export function useCopyFeedback() {
  const [copied, setCopied] = useState(false);
  const timeout = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timeout.current), []);
  function confirmCopy() {
    window.clearTimeout(timeout.current);
    setCopied(true);
    timeout.current = window.setTimeout(() => setCopied(false), COPY_FEEDBACK_MS);
  }
  return { copied, confirmCopy };
}

export function StateGlyph({ state, children, commitScale, className = "" }: {
  state: string | boolean;
  children: ReactNode;
  commitScale?: number;
  className?: string;
}) {
  const reduce = usePrefersReducedMotion();
  const variants = fadeVariants(MOTION.tactile, MOTION.popoverExit);
  return <span className={`pf-state-glyph ${className}`} aria-hidden="true">
    <AnimatePresence initial={false}>
      <m.span key={String(state)} variants={variants} initial="initial"
        animate={commitScale && !reduce
          ? { opacity: 1, scale: [1, commitScale, 1], transition: MOTION.iconPop }
          : "animate"} exit="exit">
        {children}
      </m.span>
    </AnimatePresence>
  </span>;
}

export function RefreshGlyph({ loading, size = 14 }: { loading: boolean; size?: number }) {
  return <StateGlyph state={loading}>{loading
    ? <Loader2 size={size} className="pf-spin" />
    : <RefreshCw size={size} />}</StateGlyph>;
}

export function CopyFeedbackButton({ text, onCopied, onCopyError, size = 12, children, ...props }: {
  text: string;
  onCopied?: () => void;
  onCopyError?: () => void;
  size?: number;
  children?: ReactNode;
} & Omit<ComponentProps<"button">, "onClick">) {
  const { copied, confirmCopy } = useCopyFeedback();
  return <button type="button" {...props} onClick={async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      onCopyError?.();
      return;
    }
    confirmCopy();
    onCopied?.();
  }}>
    <StateGlyph state={copied} commitScale={copied ? 1.04 : undefined}>
      {copied ? <Check size={size} /> : <Copy size={size} />}
    </StateGlyph>
    {children}
  </button>;
}
