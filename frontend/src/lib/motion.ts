import { useSyncExternalStore } from "react";
import type { Transition, Variants } from "motion/react";

export const EASE_TACTILE: [number, number, number, number] = [0.2, 0, 0, 1];
export const EASE_ENTER: [number, number, number, number] = [0.22, 1, 0.36, 1];
export const EASE_EXIT: [number, number, number, number] = [0.4, 0, 1, 1];

const tween = (duration: number, ease: Transition["ease"]) => ({ duration, ease });
const criticalSpring = (stiffness: number) => ({
  type: "spring", stiffness, damping: 2 * Math.sqrt(stiffness), mass: 1,
} satisfies Transition);

export const MOTION = {
  tactile: tween(0.1, EASE_TACTILE),
  iconPop: { ...tween(0.2, EASE_ENTER), times: [0, 0.45, 1] },
  spatialSpring: criticalSpring(520),
  popoverEnter: tween(0.16, EASE_ENTER),
  popoverExit: tween(0.11, EASE_EXIT),
  fluidSpring: criticalSpring(320),
  viewEnter: tween(0.16, EASE_ENTER),
  viewExit: tween(0.09, EASE_EXIT),
  modalEnter: tween(0.2, EASE_ENTER),
  modalExit: tween(0.13, EASE_EXIT),
  reducedFade: tween(0.1, "linear"),
  panelExit: tween(0.19, EASE_EXIT),
  contentFade: tween(0.15, EASE_ENTER),
  chapter: tween(0.14, EASE_ENTER),
  instant: { duration: 0 },
} satisfies Record<string, Transition>;

export function fadeVariants(enter: Transition, exit: Transition): Variants {
  return {
    initial: { opacity: 0 },
    animate: { opacity: 1, transition: enter },
    exit: { opacity: 0, transition: exit },
  };
}

export function popoverVariants(reduce: boolean, offsetY: number): Variants {
  if (reduce) return fadeVariants(MOTION.reducedFade, MOTION.reducedFade);
  return {
    initial: { opacity: 0, y: offsetY, scale: 0.985 },
    animate: { opacity: 1, y: 0, scale: 1, transition: MOTION.popoverEnter },
    exit: { opacity: 0, y: offsetY, scale: 0.99, transition: MOTION.popoverExit },
  };
}

export function viewVariants(reduce: boolean, offsetY = 0): Variants {
  if (reduce || !offsetY) {
    return reduce ? fadeVariants(MOTION.reducedFade, MOTION.reducedFade)
      : fadeVariants(MOTION.viewEnter, MOTION.viewExit);
  }
  return {
    initial: { opacity: 0, y: offsetY },
    animate: { opacity: 1, y: 0, transition: MOTION.viewEnter },
    exit: { opacity: 0, transition: MOTION.viewExit },
  };
}

const reducedMotionQuery = "(prefers-reduced-motion: reduce)";
const motionListeners = new Set<() => void>();
let motionMedia: MediaQueryList | undefined;

function notifyMotionListeners() {
  for (const listener of motionListeners) listener();
}

function subscribeToReducedMotion(notify: () => void) {
  if (!motionListeners.size) {
    motionMedia = window.matchMedia?.(reducedMotionQuery);
    motionMedia?.addEventListener?.("change", notifyMotionListeners);
  }
  motionListeners.add(notify);
  return () => {
    motionListeners.delete(notify);
    if (!motionListeners.size) {
      motionMedia?.removeEventListener?.("change", notifyMotionListeners);
      motionMedia = undefined;
    }
  };
}

function readReducedMotion() {
  return (motionMedia ?? window.matchMedia?.(reducedMotionQuery))?.matches ?? false;
}

export function usePrefersReducedMotion() {
  return useSyncExternalStore(subscribeToReducedMotion, readReducedMotion, () => false);
}
