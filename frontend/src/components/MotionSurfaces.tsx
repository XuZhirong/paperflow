import { m, useIsPresent } from "motion/react";
import type { ComponentProps, ReactNode } from "react";
import { fadeVariants, MOTION, popoverVariants, usePrefersReducedMotion, viewVariants } from "../lib/motion";

type MotionDivProps = ComponentProps<typeof m.div>;

export function PopoverSurface({ offsetY, ...props }: MotionDivProps & { offsetY: number }) {
  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  return <m.div {...props} inert={!present} data-exiting={present ? undefined : ""}
    variants={popoverVariants(reduced, offsetY)} initial="initial" animate="animate" exit="exit" />;
}

export function ChromeButton(props: ComponentProps<typeof m.button>) {
  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  return <m.button {...props} inert={!present} data-exiting={present ? undefined : ""}
    variants={viewVariants(reduced, 3)} initial="initial" animate="animate" exit="exit" />;
}

export function WorkspaceView({ children }: { children: ReactNode }) {
  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  return <m.div className={`pf-workspace-view${present ? "" : " is-exiting"}`} inert={!present}
    variants={viewVariants(reduced)} initial="initial" animate="animate" exit="exit">
    {children}
  </m.div>;
}

export function ModalSurface({ children, className, panelStyle, ...props }: MotionDivProps & { className: string; panelStyle?: MotionDivProps["style"] }) {
  const reduced = usePrefersReducedMotion();
  const present = useIsPresent();
  const enter = reduced ? MOTION.reducedFade : MOTION.modalEnter;
  const exit = reduced ? MOTION.reducedFade : MOTION.modalExit;
  return <m.div {...props} className="pf-modal-backdrop" inert={!present}
    variants={fadeVariants(enter, exit)} initial="initial" animate="animate" exit="exit">
    <m.div className={className} style={panelStyle} onClick={(event) => event.stopPropagation()}
      variants={{
        initial: reduced ? {} : { scale: 0.97 },
        animate: reduced ? { transition: enter } : { scale: 1, transition: enter },
        exit: reduced ? { transition: exit } : { scale: 0.98, transition: exit },
      }}>
      {children}
    </m.div>
  </m.div>;
}
