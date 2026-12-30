import { describe, expect, it } from "vitest";
import { EASE_ENTER, EASE_EXIT, MOTION, popoverVariants } from "./motion";

describe("motion tiers", () => {
  it("uses critical damping for moving chrome and distinct arrive and leave curves", () => {
    for (const spring of [MOTION.spatialSpring, MOTION.fluidSpring]) {
      expect(spring.damping).toBeCloseTo(2 * Math.sqrt(spring.stiffness * spring.mass));
    }
    expect(MOTION.popoverEnter).toEqual({ duration: 0.16, ease: EASE_ENTER });
    expect(MOTION.popoverExit).toEqual({ duration: 0.11, ease: EASE_EXIT });
    expect(MOTION.modalEnter.duration).toBe(0.2);
    expect(MOTION.modalExit.duration).toBe(0.13);
  });

  it("moves toward the anchor on either side and uses an opacity-only reduced variant", () => {
    expect(popoverVariants(false, 5).initial).toMatchObject({ opacity: 0, y: 5 });
    expect(popoverVariants(false, -5).exit).toMatchObject({ y: -5 });
    expect(popoverVariants(true, 5)).toEqual({
      initial: { opacity: 0 },
      animate: { opacity: 1, transition: MOTION.reducedFade },
      exit: { opacity: 0, transition: MOTION.reducedFade },
    });
  });
});
