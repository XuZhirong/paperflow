export const STICKY_TOP = 156;
export const TUCKED_SPINE_STEP = 31;
export const FAN_STEP = 140;
export const DISCOVER_FAN_STEP = 126;
export const FAN_SLOT_GAP = 62;
export const FOCAL_GAP = 14;
export const HOVER_INTENT_MS = 85;
export const FAN_MEDIA = "(min-width: 860px) and (pointer: fine) and (hover: hover) and (prefers-reduced-motion: no-preference)";
export const FAN_SCROLL_OMEGA = 15;
export const FAN_SCROLL_EPSILON_PX = 0.2;

export const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const lerp = (from: number, to: number, t: number) => from + (to - from) * t;

export function smoothstep(start: number, end: number, value: number) {
  const t = clamp((value - start) / (end - start), 0, 1);
  return t * t * (3 - 2 * t);
}

function hermite(t: number, start: number, end: number, startSlope: number, endSlope: number) {
  return lerp(start, end, t * t * (3 - 2 * t)) +
    t * (1 - t) * ((1 - t) * startSlope - t * endSlope);
}

// Let tucked spines taper from the flat, full-width focal card without a kink.
function scaleDepth(depth: number) {
  return depth < 0.25 ? hermite(depth / 0.25, 0, 0.25, 0, 0.25) : depth;
}

export function fanPose(distance: number, cardHeight: number, fanStep = FAN_STEP) {
  if (distance < 0) {
    const depth = -distance;
    // Flatten the last quarter-step smoothly at the edge of the TopBar clearance.
    const railDepth = depth > 2.75 ? hermite(clamp((depth - 2.75) / 0.25, 0, 1), 2.75, 3, 0.25, 0) : depth;
    const fold = Math.sin(Math.PI * Math.min(depth, 1));
    return {
      y: -railDepth * TUCKED_SPINE_STEP,
      scale: 1 - scaleDepth(depth <= 3 ? depth : 4 - Math.exp(3 - depth)) * 0.032,
      tilt: -4 * fold * smoothstep(0, 0.2, depth) * (1 - smoothstep(0.8, 1, depth)),
      opacity: 1 - smoothstep(3, 4, depth),
      fold: smoothstep(0.18, 0.79, depth),
    };
  }

  const gap = cardHeight + FOCAL_GAP;
  const tilt = distance < 1 ? hermite(distance, 0, 1, 0, 0.83)
    : distance < 2 ? hermite(distance - 1, 1, 1.65, 0.83, 0.58)
    : distance < 3 ? hermite(distance - 2, 1.65, 2.14, 0.58, 0.12)
    : 2.2 - 0.06 * Math.exp(-2 * (distance - 3));
  return {
    y: distance < 1 ? hermite(distance, 0, gap, TUCKED_SPINE_STEP, fanStep) : gap + (distance - 1) * fanStep,
    scale: 1,
    tilt,
    opacity: 1,
    fold: 0,
  };
}

export function recedingCardReveal(visibleEdge: number) {
  const body = smoothstep(TUCKED_SPINE_STEP + 2, TUCKED_SPINE_STEP + 30, visibleEdge);
  return { body, spine: 1 - body };
}

export function fanFooterReveal(visibleEdge: number, height: number, focal: boolean) {
  return focal && visibleEdge >= height - 26 ? 1 : smoothstep(height - 30, height - 10, visibleEdge);
}

export const createSpring = (value = 0) => ({ value, velocity: 0 });

// Exact solution of a critically damped spring for a constant target over dt.
export function advanceSpring(spring: ReturnType<typeof createSpring>, target: number, dt: number, omega: number, epsilon: number) {
  const offset = spring.value - target;
  if (offset === 0 && spring.velocity === 0) return false;
  const slope = spring.velocity + omega * offset;
  const step = Math.min(dt, 0.05);
  const decay = Math.exp(-omega * step);
  const next = (offset + slope * step) * decay;
  const velocity = (spring.velocity - omega * slope * step) * decay;
  if (offset * next <= 0 || (Math.abs(next) <= epsilon && Math.abs(velocity) <= epsilon * omega)) {
    spring.value = target;
    spring.velocity = 0;
    return false;
  }
  spring.value = target + next;
  spring.velocity = velocity;
  return true;
}
