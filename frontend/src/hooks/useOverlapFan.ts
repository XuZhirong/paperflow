import { useLayoutEffect, useRef, type RefObject } from "react";
import {
  advanceSpring, clamp, createSpring, FAN_MEDIA, FAN_STEP, fanFooterReveal, fanPose, FOCAL_GAP, HOVER_INTENT_MS,
  recedingCardReveal, smoothstep, STICKY_TOP, TUCKED_SPINE_STEP,
} from "../lib/libraryFan";

const HOVER_LEAVE_MS = 120;
const HOVER_SCALE = 1.006;
const FIRST_CARD_PEEK = 2;
const VIEWPORT_OVERSCAN = 160;

const FAN_CARD = "[data-fan-card]";
const FAN_SPINE = "[data-fan-spine]";
const CARD_STYLES = [
  "transform", "opacity", "--pf-fan-tucked", "--pf-fan-spine-center", "--pf-fan-body-reveal",
  "--pf-fan-thesis-reveal", "--pf-fan-footer-reveal", "--pf-fan-visible-edge",
] as const;
type CardStyle = typeof CARD_STYLES[number];

interface OverlapFanOptions {
  canvasRef: RefObject<HTMLElement | null>;
  listRef: RefObject<HTMLElement | null>;
  paperOrder: string;
  viewKey: string;
  onFocalChange: (index: number) => void;
  active?: boolean;
  scrollToTopRequest?: number;
  paused?: boolean;
  releaseAtEnd?: boolean;
  fanStep?: number;
}

function scrollBehavior(instant = false): ScrollBehavior {
  return instant || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
}

export function useOverlapFan({
  canvasRef, listRef, paperOrder, viewKey, onFocalChange, active = true, scrollToTopRequest = 0, paused, releaseAtEnd,
  fanStep = FAN_STEP,
}: OverlapFanOptions) {
  const navigation = useRef<{ moveTo: (index: number, instant?: boolean) => void; clearHover: () => void } | null>(null);
  const focal = useRef(0);
  const requested = useRef<number | null>(null);
  const savedAnchor = useRef<{
    id: string;
    offset: number;
    spring: ReturnType<typeof createSpring> | null;
  } | null>(null);
  const previousView = useRef<string | null>(null);
  const previousTopRequest = useRef(scrollToTopRequest);
  const interactionPaused = useRef(paused);

  useLayoutEffect(() => {
    interactionPaused.current = paused;
    if (paused) navigation.current?.clearHover();
  }, [paused]);

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const list = listRef.current;
    if (previousView.current !== viewKey) {
      previousView.current = viewKey;
      savedAnchor.current = null;
      if (canvas) canvas.scrollTop = 0;
    }
    if (!active || !canvas || !list?.isConnected || list.closest("[data-exiting], [inert]")) {
      focal.current = 0;
      onFocalChange(0);
      return;
    }

    const slots = Array.from(list.children).flatMap((slot) => {
      const card = slot.querySelector<HTMLElement>(FAN_CARD);
      if (!(slot instanceof HTMLElement) || !card) return [];
      return [{
        slot, card,
        railLink: card.querySelector<HTMLButtonElement>(FAN_SPINE)!,
        focusTarget: card.querySelector<HTMLElement>("[data-fan-focus]")!,
        body: card.querySelector<HTMLElement>("[data-fan-body]")!,
        actions: card.querySelector<HTMLElement>("[data-fan-actions]")!,
        plate: card.querySelector<HTMLElement>(".pf-library-plate"),
        part: createSpring(), lift: createSpring(), hidden: false, tucked: false, parted: false,
        styles: {} as Partial<Record<CardStyle, string>>,
      }];
    });
    const indices = new Map(slots.map(({ card }, index) => [card, index]));
    const lastIndex = slots.length - 1;
    const media = window.matchMedia?.(FAN_MEDIA);
    const front = createSpring();
    const flatTops: number[] = [];
    let enabled = false;
    let listTop = 0;
    let listBottom = 0;
    let height = 0;
    let viewportHeight = 0;
    let stride = 1;
    let scrollTop = 0;
    let rawFront = 0;
    let frame: number | null = null;
    let previousTime: number | null = null;
    let intentTimer: number | undefined;
    let leaveTimer: number | undefined;
    let intentOrigin: { x: number; y: number } | null = null;
    let hovered = -1;
    let pointer: { index: number; x: number; y: number } | null = null;

    function report(index: number) {
      focal.current = index;
      onFocalChange(index);
    }

    function readFront() {
      scrollTop = canvas!.scrollTop;
      return clamp((scrollTop + STICKY_TOP - listTop) / stride, 0, lastIndex);
    }

    function schedule() {
      if (enabled && frame === null) frame = requestAnimationFrame(tick);
    }

    function hideRailLink(railLink: HTMLButtonElement, focusTarget: HTMLElement) {
      if (document.activeElement === railLink) {
        focusTarget.focus({ preventScroll: true });
      }
      railLink.inert = true;
      railLink.setAttribute("aria-hidden", "true");
    }

    function setHidden(entry: typeof slots[number], hidden: boolean) {
      if (entry.hidden === hidden) return;
      entry.hidden = hidden;
      entry.slot.toggleAttribute("data-fan-hidden", hidden);
      entry.card.inert = hidden;
    }

    function writeStyle(entry: typeof slots[number], property: CardStyle, value: string) {
      if (entry.styles[property] === value) return;
      entry.styles[property] = value;
      const target = property === "--pf-fan-visible-edge" ? entry.plate : entry.card;
      target?.style.setProperty(property, value);
    }

    function paintFan(dt: number) {
      let moving = advanceSpring(front, rawFront, dt, 9.2, 0.5 / stride);
      const dock = Math.max(STICKY_TOP, listTop - scrollTop);
      const anchor = releaseAtEnd ? Math.min(dock, listBottom - scrollTop - height) : dock;
      const passing = Math.floor(front.value);
      let focalIndex = passing;
      let focalExposure = 0;
      const frontEdges: { index: number; edge: number }[] = [];
      const partAfter = hovered > passing ? hovered : Infinity;
      const partOffset = Math.max(0, height * HOVER_SCALE + FOCAL_GAP - fanStep
        - FIRST_CARD_PEEK * (2 + smoothstep(1, 2, partAfter - front.value)));

      let nextVisualTop = Infinity;
      for (let index = lastIndex; index >= 0; index -= 1) {
        const entry = slots[index]!;
        const { slot, railLink, focusTarget, body, actions, part, lift } = entry;
        const distance = index - front.value;
        const partTarget = index > partAfter ? partOffset : 0;
        // Beyond the folded spines and lower viewport, the pose cannot affect a visible card.
        const canCullBelow = distance > 1; // Keep the next card in the Tab order on short screens.
        const flatTop = anchor + height + FOCAL_GAP + (distance - 1) * fanStep;
        if (distance <= -4 || (canCullBelow && flatTop - 6 * HOVER_SCALE > viewportHeight + VIEWPORT_OVERSCAN)) {
          setHidden(entry, true);
          part.value = partTarget;
          part.velocity = lift.value = lift.velocity = 0;
          // The first culled sheet still defines the exposure of the visible sheet above it.
          if (canCullBelow) nextVisualTop = flatTop + partTarget;
          continue;
        }
        const pose = fanPose(distance, height, fanStep);
        const lifted = hovered === index && (index > passing || pose.fold >= 0.85);
        const parting = advanceSpring(part, partTarget, dt, 15, 0.08);
        const lifting = advanceSpring(lift, lifted ? 1 : 0, dt, 15, 0.001);

        const clearance = Math.max(0, anchor + pose.y - (STICKY_TOP - 3 * TUCKED_SPINE_STEP));
        const tuckedPeek = Math.min(10, clearance * (1 - Math.exp(-clearance / 10)));
        const openPeek = FIRST_CARD_PEEK + (6 - FIRST_CARD_PEEK) * smoothstep(1, 2, distance);
        const peek = openPeek + (tuckedPeek - openPeek) * pose.fold;
        const visualTop = anchor + pose.y + part.value - peek * lift.value;
        const hidden = canCullBelow && visualTop > viewportHeight + VIEWPORT_OVERSCAN;
        setHidden(entry, hidden);
        moving ||= parting || lifting;
        if (hidden) {
          nextVisualTop = visualTop;
          continue;
        }

        // Correct the transform for the position at which CSS sticky releases each slot.
        const limit = listBottom - scrollTop - (index === lastIndex ? height : stride);
        const stickyLayoutTop = Math.min(limit, Math.max(STICKY_TOP, listTop + index * stride - scrollTop));
        const dy = visualTop - stickyLayoutTop;
        const unfold = lift.value * (1 - pose.fold);
        const scale = pose.scale + (HOVER_SCALE - pose.scale) * unfold;
        const tilt = pose.tilt * (1 - unfold);
        const visibleEdge = clamp((nextVisualTop - visualTop) / scale, 0, height + FOCAL_GAP);
        if (index === passing || (index === passing + 1 && front.value > passing)) {
          const exposed = Math.min(nextVisualTop, visualTop + height * scale, viewportHeight) - Math.max(0, visualTop);
          if (exposed >= focalExposure) {
            focalIndex = index;
            focalExposure = exposed;
          }
          frontEdges.push({ index, edge: visibleEdge });
        } else {
          writeStyle(entry, "--pf-fan-footer-reveal", fanFooterReveal(visibleEdge, height, false).toFixed(3));
        }
        nextVisualTop = visualTop;
        // Keep the folio legible until the next card physically covers it.
        const reveal = distance < 0 ? recedingCardReveal(visibleEdge - peek * lift.value / scale) : null;
        const tucked = (reveal?.spine ?? 0) >= 0.5;
        const bodyInert = (reveal?.body ?? 1) < 0.5;
        if (body.inert !== bodyInert) body.inert = actions.inert = bodyInert;
        const transform = `translate3d(0, ${dy.toFixed(2)}px, 0)${Math.abs(tilt) >= 0.005
          ? ` perspective(1450px) rotateX(${tilt.toFixed(2)}deg)` : ""}${scale === 1 ? "" : ` scale(${scale.toFixed(4)})`}`;
        writeStyle(entry, "transform", transform);
        writeStyle(entry, "opacity", pose.opacity.toFixed(3));
        writeStyle(entry, "--pf-fan-tucked", (reveal?.spine ?? 0).toFixed(3));
        writeStyle(entry, "--pf-fan-body-reveal", (reveal?.body ?? 1).toFixed(3));
        if (entry.plate) {
          // Clip the figure at the same edge so its text cannot show through the sheet above it.
          writeStyle(entry, "--pf-fan-visible-edge", `${Math.min(height, Math.round(visibleEdge))}px`);
        }
        if (reveal && reveal.spine > 0) {
          // Convert the exposed strip's midpoint back into the scaled card's coordinates.
          writeStyle(entry, "--pf-fan-spine-center", `${(Math.min(visibleEdge, TUCKED_SPINE_STEP / scale) / 2).toFixed(2)}px`);
        }
        writeStyle(entry, "--pf-fan-thesis-reveal", smoothstep(fanStep + 12, height - 38, visibleEdge).toFixed(3));
        if (entry.tucked !== tucked) {
          entry.tucked = tucked;
          slot.toggleAttribute("data-tucked", tucked);
          if (tucked) {
            railLink.inert = false;
            railLink.removeAttribute("aria-hidden");
          } else hideRailLink(railLink, focusTarget);
        }
        const parted = lifted && !tucked;
        if (entry.parted !== parted) {
          entry.parted = parted;
          slot.toggleAttribute("data-parted", parted);
        }
      }
      for (const { index, edge } of frontEdges) {
        writeStyle(slots[index]!, "--pf-fan-footer-reveal", fanFooterReveal(edge, height, index === focalIndex).toFixed(3));
      }
      if (focalIndex !== focal.current) report(focalIndex);
      if (!moving && requested.current === focalIndex) requested.current = null;
      return moving;
    }

    function tick(now: number) {
      frame = null;
      const dt = previousTime === null ? 1 / 60 : Math.max(0, (now - previousTime) / 1000);
      previousTime = now;
      if (paintFan(dt)) schedule();
      else {
        previousTime = null;
        // Springs can move a card away from a stationary pointer without another pointermove.
        if (pointer && pointer.index === hovered && document.elementFromPoint &&
            document.elementFromPoint(pointer.x, pointer.y)?.closest(FAN_CARD) !== slots[hovered]?.card) {
          deferHoverClear();
        }
      }
    }

    function cancelIntent() {
      window.clearTimeout(intentTimer);
      intentOrigin = null;
    }

    function cancelLeave() {
      window.clearTimeout(leaveTimer);
      leaveTimer = undefined;
    }

    function clearHover() {
      cancelIntent();
      cancelLeave();
      pointer = null;
      if (hovered === -1) return;
      hovered = -1;
      schedule();
    }

    function deferHoverClear() {
      cancelIntent();
      pointer = null;
      if (hovered >= 0 && leaveTimer === undefined) leaveTimer = window.setTimeout(clearHover, HOVER_LEAVE_MS);
    }

    function onPointerMove(event: PointerEvent) {
      if (!enabled || interactionPaused.current || event.pointerType !== "mouse" || event.buttons || !(event.target instanceof Element)) return;
      const card = event.target.closest<HTMLElement>(FAN_CARD);
      const index = card ? indices.get(card) : undefined;
      if (index === undefined) {
        deferHoverClear();
        return;
      }
      cancelLeave();
      const previous = pointer?.index;
      pointer = { index, x: event.clientX, y: event.clientY };
      if (index === hovered) {
        cancelIntent();
        return;
      }
      if (index === previous && intentOrigin && Math.hypot(pointer.x - intentOrigin.x, pointer.y - intentOrigin.y) < 8) return;
      cancelIntent();
      intentOrigin = pointer;
      intentTimer = window.setTimeout(() => {
        intentOrigin = null;
        hovered = index;
        schedule();
      }, HOVER_INTENT_MS);
    }

    function flatFocal() {
      if (canvas!.scrollTop > 0 && canvas!.scrollHeight - canvas!.clientHeight - canvas!.scrollTop < 1) return Math.max(0, lastIndex);
      const threshold = canvas!.scrollTop + STICKY_TOP - listTop;
      let index = 0;
      while (index < lastIndex && flatTops[index + 1]! > flatTops[index]! && flatTops[index + 1]! <= threshold) index += 1;
      return index;
    }

    function onScroll() {
      if (!slots.length) return;
      if (enabled) {
        rawFront = readFront();
        schedule();
      } else if (requested.current !== null) {
        const maxScroll = Math.max(0, canvas!.scrollHeight - canvas!.clientHeight);
        if (Math.abs(canvas!.scrollTop - Math.min(maxScroll, scrollTarget(requested.current))) < 1) requested.current = null;
      } else {
        const index = flatFocal();
        if (index !== focal.current) report(index);
      }
    }

    function onManualScroll() {
      requested.current = null;
      clearHover();
    }

    function onPointerDown(event: PointerEvent) {
      if (event.target === canvas) onManualScroll();
    }

    function cardScrollTop(index: number) {
      return Math.max(0, listTop + (enabled ? index * stride : flatTops[index]!) - STICKY_TOP);
    }

    function scrollTarget(index: number) {
      return index === 0 ? 0 : cardScrollTop(index);
    }

    function moveTo(index: number, instant = false) {
      if (index !== 0 && !slots[index]) return;
      clearHover();
      const maxScroll = Math.max(0, canvas!.scrollHeight - canvas!.clientHeight);
      const top = Math.min(maxScroll, scrollTarget(index));
      const atTarget = Math.abs(top - canvas!.scrollTop) < 1;
      requested.current = atTarget ? null : index;
      canvas!.scrollTo({ top, behavior: scrollBehavior(instant || atTarget) });
      if (enabled && instant) {
        front.value = rawFront = readFront();
        front.velocity = 0;
        paintFan(0);
      } else if (!enabled) {
        report(index);
      }
    }

    function onFocus(event: FocusEvent) {
      if (!enabled || !(event.target instanceof HTMLElement) || !event.target.matches(":focus-visible") ||
          event.target.matches(FAN_SPINE)) return;
      const card = event.target.closest<HTMLElement>(FAN_CARD);
      const index = card ? indices.get(card) : undefined;
      if (index !== undefined && event.relatedTarget !== slots[index]!.railLink && Math.abs(index - front.value) > 0.002) {
        moveTo(index, true);
      }
    }

    function measure() {
      const listRect = list!.getBoundingClientRect();
      listTop = canvas!.scrollTop + listRect.top - canvas!.getBoundingClientRect().top;
      if (enabled) {
        const slot = slots[0]!.slot;
        height = slot.offsetHeight;
        stride = Math.max(1, height + (Number.parseFloat(getComputedStyle(slot).marginBlockEnd) || 0));
        viewportHeight = canvas!.clientHeight;
        const viewportSize = `${viewportHeight}px`;
        if (canvas!.style.getPropertyValue("--pf-fan-viewport-height") !== viewportSize) {
          canvas!.style.setProperty("--pf-fan-viewport-height", viewportSize);
        }
        listBottom = listTop + list!.offsetHeight;
        rawFront = readFront();
      } else {
        for (let index = 0; index < slots.length; index += 1) flatTops[index] = slots[index]!.slot.offsetTop;
      }
    }

    function resetFan() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      previousTime = null;
      cancelIntent();
      cancelLeave();
      pointer = null;
      hovered = -1;
      requested.current = null;
      list!.removeAttribute("data-fan");
      canvas!.style.removeProperty("--pf-fan-viewport-height");
      for (const entry of slots) {
        const { card, slot, railLink, focusTarget, body, actions, plate, part, lift } = entry;
        setHidden(entry, false);
        for (const property of CARD_STYLES) {
          if (entry.styles[property] === undefined) continue;
          const target = property === "--pf-fan-visible-edge" ? plate : card;
          target?.style.removeProperty(property);
        }
        entry.styles = {};
        if (body.inert) body.inert = actions.inert = false;
        if (entry.tucked) {
          entry.tucked = false;
          slot.removeAttribute("data-tucked");
        }
        if (!railLink.inert) hideRailLink(railLink, focusTarget);
        if (entry.parted) {
          entry.parted = false;
          slot.removeAttribute("data-parted");
        }
        part.value = part.velocity = lift.value = lift.velocity = 0;
      }
    }

    function setup() {
      resetFan();
      enabled = Boolean(media?.matches && lastIndex > 0);
      list!.toggleAttribute("data-fan", enabled);
      measure();
      const anchor = savedAnchor.current;
      savedAnchor.current = null;
      const restored = anchor ? slots.findIndex(({ card }) => card.dataset.fanCard === anchor.id) : -1;
      if (anchor && restored >= 0) canvas!.scrollTop = cardScrollTop(restored) + anchor.offset;
      if (enabled) {
        rawFront = readFront();
        const spring = restored >= 0 ? anchor?.spring : null;
        front.value = spring ? clamp(restored + spring.value, 0, lastIndex) : rawFront;
        front.velocity = spring?.velocity ?? 0;
        if (paintFan(0)) schedule();
      } else report(flatFocal());
    }

    function onResize() {
      measure();
      onScroll();
    }

    setup();
    navigation.current = { moveTo, clearHover };
    canvas.addEventListener("scroll", onScroll, { passive: true });
    canvas.addEventListener("wheel", onManualScroll, { passive: true });
    canvas.addEventListener("touchstart", onManualScroll, { passive: true });
    canvas.addEventListener("pointermove", onPointerMove, { passive: true });
    canvas.addEventListener("pointerdown", onPointerDown, { passive: true });
    canvas.addEventListener("pointerleave", deferHoverClear);
    list.addEventListener("focusin", onFocus);
    media?.addEventListener("change", setup);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(onResize);
    observer?.observe(canvas);
    observer?.observe(list);
    // Filter and metadata rows above the list can change its offset without resizing the list.
    if (canvas.firstElementChild) observer?.observe(canvas.firstElementChild);
    return () => {
      const index = focal.current;
      const id = slots[index]?.card.dataset.fanCard;
      savedAnchor.current = id && canvas.scrollTop > Math.max(0, listTop - STICKY_TOP)
        ? {
          id,
          offset: canvas.scrollTop - cardScrollTop(index),
          spring: enabled ? { value: front.value - index, velocity: front.velocity } : null,
        }
        : null;
      resetFan();
      observer?.disconnect();
      media?.removeEventListener("change", setup);
      canvas.removeEventListener("scroll", onScroll);
      canvas.removeEventListener("wheel", onManualScroll);
      canvas.removeEventListener("touchstart", onManualScroll);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointerleave", deferHoverClear);
      list.removeEventListener("focusin", onFocus);
      navigation.current = null;
    };
  }, [active, canvasRef, fanStep, listRef, onFocalChange, paperOrder, releaseAtEnd, viewKey]);

  useLayoutEffect(() => {
    if (previousTopRequest.current === scrollToTopRequest) return;
    previousTopRequest.current = scrollToTopRequest;
    const canvas = canvasRef.current;
    if (!canvas?.scrollTop) return;
    if (navigation.current) navigation.current.moveTo(0);
    else canvas.scrollTo({ top: 0, behavior: scrollBehavior() });
  }, [canvasRef, scrollToTopRequest]);

  return { navigation, focal, requested };
}
