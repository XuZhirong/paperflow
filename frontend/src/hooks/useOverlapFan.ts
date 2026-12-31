import { useLayoutEffect, useMemo, useRef, type RefObject } from "react";
import {
  advanceSpring, CARD_SHEEN_MEDIA, clamp, createSpring, FAN_MEDIA, FAN_SLOT_GAP, FAN_STEP,
  fanFooterReveal, fanPose, FOCAL_GAP, HOVER_INTENT_MS,
  recedingCardReveal, smoothstep, STICKY_TOP, TUCKED_SPINE_STEP,
} from "../lib/libraryFan";

const HOVER_LEAVE_MS = 120;
const HOVER_SCALE = 1.006;
const FIRST_CARD_PEEK = 2;
const VIEWPORT_OVERSCAN = 160;
const PREWARM_LOOKAHEAD = 6;
const SCROLL_IDLE_MS = 120;
const MIN_VISIBLE_TILT = 0.01;

const FAN_CARD = "[data-fan-card]";
const FAN_SPINE = "[data-fan-spine]";
type AnimatedProperty = "transform" | "opacity";

export interface FanFocus {
  subscribe: (listener: () => void) => () => void;
  getIndex: () => number;
}

interface OverlapFanOptions {
  canvasRef: RefObject<HTMLElement | null>;
  listRef: RefObject<HTMLElement | null>;
  paperOrder: string;
  viewKey: string;
  onFocalSettled?: (index: number) => void;
  onFocalScrollChange?: (scrolling: boolean) => void;
  active?: boolean;
  scrollToTopRequest?: number;
  paused?: boolean;
  releaseAtEnd?: boolean;
  fanStep?: number;
  variableCardHeight?: boolean;
}

function scrollBehavior(instant = false): ScrollBehavior {
  return instant || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
}

export function useOverlapFan({
  canvasRef, listRef, paperOrder, viewKey, onFocalSettled, onFocalScrollChange,
  active = true, scrollToTopRequest = 0, paused, releaseAtEnd,
  fanStep = FAN_STEP, variableCardHeight = false,
}: OverlapFanOptions) {
  const navigation = useRef<{ moveTo: (index: number, instant?: boolean) => void; clearHover: () => void } | null>(null);
  const focal = useRef(0);
  const focalListeners = useRef(new Set<() => void>());
  const fanFocus = useMemo<FanFocus>(() => ({
    subscribe(listener) {
      const listeners = focalListeners.current;
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    getIndex: () => focal.current,
  }), []);
  const requested = useRef<number | null>(null);
  const savedAnchor = useRef<{ id: string; offset: number } | null>(null);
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
    let focalSlot: HTMLElement | null = null;
    if (previousView.current !== viewKey) {
      previousView.current = viewKey;
      savedAnchor.current = null;
      if (canvas) canvas.scrollTop = 0;
    }
    if (!active || !canvas || !list?.isConnected || list.closest("[data-exiting], [inert]")) {
      report(0, null);
      onFocalSettled?.(0);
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
        byline: card.querySelector<HTMLElement>("[data-fan-byline]")!,
        orgMark: card.querySelector<HTMLElement>("[data-fan-org], [data-fan-byline] > .pf-library-org-mark"),
        provenance: card.querySelector<HTMLElement>("[data-fan-provenance]"),
        summary: card.querySelector<HTMLElement>("[data-fan-summary]"),
        colophon: card.querySelector<HTMLElement>("[data-fan-colophon]"),
        filament: card.querySelector<HTMLElement>("[data-fan-filament]"),
        sheen: card.querySelector<HTMLElement>("[data-card-sheen]"),
        height: 0, part: createSpring(), lift: createSpring(),
        hidden: false, tucked: false, parted: false, morphing: false, prewarmed: false,
      }];
    });
    const indices = new Map(slots.map(({ card }, index) => [card, index]));
    const lastIndex = slots.length - 1;
    const media = window.matchMedia?.(FAN_MEDIA);
    const sheenMedia = window.matchMedia?.(CARD_SHEEN_MEDIA);
    const flatTops: number[] = [];
    const styles = new Map<HTMLElement, Partial<Record<AnimatedProperty, string>>>();
    let enabled = false;
    let listTop = 0;
    let listBottom = 0;
    let slotHeight = 0;
    let viewportHeight = 0;
    let railCenter = 0;
    let stride = 1;
    let scrollTop = 0;
    let requestedTop = 0;
    let frame: number | null = null;
    let fanPending = false;
    let previousTime: number | null = null;
    let scheduledTime: number | null = null;
    let intentTimer: number | undefined;
    let leaveTimer: number | undefined;
    let intentOrigin: { x: number; y: number } | null = null;
    let hovered = -1;
    let pointer: { index: number; x: number; y: number } | null = null;
    let sheen: { card: HTMLElement; layer: HTMLElement; rect: DOMRect | null; x: number; y: number; dirty: boolean } | null = null;
    let settledFocal: number | undefined;
    let scrolling = false;
    let scrollIdleTimer: number | undefined;

    function report(index: number, slot: HTMLElement | null) {
      if (focalSlot !== slot) {
        focalSlot?.removeAttribute("data-focal");
        focalSlot = slot;
        focalSlot?.setAttribute("data-focal", "");
      }
      if (focal.current === index) return;
      focal.current = index;
      for (const listener of focalListeners.current) listener();
    }

    function stopWaitingForScroll() {
      if (!scrolling) return;
      window.clearTimeout(scrollIdleTimer);
      scrollIdleTimer = undefined;
      scrolling = false;
      list!.removeAttribute("data-fan-scrolling");
      onFocalScrollChange?.(false);
    }

    function settleFocal() {
      if (scrollIdleTimer !== undefined || fanPending) return;
      if (scrolling) {
        if (!enabled && requested.current !== null) {
          const index = flatFocal();
          report(index, slots[index]?.slot ?? null);
        }
        requested.current = null;
        stopWaitingForScroll();
      }
      if (onFocalSettled && settledFocal !== focal.current) {
        settledFocal = focal.current;
        onFocalSettled(settledFocal);
      }
    }

    function waitForScrollIdle() {
      if (!scrolling) {
        scrolling = true;
        list!.setAttribute("data-fan-scrolling", "");
        clearHover();
        onFocalScrollChange?.(true);
      }
      window.clearTimeout(scrollIdleTimer);
      scrollIdleTimer = window.setTimeout(() => {
        scrollIdleTimer = undefined;
        settleFocal();
      }, SCROLL_IDLE_MS);
    }

    function readFront() {
      return clamp((scrollTop + STICKY_TOP - listTop) / stride, 0, lastIndex);
    }

    function schedule() {
      if (frame === null) frame = requestAnimationFrame(tick);
    }

    function scheduleFan() {
      if (!enabled) return;
      fanPending = true;
      if (previousTime === null && scheduledTime === null) scheduledTime = performance.now();
      schedule();
    }

    function prewarmImages(entry: typeof slots[number]) {
      if (entry.prewarmed) return;
      entry.prewarmed = true;
      for (const img of entry.card.querySelectorAll<HTMLImageElement>("img")) {
        if (img.loading === "lazy") img.loading = "eager";
        if (typeof img.decode === "function") void img.decode().catch(() => undefined);
      }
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
      if (hidden) setMorphing(entry, false);
    }

    function setMorphing(entry: typeof slots[number], morphing: boolean) {
      if (entry.morphing === morphing) return;
      entry.morphing = morphing;
      entry.slot.toggleAttribute("data-fan-morph", morphing);
    }

    function writeStyle(target: HTMLElement | null, property: AnimatedProperty, value: string) {
      if (!target) return;
      let cached = styles.get(target);
      if ((cached?.[property] ?? "") === value) return;
      if (!cached) {
        cached = {};
        styles.set(target, cached);
      }
      cached[property] = value;
      if (value) target.style.setProperty(property, value);
      else target.style.removeProperty(property);
      if (property === "transform" && target === sheen?.card) sheen.rect = null;
    }

    function writeOpacity(target: HTMLElement | null, opacity: number, base = 1) {
      const rounded = Math.round(opacity * 1000) / 1000;
      writeStyle(target, "opacity", rounded === base ? "" : String(rounded));
    }

    function paintFooter(entry: typeof slots[number], visibleEdge: number, isFocal: boolean) {
      const opacity = fanFooterReveal(visibleEdge, entry.height, isFocal);
      writeOpacity(entry.colophon, opacity);
      writeOpacity(entry.filament, opacity);
    }

    function paintFan(dt: number) {
      // Native scroll already supplies the motion curve. Only hover uses springs.
      const front = readFront();
      let moving = false;
      const dock = Math.max(STICKY_TOP, listTop - scrollTop);
      const anchor = releaseAtEnd ? Math.min(dock, listBottom - scrollTop - slotHeight) : dock;
      const passing = Math.floor(front);
      // Slot height controls scroll distance. The rendered sheets determine the visible gaps.
      const passingHeight = slots[passing]!.height;
      const nextHeight = slots[passing + 1]?.height ?? passingHeight;
      const stackHeight = passingHeight + (nextHeight - passingHeight) * (front - passing);
      let focalIndex = passing;
      let focalExposure = 0;
      const frontEdges: { index: number; edge: number }[] = [];
      const partAfter = hovered > passing ? hovered : Infinity;
      const partOffset = Math.max(0, (slots[partAfter]?.height ?? stackHeight) * HOVER_SCALE + FOCAL_GAP - fanStep
        - FIRST_CARD_PEEK * (2 + smoothstep(1, 2, partAfter - front)));

      let nextVisualTop = Infinity;
      let lastVisibleIndex = passing;
      for (let index = lastIndex; index >= 0; index -= 1) {
        const entry = slots[index]!;
        const { slot, card, railLink, focusTarget, body, actions, byline, orgMark, provenance, summary, part, lift, height } = entry;
        const distance = index - front;
        const partTarget = index > partAfter ? partOffset : 0;
        // Beyond the folded spines and lower viewport, the pose cannot affect a visible card.
        const canCullBelow = distance > 1; // Keep the next card in the Tab order on short screens.
        const flatTop = anchor + stackHeight + FOCAL_GAP + (distance - 1) * fanStep;
        if (distance <= -4 || (canCullBelow && flatTop - 6 * HOVER_SCALE > viewportHeight + VIEWPORT_OVERSCAN)) {
          setHidden(entry, true);
          part.value = partTarget;
          part.velocity = lift.value = lift.velocity = 0;
          // The first culled sheet still defines the exposure of the visible sheet above it.
          if (canCullBelow) nextVisualTop = flatTop + partTarget;
          continue;
        }
        const pose = fanPose(distance, stackHeight, fanStep);
        const lifted = hovered === index && (index > passing || pose.fold >= 0.85);
        const parting = advanceSpring(part, partTarget, dt, 15, 0.08);
        const lifting = advanceSpring(lift, lifted ? 1 : 0, dt, 15, 0.001);

        const clearance = Math.max(0, anchor + pose.y - (STICKY_TOP - 3 * TUCKED_SPINE_STEP));
        const tuckedPeek = Math.min(10, clearance * (1 - Math.exp(-clearance / 10)));
        const openPeek = FIRST_CARD_PEEK + (6 - FIRST_CARD_PEEK) * smoothstep(1, 2, distance);
        const peek = openPeek + (tuckedPeek - openPeek) * pose.fold;
        // All slots occupy grid-area 1/1 and share the same CSS sticky frame (`anchor`),
        // so `dy` never counter-translates the compositor's scroll offset.
        const dy = pose.y + part.value - peek * lift.value;
        const visualTop = anchor + dy;
        const hidden = canCullBelow && visualTop > viewportHeight + VIEWPORT_OVERSCAN;
        setHidden(entry, hidden);
        moving ||= parting || lifting;
        if (hidden) {
          nextVisualTop = visualTop;
          continue;
        }
        if (index > lastVisibleIndex) lastVisibleIndex = index;
        setMorphing(entry, distance >= -1.15 && distance <= 1.25);

        const unfold = lift.value * (1 - pose.fold);
        const scale = pose.scale + (HOVER_SCALE - pose.scale) * unfold;
        const tilt = pose.tilt * (1 - unfold);
        const visibleEdge = clamp((nextVisualTop - visualTop) / scale, 0, height + FOCAL_GAP);
        if (index === passing || (index === passing + 1 && front > passing)) {
          const exposed = Math.min(nextVisualTop, visualTop + height * scale, viewportHeight) - Math.max(0, visualTop);
          if (exposed >= focalExposure) {
            focalIndex = index;
            focalExposure = exposed;
          }
          frontEdges.push({ index, edge: visibleEdge });
        } else {
          paintFooter(entry, visibleEdge, false);
        }
        nextVisualTop = visualTop;
        // Keep the folio legible until the next card physically covers it.
        const reveal = distance < 0 ? recedingCardReveal(visibleEdge - peek * lift.value / scale) : null;
        const spine = reveal?.spine ?? 0;
        const bodyOpacity = reveal?.body ?? 1;
        const tucked = spine >= 0.5;
        const bodyInert = bodyOpacity < 0.5;
        if (body.inert !== bodyInert) body.inert = actions.inert = bodyInert;
        const transform = `translate3d(0, ${dy.toFixed(2)}px, 0)${Math.abs(tilt) >= MIN_VISIBLE_TILT
          ? ` perspective(1450px) rotateX(${tilt.toFixed(2)}deg)` : ""}${scale === 1 ? "" : ` scale(${scale.toFixed(4)})`}`;
        writeStyle(card, "transform", transform);
        writeOpacity(card, pose.opacity);
        // Keep the byline centered on the exposed strip in the scaled card's coordinates.
        const spineCenter = Math.min(visibleEdge, TUCKED_SPINE_STEP / scale) / 2;
        const bylineShift = spine ? Math.round((spineCenter - railCenter) * spine * 4) / 4 : 0;
        writeStyle(byline, "transform", spine ? `translateY(${bylineShift.toFixed(2)}px)` : "");
        writeStyle(orgMark, "transform", spine ? `scale(${(1 - 0.18 * spine).toFixed(4)})` : "");
        writeOpacity(provenance, 1 - smoothstep(0, 0.5, spine));
        writeOpacity(railLink, smoothstep(0.5, 1, spine), 0);
        writeStyle(railLink, "transform", spine ? `translateY(${(3 * (1 - spine)).toFixed(2)}px)` : "");
        writeOpacity(body, bodyOpacity);
        writeOpacity(actions, bodyOpacity);
        const summaryEnd = Math.min(height, Math.max(fanStep + 24, height - 38));
        writeOpacity(summary, smoothstep(Math.min(fanStep + 12, summaryEnd - 12), summaryEnd, visibleEdge));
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
      const prewarmEnd = Math.min(lastIndex, lastVisibleIndex + PREWARM_LOOKAHEAD);
      for (let index = Math.max(0, passing); index <= prewarmEnd; index += 1) {
        prewarmImages(slots[index]!);
      }
      for (const { index, edge } of frontEdges) {
        paintFooter(slots[index]!, edge, index === focalIndex);
      }
      report(focalIndex, slots[focalIndex]?.slot ?? null);
      settleFocal();
      if (requested.current !== null && Math.abs(scrollTop - requestedTop) < 1) requested.current = null;
      return moving;
    }

    function tick(now: number) {
      frame = null;
      if (fanPending) {
        fanPending = false;
        const dt = previousTime === null
          ? (scheduledTime === null ? 1 / 60 : clamp((now - scheduledTime) / 1000, 1 / 240, 1 / 60))
          : Math.max(0, (now - previousTime) / 1000);
        previousTime = now;
        scheduledTime = null;
        if (paintFan(dt)) scheduleFan();
        else {
          previousTime = null;
          // Springs can move a card away from a stationary pointer without another pointermove.
          if (pointer && pointer.index === hovered && document.elementFromPoint &&
              document.elementFromPoint(pointer.x, pointer.y)?.closest(FAN_CARD) !== slots[hovered]?.card) {
            deferHoverClear();
          }
        }
      }
      paintSheen();
    }

    function cancelIntent() {
      window.clearTimeout(intentTimer);
      intentOrigin = null;
    }

    function cancelLeave() {
      window.clearTimeout(leaveTimer);
      leaveTimer = undefined;
    }

    function clearFanHover() {
      cancelIntent();
      cancelLeave();
      pointer = null;
      if (hovered === -1) return;
      hovered = -1;
      scheduleFan();
    }

    function deferHoverClear() {
      cancelIntent();
      pointer = null;
      if (hovered >= 0 && leaveTimer === undefined) leaveTimer = window.setTimeout(clearFanHover, HOVER_LEAVE_MS);
    }

    function clearSheen() {
      sheen?.layer.removeAttribute("data-sheen-active");
      sheen = null;
    }

    function clearHover() {
      clearFanHover();
      clearSheen();
    }

    function paintSheen() {
      if (!sheen || scrolling || !sheenMedia?.matches || (sheen.rect && !sheen.dirty)) return;
      sheen.dirty = false;
      const { x, y, layer, card } = sheen;
      if (card.inert) {
        clearSheen();
        return;
      }
      // Measure after the fan has applied any new transforms for this frame.
      const rect = sheen.rect ??= card.getBoundingClientRect();
      if (x < rect.left || x > rect.right || y < rect.top || y > rect.bottom) {
        layer.removeAttribute("data-sheen-active");
        return;
      }
      layer.style.setProperty("--pf-sheen-x", `${Math.round(x - rect.left - rect.width / 2)}px`);
      layer.style.setProperty("--pf-sheen-y", `${Math.round(y - rect.top - rect.height / 2)}px`);
      layer.setAttribute("data-sheen-active", "");
    }

    function trackSheen(index: number | undefined, { clientX, clientY }: PointerEvent) {
      if (scrolling || !sheenMedia?.matches) return;
      const entry = index === undefined ? undefined : slots[index];
      if (!entry?.sheen) {
        clearSheen();
        return;
      }
      if (sheen?.card === entry.card) {
        sheen.x = clientX;
        sheen.y = clientY;
        sheen.dirty = true;
      } else {
        clearSheen();
        sheen = { card: entry.card, layer: entry.sheen, rect: null, x: clientX, y: clientY, dirty: true };
      }
      schedule();
    }

    function onPointerOver(event: PointerEvent) {
      if (interactionPaused.current || event.pointerType !== "mouse" || event.buttons || !(event.target instanceof Element)) return;
      const card = event.target.closest<HTMLElement>(FAN_CARD);
      if (card === sheen?.card) return;
      trackSheen(card ? indices.get(card) : undefined, event);
    }

    function onPointerLeave() {
      clearSheen();
      deferHoverClear();
    }

    function onPointerMove(event: PointerEvent) {
      if (interactionPaused.current || event.pointerType !== "mouse" || event.buttons || !(event.target instanceof Element)) return;
      const card = event.target.closest<HTMLElement>(FAN_CARD);
      const index = card ? indices.get(card) : undefined;
      trackSheen(index, event);
      if (!enabled || scrolling) return;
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
        scheduleFan();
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
      const previousTop = scrollTop;
      scrollTop = canvas!.scrollTop;
      if (previousTop !== scrollTop) waitForScrollIdle();
      if (enabled) {
        scheduleFan();
      } else if (requested.current !== null) {
        if (Math.abs(scrollTop - requestedTop) < 1) requested.current = null;
      } else {
        const index = flatFocal();
        report(index, slots[index]?.slot ?? null);
        settleFocal();
      }
    }

    function onManualScroll() {
      requested.current = null;
      clearFanHover();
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
      requestedTop = top;
      requested.current = atTarget ? null : index;
      canvas!.scrollTo({ top, behavior: scrollBehavior(instant || atTarget) });
      if (enabled && instant) {
        stopWaitingForScroll();
        scrollTop = canvas!.scrollTop;
        paintFan(0);
      } else if (!enabled) {
        report(index, slots[index]?.slot ?? null);
        settleFocal();
      }
    }

    function onFocus(event: FocusEvent) {
      if (!enabled || !(event.target instanceof HTMLElement) || !event.target.matches(":focus-visible") ||
          event.target.matches(FAN_SPINE)) return;
      const card = event.target.closest<HTMLElement>(FAN_CARD);
      const index = card ? indices.get(card) : undefined;
      if (index !== undefined && event.relatedTarget !== slots[index]!.railLink && Math.abs(index - readFront()) > 0.002) {
        moveTo(index, true);
      }
    }

    function measure() {
      const listRect = list!.getBoundingClientRect();
      listTop = canvas!.scrollTop + listRect.top - canvas!.getBoundingClientRect().top;
      if (enabled) {
        const slot = slots[0]!.slot;
        const cardStyle = getComputedStyle(slots[0]!.card);
        const railStyle = getComputedStyle(slots[0]!.byline.parentElement!);
        railCenter = (Number.parseFloat(cardStyle.borderTopWidth) || 0) +
          (Number.parseFloat(cardStyle.paddingTop) || 0) + (Number.parseFloat(railStyle.minHeight) || 0) / 2;
        slotHeight = slot.offsetHeight;
        const slotGap = Number.parseFloat(getComputedStyle(slot).marginBlockEnd) || FAN_SLOT_GAP;
        stride = Math.max(1, slotHeight + slotGap);
        for (const entry of slots) {
          entry.height = variableCardHeight ? entry.card.offsetHeight || slotHeight : slotHeight;
        }
        viewportHeight = canvas!.clientHeight;
        const viewportSize = `${viewportHeight}px`;
        if (canvas!.style.getPropertyValue("--pf-fan-viewport-height") !== viewportSize) {
          canvas!.style.setProperty("--pf-fan-viewport-height", viewportSize);
        }
        const runwaySize = `${lastIndex * stride + slotHeight}px`;
        if (list!.style.getPropertyValue("--pf-fan-runway") !== runwaySize) {
          list!.style.setProperty("--pf-fan-runway", runwaySize);
        }
        const lastOverflow = variableCardHeight ? Math.max(0, slots[lastIndex]!.height - slotHeight) : 0;
        const overflowSize = lastOverflow > 0 ? `${lastOverflow}px` : "";
        if (canvas!.style.getPropertyValue("--pf-fan-last-overflow") !== overflowSize) {
          if (overflowSize) canvas!.style.setProperty("--pf-fan-last-overflow", overflowSize);
          else canvas!.style.removeProperty("--pf-fan-last-overflow");
        }
        listBottom = listTop + list!.offsetHeight;
      } else {
        for (let index = 0; index < slots.length; index += 1) flatTops[index] = slots[index]!.slot.offsetTop;
      }
    }

    function resetFan() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      fanPending = false;
      previousTime = null;
      scheduledTime = null;
      stopWaitingForScroll();
      settledFocal = undefined;
      cancelIntent();
      cancelLeave();
      clearSheen();
      pointer = null;
      hovered = -1;
      requested.current = null;
      list!.removeAttribute("data-fan");
      list!.style.removeProperty("--pf-fan-runway");
      canvas!.style.removeProperty("--pf-fan-viewport-height");
      canvas!.style.removeProperty("--pf-fan-last-overflow");
      focalSlot?.removeAttribute("data-focal");
      focalSlot = null;
      for (const [element, properties] of styles) {
        if (properties.transform) element.style.removeProperty("transform");
        if (properties.opacity) element.style.removeProperty("opacity");
      }
      styles.clear();
      for (const entry of slots) {
        const { slot, railLink, focusTarget, body, actions, part, lift } = entry;
        setHidden(entry, false);
        setMorphing(entry, false);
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
      scrollTop = canvas!.scrollTop;
      if (enabled) {
        if (paintFan(0)) scheduleFan();
      } else {
        const index = flatFocal();
        report(index, slots[index]?.slot ?? null);
        settleFocal();
      }
    }

    function onResize(entries?: ResizeObserverEntry[]) {
      if (enabled && entries?.length && variableCardHeight) {
        let changed = false;
        for (const entry of entries) {
          const target = entry.target;
          if (target === canvas || target === list || target === canvas!.firstElementChild) {
            changed = true;
            break;
          }
          const idx = target instanceof HTMLElement ? indices.get(target) : undefined;
          const rawBlock = entry.borderBoxSize?.[0]?.blockSize;
          const nextH = rawBlock !== undefined ? Math.round(rawBlock) : (target as HTMLElement).offsetHeight;
          if (idx !== undefined && nextH && Math.abs(slots[idx]!.height - nextH) > 0.5) {
            changed = true;
            break;
          }
        }
        if (!changed) return;
      }
      measure();
      onScroll();
      if (sheen) {
        sheen.rect = null;
        schedule();
      }
    }

    setup();
    navigation.current = { moveTo, clearHover };
    canvas.addEventListener("scroll", onScroll, { passive: true });
    canvas.addEventListener("wheel", onManualScroll, { passive: true });
    canvas.addEventListener("touchstart", onManualScroll, { passive: true });
    canvas.addEventListener("pointerdown", onPointerDown, { passive: true });
    list.addEventListener("pointerover", onPointerOver, { passive: true });
    list.addEventListener("pointermove", onPointerMove, { passive: true });
    list.addEventListener("pointerleave", onPointerLeave);
    list.addEventListener("focusin", onFocus);
    media?.addEventListener("change", setup);
    sheenMedia?.addEventListener("change", clearSheen);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(onResize);
    observer?.observe(canvas);
    observer?.observe(list);
    if (observer && variableCardHeight) {
      for (const { card } of slots) observer.observe(card);
    }
    // Filter and metadata rows above the list can change its offset without resizing the list.
    if (canvas.firstElementChild) observer?.observe(canvas.firstElementChild);
    return () => {
      const index = focal.current;
      const id = slots[index]?.card.dataset.fanCard;
      savedAnchor.current = id && canvas.scrollTop > Math.max(0, listTop - STICKY_TOP)
        ? { id, offset: canvas.scrollTop - cardScrollTop(index) }
        : null;
      resetFan();
      observer?.disconnect();
      media?.removeEventListener("change", setup);
      sheenMedia?.removeEventListener("change", clearSheen);
      canvas.removeEventListener("scroll", onScroll);
      canvas.removeEventListener("wheel", onManualScroll);
      canvas.removeEventListener("touchstart", onManualScroll);
      canvas.removeEventListener("pointerdown", onPointerDown);
      list.removeEventListener("pointerover", onPointerOver);
      list.removeEventListener("pointermove", onPointerMove);
      list.removeEventListener("pointerleave", onPointerLeave);
      list.removeEventListener("focusin", onFocus);
      navigation.current = null;
    };
  }, [active, canvasRef, fanStep, listRef, onFocalScrollChange, onFocalSettled, paperOrder, releaseAtEnd, variableCardHeight, viewKey]);

  useLayoutEffect(() => {
    if (previousTopRequest.current === scrollToTopRequest) return;
    previousTopRequest.current = scrollToTopRequest;
    const canvas = canvasRef.current;
    if (!canvas?.scrollTop) return;
    if (navigation.current) navigation.current.moveTo(0);
    else canvas.scrollTo({ top: 0, behavior: scrollBehavior() });
  }, [canvasRef, scrollToTopRequest]);

  return { navigation, focal, requested, fanFocus };
}
