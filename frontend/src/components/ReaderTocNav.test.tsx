// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TocItem } from "../types/api";
import { ReaderTocNav, useReaderTocLayout } from "./ReaderTocNav";

const items: TocItem[] = [
  { section_id: "intro", title_en: "1 Introduction", title_zh: "引言", level: 1, first_block_id: "intro-block", translated_count: 1, total_count: 1 },
  { section_id: "method", title_en: "2.1 Method", title_zh: "方法", level: 2, first_block_id: "method-block", translated_count: 1, total_count: 1 },
  { section_id: "appendix", title_en: "Appendix", title_zh: null, level: 1, first_block_id: null, translated_count: 0, total_count: 0 },
];

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("ReaderTocNav", () => {
  it("highlights the active section, scrolls the directory itself and jumps without closing the dock", () => {
    const onJump = vi.fn();
    const onClose = vi.fn();
    const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      return this.matches("nav") ? new DOMRect(0, 64, 216, 200)
        : this.matches(".level-2") ? new DOMRect(0, 290, 216, 28)
        : new DOMRect(0, 70, 216, 28);
    });
    const render = (activeSectionId: string) => act(() => root.render(
      <ReaderTocNav items={items} activeSectionId={activeSectionId} docked open onJumpToBlock={onJump} onClose={onClose} />,
    ));

    render("intro");
    expect(host.querySelector('[aria-current="location"]')?.textContent).toBe("1引言");

    render("method");
    const current = host.querySelector<HTMLButtonElement>('[aria-current="location"]')!;
    expect(current.textContent).toBe("2.1方法");
    expect(host.querySelector("nav")?.scrollTop).toBe(60);
    expect(host.querySelector<HTMLButtonElement>('button[title="Appendix"]')?.disabled).toBe(true);
    act(() => current.click());
    expect(onJump).toHaveBeenCalledWith("method-block");
    expect(onClose).not.toHaveBeenCalled();
    expect(rect).toHaveBeenCalled();
  });

  it("uses the observed center pane width to switch between a dock and an initially closed drawer", () => {
    let resized: ResizeObserverCallback | undefined;
    const observe = vi.fn();
    const disconnect = vi.fn();
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: ResizeObserverCallback) { resized = callback; }
      observe = observe;
      disconnect = disconnect;
    });
    const onJump = vi.fn();
    function Harness() {
      const [center, setCenter] = useState<HTMLElement | null>(null);
      const { tocDocked, tocOpen, setTocOpen } = useReaderTocLayout(center);
      return (
        <main ref={setCenter} className="pf-center-pane">
          <button type="button" id="toc-toggle" onClick={() => setTocOpen(!tocOpen)}>切换目录</button>
          <ReaderTocNav items={items} activeSectionId="method" docked={tocDocked} open={tocOpen}
            onJumpToBlock={onJump} onClose={() => setTocOpen(false)} />
          <div className="pf-reader-scroll" />
        </main>
      );
    }

    act(() => root.render(<Harness />));
    const center = host.querySelector("main")!;
    const resizeTo = (width: number) => act(() => resized?.(
      [{
        target: center, contentRect: new DOMRect(0, 0, width, 800),
        borderBoxSize: [], contentBoxSize: [], devicePixelContentBoxSize: [],
      }],
      {} as ResizeObserver,
    ));
    const slot = () => host.querySelector(".pf-toc-slot")!;
    const toggle = () => act(() => host.querySelector<HTMLButtonElement>("#toc-toggle")!.click());

    expect(observe).toHaveBeenCalledWith(center);
    expect(slot().matches(".is-drawer[inert]")).toBe(true);
    resizeTo(1180);
    expect(slot().matches(".is-docked.is-open")).toBe(true);
    expect(slot().nextElementSibling?.className).toBe("pf-reader-scroll");
    toggle();
    expect(slot().matches(".is-docked[inert]")).toBe(true);

    resizeTo(1179);
    expect(slot().matches(".is-docked[inert]")).toBe(true);
    resizeTo(1159);
    expect(slot().matches(".is-drawer[inert]")).toBe(true);
    toggle();
    expect(slot().matches(".is-drawer.is-open")).toBe(true);
    expect(host.querySelector(".pf-toc-scrim:not([inert])")).not.toBeNull();
    expect(document.activeElement?.getAttribute("aria-current")).toBe("location");
    act(() => (document.activeElement as HTMLButtonElement).click());
    expect(onJump).toHaveBeenCalledWith("method-block");
    expect(slot().matches(".is-drawer[inert]")).toBe(true);
    expect(host.querySelector(".pf-toc-scrim:not([inert])")).toBeNull();

    resizeTo(1280);
    expect(slot().matches(".is-docked.is-open")).toBe(true);
  });
});
