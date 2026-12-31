// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import { CommandPalette } from "./CommandPalette";

describe("CommandPalette community hit check", () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("CSS", { supports: () => true });
    Object.defineProperties(HTMLDialogElement.prototype, {
      showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
      close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
    });
    host = document.body.appendChild(document.createElement("div"));
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("offers instant community import when a pasted arXiv URL hits the community catalog", async () => {
    const url = "https://arxiv.org/abs/2601.12345";
    const check = vi.spyOn(api, "checkCommunity").mockResolvedValue({
      items: [{ input: url, status: "community_hit", slug: "arxiv_2601.12345", arxiv_version: "v2", contributor: "alice" }],
    });
    const importResult = { status: "imported", paper_id: "p_comm" } as const;
    const importCommunity = vi.spyOn(api, "importCommunity").mockResolvedValue(importResult);
    const ingestPapers = vi.spyOn(api, "ingestPapers");
    const onCommunityImported = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    await act(async () => root.render(
      <LazyMotion features={domAnimation}>
        <CommandPalette
          open
          checkCommunityEnabled
          onCommunityImported={onCommunityImported}
          papers={[]}
          currentPaperId={null}
          readerLocked={false}
          canToggleToc={false}
          canUseFocus={false}
          focusActive={false}
          resolvedTheme="light"
          onClose={onClose}
          onSelectPaper={vi.fn()}
          onViewModeChange={vi.fn()}
          onToggleToc={vi.fn()}
          onToggleRight={vi.fn()}
          onToggleFocus={vi.fn()}
          onOpenInterpretation={vi.fn()}
          onOpenBatchIngest={vi.fn()}
          onIngested={vi.fn().mockResolvedValue(undefined)}
          onToast={vi.fn()}
          onOpenSettings={vi.fn()}
          onToggleTheme={vi.fn()}
        />
      </LazyMotion>,
    ));

    const input = host.querySelector<HTMLTextAreaElement>(".pf-cmdk-input")!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(input, url);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => vi.advanceTimersByTimeAsync(200));

    expect(check).toHaveBeenCalledWith([url], expect.any(AbortSignal));
    const items = [...host.querySelectorAll<HTMLButtonElement>(".pf-cmdk-item")];
    expect(items[0]?.textContent).toContain("1 秒免费导入社区精读版");
    expect(items[0]?.textContent).toContain("v2 · @alice");
    expect(items[1]?.textContent).toContain("仍要自行解析翻译");

    await act(async () => items[0]!.click());
    expect(importCommunity).toHaveBeenCalledExactlyOnceWith("arxiv_2601.12345");
    expect(onCommunityImported).toHaveBeenCalledExactlyOnceWith(importResult, true);
    expect(ingestPapers).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledOnce();
  });
});
