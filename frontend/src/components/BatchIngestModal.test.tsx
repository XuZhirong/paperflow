// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { api } from "../lib/api";
import { BatchIngestModal } from "./BatchIngestModal";

it.each(["https://arxiv.org/abs/2601.12345v2", "https://doi.org/10.1234/community"])(
  "shows a community hit for %s in the link composer",
  async (input) => {
    vi.useFakeTimers();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("CSS", { supports: () => true });
    const host = document.body.appendChild(document.createElement("div"));
    const root = createRoot(host);
    const check = vi.spyOn(api, "checkCommunity").mockResolvedValue({ items: [{
      input, status: "community_hit", slug: "arxiv_2601.12345", arxiv_version: "v2", contributor: "alice",
    }] });
    const onCommunityImported = vi.fn().mockResolvedValue(undefined);
    const result = { status: "imported", paper_id: "local-community" } as const;
    const importEdition = vi.spyOn(api, "importCommunity").mockResolvedValue(result);
    const showModal = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, "showModal");
    const close = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, "close");
    Object.defineProperties(HTMLDialogElement.prototype, {
      showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
      close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
    });
    try {
      await act(async () => root.render(<LazyMotion features={domAnimation}>
        <BatchIngestModal open checkCommunityEnabled onClose={vi.fn()} onOpenPaper={vi.fn()}
          onIngested={vi.fn()} onCommunityImported={onCommunityImported} />
      </LazyMotion>));
      expect(host.querySelector('[aria-label="导入来源"]')).toBeNull();
      expect(host.textContent).not.toContain("社区精读库");
      const textarea = host.querySelector("textarea")!;
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, input);
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
      });
      await act(async () => vi.advanceTimersByTimeAsync(180));
      expect(check).toHaveBeenCalledWith([input], expect.any(AbortSignal));
      const prompt = host.querySelector(".pf-community-hit")!;
      expect(prompt.textContent).toContain("社区已有精读版（v2 · @alice）");
      expect(host.querySelector<HTMLButtonElement>(".pf-import-submit")?.disabled).toBe(true);
      await act(async () => prompt.querySelector("button")!.click());
      expect(importEdition).toHaveBeenCalledExactlyOnceWith("arxiv_2601.12345");
      expect(onCommunityImported).toHaveBeenCalledExactlyOnceWith(result, true);
    } finally {
      act(() => root.unmount());
      host.remove();
      if (showModal) Object.defineProperty(HTMLDialogElement.prototype, "showModal", showModal);
      else Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
      if (close) Object.defineProperty(HTMLDialogElement.prototype, "close", close);
      else Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  },
);

it("shows unconfigured LLM notice and formats raw English config error with Settings action", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("CSS", { supports: () => true });
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const onOpenSettings = vi.fn();
  const onClose = vi.fn();
  vi.spyOn(api, "ingestPapers").mockResolvedValue({
    items: [{
      input_raw: "2601.99999",
      paper_id: null,
      job_id: null,
      deduplicated: false,
      status: "error",
      error: "LLM base_url is empty; please configure it in Settings.",
    }],
  });
  const showModal = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, "showModal");
  const close = Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, "close");
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
    close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
  });
  try {
    await act(async () => root.render(<LazyMotion features={domAnimation}>
      <BatchIngestModal open checkCommunityEnabled={false} llmUnconfigured
        onClose={onClose} onOpenPaper={vi.fn()} onOpenSettings={onOpenSettings}
        onIngested={vi.fn().mockResolvedValue(undefined)} onCommunityImported={vi.fn().mockResolvedValue(undefined)} />
    </LazyMotion>));

    const banner = host.querySelector(".pf-import-llm-banner")!;
    expect(banner.textContent).toContain("尚未配置 AI 模型");
    expect(banner.querySelector("button")?.textContent).toBe("前往设置");

    const textarea = host.querySelector("textarea")!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, "2601.99999");
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => host.querySelector<HTMLButtonElement>(".pf-import-submit")!.click());

    const resultRow = host.querySelector(".pf-import-result.is-error")!;
    expect(resultRow.textContent).toContain("尚未完成 AI 模型配置");
    expect(resultRow.textContent).not.toContain("LLM base_url is empty");
    const settingsBtn = resultRow.querySelector<HTMLButtonElement>("button")!;
    expect(settingsBtn.textContent).toBe("前往设置");
    await act(async () => settingsBtn.click());
    expect(onClose).toHaveBeenCalledOnce();
    expect(onOpenSettings).toHaveBeenCalledOnce();
  } finally {
    act(() => root.unmount());
    host.remove();
    if (showModal) Object.defineProperty(HTMLDialogElement.prototype, "showModal", showModal);
    else Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
    if (close) Object.defineProperty(HTMLDialogElement.prototype, "close", close);
    else Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});
