// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { Settings } from "../types/api";
import { SettingsGlossaryModal } from "./SettingsGlossaryModal";

const baseSettings: Settings = {
  base_url: "https://api.openai.com/v1",
  api_key_configured: true,
  api_key_preview: "sk-••••1234",
  default_model: "gpt-4o",
  prescan_model: "",
  translate_model: "",
  polish_model: "",
  companion_model: "",
  fallback_model: "",
  paper_concurrency: 2,
  llm_concurrency: 6,
  theme: "light",
  enabled_glossary_categories: ["LLM"],
};

describe("SettingsGlossaryModal masked api_key behavior", () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("matchMedia", (media: string) => ({
      media, matches: false, addEventListener: () => {}, removeEventListener: () => {},
    }));
    host = document.body.appendChild(document.createElement("div"));
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  const setInput = (input: HTMLInputElement, value: string) => act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });

  const buttonByText = (label: string) =>
    [...host.querySelectorAll<HTMLButtonElement>("button")].find((btn) => btn.textContent?.trim() === label);

  const renderModal = (settings: Settings = baseSettings, onToast = vi.fn(), onSettingsSaved = vi.fn()) =>
    act(async () => root.render(
      <LazyMotion features={domAnimation}>
        <SettingsGlossaryModal
          open
          initialTab="settings"
          settings={settings}
          clientToken="tok"
          onClose={vi.fn()}
          onSettingsSaved={onSettingsSaved}
          onToast={onToast}
        />
      </LazyMotion>,
    ));

  it("shows masked placeholder, omits api_key on untouched save, and omits api_key on same-URL test", async () => {
    const updateSettings = vi.spyOn(api, "updateSettings").mockResolvedValue(baseSettings);
    const testModels = vi.spyOn(api, "testModels").mockResolvedValue([{ id: "gpt-4o", owned_by: "openai" }]);
    const onToast = vi.fn();

    await renderModal(baseSettings, onToast);

    const keyInput = host.querySelector<HTMLInputElement>("#pf-settings-api-key")!;
    expect(keyInput.value).toBe("");
    expect(keyInput.placeholder).toBe("已配置（sk-••••1234），留空保持不变");
    expect(buttonByText("清除 Key")).toBeDefined();

    await act(async () => buttonByText("测试连接并获取模型")!.click());
    expect(testModels).toHaveBeenCalledExactlyOnceWith({ base_url: "https://api.openai.com/v1" });
    expect("api_key" in testModels.mock.calls[0]![0]).toBe(false);

    await act(async () => buttonByText("保存设置")!.click());
    expect(updateSettings).toHaveBeenCalledTimes(1);
    const patch = updateSettings.mock.calls[0]![0];
    expect("api_key" in patch).toBe(false);
    expect("api_key_configured" in patch).toBe(false);
    expect("api_key_preview" in patch).toBe(false);
  });

  it("sends empty api_key when user clicks clear, and supports undoing clear", async () => {
    const updateSettings = vi.spyOn(api, "updateSettings").mockResolvedValue({
      ...baseSettings, api_key_configured: false, api_key_preview: null,
    });
    const testModels = vi.spyOn(api, "testModels").mockResolvedValue([]);

    await renderModal();

    await act(async () => buttonByText("清除 Key")!.click());
    expect(buttonByText("撤销清除")).toBeDefined();

    await act(async () => buttonByText("测试连接并获取模型")!.click());
    expect(testModels).toHaveBeenCalledWith({ base_url: "https://api.openai.com/v1", api_key: "" });

    await act(async () => buttonByText("撤销清除")!.click());
    expect(buttonByText("清除 Key")).toBeDefined();

    await act(async () => buttonByText("清除 Key")!.click());
    await act(async () => buttonByText("保存设置")!.click());
    expect(updateSettings.mock.calls[0]![0].api_key).toBe("");
  });

  it("sends typed replacement api_key on test and save, and warns when base_url changes without a new key", async () => {
    const updateSettings = vi.spyOn(api, "updateSettings").mockResolvedValue({
      ...baseSettings, base_url: "https://api.deepseek.com/v1", api_key_preview: "sk-••••9999",
    });
    const testModels = vi.spyOn(api, "testModels")
      .mockRejectedValueOnce(new Error("401"))
      .mockResolvedValueOnce([{ id: "deepseek-chat", owned_by: "deepseek" }]);
    const onToast = vi.fn();

    await renderModal(baseSettings, onToast);

    const urlInput = host.querySelector<HTMLInputElement>('input[placeholder="https://api.openai.com/v1"]')!;
    await setInput(urlInput, "https://api.deepseek.com/v1");
    expect(host.textContent).toContain("已更改接口地址");

    await act(async () => buttonByText("测试连接并获取模型")!.click());
    expect(testModels).toHaveBeenNthCalledWith(1, { base_url: "https://api.deepseek.com/v1", api_key: "" });
    expect(onToast).toHaveBeenCalledWith("error", expect.stringContaining("已切换接口地址"));

    const keyInput = host.querySelector<HTMLInputElement>("#pf-settings-api-key")!;
    await setInput(keyInput, "  sk-new-secret-9999  ");
    await act(async () => buttonByText("测试连接并获取模型")!.click());
    expect(testModels).toHaveBeenNthCalledWith(2, {
      base_url: "https://api.deepseek.com/v1",
      api_key: "sk-new-secret-9999",
    });

    await act(async () => buttonByText("保存设置")!.click());
    expect(updateSettings.mock.calls[0]![0]).toMatchObject({
      base_url: "https://api.deepseek.com/v1",
      api_key: "sk-new-secret-9999",
    });
  });

  it("clears api_key when saving a switched base_url without entering a new key", async () => {
    const updateSettings = vi.spyOn(api, "updateSettings").mockResolvedValue({
      ...baseSettings, base_url: "http://127.0.0.1:11434/v1", api_key_configured: false, api_key_preview: null,
    });
    await renderModal(baseSettings);

    const urlInput = host.querySelector<HTMLInputElement>('input[placeholder="https://api.openai.com/v1"]')!;
    await setInput(urlInput, "http://127.0.0.1:11434/v1");
    await act(async () => buttonByText("保存设置")!.click());
    expect(updateSettings).toHaveBeenCalledTimes(1);
    expect(updateSettings.mock.calls[0]![0]).toMatchObject({
      base_url: "http://127.0.0.1:11434/v1",
      api_key: "",
    });
  });
});
