// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { GlassSelect } from "./GlassSelect";

const options = [
  { value: "first", label: "第一个多行对话标题，包含足够长的说明和技术术语" },
  { value: "last", label: "最后一个多行对话标题，使用键盘也能滚动到整行" },
];

let host: HTMLElement;
let root: ReturnType<typeof createRoot>;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("innerHeight", 500);
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each([
  { top: 75, placement: "below", maxHeight: 320 },
  { top: 296, placement: "below", maxHeight: 161 },
  { top: 455, placement: "above", maxHeight: 320 },
])("sizes the wrapping list for the available space $placement its trigger", ({ top, placement, maxHeight }) => {
  const onChange = vi.fn();
  act(() => root.render(<GlassSelect label="历史对话" placeholder="请选择对话" value="" options={options} onChange={onChange} />));
  const trigger = host.querySelector("button")!;
  vi.spyOn(trigger, "getBoundingClientRect").mockReturnValue(new DOMRect(90, top, 138, 30));
  expect(trigger.textContent).toBe("请选择对话");

  act(() => trigger.click());
  const list = document.querySelector<HTMLElement>('[role="listbox"]')!;
  expect(list.dataset.placement).toBe(placement);
  expect(list.style.maxHeight).toBe(`${maxHeight}px`);
  expect(list.querySelector('[aria-selected="true"]')).toBeNull();
  expect(list.querySelectorAll('[role="option"]')).toHaveLength(2);

  act(() => list.dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true })));
  expect(list.querySelector(".active")?.textContent).toBe(options[1]?.label);
  act(() => list.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })));
  expect(onChange).toHaveBeenCalledExactlyOnceWith("last");
  expect(document.activeElement).toBe(trigger);
});

it("keeps the listbox outline hidden while focused without suppressing the trigger outline", () => {
  const primitivesCss = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), "../styles/primitives.css"), "utf8");
  // Load the production focus rules without the modern at-rules JSDOM cannot parse.
  const focusRules = primitivesCss.match(/[^{};]*:focus(?:-visible)?[^{}]*\{[^{}]*\}/g) ?? [];
  const style = document.head.appendChild(document.createElement("style"));
  style.textContent = focusRules
    .filter((rule) => rule.includes("[tabindex]:focus-visible") || rule.includes(".pf-glass-select-list:focus"))
    .join("\n");

  try {
    act(() => root.render(<GlassSelect label="历史对话" value="first" options={options} onChange={() => {}} />));
    const trigger = host.querySelector("button")!;
    act(() => trigger.focus());
    expect(getComputedStyle(trigger).outline).not.toBe("none");
    act(() => trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })));
    const list = document.querySelector<HTMLElement>('[role="listbox"]')!;
    expect(document.activeElement).toBe(list);
    expect(style.textContent).toContain(".pf-glass-select-list:focus-visible");
    expect(getComputedStyle(list).outline).toBe("none");
    expect(list.querySelector(".active")?.getAttribute("aria-selected")).toBe("true");
  } finally {
    style.remove();
  }
});
