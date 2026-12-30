// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CopyFeedbackButton } from "./CopyFeedbackButton";

let host: HTMLDivElement;
let root: ReturnType<typeof createRoot>;
let clipboard: PropertyDescriptor | undefined;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.useFakeTimers();
  clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
  else Reflect.deleteProperty(navigator, "clipboard");
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("shows confirmation for 1400ms from the most recent successful copy", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  act(() => root.render(<CopyFeedbackButton text="hello">复制</CopyFeedbackButton>));
  const click = () => act(async () => host.querySelector("button")!.click());

  await click();
  expect(writeText).toHaveBeenCalledWith("hello");
  expect(host.querySelector(".lucide-check")).not.toBeNull();
  act(() => vi.advanceTimersByTime(1300));
  await click();
  act(() => vi.advanceTimersByTime(1399));
  expect(host.querySelector(".lucide-check")).not.toBeNull();
  act(() => vi.advanceTimersByTime(1));
  expect(host.querySelector(".lucide-copy")).not.toBeNull();
  expect(host.querySelector(".lucide-check")).toBeNull();
});

it("keeps the copy glyph when the browser denies clipboard access", async () => {
  const onCopyError = vi.fn();
  Object.defineProperty(navigator, "clipboard", {
    configurable: true, value: { writeText: vi.fn().mockRejectedValue(new Error("Denied")) },
  });
  act(() => root.render(<CopyFeedbackButton text="hello" onCopyError={onCopyError} />));
  await act(async () => host.querySelector("button")!.click());
  expect(onCopyError).toHaveBeenCalledOnce();
  expect(host.querySelector(".lucide-check")).toBeNull();
});
