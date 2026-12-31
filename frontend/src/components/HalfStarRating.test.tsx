// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import type { PaperSummary } from "../types/api";
import { HalfStarRating, ReadOnlyStarRating } from "./HalfStarRating";

it("shares unique star masks while keeping only the Library rating editable", () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const onChange = vi.fn();
  const paper = { user_rating: 3.5, ai_rating: 4.5 } as PaperSummary;
  try {
    act(() => root.render(<>
      <HalfStarRating paper={paper} saving={false} onChange={onChange} />
      <ReadOnlyStarRating rating={paper.ai_rating!} />
    </>));
    const masks = [...host.querySelectorAll("clipPath")];
    expect(new Set(masks.map((mask) => mask.id)).size).toBe(10);
    expect(masks[3]?.firstElementChild?.getAttribute("width")).toBe("12");
    expect(masks[9]?.firstElementChild?.getAttribute("width")).toBe("12");
    expect(host.querySelector('[role="img"] button')).toBeNull();

    const selected = host.querySelector<HTMLButtonElement>('[aria-pressed="true"][tabindex="0"]')!;
    expect(selected.getAttribute("aria-label")).toBe("3.5 分，点击恢复 AI 评分");
    act(() => selected.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
    expect(document.activeElement?.getAttribute("aria-label")).toBe("4.0 分");
    act(() => selected.click());
    expect(onChange).toHaveBeenCalledExactlyOnceWith(null);
  } finally {
    act(() => root.unmount());
    host.remove();
    vi.unstubAllGlobals();
  }
});
