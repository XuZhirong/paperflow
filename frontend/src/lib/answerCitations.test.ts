// @vitest-environment jsdom
import { expect, it, vi } from "vitest";
import { citationExcerpt, renderAnswerCitations } from "./answerCitations";

it.each([
  "<pre><code>out = hidden[b_idx]\nindices = [b_0122]</code></pre>",
  "<p><code>arr[b_idx]</code> <code>[b_idx]</code> <code>[b_0, b_1]</code> <code>arr[b_0122]</code></p>",
  '<span class="katex"><math><annotation>f([b_0, b_1]) + [b_0122]</annotation></math></span>',
  '<span class="katex"><code>[b_0122]</code></span>',
  "<p>Keep [b_0, b_1], [b_min, b_max], and [b_idx].</p>",
])("preserves notation exactly in %s", (html) => {
  const resolve = vi.fn(() => ({ label: "§1" }));
  expect(renderAnswerCitations(html)).toBe(html);
  expect(renderAnswerCitations(html, resolve)).toBe(html);
  expect(resolve).not.toHaveBeenCalled();
});

it("resolves decimal and hex citation IDs, unwraps citation-only code, and strips unresolved IDs", () => {
  const labels: Record<string, string> = { b_0122: "§1", b_123abc: "§2" };
  const resolve = (id: string) => labels[id] ? { label: labels[id] } : undefined;
  const template = document.createElement("template");
  template.innerHTML = renderAnswerCitations(
    "<p>See [b_0122, b_9999] <code>[b_123abc]</code>. <a>Evidence [b_0122]</a>.</p>",
    resolve,
  );
  expect(template.content.textContent).toBe("See §1 §2. Evidence.");
  expect([...template.content.querySelectorAll("button")].map((chip) => chip.dataset.pfCiteBlock))
    .toEqual(["b_0122", "b_123abc"]);
  expect(template.content.querySelector("code, a button")).toBeNull();
});

it("strips only citation IDs without a resolver and preserves notation in excerpts", () => {
  expect(renderAnswerCitations("<p>Keep [b_0, b_1] and [b_idx] [b_9999]. Skip <code>[b_0122]</code> this.</p>"))
    .toBe("<p>Keep [b_0, b_1] and [b_idx]. Skip this.</p>");
  expect(citationExcerpt("Compare [b_min, b_max] [b_0122] next.")).toBe("Compare [b_min, b_max] next.");
});
