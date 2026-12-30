// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act, type ComponentProps } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { ChatMessage, ChatThread, PaperBlock, PaperDetail } from "../types/api";
import { RightRail } from "./RightRail";

const noop = () => {};
const paper = {
  id: "paper", pipeline_state: "completed", toc: [], suggested_questions: ["如何验证这一结论？"],
} as unknown as PaperDetail;
const thread: ChatThread = {
  id: "thread", paper_id: paper.id, scope: "paper", anchor_block_id: null,
  title: "当前论文的实验与方法", paper_ids: [], created_at: "", updated_at: "",
};
const props: ComponentProps<typeof RightRail> = {
  collapsed: false, activeTab: "chat", onTabChange: noop, onCollapse: noop, paper,
  primaryProcessing: false, activeSectionTitle: null, blocks: [], annotations: [], unanchoredIds: new Set(),
  chatSeed: null, formulaCards: [], formulaLoading: false, onDismissFormulaCard: noop, diagramRefreshKey: 0,
  onClearChatSeed: noop, onJumpToBlock: noop, onJumpToSection: () => true, onCreateAnnotation: async () => null,
  onUpdateAnnotation: async () => {}, onDeleteAnnotation: async () => {}, onExportNotes: noop,
  onBlogGenerated: noop, onModalOpenChange: noop, onToast: noop,
};

let host: HTMLElement;
let root: ReturnType<typeof createRoot>;
let restoreScroll: PropertyDescriptor | undefined;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("CSS", { supports: () => true });
  restoreScroll = Object.getOwnPropertyDescriptor(Element.prototype, "scrollIntoView");
  Object.defineProperty(Element.prototype, "scrollIntoView", { configurable: true, value: noop });
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  if (restoreScroll) Object.defineProperty(Element.prototype, "scrollIntoView", restoreScroll);
  else Reflect.deleteProperty(Element.prototype, "scrollIntoView");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const render = (overrides: Partial<typeof props> = {}) =>
  act(async () => root.render(<LazyMotion features={domAnimation}><RightRail {...props} {...overrides} /></LazyMotion>));
const click = (element: HTMLElement) => act(async () => element.click());

it("renders section citations for stored chat, removes orphan IDs and jumps to each section's first cited block", async () => {
  const blocks = [
    { block_id: "b_0122", section_title: "3.3.2 Method", en_plain: "First excerpt." },
    { block_id: "b_0185", section_title: "3.3.2 方法", en_plain: "Second excerpt." },
    { block_id: "b_0187", section_title: "3.3.3 Evaluation", en_plain: "Third excerpt." },
    { block_id: "b_0199", section_title: "3.3.3 Evaluation", en_plain: "Legacy excerpt." },
  ] as PaperBlock[];
  const content = [
    "证据 [b_0122] [b_0185, b_0187] [b_9999]。",
    "单独复核 `[b_0199]` `[b_0187]`，再看 [b_0122]。",
    "Remove [b_9998] cleanly [b_9998]. $x^2$",
    '<button data-pf-cite-block="b_0185">伪造定位</button>',
  ].join("\n\n");
  const user: ChatMessage = {
    id: "user", thread_id: thread.id, role: "user", content_md: "请解释实验。",
    citations: [], model_used: null, created_at: "",
  };
  const assistant: ChatMessage = {
    ...user, id: "assistant", role: "assistant", content_md: content,
    citations: blocks.slice(0, 3).map(({ block_id, section_title, en_plain }) => ({
      paper_id: paper.id, block_id, section_title, excerpt: en_plain,
    })),
  };
  vi.spyOn(api, "listChatThreads").mockResolvedValue([thread]);
  vi.spyOn(api, "listChatMessages").mockResolvedValue([user, assistant]);
  const onJumpToBlock = vi.fn();
  await render({ blocks, onJumpToBlock });

  expect(host.querySelector(".pf-chat-msg .pf-editorial-kicker")).toBeNull();
  const message = host.querySelector(".pf-chat-msg.assistant")!;
  expect(message.textContent).not.toMatch(/\[b_[\w-]+/);
  expect(message.textContent).toContain("Remove cleanly.");
  expect(message.querySelector(".katex")).not.toBeNull();
  const inline = [...message.querySelectorAll<HTMLButtonElement>("[data-pf-cite-block]")];
  expect(inline.map((chip) => [chip.textContent, chip.dataset.pfCiteBlock, chip.title])).toEqual([
    ["§3.3.2", "b_0122", "First excerpt."],
    ["§3.3.3", "b_0187", "Third excerpt."],
    ["§3.3.3", "b_0199", "Legacy excerpt."],
    ["§3.3.2", "b_0122", "First excerpt."],
  ]);
  await click(inline[2]!);
  expect(onJumpToBlock).toHaveBeenLastCalledWith("b_0199");
  const footer = [...message.querySelectorAll<HTMLButtonElement>(".pf-chat-citations button")];
  expect(footer.map((chip) => chip.textContent)).toEqual(["§3.3.2", "§3.3.3"]);
  expect(footer[0]?.title).toBe("First excerpt.\n\nSecond excerpt.");
  await click(footer[0]!);
  expect(onJumpToBlock.mock.calls).toEqual([["b_0199"], ["b_0122"]]);
  expect(assistant.content_md).toBe(content);
});

it("keeps only real threads in history and uses the plus button to start a new conversation", async () => {
  vi.spyOn(api, "listChatThreads").mockResolvedValue([thread]);
  vi.spyOn(api, "listChatMessages").mockResolvedValue([]);
  await render();
  const plus = host.querySelector<HTMLButtonElement>('[aria-label="新建对话"]')!;
  expect(host.querySelector('[aria-label="删除当前对话"]')).not.toBeNull();
  expect(plus.disabled).toBe(false);
  await click(plus);
  expect(plus.disabled).toBe(true);
  expect(host.querySelector('[aria-label="删除当前对话"]')).toBeNull();
  await click(host.querySelector<HTMLButtonElement>(".pf-chat-thread-select")!);
  expect(document.querySelector('[role="listbox"]')?.getAttribute("data-align")).toBe("left");
  const options = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
  expect(options.map((option) => option.textContent)).toEqual([thread.title]);
  expect(options[0]?.getAttribute("aria-selected")).toBe("false");
  await click(options[0]!);
  expect(plus.disabled).toBe(false);
});

it("renders public notes and interpretation without autogenerating missing interpretation or chat", async () => {
  vi.stubEnv("VITE_APP_MODE", "public");
  try {
    const chat = vi.spyOn(api, "listChatThreads");
    const questions = vi.spyOn(api, "ensureSuggestedQuestions");
    const blog = vi.spyOn(api, "generateBlog");
    const diagram = vi.spyOn(api, "generateDiagram");
    await render();
    expect([...host.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent)).toEqual(["解读", "笔记"]);
    expect(host.textContent).toContain("暂无解读");
    expect(host.querySelector('[aria-label="刷新解读"]')).toBeNull();
    for (const call of [chat, questions, blog, diagram]) expect(call).not.toHaveBeenCalled();
  } finally {
    vi.unstubAllEnvs();
  }
});
