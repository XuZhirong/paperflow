import { expect, it } from "vitest";
import { classifyOmniInput, isExistingIngest } from "./paperOmni";

it.each([
  ["  \n  ", "empty"],
  ["2501.12948", "import"],
  ["arXiv:2501.12948v4", "import"],
  ["hep-th/9901001v2", "import"],
  ["10.1234/MixedCase", "import"],
  ["https://example.org/paper?ref=abstract", "import"],
  ["http://arxiv.org/abs/2501.12948\r\n\r\n10.1234/paper", "import"],
  ["long context attention", "search"],
  ["2.71828", "search"],
  ["arXiv 论文", "search"],
  ["KV Cache\nmore results", "search"],
  ["How does attention work", "question"],
  ["多模态论文如何处理视频输入", "question"],
  ["Why?", "question"],
  ["真的？", "question"],
] as const)("classifies %j as %s", (value, kind) => {
  expect(classifyOmniInput(value).kind).toBe(kind);
});

it("retains exact question text and trims only whitespace around imported lines", () => {
  expect(classifyOmniInput("  What is KV Cache?  ")).toEqual({ kind: "question", query: "What is KV Cache?" });
  expect(classifyOmniInput(" 2501.12948\r\n\r\n  hep-th/9901001v2 ")).toEqual({
    kind: "import", inputs: ["2501.12948", "hep-th/9901001v2"],
  });
});

it.each([
  ["existing", true],
  ["queued", false],
  ["error", false],
] as const)("counts a deduplicated %s response as skipped only if it is existing", (status, skipped) => {
  expect(isExistingIngest({
    input_raw: "2501.12948", paper_id: "known", job_id: "job", deduplicated: true, status, error: null,
  })).toBe(skipped);
});
