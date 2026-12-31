// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { api, ApiError } from "../lib/api";
import type { PaperSummary } from "../types/api";
import type { CommunitySharePreview } from "../types/community";
import { CommunityShareModal } from "./CommunityShareModal";

const officialGateway = "https://paperflow-api.nowlab.app";
const customGateway = "https://gateway.example.com";
const paper = {
  id: "paper-1", title: "A useful paper", title_zh: "一篇有用的论文",
  primary_org: "Example Lab", venue: "ICML", year: 2026, arxiv_id: "2602.12345",
} as PaperSummary;
const previewPath = `/api/papers/${paper.id}/community-preview`;
const sharePath = `/api/papers/${paper.id}/community-share`;
const deviceStart = "/api/community/github/device-start";
const devicePoll = "/api/community/github/device-poll";
const prUrl = "https://github.com/example/library/pull/42";
const expired = { detail: "GitHub 授权已过期，请重新连接 GitHub" };
const result = () => Response.json({ pr_number: 42, pr_url: prUrl });
const encode = (text: string) => new TextEncoder().encode(text);
const frame = (event: object, ending = "\n\n") => `data: ${JSON.stringify(event)}${ending}`;
let container: HTMLDivElement;
let root: ReturnType<typeof createRoot>;

beforeEach(() => {
  vi.stubEnv("VITE_APP_MODE", "local");
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

function mockRequests({
  connected = false, configured = true, preview, githubStatus, share = result, start, poll,
}: {
  connected?: boolean;
  configured?: boolean;
  preview?: Partial<CommunitySharePreview>;
  githubStatus?: Promise<Response>;
  share?: (init: RequestInit) => Response;
  start?: (init: RequestInit) => Promise<Response>;
  poll?: (init: RequestInit) => Promise<Response>;
} = {}) {
  const fetch = vi.fn(async (path: string, init: RequestInit) => {
    if (path === previewPath) return Response.json({
      eligible: true, arxiv_version: "v2", version_action: "new", estimated_size_bytes: 39.7 * 1024 ** 2,
      stripped_private_counts: { annotations: 0, chats: 0 }, ...preview,
    });
    if (path === "/api/community/github/status") return githubStatus ?? Response.json({
      connected, login: connected ? "alice" : null, avatar_url: null, oauth_configured: configured,
    });
    if (path === sharePath) return share(init);
    if (path === deviceStart) return start ? start(init) : Response.json({
      verification_uri: "https://github.com/login/device", device_code: "test-device-code", user_code: "ABCD-EFGH",
      expires_in: 600, interval: 5,
    });
    if (path === devicePoll && poll) return poll(init);
    throw new Error(`Unexpected fetch: ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

const mount = (gateway = officialGateway, onClose = vi.fn()) => act(async () => root.render(
  <LazyMotion features={domAnimation}>
    <CommunityShareModal paper={paper} gateway={gateway} onClose={onClose} />
  </LazyMotion>,
));
const card = () => container.querySelector(".pf-share-card")!;
const credit = () => container.querySelector<HTMLInputElement>(".pf-share-credit input");
const consent = () => container.querySelector<HTMLInputElement>(".pf-share-consent input");
const primary = () => container.querySelector<HTMLButtonElement>("footer button")!;
const alertText = () => container.querySelector('[role="alert"]')?.textContent;
const progressbar = () => container.querySelector('[role="progressbar"]');
const click = (element: HTMLElement) => act(async () => element.click());
const payload = (anonymous: boolean, allowCustomGateway = false) => expect.objectContaining({
  method: "POST", body: JSON.stringify({ allow_custom_gateway: allowCustomGateway, anonymous }),
});

it("shares anonymously in one click and retains the editorial card after submission", async () => {
  const fetch = mockRequests();
  await mount();
  expect(credit()?.checked).toBe(false);
  expect(credit()?.labels?.[0]?.textContent).toBe("GitHub 署名");
  expect(consent()).toBeNull();
  expect(primary().disabled).toBe(false);
  expect(card().querySelector(".pf-share-affiliation")?.textContent).toBe("Example Lab");
  expect(card().querySelector(".pf-share-edition")?.textContent).toBe("ICML · 2026");
  expect(card().textContent).toContain("v2 · 首发");
  expect(card().querySelector("h3")?.textContent).toBe(paper.title_zh);
  expect(card().querySelector('[lang="en"]')?.textContent).toBe(paper.title);
  expect(card().querySelector(".pf-share-reference")?.textContent).toBe("arXiv 2602.12345");
  expect(card().querySelector(".pf-share-size")?.textContent).toBe("39.7 MB");
  expect(card().textContent).toContain("不上传笔记与对话");

  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true));
  expect(fetch.mock.calls.some(([path]) => path === deviceStart)).toBe(false);
  expect(card().querySelector("h3")?.textContent).toBe(paper.title_zh);
  expect(container.querySelector('[role="status"]')?.textContent).toBe("已提交至社区审核，通过自动质检后上线");
  expect(container.querySelector("footer a")?.getAttribute("href")).toBe(prUrl);
  expect(primary().textContent).toBe("完成");
  expect(document.activeElement).toBe(primary());
});

it("shows progress immediately and reads coalesced and split SSE events until the share completes", async () => {
  let stream!: ReadableStreamDefaultController<Uint8Array>;
  const cancel = vi.fn();
  const response = new Response(new ReadableStream<Uint8Array>({ start: (controller) => { stream = controller; }, cancel }), {
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
  const fetch = mockRequests({ share: () => response });
  await mount();
  await click(primary());
  expect(progressbar()?.getAttribute("aria-valuenow")).toBe("4");
  expect(progressbar()?.getAttribute("aria-label")).toBe("正在打包正文、图表与 PDF…");
  expect((fetch.mock.calls.find(([path]) => path === sharePath)?.[1].headers as Headers).get("Accept"))
    .toBe("text/event-stream, application/json");

  const exported = encode(frame({ type: "progress", phase: "export", label: "打包完成，准备上传…", progress: 0.24 }, "\r\n\r\n"));
  await act(async () => {
    stream.enqueue(exported.slice(0, 48));
    stream.enqueue(exported.slice(48, -1));
  });
  expect(progressbar()?.getAttribute("aria-valuenow")).toBe("4");
  await act(async () => stream.enqueue(exported.slice(-1)));
  expect(progressbar()?.getAttribute("aria-valuenow")).toBe("24");
  expect(progressbar()?.getAttribute("aria-label")).toBe("打包完成，准备上传…");

  const uploading = frame({ type: "progress", phase: "upload", label: "正在上传 12/23 个文件", progress: 0.68,
    uploaded_bytes: Math.round(12.4 * 1024 ** 2), total_bytes: Math.round(24.3 * 1024 ** 2), uploaded_files: 12, total_files: 23,
  });
  await act(async () => stream.enqueue(encode(": heartbeat\n\n" +
    frame({ type: "progress", phase: "presign", label: "正在申请上传通道…", progress: 0.28 }) + uploading)));
  expect(progressbar()?.getAttribute("aria-valuenow")).toBe("68");
  expect(progressbar()?.getAttribute("aria-label")).toBe("正在上传 12/23 个文件");
  expect(container.querySelector(".pf-share-progress")?.textContent).toContain("12.4 / 24.3 MB · 68%");

  await act(async () => stream.enqueue(encode(frame({ type: "done", result: { pr_number: 42, pr_url: prUrl } }))));
  expect(progressbar()).toBeNull();
  expect(container.querySelector("footer a")?.getAttribute("href")).toBe(prUrl);
  expect(cancel).toHaveBeenCalledOnce();
  expect(response.body?.locked).toBe(false);
});

it("displays small uploads in KB and keeps non-finite progress out of the meter", async () => {
  let stream!: ReadableStreamDefaultController<Uint8Array>;
  mockRequests({ share: () => new Response(new ReadableStream<Uint8Array>({ start: (controller) => { stream = controller; } }), {
    headers: { "Content-Type": "text/event-stream" },
  }) });
  await mount();
  await click(primary());
  const event = { type: "progress", phase: "upload", label: "正在上传", uploaded_bytes: 7500, total_bytes: 16000, progress: 0.6 };
  await act(async () => stream.enqueue(encode(frame(event))));
  expect(container.querySelector(".pf-share-progress-metric")?.textContent).toBe("8 / 16 KB · 60%");
  await act(async () => stream.enqueue(encode(frame(event).replace('"progress":0.6', '"progress":1e309'))));
  expect(progressbar()?.getAttribute("aria-valuenow")).toBe("0");
  expect(container.querySelector(".pf-share-progress-fill")?.getAttribute("style")).toContain("scaleX(0)");
  await act(async () => stream.enqueue(encode(frame({ type: "done", result: { pr_number: 42, pr_url: prUrl } }))));
});

it.each([
  [{ type: "error", status: 429, detail: "分享次数已达上限", code: "rate_limit" }, 429, "分享次数已达上限", "rate_limit"],
  [{ type: "error", status: 502, detail: "无法上传文件" }, 502, "无法上传文件", undefined],
  [{ type: "error" }, 502, "提交失败，请重试", undefined],
  [{ type: "progress", phase: "upload", label: "正在上传", progress: 0.6 }, 502, "分享连接已中断，请重试", undefined],
] as const)("propagates a streaming error or an incomplete stream as ApiError (case %#)", async (event, status, detail, code) => {
  mockRequests({ share: () => new Response(frame(event), { headers: { "Content-Type": "text/event-stream" } }) });
  await expect(api.shareCommunity(paper.id, { onProgress: vi.fn() })).rejects.toBeInstanceOf(ApiError);
  await expect(api.shareCommunity(paper.id, { onProgress: vi.fn() })).rejects.toMatchObject({ status, detail, code });
  await mount();
  await click(primary());
  expect(alertText()).toBe(detail);
  expect(progressbar()).toBeNull();
  expect(primary().disabled).toBe(false);
});

it("aborts the share on unmount", async () => {
  const fetch = mockRequests({ share: () => new Response(new ReadableStream(), { headers: { "Content-Type": "text/event-stream" } }) });
  await mount();
  await click(primary());
  const signal = fetch.mock.calls.find(([path]) => path === sharePath)?.[1].signal;
  expect(signal?.aborted).toBe(false);
  await act(async () => root.render(null));
  expect(signal?.aborted).toBe(true);
});

it("preselects connected attribution and never requires consent for the official gateway", async () => {
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", customGateway);
  const fetch = mockRequests({ connected: true });
  await mount("https://PAPERFLOW-api.nowlab.app:443/");
  expect(credit()?.checked).toBe(true);
  expect(credit()?.labels?.[0]?.textContent).toBe("@alice");
  expect(consent()).toBeNull();
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(false));
});

it("waits for GitHub status before allowing a share and uses the connected attribution", async () => {
  let resolveStatus!: (response: Response) => void;
  const githubStatus = new Promise<Response>((resolve) => { resolveStatus = resolve; });
  const fetch = mockRequests({ githubStatus });
  await mount();
  expect(card().querySelector(".pf-share-badge")?.textContent).toBe("v2 · 首发");
  expect(primary().disabled).toBe(true);
  await click(primary());
  expect(fetch.mock.calls.some(([path]) => path === sharePath)).toBe(false);

  await act(async () => resolveStatus(Response.json({ connected: true, login: "alice", avatar_url: null, oauth_configured: true })));
  expect(primary().disabled).toBe(false);
  expect(credit()?.checked).toBe(true);
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(false));
});

it("can opt out for this submission while retaining the GitHub connection", async () => {
  const fetch = mockRequests({ connected: true });
  await mount();
  await click(credit()!);
  expect(credit()?.checked).toBe(false);
  expect(credit()?.labels?.[0]?.textContent).toBe("@alice");
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true));
  expect(fetch.mock.calls.some(([path]) => path === "/api/community/github/disconnect")).toBe(false);
});

it("hides attribution when OAuth is unconfigured and still shares anonymously", async () => {
  const fetch = mockRequests({ configured: false });
  await mount();
  expect(credit()).toBeNull();
  expect(primary().disabled).toBe(false);
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true));
});

it("requires fresh consent when attribution changes for a custom gateway", async () => {
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", customGateway);
  const fetch = mockRequests({ connected: true });
  await mount(customGateway);
  expect(consent()?.labels?.[0]?.textContent).toBe("确认向自定义网关 gateway.example.com 提交（含 GitHub 署名验证）");
  expect(primary().disabled).toBe(true);
  await click(consent()!);
  expect(primary().disabled).toBe(false);
  await click(credit()!);
  expect(consent()?.labels?.[0]?.textContent).toBe("确认向自定义网关 gateway.example.com 提交");
  expect(primary().disabled).toBe(true);
  await click(consent()!);
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true, true));
});

it.each([undefined, "custom_gateway_approval_required"])("resets custom gateway consent only for a typed approval error (%s)", async (code) => {
  mockRequests({ share: () => Response.json({ detail: "网关拒绝了请求", code }, { status: 403 }) });
  await mount(customGateway);
  await click(consent()!);
  await click(primary());
  expect(alertText()).toBe("网关拒绝了请求");
  expect(consent()?.checked).toBe(code === undefined);
  expect(primary().disabled).toBe(code !== undefined);
});

it.each([
  [403, "社区暂未开放匿名分享，请勾选 GitHub 署名后提交"],
  [429, "当前 IP 今日匿名分享次数已达上限，勾选 GitHub 署名可继续提交"],
  [401, "本次匿名分享凭证已失效，请重新提交"],
])("shows anonymous HTTP %i feedback without adding consent or reconnect UI", async (status, detail) => {
  mockRequests({ share: () => Response.json({ detail }, { status }) });
  await mount();
  await click(primary());
  expect(alertText()).toBe(detail);
  expect(consent()).toBeNull();
  expect(credit()?.checked).toBe(false);
  expect(primary().disabled).toBe(false);
});

it("starts device authorization when checked and aborts an in-flight poll when unchecked", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  let finishPoll: (response: Response) => void = () => {};
  const fetch = mockRequests({ poll: () => new Promise((resolve) => { finishPoll = resolve; }) });
  await mount();
  await click(credit()!);
  expect(fetch).toHaveBeenCalledWith(deviceStart, expect.objectContaining({ method: "POST" }));
  expect(container.querySelector(".pf-share-auth code")?.textContent).toBe("ABCD-EFGH");
  expect(container.querySelector(".pf-share-auth a")?.getAttribute("href")).toBe("https://github.com/login/device");
  expect(primary().disabled).toBe(true);
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  const signal = fetch.mock.calls.find(([path]) => path === devicePoll)?.[1].signal;
  expect(signal).not.toBe(fetch.mock.calls.find(([path]) => path === deviceStart)?.[1].signal);
  expect(signal?.aborted).toBe(false);
  await click(credit()!);
  expect(signal?.aborted).toBe(true);
  expect(container.querySelector(".pf-share-auth")).toBeNull();
  expect(primary().disabled).toBe(false);
  await act(async () => finishPoll(Response.json({ connected: true, login: "late-arrival" })));
  expect(credit()?.labels?.[0]?.textContent).toBe("GitHub 署名");
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true));
});

it("aborts a device start before a late code can reopen the authorization bar", async () => {
  let finishStart: (response: Response) => void = () => {};
  const fetch = mockRequests({ start: () => new Promise((resolve) => { finishStart = resolve; }) });
  await mount();
  await click(credit()!);
  expect(container.querySelector(".pf-share-auth [role=status]")?.textContent).toBe("正在连接 GitHub 获取授权码…");
  const signal = fetch.mock.calls.find(([path]) => path === deviceStart)?.[1].signal;
  await click(credit()!);
  expect(signal?.aborted).toBe(true);
  expect(container.querySelector(".pf-share-auth")).toBeNull();
  expect(primary().disabled).toBe(false);
  await act(async () => finishStart(Response.json({
    verification_uri: "https://github.com/login/device", device_code: "late", user_code: "LATE-CODE",
  })));
  expect(container.querySelector(".pf-share-auth")).toBeNull();
});

it("replaces the instant auth indicator with the device code once it arrives", async () => {
  let finishStart!: (response: Response) => void;
  mockRequests({ start: () => new Promise((resolve) => { finishStart = resolve; }) });
  await mount();
  await click(credit()!);
  expect(container.querySelector(".pf-share-auth-loading")?.textContent).toBe("正在连接 GitHub 获取授权码…");
  expect(container.querySelector(".pf-share-auth code")).toBeNull();
  await act(async () => finishStart(Response.json({
    verification_uri: "https://github.com/login/device", device_code: "device-code", user_code: "ABCD-EFGH",
    expires_in: 600, interval: 5,
  })));
  expect(container.querySelector(".pf-share-auth-loading")).toBeNull();
  expect(container.querySelector(".pf-share-auth code")?.textContent).toBe("ABCD-EFGH");
});

it.each([false, true])("offers in-place reauthorization after an attributed 401 (streaming: %s)", async (streaming) => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  const fetch = mockRequests({
    connected: true, share: () => streaming
      ? new Response(frame({ type: "error", status: 401, ...expired }), { headers: { "Content-Type": "text/event-stream" } })
      : Response.json(expired, { status: 401 }),
    poll: async () => Response.json({ status: "connected", connected: true, login: "new-alice" }),
  });
  await mount();
  await click(primary());
  expect(progressbar()).toBeNull();
  expect(alertText()).toBe("GitHub 授权已失效，请重新授权或取消勾选匿名分享");
  expect(credit()?.checked).toBe(true);
  expect(primary().disabled).toBe(true);
  await click(container.querySelector<HTMLButtonElement>(".pf-share-reauthorize")!);
  expect(container.querySelector(".pf-share-auth code")?.textContent).toBe("ABCD-EFGH");
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(fetch).toHaveBeenCalledWith(devicePoll, expect.anything());
  expect(credit()?.labels?.[0]?.textContent).toBe("@new-alice");
  expect(primary().disabled).toBe(false);
});

it("clears consent on attributed 401 and allows an anonymous retry", async () => {
  const fetch = mockRequests({
    connected: true,
    share: (init) => JSON.parse(String(init.body)).anonymous ? result() : Response.json(expired, { status: 401 }),
  });
  await mount(customGateway);
  await click(consent()!);
  await click(primary());
  expect(consent()?.checked).toBe(false);
  await click(credit()!);
  expect(alertText()).toBeUndefined();
  await click(consent()!);
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true, true));
});

it("offers anonymous sharing after GitHub expiry when OAuth is unconfigured", async () => {
  const fetch = mockRequests({
    connected: true, configured: false,
    share: (init) => JSON.parse(String(init.body)).anonymous ? result() : Response.json(expired, { status: 401 }),
  });
  await mount();
  await click(primary());
  expect(alertText()).toBe("GitHub 授权已失效，可直接匿名分享");
  expect(credit()).toBeNull();
  expect(container.querySelector(".pf-share-reauthorize")).toBeNull();
  expect(primary().disabled).toBe(false);
  await click(primary());
  expect(fetch).toHaveBeenCalledWith(sharePath, payload(true));
});

it.each([
  {
    versionAction: "same" as const, existingVersion: "v2", badge: "同版本", gateway: officialGateway,
    message: "社区书库已收录该版本，无需重复上传；若论文后续发布新版本，更新后再分享即可。",
  },
  {
    versionAction: "downgrade" as const, existingVersion: "v3", badge: "社区已有 v3", gateway: officialGateway,
    message: "社区书库已有更新版本（v3），无需上传旧版本。",
  },
  {
    versionAction: "downgrade" as const, existingVersion: null, badge: "社区已有 更新版本", gateway: "",
    message: "社区书库已有更新版本（更新版本），无需上传旧版本。",
  },
])("closes a $versionAction preview with community version $existingVersion without submitting", async ({
  versionAction, existingVersion, badge, gateway, message,
}) => {
  const fetch = mockRequests({ connected: true, preview: {
    version_action: versionAction, existing_community_version: existingVersion,
    stripped_private_counts: { annotations: 3, chats: 0 },
  } });
  const onClose = vi.fn();
  await mount(gateway, onClose);
  expect(card().querySelector(".pf-share-badge")?.textContent).toBe(badge);
  expect(card().textContent).toContain("已过滤 3 条笔记");
  expect(card().textContent).not.toContain("段对话");
  expect(card().nextElementSibling?.getAttribute("role")).toBe("status");
  expect(card().nextElementSibling?.textContent?.trim()).toBe(message);
  expect(credit()).toBeNull();
  expect(container.textContent).not.toContain("配置 HTTPS 提交网关");
  expect(primary().textContent).toBe("完成");
  expect(primary().disabled).toBe(false);
  expect(fetch.mock.calls.filter(([, init]) => init.method === "POST").map(([path]) => path)).toEqual([previewPath]);
  const requestCount = fetch.mock.calls.length;
  await click(primary());
  expect(onClose).toHaveBeenCalledOnce();
  expect(fetch).toHaveBeenCalledTimes(requestCount);
});

it("warns and polls while dual PDF is generating, then clears once ready", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  let previewCalls = 0;
  const fetch = vi.fn(async (path: string) => {
    if (path === previewPath) {
      previewCalls += 1;
      return Response.json({
        eligible: true, arxiv_version: "v1", version_action: "new",
        estimated_size_bytes: (previewCalls === 1 ? 1.2 : 3.8) * 1024 ** 2,
        stripped_private_counts: { annotations: 0, chats: 0 },
        dual_pdf_status: previewCalls === 1 ? "generating" : "ready",
      });
    }
    if (path === "/api/community/github/status") {
      return Response.json({ connected: false, login: null, avatar_url: null, oauth_configured: true });
    }
    throw new Error(`Unexpected fetch: ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  await mount();
  expect(container.querySelector('.pf-share-notice[data-state="generating"]')?.textContent)
    .toContain("双语 PDF 正在后台生成");
  expect(card().querySelector(".pf-share-size")?.textContent).toBe("1.2 MB");
  expect(primary().disabled).toBe(false);

  await act(async () => vi.advanceTimersByTimeAsync(4000));
  expect(previewCalls).toBe(2);
  expect(container.querySelector(".pf-share-notice")).toBeNull();
  expect(card().querySelector(".pf-share-size")?.textContent).toBe("3.8 MB");

  // Stops polling once dual PDF is ready.
  await act(async () => vi.advanceTimersByTimeAsync(8000));
  expect(previewCalls).toBe(2);
});

it("shows a non-blocking notice without polling when dual PDF is missing", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const fetch = mockRequests({ preview: { dual_pdf_status: "missing" } });
  await mount();
  expect(container.querySelector('.pf-share-notice[data-state="missing"]')?.textContent)
    .toContain("当前未生成双语 PDF");
  expect(primary().disabled).toBe(false);
  await act(async () => vi.advanceTimersByTimeAsync(8000));
  expect(fetch.mock.calls.filter(([path]) => path === previewPath)).toHaveLength(1);
});

it("hides dual PDF notices when the community edition already covers this version", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const fetch = mockRequests({ preview: { version_action: "same", dual_pdf_status: "generating" } });
  await mount();
  expect(container.querySelector(".pf-share-notice")).toBeNull();
  await act(async () => vi.advanceTimersByTimeAsync(8000));
  expect(fetch.mock.calls.filter(([path]) => path === previewPath)).toHaveLength(1);
});
