import { AlertCircle, ArrowUpRight, CheckCircle2, Loader2, Lock } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import { communityVersion } from "../lib/community";
import { normalizePublicSource } from "../lib/runtime";
import type { PaperSummary } from "../types/api";
import type { CommunityDeviceStart, CommunityGithubStatus, CommunitySharePreview, CommunityShareProgress, CommunityShareResult } from "../types/community";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { GithubIcon } from "./GithubIcon";
import { GlassDialog } from "./GlassDialog";
import { ChromeButton } from "./MotionSurfaces";
import { PaperOrgMark } from "./PaperCardParts";

const OFFICIAL_GATEWAY = "https://paperflow-api.nowlab.app";
const DISCONNECTED = { connected: false, login: null, avatar_url: null, oauth_configured: true };
const INITIAL_SHARE_PROGRESS: CommunityShareProgress = { phase: "export", label: "正在打包正文、图表与 PDF…", progress: 0.04 };
const MEGABYTE = 1024 ** 2;

function formatBytes(bytes: number, unit: "MB" | "KB"): string {
  return unit === "MB" ? (bytes / MEGABYTE).toFixed(1) : String(Math.ceil(bytes / 1024));
}

function githubLink(raw: string): string | undefined {
  try {
    const url = new URL(raw);
    return url.origin === "https://github.com" && !url.username && !url.password ? url.href : undefined;
  } catch {
    return undefined;
  }
}

function versionLabel(preview: CommunitySharePreview) {
  const version = communityVersion(preview.arxiv_version);
  switch (preview.version_action) {
    case "new": return version ? `${version} · 首发` : "首发";
    case "upgrade": return version ? `升级至 ${version}` : "版本升级";
    case "same": return "同版本";
    case "downgrade": return `社区已有 ${communityVersion(preview.existing_community_version) || "更新版本"}`;
  }
}

function ShareCard({ paper, preview }: { paper: PaperSummary; preview?: CommunitySharePreview }) {
  const translatedTitle = paper.title_zh?.trim();
  const org = paper.primary_org?.trim();
  const venue = paper.venue?.trim();
  const institution = org || venue;
  const secondaryVenue = org && venue !== org ? venue : null;
  const byline = [institution, secondaryVenue, paper.year].filter(Boolean).join(" · ");
  const reference = paper.arxiv_id ? `arXiv ${paper.arxiv_id}` : paper.doi ? `DOI\u00a0${paper.doi}` : null;
  const bytes = preview?.estimated_size_bytes ?? 0;
  const unit = bytes >= MEGABYTE ? "MB" : "KB";
  const size = `${formatBytes(bytes, unit)} ${unit}`;
  const { annotations, chats } = preview?.stripped_private_counts ?? { annotations: 0, chats: 0 };
  const stripped = [annotations ? `${annotations} 条笔记` : "", chats ? `${chats} 段对话` : ""].filter(Boolean).join(" · ");
  return <article className="pf-share-card">
    <div className="pf-share-card-top">
      <div className="pf-share-byline">
        <PaperOrgMark paper={paper} />
        {byline && <div className="pf-share-byline-text" title={byline}>
          {institution && <span className="pf-share-affiliation">{institution}</span>}
          {(secondaryVenue || paper.year) && <span className="pf-share-edition">
            {secondaryVenue && <span className="pf-share-venue">{secondaryVenue}</span>}
            {paper.year && <span className="pf-share-year">{secondaryVenue && " · "}{paper.year}</span>}
          </span>}
        </div>}
      </div>
      {preview?.eligible && <span className="pf-share-badge" data-version={preview.version_action}>
        {versionLabel(preview)}
      </span>}
    </div>
    <div className="pf-share-titles">
      <h3>{translatedTitle || paper.title}</h3>
      {translatedTitle && translatedTitle !== paper.title.trim() && <p lang="en">{paper.title}</p>}
    </div>
    {preview?.eligible && <div className="pf-share-card-meta">
      <span className="pf-share-file-meta">
        {reference && <span className="pf-share-reference">{reference}</span>}
        <span className="pf-share-size">{size}</span>
      </span>
      <span className="pf-share-privacy"><Lock size={12} />{stripped ? `已过滤 ${stripped}` : "不上传笔记与对话"}</span>
    </div>}
  </article>;
}

function ShareProgress({ progress }: { progress: CommunityShareProgress }) {
  const { phase, label, uploaded_bytes = 0, total_bytes = 0 } = progress;
  const fraction = Number.isFinite(progress.progress) ? Math.min(1, Math.max(0, progress.progress)) : 0;
  const pct = Math.round(fraction * 100);
  const unit = total_bytes >= MEGABYTE ? "MB" : "KB";
  const volume = phase === "upload" && total_bytes > 0
    ? `${formatBytes(uploaded_bytes, unit)} / ${formatBytes(total_bytes, unit)} ${unit} · ` : "";

  return <div className="pf-share-progress">
    <div className="pf-share-progress-meta">
      <span className="pf-share-progress-label">{label}</span>
      <span className="pf-share-progress-metric">{volume}{pct}%</span>
    </div>
    <div className="pf-share-progress-track" role="progressbar" aria-label={label}
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
      <div className="pf-share-progress-fill" style={{ transform: `scaleX(${fraction})` }} />
    </div>
  </div>;
}

export function CommunityShareModal({ paper, gateway, onClose }: {
  paper: PaperSummary;
  gateway?: string;
  onClose: () => void;
}) {
  const [preview, setPreview] = useState<CommunitySharePreview>();
  const [github, setGithub] = useState<CommunityGithubStatus>();
  const [attribution, setAttribution] = useState<boolean>();
  const [device, setDevice] = useState<CommunityDeviceStart>();
  const [submission, setSubmission] = useState<CommunityShareResult>();
  const [progress, setProgress] = useState<CommunityShareProgress>();
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [copyError, setCopyError] = useState(false);
  const [consent, setConsent] = useState(false);
  const [attempt, retry] = useState(0);
  const deviceRequest = useRef<AbortController | null>(null);
  const devicePolling = useRef<AbortController | null>(null);
  const shareRequest = useRef<AbortController | null>(null);
  const doneButton = useRef<HTMLButtonElement>(null);
  const validGateway = normalizePublicSource(gateway);
  const customGateway = Boolean(validGateway && validGateway !== OFFICIAL_GATEWAY);
  const useGithub = attribution ?? Boolean(github?.connected);
  const busy = progress !== undefined;
  const alreadyCovered = preview?.version_action === "same" || preview?.version_action === "downgrade";
  const covered = preview?.eligible && alreadyCovered;
  const eligible = !!preview?.eligible && !alreadyCovered && !!validGateway;
  const pollingDualPdf = eligible && !submission && !busy && preview?.dual_pdf_status === "generating";

  useEffect(() => {
    let active = true;
    void api.previewCommunityShare(paper.id).then((data) => {
      if (active) setPreview(data);
    }, (err: unknown) => {
      if (active) setError(err instanceof Error ? err.message : "暂时无法读取分享预览");
    });
    return () => { active = false; };
  }, [paper.id, attempt]);

  useEffect(() => {
    if (!pollingDualPdf) return;
    let active = true;
    let timer: number;
    const refresh = async () => {
      try {
        const next = await api.previewCommunityShare(paper.id);
        if (!active) return;
        setPreview(next);
        if (next.dual_pdf_status === "generating") {
          timer = window.setTimeout(() => void refresh(), 4000);
        }
      } catch (err) {
        if (!active) return;
        if (err instanceof ApiError && (err.status === 404 || err.status === 409)) return;
        timer = window.setTimeout(() => void refresh(), 4000);
      }
    };
    timer = window.setTimeout(() => void refresh(), 4000);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [pollingDualPdf, paper.id]);

  useEffect(() => {
    let active = true;
    void api.getCommunityGithubStatus().then((status) => {
      if (active) setGithub(status);
    }, () => {
      if (active) setGithub(DISCONNECTED);
    });
    return () => { active = false; };
  }, []);

  useEffect(() => () => {
    deviceRequest.current?.abort();
    shareRequest.current?.abort();
  }, []);
  useEffect(() => { setConsent(false); }, [validGateway]);
  useEffect(() => { if (submission) doneButton.current?.focus(); }, [submission]);

  useEffect(() => {
    if (!device) return;
    const controller = new AbortController();
    devicePolling.current = controller;
    const { signal } = controller;
    const expiresAt = Date.now() + device.expires_in * 1000;
    let timer: number;
    let interval = Math.max(1, device.interval);
    const end = (message: string) => { setDevice(undefined); setError(message); };
    const poll = async () => {
      if (signal.aborted) return;
      if (Date.now() >= expiresAt) {
        end("授权码已过期，请重新获取");
        return;
      }
      try {
        const state = await api.pollCommunityGithubDevice(device.device_code, signal);
        if (signal.aborted) return;
        if (state.connected && state.login) {
          setGithub({ connected: true, login: state.login, avatar_url: state.avatar_url, oauth_configured: true });
          setDevice(undefined);
        } else if (state.status === "expired_token" || state.status === "access_denied") {
          end(state.status === "expired_token" ? "授权码已过期，请重新获取" : "GitHub 授权未完成");
        } else {
          interval = Math.max(1, state.interval ?? (state.status === "slow_down" ? interval + 5 : interval));
          schedule();
        }
      } catch (err) {
        if (!signal.aborted) end(err instanceof Error ? err.message : "暂时无法获取授权状态");
      }
    };
    function schedule() {
      timer = window.setTimeout(() => void poll(), Math.min(interval * 1000, Math.max(0, expiresAt - Date.now())));
    }
    schedule();
    return () => {
      window.clearTimeout(timer);
      controller.abort();
      devicePolling.current = null;
    };
  }, [device]);

  function cancelAuthorization() {
    deviceRequest.current?.abort();
    deviceRequest.current = null;
    devicePolling.current?.abort();
    setStarting(false);
    setDevice(undefined);
    setCopyError(false);
  }

  async function connect() {
    const controller = new AbortController();
    deviceRequest.current?.abort();
    deviceRequest.current = controller;
    setError("");
    setCopyError(false);
    setStarting(true);
    try {
      const next = await api.startCommunityGithubDevice(controller.signal);
      if (controller.signal.aborted) return;
      if (!githubLink(next.verification_uri)) throw new Error("无法打开 GitHub 授权地址");
      setDevice(next);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "无法启动 GitHub 授权");
    } finally {
      if (deviceRequest.current === controller) {
        deviceRequest.current = null;
        setStarting(false);
      }
    }
  }

  function changeAttribution(checked: boolean) {
    setAttribution(checked);
    setConsent(false);
    setError("");
    if (!checked) cancelAuthorization();
    else if (!github?.connected) void connect();
  }

  async function share() {
    if (shareRequest.current) return;
    const controller = new AbortController();
    shareRequest.current = controller;
    const { signal } = controller;
    setError("");
    setProgress(INITIAL_SHARE_PROGRESS);
    try {
      const result = await api.shareCommunity(paper.id, {
        allowCustomGateway: customGateway && consent,
        anonymous: !useGithub,
        signal,
        onProgress: (event) => { if (!signal.aborted) setProgress(event); },
      });
      if (!signal.aborted) setSubmission(result);
    } catch (err) {
      if (signal.aborted) return;
      if (useGithub && err instanceof ApiError && err.status === 401) {
        const configured = github?.oauth_configured !== false;
        setAttribution(configured);
        setGithub({ ...DISCONNECTED, oauth_configured: configured });
        setConsent(false);
        setError(configured ? "GitHub 授权已失效，请重新授权或取消勾选匿名分享" : "GitHub 授权已失效，可直接匿名分享");
      } else {
        if (customGateway && err instanceof ApiError && err.status === 403 && err.code === "custom_gateway_approval_required") {
          setConsent(false);
        }
        setError(err instanceof Error ? err.message : "提交失败，请重试");
      }
    } finally {
      shareRequest.current = null;
      if (!signal.aborted) setProgress(undefined);
    }
  }

  const prLink = submission && githubLink(submission.pr_url);
  const verificationLink = device && githubLink(device.verification_uri);
  const awaitingGithub = useGithub && !github?.connected;
  const showCredit = eligible && github && (github.connected || github.oauth_configured !== false);
  const footer = submission || covered ? <>
    {submission && prLink && <a className="pf-btn pf-btn-ghost pf-share-pr" href={prLink} target="_blank" rel="noopener noreferrer">
      查看 PR #{submission.pr_number} <ArrowUpRight size={14} />
    </a>}
    <button type="button" ref={doneButton} className="pf-btn pf-btn-soft pf-share-cta pf-share-done" onClick={onClose}>完成</button>
  </> : <>
    {showCredit && <label className="pf-share-credit">
      <input type="checkbox" checked={useGithub} disabled={busy} onChange={(event) => changeAttribution(event.target.checked)} />
      <GithubIcon size={14} />
      <span>{github.login ? `@${github.login}` : "GitHub 署名"}</span>
    </label>}
    {!preview && error
      ? <ChromeButton type="button" className="pf-btn pf-btn-soft pf-share-cta"
        onClick={() => { setError(""); retry(attempt + 1); }}>重试</ChromeButton>
      : <button type="button" className="pf-btn pf-btn-primary pf-share-cta"
        disabled={busy || !github || !eligible || awaitingGithub || (customGateway && !consent)}
        onClick={() => void share()}>{busy ? "正在提交…" : "分享到社区"}</button>}
  </>;

  return <GlassDialog title="分享到社区" className="pf-share-modal" footerClassName="pf-share-foot"
    close={() => { cancelAuthorization(); onClose(); }} busy={busy} footer={footer}>
    <ShareCard paper={paper} preview={preview} />
    {progress && <ShareProgress progress={progress} />}
    {submission ? <p role="status" className="pf-share-success">
      <CheckCircle2 size={15} />已提交至社区审核，通过自动质检后上线
    </p> : <>
      {!preview && !error && <p role="status">正在读取分享预览…</p>}
      {preview && !preview.eligible && <p>{preview.reason || "这篇论文暂不可分享。"}</p>}
      {covered && <p role="status">
        {preview.version_action === "same"
          ? "社区书库已收录该版本，无需重复上传；若论文后续发布新版本，更新后再分享即可。"
          : `社区书库已有更新版本（${communityVersion(preview.existing_community_version) || "更新版本"}），无需上传旧版本。`}
      </p>}
      {preview?.eligible && !alreadyCovered && !validGateway && <p>请先在设置中配置 HTTPS 提交网关。</p>}
      {eligible && !busy && preview?.dual_pdf_status === "generating" && <p role="status" className="pf-share-notice" data-state="generating">
        <Loader2 size={13} className="pf-spin" aria-hidden="true" />
        <span>双语 PDF 正在后台生成，现在分享将不含双语 PDF；建议稍等片刻。</span>
      </p>}
      {eligible && !busy && preview?.dual_pdf_status === "missing" && <p role="status" className="pf-share-notice" data-state="missing">
        <AlertCircle size={13} aria-hidden="true" />
        <span>当前未生成双语 PDF，本次分享将仅包含精读与原版 PDF。</span>
      </p>}
      {awaitingGithub && starting && <div className="pf-share-auth">
        <p role="status" className="pf-share-auth-loading">
          <Loader2 size={14} className="pf-spin" aria-hidden="true" />
          <span>正在连接 GitHub 获取授权码…</span>
        </p>
      </div>}
      {awaitingGithub && !starting && device && verificationLink && <div className="pf-share-auth">
        <div className="pf-share-auth-controls">
          <code>{device.user_code}</code>
          <CopyFeedbackButton className="pf-btn pf-btn-xs pf-btn-ghost" text={device.user_code}
            onCopied={() => setCopyError(false)} onCopyError={() => setCopyError(true)}>复制</CopyFeedbackButton>
          <a className="pf-btn pf-btn-xs pf-btn-soft" href={verificationLink} target="_blank" rel="noopener noreferrer">
            前往 GitHub <ArrowUpRight size={13} />
          </a>
        </div>
        <p role="status" className="pf-share-auth-note">仅读取用户名，无仓库写权限 · 等待授权…</p>
        {copyError && <p role="status" className="pf-share-auth-note">可选中授权码手动复制。</p>}
      </div>}
      {eligible && github && customGateway && validGateway && <label className="pf-community-check pf-share-consent">
        <input type="checkbox" checked={consent} disabled={busy} onChange={(event) => setConsent(event.target.checked)} />
        <span>确认向自定义网关 <b>{new URL(validGateway).host}</b> 提交{useGithub && "（含 GitHub 署名验证）"}</span>
      </label>}
      {error && <p role="alert" className="pf-community-error">{error}</p>}
      {awaitingGithub && !starting && !device && github?.oauth_configured !== false &&
        <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-soft pf-share-reauthorize"
          onClick={() => void connect()}>重新授权</ChromeButton>}
    </>}
  </GlassDialog>;
}
