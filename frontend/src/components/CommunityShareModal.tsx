import { ArrowUpRight } from "lucide-react";
import { GithubIcon } from "./GithubIcon";
import { useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import { communityVersion } from "../lib/community";
import { getGatewayUrl, normalizePublicSource } from "../lib/runtime";
import type { PaperSummary } from "../types/api";
import type { CommunityDeviceStart, CommunityGithubStatus, CommunitySharePreview, CommunityShareResult } from "../types/community";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { GlassDialog } from "./GlassDialog";
import { ChromeButton } from "./MotionSurfaces";

const VERSION_LABEL = { new: "New", upgrade: "Upgrade", same: "同版本", downgrade: "旧版本" };

function githubLink(raw: string): string | undefined {
  try {
    const url = new URL(raw);
    return url.origin === "https://github.com" && !url.username && !url.password ? url.href : undefined;
  } catch {
    return undefined;
  }
}

export function CommunityShareModal({ paper, gateway, onClose }: {
  paper: PaperSummary;
  gateway?: string;
  onClose: () => void;
}) {
  const [preview, setPreview] = useState<CommunitySharePreview>();
  const [github, setGithub] = useState<CommunityGithubStatus>();
  const [device, setDevice] = useState<CommunityDeviceStart>();
  const [submission, setSubmission] = useState<CommunityShareResult>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [copyError, setCopyError] = useState(false);
  const [consent, setConsent] = useState(false);
  const [confirmedCustom, setConfirmedCustom] = useState(false);
  const [attempt, retry] = useState(0);
  const validGateway = normalizePublicSource(gateway);
  const customGateway = Boolean(validGateway && (confirmedCustom || validGateway !== getGatewayUrl()));

  useEffect(() => {
    let active = true;
    void Promise.all([api.previewCommunityShare(paper.id), api.getCommunityGithubStatus()]).then(([data, status]) => {
      if (!active) return;
      setPreview(data);
      setGithub(status);
    }, (err: unknown) => { if (active) setError(err instanceof Error ? err.message : "暂时无法读取分享预览"); });
    return () => { active = false; };
  }, [paper.id, attempt]);

  useEffect(() => {
    if (!device) return;
    const controller = new AbortController();
    const expiresAt = Date.now() + device.expires_in * 1000;
    let timer: number;
    let interval = Math.max(1, device.interval);
    const end = (message: string) => { setDevice(undefined); setError(message); };
    const poll = async () => {
      if (Date.now() >= expiresAt) {
        end("授权码已过期，请重新获取");
        return;
      }
      try {
        const state = await api.pollCommunityGithubDevice(device.device_code, controller.signal);
        if (controller.signal.aborted) return;
        if (state.connected) {
          setGithub({ ...state, oauth_configured: true });
          setDevice(undefined);
        } else if (state.status === "expired_token" || state.status === "access_denied") {
          end(state.status === "expired_token" ? "授权码已过期，请重新获取" : "GitHub 授权未完成");
        } else {
          interval = Math.max(1, state.interval ?? (state.status === "slow_down" ? interval + 5 : interval));
          schedule();
        }
      } catch (err) {
        if (!controller.signal.aborted) end(err instanceof Error ? err.message : "暂时无法获取授权状态");
      }
    };
    function schedule() {
      timer = window.setTimeout(() => void poll(), Math.min(interval * 1000, Math.max(0, expiresAt - Date.now())));
    }
    schedule();
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [device]);

  async function connect() {
    setError("");
    setCopyError(false);
    setBusy(true);
    try {
      const next = await api.startCommunityGithubDevice();
      if (!githubLink(next.verification_uri)) throw new Error("无法打开 GitHub 授权地址");
      setDevice(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法启动 GitHub 授权");
    } finally {
      setBusy(false);
    }
  }

  async function share() {
    setError("");
    setBusy(true);
    try {
      setSubmission(await api.shareCommunity(paper.id, customGateway && consent));
    } catch (err) {
      if (err instanceof ApiError && err.status === 403 && !customGateway) {
        setConfirmedCustom(true);
      } else {
        setError(err instanceof Error ? err.message : "提交失败，请重试");
      }
    } finally {
      setBusy(false);
    }
  }

  const prLink = submission && githubLink(submission.pr_url);
  const verificationLink = device && githubLink(device.verification_uri);
  const mayShare = github?.connected && preview?.eligible && validGateway && preview.version_action !== "downgrade";
  const oauthUnavailable = github?.oauth_configured === false && !github.connected;
  const footer = submission ? <ChromeButton type="button" className="pf-btn pf-btn-soft" onClick={onClose}>完成</ChromeButton> :
    mayShare ? <ChromeButton type="button" className="pf-btn pf-btn-primary" disabled={busy || (customGateway && !consent)}
      onClick={() => void share()}>{busy ? "正在提交…" : "分享到社区"}</ChromeButton> :
    !preview && error ? <ChromeButton type="button" className="pf-btn pf-btn-soft"
      onClick={() => { setError(""); retry(attempt + 1); }}>重试</ChromeButton> :
    oauthUnavailable ? <ChromeButton type="button" className="pf-btn pf-community-secondary" onClick={onClose}>关闭</ChromeButton> :
    preview?.eligible && !github?.connected && github?.oauth_configured && !device ?
      <ChromeButton type="button" className="pf-btn pf-btn-primary" disabled={busy} onClick={() => void connect()}>
        <GithubIcon size={14} />{busy ? "正在获取…" : "连接 GitHub"}
      </ChromeButton> : undefined;

  return <GlassDialog title="分享到社区" close={onClose} busy={busy} footer={footer}>
    <p className="pf-community-paper-title">{paper.title_zh || paper.title}</p>
    {submission ? <>
      <p role="status">已提交，等待社区审核。</p>
      {prLink && <a className="pf-btn pf-btn-soft pf-community-link" href={prLink} target="_blank" rel="noopener noreferrer">
        查看 PR #{submission.pr_number} <ArrowUpRight size={14} />
      </a>}
    </> : preview && github ? !preview.eligible ? <p>{preview.reason || "这篇论文暂不可分享。"}</p> :
      oauthUnavailable ? <div className="pf-community-info">
        <p><strong>GitHub 授权尚未配置</strong></p>
        <p>在 <code>.env</code> 中设置 <code>PAPERFLOW_GITHUB_OAUTH_CLIENT_ID</code>，载入启动环境后重启本地服务。</p>
      </div> : !github.connected ? <>
        <p>仅 read:user 身份署名，零仓库写权限。</p>
        {device && verificationLink && <>
          <div className="pf-community-code pf-community-device">
            <code>{device.user_code}</code>
            <CopyFeedbackButton className="pf-btn pf-btn-xs pf-btn-ghost" text={device.user_code}
              onCopied={() => setCopyError(false)} onCopyError={() => setCopyError(true)}>复制授权码</CopyFeedbackButton>
          </div>
          {copyError && <small role="status">可选中授权码手动复制。</small>}
          <a className="pf-btn pf-btn-soft pf-community-link" href={verificationLink} target="_blank" rel="noopener noreferrer">
            前往 GitHub 授权 <ArrowUpRight size={14} />
          </a>
          <small role="status">等待 GitHub 授权…</small>
        </>}
      </> : <>
        <dl className="pf-community-facts">
          <dt>署名</dt><dd>@{github.login}</dd>
          <dt>版本</dt><dd>{[communityVersion(preview.arxiv_version), VERSION_LABEL[preview.version_action]].filter(Boolean).join(" · ")}</dd>
          <dt>预计体积</dt><dd>{preview.estimated_size_bytes >= 1024 ** 2
            ? `${(preview.estimated_size_bytes / 1024 ** 2).toFixed(1)} MB`
            : `${Math.ceil(preview.estimated_size_bytes / 1024)} KB`}</dd>
          <dt>剥离的个人数据</dt><dd>{preview.stripped_private_counts.annotations} 条笔记 · {preview.stripped_private_counts.chats} 段对话</dd>
        </dl>
        {preview.version_action === "downgrade" &&
          <p>社区已有更新版本 {communityVersion(preview.existing_community_version)}。</p>}
        {!validGateway && <p>请先在设置中配置 HTTPS 提交网关。</p>}
        {customGateway && <label className="pf-community-check">
          <input type="checkbox" checked={consent} disabled={busy} onChange={(event) => setConsent(event.target.checked)} />
          <span>允许将 GitHub 授权凭据发送到 <b>{new URL(validGateway!).host}</b></span>
        </label>}
      </> : !error && <p role="status">正在读取分享预览…</p>}
    {error && <p role="alert" className="pf-community-error">{error}</p>}
  </GlassDialog>;
}
