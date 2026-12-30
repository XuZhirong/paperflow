import { useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { getGithubRepo } from "../lib/runtime";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { GlassDialog } from "./GlassDialog";

export function LocalDeployModal({ onClose }: { onClose: () => void }) {
  const repo = `https://github.com/${getGithubRepo()}`;
  const guide = `${repo}/blob/main/docs/install-for-ai.md`;
  const intro = "请在这台电脑上部署 PaperFlow。先阅读";
  const instructions = "按文档使用已验证的发布包安装，启动本地服务并打开阅读页面。需要 API Key 时请让我在界面里填写。";
  const prompt = `${intro}\n${guide}\n${instructions}`;
  const [feedback, setFeedback] = useState("");
  return <GlassDialog title="本地部署" close={onClose} footer={<>
    <a className="pf-btn pf-community-secondary" href={repo} target="_blank" rel="noopener noreferrer">GitHub <ArrowUpRight size={13} aria-hidden="true" /></a>
    <CopyFeedbackButton text={prompt} className="pf-btn pf-btn-primary" onCopied={() => setFeedback("已复制")}
      onCopyError={() => setFeedback("无法访问剪贴板，可选中文字复制")}>复制安装指令</CopyFeedbackButton>
  </>}>
    <p>把这段指令交给你的 AI 编程助手。</p>
    <blockquote className="pf-community-code pf-deploy-prompt">
      <p>{intro}</p>
      <code className="pf-deploy-prompt-url" lang="en">{guide}</code>
      <p>{instructions}</p>
    </blockquote>
    {feedback && <small role="status">{feedback}</small>}
  </GlassDialog>;
}
