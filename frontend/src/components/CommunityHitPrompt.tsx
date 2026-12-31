import { useState } from "react";
import { api } from "../lib/api";
import { communityVersion, type CommunityImported } from "../lib/community";
import type { CommunityCheckItem } from "../types/community";
import { ChromeButton, PopoverSurface } from "./MotionSurfaces";

export function CommunityHitPrompt({ hit, onImported, onParse }: {
  hit: CommunityCheckItem;
  onImported: CommunityImported;
  onParse: () => void;
}) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const contributor = hit.contributor ? `@${hit.contributor}` : "匿名提交";
  const details = [communityVersion(hit.arxiv_version), contributor].filter(Boolean).join(" · ");
  const slug = hit.slug;
  if (!slug) return null;
  return <PopoverSurface className="pf-community-hit" offsetY={-3}>
    <span>社区已有精读版{details && `（${details}）`}</span>
    <div className="pf-community-actions">
      <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-soft" disabled={pending} onClick={async () => {
        setPending(true);
        setError("");
        try {
          await onImported(await api.importCommunity(slug));
        } catch (err) {
          setError(err instanceof Error ? err.message : "社区导入失败");
        } finally {
          setPending(false);
        }
      }}>{pending ? "正在导入…" : "1 秒免费导入"}</ChromeButton>
      <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-ghost" disabled={pending} onClick={onParse}>自行解析</ChromeButton>
    </div>
    {error && <small role="alert" className="pf-community-error">{error}</small>}
  </PopoverSurface>;
}
