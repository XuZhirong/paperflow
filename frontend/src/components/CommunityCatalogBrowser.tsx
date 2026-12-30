import { Library } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { findCommunityPaper, type CommunityImported } from "../lib/community";
import { indexPaperInputs } from "../lib/paperOmni";
import { contributorLogin } from "../lib/publicDataSource";
import type { PaperSummary } from "../types/api";
import type { CommunityCatalogResponse } from "../types/community";
import { ChromeButton } from "./MotionSurfaces";
import { GlassSelect } from "./GlassSelect";
import { CommunityAttribution } from "./PaperCardParts";

export function CommunityCatalogBrowser({ papers, onImported, onOpenPaper, onOpenCommunitySettings }: {
  papers: readonly PaperSummary[];
  onImported: CommunityImported;
  onOpenPaper: (paperId: string) => void;
  onOpenCommunitySettings: () => void;
}) {
  const [catalog, setCatalog] = useState<CommunityCatalogResponse>();
  const [tag, setTag] = useState("");
  const [query, setQuery] = useState("");
  const [pending, setPending] = useState("");
  const [imported, setImported] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  const index = useMemo(() => indexPaperInputs(papers), [papers]);
  useEffect(() => {
    let active = true;
    void api.getCommunityCatalog().then((response) => { if (active) setCatalog(response); }, () => {
      if (active) setCatalog({ configured: true, reachable: false, items: [], error: null });
    });
    return () => { active = false; };
  }, [attempt]);

  if (!catalog) return <p role="status">正在读取社区书库…</p>;
  if (!catalog.configured) return <div className="pf-community-empty">
    <span className="pf-community-empty-icon"><Library size={18} aria-hidden="true" /></span>
    <div>
      <h3>尚未连接社区精读库</h3>
      <p>添加社区数据源后即可浏览论文。</p>
    </div>
    <ChromeButton type="button" className="pf-btn pf-btn-soft" onClick={onOpenCommunitySettings}>前往设置</ChromeButton>
  </div>;
  if (!catalog.reachable) return <div className="pf-community-actions">
    <span role="status">暂时无法连接社区书库</span>
    <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-soft" onClick={() => { setCatalog(undefined); retry(attempt + 1); }}>重试</ChromeButton>
  </div>;
  const search = query.trim().toLowerCase();
  const tags = [...new Set(catalog.items.flatMap((item) => item.tags ?? []))].sort();
  const items = catalog.items.filter((item) => (!tag || item.tags?.includes(tag)) && [item.title, item.title_zh, item.canonical_key,
    ...item.authors ?? [], ...item.tags ?? [], contributorLogin(item)].filter(Boolean).join(" ").toLowerCase().includes(search));
  return <>
    <div className="pf-community-actions">
      <input className="pf-input pf-community-catalog-search" type="search" aria-label="搜索社区精读库"
        placeholder="搜索标题、作者或主题" value={query} onChange={(event) => setQuery(event.target.value)} />
      {tags.length > 0 && <GlassSelect label="主题" value={tag} onChange={setTag} appearance="paper"
        options={[{ value: "", label: "全部主题" }, ...tags.map((value) => ({ value, label: value }))]} />}
    </div>
    {error && <p role="alert" className="pf-community-error">{error}</p>}
    {items.length ? <ul className="pf-community-list">
      {items.map((item) => {
        const existing = imported[item.slug] ?? findCommunityPaper(item, index)?.id;
        return <li key={item.slug}>
          <div className="pf-community-edition">
            <strong>{item.title_zh || item.title}</strong>
            <CommunityAttribution handle={contributorLogin(item)} />
          </div>
          {existing ? <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-ghost"
            onClick={() => onOpenPaper(existing)}>已在书库</ChromeButton> :
            <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-soft" disabled={Boolean(pending)} onClick={async () => {
              setPending(item.slug);
              setError("");
              try {
                const result = await api.importCommunity(item.slug);
                setImported((current) => ({ ...current, [item.slug]: result.paper_id }));
                await onImported(result, false);
              } catch (err) {
                setError(err instanceof Error ? err.message : "导入失败");
              } finally {
                setPending("");
              }
            }}>{pending === item.slug ? "正在导入…" : "1 秒免费导入"}</ChromeButton>}
        </li>;
      })}
    </ul> : <p role="status">没有匹配的论文</p>}
  </>;
}
