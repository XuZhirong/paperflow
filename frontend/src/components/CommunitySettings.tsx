import { Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { parseNotesBackup } from "../lib/notesBackup";
import { exportBackupJson, importBackupJson, publicStore } from "../lib/publicStore";
import { getCustomSource, getGatewayUrl, getOfficialDataUrl, setCustomSource } from "../lib/runtime";
import type { Settings } from "../types/api";
import type { CommunityGithubStatus } from "../types/community";
import { GlassDialog } from "./GlassDialog";
import { ChromeButton } from "./MotionSurfaces";
import { SegmentedControl } from "./SegmentedControl";

type Toast = (kind: "info" | "success" | "error", text: string) => void;

function downloadBackup(json: string) {
  const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "paperflow-notes-backup.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function PublicSettings({ onClose, onSourceChanged, onBackupImported, onToast }: {
  onClose: () => void;
  onSourceChanged?: () => Promise<void>;
  onBackupImported?: () => Promise<void>;
  onToast: Toast;
}) {
  const [stats, setStats] = useState({ notes: 0, reading: 0 });
  const [source, setSource] = useState(getCustomSource() ?? "");
  const [mode, setMode] = useState<"merge" | "replace">("merge");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const customSource = getCustomSource();

  async function refreshStats() {
    const [states, notes] = await Promise.all([publicStore.listStates(), publicStore.listAnnotations()]);
    setStats({ notes: notes.length, reading: states.filter((state) => state.last_opened_at || state.reading_status !== "unread" || state.reading_progress > 0).length });
  }

  useEffect(() => { void refreshStats().catch(() => setError("无法读取个人数据")); }, []);

  async function updateSource(value: string | null) {
    const previous = getCustomSource();
    setBusy(true);
    setError("");
    try {
      setCustomSource(value);
      try {
        await onSourceChanged?.();
      } catch {
        setCustomSource(previous);
        throw new Error("无法读取该数据源的社区目录");
      }
      setSource(getCustomSource() ?? "");
      onToast("success", value ? "已切换社区数据源" : "已恢复默认数据源");
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法切换数据源");
    } finally {
      setBusy(false);
    }
  }

  return <GlassDialog title="设置" close={onClose} busy={busy}>
    <section className="pf-community-fields">
      <h3 className="pf-settings-group-title">个人数据与备份</h3>
      <p>{stats.notes} 条笔记与高亮 · {stats.reading} 篇阅读记录</p>
      <div className="pf-community-actions">
        <ChromeButton type="button" className="pf-btn pf-btn-soft pf-btn-xs" disabled={busy} onClick={async () => {
          try { downloadBackup(await exportBackupJson()); }
          catch { setError("无法导出备份"); }
        }}>导出 JSON 备份</ChromeButton>
        <ChromeButton type="button" className="pf-btn pf-btn-xs pf-community-secondary" disabled={busy}
          onClick={() => file.current?.click()}><Upload size={13} aria-hidden="true" />导入备份</ChromeButton>
        <input ref={file} hidden type="file" accept=".json,application/json" onChange={async (event) => {
          const selected = event.target.files?.[0];
          event.target.value = "";
          if (!selected) return;
          if (mode === "replace" && !window.confirm("用这份备份替换此浏览器的阅读记录和笔记？")) return;
          setBusy(true);
          setError("");
          try {
            await importBackupJson(await selected.text(), mode);
            await refreshStats();
            await onBackupImported?.();
            onToast("success", "备份已导入");
          } catch (err) {
            setError(err instanceof Error ? err.message : "无法导入备份");
          } finally {
            setBusy(false);
          }
        }} />
      </div>
      <div className="pf-community-backup-mode">
        <span>导入方式</span>
        <SegmentedControl id="backup-mode" label="备份导入方式" value={mode} onChange={setMode}
          options={[{ value: "merge", label: "合并", disabled: busy }, { value: "replace", label: "替换", disabled: busy }]} />
      </div>
    </section>
    <section className="pf-community-fields pf-community-section">
      <h3 className="pf-settings-group-title">社区数据源</h3>
      <p>{customSource ? "自定义数据源" : "官方默认源"}</p>
      <form className="pf-community-fields" onSubmit={(event) => { event.preventDefault(); void updateSource(source); }}>
        <input className="pf-input" type="url" aria-label="自定义社区数据源" placeholder="https://data.your-domain.com/published"
          value={source} disabled={busy} onChange={(event) => setSource(event.target.value)} />
        <div className="pf-community-actions">
          <ChromeButton type="submit" className="pf-btn pf-btn-soft pf-btn-xs" disabled={busy || source.trim() === (customSource ?? "")}>
            应用数据源
          </ChromeButton>
          {customSource && <ChromeButton type="button" className="pf-btn pf-btn-ghost pf-btn-xs" disabled={busy}
            onClick={() => void updateSource(null)}>恢复默认</ChromeButton>}
        </div>
      </form>
    </section>
    {error && <p className="pf-community-error" role="alert">{error}</p>}
  </GlassDialog>;
}

export function LocalCommunitySettings({ draft, onChange, onBackupImported, onToast }: {
  draft: Settings;
  onChange: (patch: Partial<Settings>) => void;
  onBackupImported?: () => Promise<void>;
  onToast: Toast;
}) {
  const [status, setStatus] = useState<CommunityGithubStatus>();
  const [error, setError] = useState(false);
  const [busy, setBusy] = useState(false);
  const [attempt, retry] = useState(0);
  const file = useRef<HTMLInputElement>(null);
  useEffect(() => {
    let active = true;
    void api.getCommunityGithubStatus().then((value) => { if (active) setStatus(value); }, () => {
      if (active) setError(true);
    });
    return () => { active = false; };
  }, [attempt]);

  return <div className="pf-community-fields">
    <label className="pf-community-field">社区数据源
      <input className="pf-input" value={draft.community_source_url ?? ""}
        placeholder={`例如 ${getOfficialDataUrl() || "https://data.your-domain.com/published"}`}
        onChange={(event) => onChange({ community_source_url: event.target.value })} />
    </label>
    <label className="pf-community-field">社区提交网关
      <input className="pf-input" value={draft.community_gateway_url ?? ""}
        placeholder={`例如 ${getGatewayUrl() || "https://gw.your-domain.com"}`}
        onChange={(event) => onChange({ community_gateway_url: event.target.value })} />
    </label>
    <div className="pf-community-actions">
      <span>GitHub {status?.connected ? `· @${status.login}` : status ? "· 未连接" : error ? "· 状态暂不可用" : "· 正在查询"}</span>
      {error && <ChromeButton type="button" className="pf-btn pf-btn-ghost pf-btn-xs"
        onClick={() => { setError(false); retry(attempt + 1); }}>重试</ChromeButton>}
      {status?.connected && <ChromeButton type="button" className="pf-btn pf-btn-ghost pf-btn-xs" disabled={busy}
        onClick={async () => {
          setBusy(true);
          try { setStatus(await api.disconnectCommunityGithub()); }
          catch (err) { onToast("error", err instanceof Error ? err.message : "无法断开 GitHub"); }
          finally { setBusy(false); }
        }}>断开连接</ChromeButton>}
    </div>
    <div>
      <ChromeButton type="button" className="pf-btn pf-btn-soft pf-btn-xs" disabled={busy}
        onClick={() => file.current?.click()}>导入公开站笔记备份（JSON）</ChromeButton>
      <input ref={file} hidden type="file" accept=".json,application/json" onChange={async (event) => {
        const selected = event.target.files?.[0];
        event.target.value = "";
        if (!selected) return;
        setBusy(true);
        try {
          if (selected.size > 10 * 1024 * 1024) throw new Error("笔记备份超过 10 MB");
          const result = await api.importLibraryNotes(parseNotesBackup(await selected.text()));
          await onBackupImported?.();
          onToast("success", `导入 ${result.imported_annotations} 条笔记 · 更新 ${result.updated_papers} 篇进度${result.missing_papers ? ` · ${result.missing_papers} 篇未入库` : ""}`);
        } catch (err) {
          onToast("error", err instanceof Error ? err.message : "无法导入备份");
        } finally {
          setBusy(false);
        }
      }} />
    </div>
  </div>;
}
