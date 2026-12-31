import { isPublicMode } from "../lib/runtime";
import { LocalCommunitySettings, PublicSettings } from "./CommunitySettings";
import { ModalSurface } from "./MotionSurfaces";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { useIsPresent } from "motion/react";
import {
  Bookmark,
  Check,
  ChevronRight,
  Edit3,
  Eye,
  EyeOff,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import { buildBookmarkletHref, scrollBehaviorPref } from "../lib/domUtils";
import { displayCategoryLabel, GLOSSARY_CATEGORIES } from "../lib/labels";
import type {
  GlossaryCategory,
  GlossaryTerm,
  ModelInfo,
  ModelTestRequest,
  Settings,
  SettingsUpdate,
} from "../types/api";
import { ModelCombobox } from "./ModelCombobox";
import { NumberStepper } from "./NumberStepper";
import { GlassSelect } from "./GlassSelect";
import { SegmentedControl } from "./SegmentedControl";

const MODEL_LIST_CACHE = new Map<string, ModelInfo[]>();
const GLOSSARY_OPTIONS = GLOSSARY_CATEGORIES.map((value) => ({ value, label: displayCategoryLabel(value) }));

function simpleKeyHash(secret: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < secret.length; i += 1) {
    h ^= secret.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16);
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, "");
}

type ModelCacheCredential =
  | { mode: "saved"; preview?: string | null }
  | { mode: "custom"; input: string }
  | { mode: "none" };

function buildModelCacheKey(baseUrl: string, cred: ModelCacheCredential): string {
  const normalizedUrl = normalizeBaseUrl(baseUrl);
  if (cred.mode === "saved") {
    return `${normalizedUrl}::saved:${cred.preview ?? ""}`;
  }
  if (cred.mode === "custom") {
    return `${normalizedUrl}::custom:${simpleKeyHash(cred.input.trim())}`;
  }
  return `${normalizedUrl}::noauth`;
}

function resolveModelCacheCredential(
  draftBaseUrl: string,
  savedSettings: Settings,
  apiKeyInput: string,
  clearApiKey: boolean,
): ModelCacheCredential {
  const trimmedInput = apiKeyInput.trim();
  if (trimmedInput) return { mode: "custom", input: trimmedInput };
  if (clearApiKey) return { mode: "none" };
  const savedUrl = normalizeBaseUrl(savedSettings.base_url);
  if (savedSettings.api_key_configured && savedUrl && normalizeBaseUrl(draftBaseUrl) === savedUrl) {
    return { mode: "saved", preview: savedSettings.api_key_preview };
  }
  return { mode: "none" };
}

const STAGE_MODEL_ROWS: ReadonlyArray<{
  key: "prescan_model" | "translate_model" | "polish_model" | "companion_model" | "fallback_model";
  label: string;
  hint: string;
}> = [
  { key: "prescan_model", label: "预扫描与元数据", hint: "提取术语、摘要与卡片评分" },
  { key: "translate_model", label: "正文翻译", hint: "段落初译与公式排版保持" },
  { key: "polish_model", label: "全文润色", hint: "二次润色表达与术语统一" },
  { key: "companion_model", label: "深度解读与助手", hint: "右侧解读、可视化与公式问答" },
  { key: "fallback_model", label: "异常备用", hint: "主模型异常时自动回退" },
];

interface SettingsGlossaryModalProps {
  open: boolean;
  initialTab: "settings" | "glossary";
  initialSection?: "community";
  settings: Settings;
  clientToken: string;
  onClose: () => void;
  onSourceChanged?: () => Promise<void>;
  onBackupImported?: () => Promise<void>;
  onSettingsSaved: (next: Settings) => void;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
}

export function SettingsGlossaryModal(props: SettingsGlossaryModalProps) {
  return isPublicMode() ? (props.open && <PublicSettings {...props} />) : <LocalSettingsGlossaryModal {...props} />;
}

function LocalSettingsGlossaryModal({
  open,
  initialTab,
  initialSection,
  settings,
  clientToken,
  onClose,
  onSettingsSaved,
  onBackupImported,
  onToast,
}: SettingsGlossaryModalProps) {
  const [tab, setTab] = useState<"settings" | "glossary">(initialTab);
  const [draft, setDraft] = useState<Settings>(settings);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [clearApiKey, setClearApiKey] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [communityOpen, setCommunityOpen] = useState(initialSection === "community");
  const communitySummaryRef = useRef<HTMLElement | null>(null);
  const [showKey, setShowKey] = useState(false);
  const [saving, setSaving] = useState(false);
  const [models, setModels] = useState<ModelInfo[]>(() => {
    const cred = resolveModelCacheCredential(settings.base_url, settings, "", false);
    return MODEL_LIST_CACHE.get(buildModelCacheKey(settings.base_url, cred)) ?? [];
  });
  const [testingConn, setTestingConn] = useState(false);
  const advancedSectionRef = useRef<HTMLDivElement | null>(null);
  const advancedCollapseInnerRef = useRef<HTMLDivElement | null>(null);
  const testReqIdRef = useRef(0);
  const prevOpenRef = useRef(false);

  // Glossary state
  const [terms, setTerms] = useState<GlossaryTerm[]>([]);
  const [loadingTerms, setLoadingTerms] = useState(false);
  const [catFilter, setCatFilter] = useState<"ALL" | GlossaryCategory>("ALL");
  const [termSearch, setTermSearch] = useState("");
  const [newSource, setNewSource] = useState("");
  const [newTarget, setNewTarget] = useState("");
  const [newCategory, setNewCategory] = useState<GlossaryCategory>("Custom");
  const [newKeepEn, setNewKeepEn] = useState(true);
  const [editingTermId, setEditingTermId] = useState<number | null>(null);
  const [editTarget, setEditTarget] = useState("");
  const [editKeepEn, setEditKeepEn] = useState(true);
  const [editCategory, setEditCategory] = useState<GlossaryCategory>("Custom");
  const [editNote, setEditNote] = useState("");

  useEffect(() => {
    if (!prevOpenRef.current && open) {
      testReqIdRef.current += 1;
      setTestingConn(false);
      setTab(initialTab);
      setDraft(settings);
      setApiKeyInput("");
      setClearApiKey(false);
      setShowKey(false);
      setAdvancedOpen(false);
      setCommunityOpen(initialSection === "community");
      const cred = resolveModelCacheCredential(settings.base_url, settings, "", false);
      const cached = MODEL_LIST_CACHE.get(buildModelCacheKey(settings.base_url, cred));
      setModels(cached ?? []);
    }
    prevOpenRef.current = open;
  }, [open, initialTab, initialSection, settings]);

  const present = useIsPresent();
  useEffect(() => {
    if (!open || !present || initialSection !== "community") return;
    const summary = communitySummaryRef.current;
    summary?.scrollIntoView?.({ block: "start" });
    summary?.focus({ preventScroll: true });
  }, [open, present, initialSection]);

  useEffect(() => {
    if (!open || !present) return;
    const cred = resolveModelCacheCredential(draft.base_url, settings, apiKeyInput, clearApiKey);
    const cached = MODEL_LIST_CACHE.get(buildModelCacheKey(draft.base_url, cred));
    setModels(cached ?? []);
  }, [open, present, draft.base_url, settings, apiKeyInput, clearApiKey]);

  // Prevent keyboard Tab focus from entering collapsed Advanced inputs while preserving smooth animation
  useEffect(() => {
    const el = advancedCollapseInnerRef.current as (HTMLDivElement & { inert?: boolean }) | null;
    if (el) {
      el.inert = !advancedOpen;
    }
  }, [advancedOpen, open, tab]);

  useEffect(() => {
    if (!advancedOpen) return;
    const timer = window.setTimeout(() => {
      advancedSectionRef.current?.scrollIntoView({
        behavior: scrollBehaviorPref(),
        block: "nearest",
      });
    }, 220);
    return () => window.clearTimeout(timer);
  }, [advancedOpen]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        // When a ModelCombobox dropdown is open, let it handle Escape exclusively
        if (document.querySelector(':is([data-pf-combobox-open="true"], .pf-glass-select-list):not([inert])')) {
          return;
        }
        e.preventDefault();
        e.stopImmediatePropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, onClose, present]);

  useEffect(() => {
    if (!open || tab !== "glossary") return;
    setLoadingTerms(true);
    api
      .listGlossary()
      .then((list) => setTerms(list))
      .catch((err) =>
        onToast("error", `读取专有名词失败：${err instanceof Error ? err.message : "请稍后重试"}`),
      )
      .finally(() => setLoadingTerms(false));
  }, [open, tab, onToast]);

  const bookmarkletHref = useMemo(() => {
    const origin =
      typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8765";
    return buildBookmarkletHref(origin, clientToken);
  }, [clientToken]);

  // React 19 neutralizes JSX `href="javascript:..."` into a throw stub; set imperatively so
  // dragging the button onto the browser bookmarks bar carries the real shortcut URL.
  const bookmarkletLinkRef = useRef<HTMLAnchorElement | null>(null);
  useEffect(() => {
    if (!open || tab !== "settings") return;
    const el = bookmarkletLinkRef.current;
    if (el) {
      el.setAttribute("href", bookmarkletHref);
    }
  }, [open, tab, bookmarkletHref]);

  const filteredTerms = useMemo(() => {
    const q = termSearch.trim().toLowerCase();
    return terms.filter((t) => {
      if (catFilter !== "ALL" && t.category !== catFilter) return false;
      if (!q) return true;
      return (
        t.source.toLowerCase().includes(q) ||
        t.target.toLowerCase().includes(q) ||
        t.note.toLowerCase().includes(q)
      );
    });
  }, [terms, catFilter, termSearch]);

  if (!open) return null;

  const savedBaseUrl = normalizeBaseUrl(settings.base_url);
  const draftBaseUrl = normalizeBaseUrl(draft.base_url);
  const sameBaseUrlAsSaved = Boolean(savedBaseUrl) && draftBaseUrl === savedBaseUrl;
  const switchedBaseUrlWithoutKey =
    settings.api_key_configured && !clearApiKey && !apiKeyInput.trim() && Boolean(draftBaseUrl) && !sameBaseUrlAsSaved;

  const handleTestAndFetchModels = async () => {
    const reqId = ++testReqIdRef.current;
    const normalizedUrl = normalizeBaseUrl(draft.base_url);
    if (!normalizedUrl) {
      onToast("error", "请先填写接口地址");
      return;
    }
    const trimmedInput = apiKeyInput.trim();
    const payload: ModelTestRequest = { base_url: normalizedUrl };
    if (trimmedInput) {
      payload.api_key = trimmedInput;
    } else if (clearApiKey) {
      payload.api_key = "";
    } else if (settings.api_key_configured && sameBaseUrlAsSaved) {
      // Omit api_key so backend safely falls back to the stored key for the saved base_url.
    } else {
      payload.api_key = "";
    }

    const cred = resolveModelCacheCredential(normalizedUrl, settings, apiKeyInput, clearApiKey);
    const cacheKey = buildModelCacheKey(normalizedUrl, cred);
    setTestingConn(true);
    try {
      // Dry-run connection test with draft credentials — NEVER mutates saved settings!
      const list = await api.testModels(payload);
      if (testReqIdRef.current !== reqId) return;
      MODEL_LIST_CACHE.set(cacheKey, list);
      setModels(list);
      onToast("success", `连接成功，已获取 ${list.length} 个可用模型`);
    } catch (err) {
      if (testReqIdRef.current !== reqId) return;
      if (switchedBaseUrlWithoutKey) {
        onToast("error", "已切换接口地址，请填写新服务商的 API Key 后再测试（本地免密接口除外）");
      } else {
        onToast(
          "error",
          `连接失败：${err instanceof Error ? err.message : "请检查接口地址与 API Key"}`,
        );
      }
    } finally {
      if (testReqIdRef.current === reqId) {
        setTestingConn(false);
      }
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const {
        theme: _omitTheme,
        api_key_configured: _omitConfigured,
        api_key_preview: _omitPreview,
        ...rest
      } = draft;
      const trimmedInput = apiKeyInput.trim();
      const patch: SettingsUpdate = {
        ...rest,
        base_url: draft.base_url.trim(),
      };
      if (trimmedInput) {
        patch.api_key = trimmedInput;
      } else if (clearApiKey || switchedBaseUrlWithoutKey) {
        patch.api_key = "";
      }
      const updated = await api.updateSettings(patch);
      setApiKeyInput("");
      setClearApiKey(false);
      setShowKey(false);
      onSettingsSaved(updated);
      onToast("success", "设置已保存");
      onClose();
    } catch (err) {
      onToast("error", `保存失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      setSaving(false);
    }
  };

  const handleAddTerm = async (e: React.FormEvent) => {
    e.preventDefault();
    const src = newSource.trim();
    if (!src) return;
    try {
      const created = await api.createGlossaryTerm({
        category: newCategory,
        source: src,
        target: newKeepEn ? "" : newTarget.trim(),
        keep_english: newKeepEn,
        enabled: true,
      });
      setTerms((prev) => [created, ...prev.filter((t) => t.id !== created.id)]);
      setNewSource("");
      setNewTarget("");
      onToast("success", `已添加专有名词：${created.source}`);
    } catch (err) {
      onToast("error", `添加失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    }
  };

  const toggleCategoryEnabled = (cat: GlossaryCategory) => {
    setDraft((prev) => {
      const exists = prev.enabled_glossary_categories.includes(cat);
      const nextCats = exists
        ? prev.enabled_glossary_categories.filter((c) => c !== cat)
        : [...prev.enabled_glossary_categories, cat];
      return { ...prev, enabled_glossary_categories: nextCats };
    });
  };

  return (
    <ModalSurface
      className={`pf-modal ${tab === "settings" ? "settings-auto" : "wide"}`}
      panelStyle={tab === "glossary" ? { maxWidth: 760 } : undefined}
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="设置与专有名词"
    >
        <div className="pf-modal-head">
          <SegmentedControl id="settings-tabs" label="设置标签页" tabs value={tab} onChange={setTab}
            options={[{ value: "settings", label: "常规设置" }, { value: "glossary", label: "专有名词" }]} />

          <button type="button" className="pf-icon-btn" onClick={onClose} aria-label="关闭设置">
            <X size={15} />
          </button>
        </div>

        {tab === "settings" ? (
          <form
            onSubmit={handleSaveSettings}
            style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}
          >
            <div className="pf-modal-body">
              {/* 1. AI Model Connection */}
              <section className="pf-settings-group">
                <div className="pf-settings-group-head">
                  <span className="pf-settings-group-title">AI 模型连接</span>
                  <button
                    type="button"
                    className="pf-btn pf-btn-soft pf-btn-xs"
                    disabled={testingConn}
                    onClick={() => void handleTestAndFetchModels()}
                  >
                    {testingConn ? (
                      <Loader2 size={12} className="pf-spin" />
                    ) : (
                      <RefreshCw size={12} />
                    )}
                    <span>测试连接并获取模型</span>
                  </button>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
                  <div>
                    <label
                      style={{
                        display: "block",
                        fontSize: 12,
                        color: "var(--pf-text-secondary)",
                        marginBottom: 5,
                      }}
                    >
                      接口地址
                    </label>
                    <input
                      className="pf-input"
                      value={draft.base_url}
                      onChange={(e) => setDraft({ ...draft, base_url: e.target.value })}
                      placeholder="https://api.openai.com/v1"
                    />
                  </div>
                  <div>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 5 }}>
                      <label
                        htmlFor="pf-settings-api-key"
                        style={{
                          display: "block",
                          fontSize: 12,
                          color: "var(--pf-text-secondary)",
                        }}
                      >
                        API Key
                      </label>
                      {settings.api_key_configured && !apiKeyInput && (
                        clearApiKey ? (
                          <button
                            type="button"
                            className="pf-micro-action"
                            onClick={() => setClearApiKey(false)}
                          >
                            撤销清除
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="pf-micro-action"
                            onClick={() => {
                              setClearApiKey(true);
                              setApiKeyInput("");
                              setShowKey(false);
                            }}
                          >
                            清除 Key
                          </button>
                        )
                      )}
                    </div>
                    <div className="pf-input-action-wrap">
                      <input
                        id="pf-settings-api-key"
                        className="pf-input"
                        type={showKey ? "text" : "password"}
                        autoComplete="off"
                        value={apiKeyInput}
                        onChange={(e) => {
                          setApiKeyInput(e.target.value);
                          if (e.target.value && clearApiKey) setClearApiKey(false);
                        }}
                        placeholder={
                          settings.api_key_configured && !clearApiKey
                            ? `已配置（${settings.api_key_preview ?? "••••"}），留空保持不变`
                            : clearApiKey
                              ? "保存后将清除已存 Key"
                              : "留空则使用本地免密接口"
                        }
                      />
                      <button
                        type="button"
                        className="pf-icon-btn pf-input-action-btn"
                        onClick={() => setShowKey((v) => !v)}
                        title={showKey ? "隐藏" : "显示"}
                        aria-label={showKey ? "隐藏 API Key" : "显示 API Key"}
                      >
                        {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
                      </button>
                    </div>
                    {switchedBaseUrlWithoutKey && (
                      <div style={{ marginTop: 4, fontSize: 11, color: "var(--pf-warn-ink)" }}>
                        已更改接口地址，切换服务商时请填写对应的新 Key（本地免密接口除外）。
                      </div>
                    )}
                  </div>
                </div>

                <div>
                  <label
                    style={{
                      display: "block",
                      fontSize: 12,
                      color: "var(--pf-text-secondary)",
                      marginBottom: 5,
                    }}
                  >
                    主力模型
                  </label>
                  <ModelCombobox
                    value={draft.default_model}
                    onChange={(nextModel) => setDraft({ ...draft, default_model: nextModel })}
                    models={models}
                    placeholder="选择或输入模型名称"
                    ariaLabel="主力模型"
                  />
                  {models.length > 0 && (
                    <div style={{ marginTop: 6, fontSize: 11.5, color: "var(--pf-success)" }}>
                      已缓存 {models.length} 个可用模型，可在下拉列表中搜索或直接输入自定义模型名。
                    </div>
                  )}
                </div>

                {/* Collapsible Per-Stage Model Overrides directly beneath Primary Model */}
                <div className="pf-settings-stage-disclosure">
                  <button
                    type="button"
                    className="pf-disclosure-trigger"
                    onClick={() => setAdvancedOpen((v) => !v)}
                    aria-expanded={advancedOpen}
                  >
                    <ChevronRight
                      size={14}
                      style={{
                        transform: advancedOpen ? "rotate(90deg)" : "rotate(0deg)",
                        transition: "transform var(--pf-dur-enter) var(--pf-ease-out)",
                      }}
                    />
                    <span>按环节指定模型</span>
                    {(() => {
                      const configuredCount = STAGE_MODEL_ROWS.filter((r) => draft[r.key].trim()).length;
                      return configuredCount > 0 ? (
                        <span className="pf-settings-stage-badge">已指定 {configuredCount} 项</span>
                      ) : (
                        <span className="pf-settings-inset-note">留空则沿用主力模型</span>
                      );
                    })()}
                  </button>

                  <div className={`pf-collapse ${advancedOpen ? "open" : ""}`} aria-hidden={!advancedOpen} inert={!advancedOpen}>
                    <div ref={advancedCollapseInnerRef} className="pf-collapse-inner">
                      <div ref={advancedSectionRef} style={{ paddingTop: 8 }}>
                        <div className="pf-settings-inset-card">
                          {STAGE_MODEL_ROWS.map((row) => (
                            <div key={row.key} className="pf-settings-stage-row">
                              <div className="pf-settings-row-meta">
                                <div className="pf-settings-row-label">{row.label}</div>
                                <div className="pf-settings-row-hint">{row.hint}</div>
                              </div>
                              <ModelCombobox
                                value={draft[row.key]}
                                onChange={(val) => setDraft({ ...draft, [row.key]: val })}
                                models={models}
                                allowInherit
                                placeholder="沿用主力模型（默认）"
                                ariaLabel={`${row.label}模型`}
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* 2. Processing Concurrency */}
              <section className="pf-settings-group">
                <div className="pf-settings-group-head">
                  <span className="pf-settings-group-title">处理并发</span>
                </div>
                <div className="pf-settings-inset-card">
                  <div className="pf-settings-control-row">
                    <div className="pf-settings-row-meta">
                      <div className="pf-settings-row-label">同时处理论文数</div>
                      <div className="pf-settings-row-hint">建议 1–4 篇（范围 1–8）</div>
                    </div>
                    <NumberStepper
                      value={draft.paper_concurrency}
                      min={1}
                      max={8}
                      onChange={(val) =>
                        setDraft((prev) => ({ ...prev, paper_concurrency: val }))
                      }
                      ariaLabel="同时处理论文数"
                    />
                  </div>
                  <div className="pf-settings-control-row">
                    <div className="pf-settings-row-meta">
                      <div className="pf-settings-row-label">单篇并发请求数</div>
                      <div className="pf-settings-row-hint">建议 4–12 路（范围 1–24）</div>
                    </div>
                    <NumberStepper
                      value={draft.llm_concurrency}
                      min={1}
                      max={24}
                      onChange={(val) =>
                        setDraft((prev) => ({ ...prev, llm_concurrency: val }))
                      }
                      ariaLabel="单篇并发请求数"
                    />
                  </div>
                </div>
              </section>

              <section className="pf-settings-group">
                <details className="pf-community-local-settings" open={communityOpen} onToggle={(event) => setCommunityOpen(event.currentTarget.open)}>
                  <summary ref={communitySummaryRef} className="pf-settings-group-title">高级设置 · 社区与备份</summary>
                  {communityOpen && <LocalCommunitySettings draft={draft} onChange={(patch) => setDraft((current) => ({ ...current, ...patch }))}
                    onBackupImported={onBackupImported} onToast={onToast} />}
                </details>
              </section>

              {/* 3. Built-in Glossary Categories */}
              <section className="pf-settings-group">
                <div className="pf-settings-group-head">
                  <span className="pf-settings-group-title">专有名词领域</span>
                  <button
                    type="button"
                    className="pf-micro-action"
                    onClick={() => setTab("glossary")}
                  >
                    <span>管理词库</span>
                    <ChevronRight size={12} />
                  </button>
                </div>
                <div className="pf-settings-inset-card pf-settings-chips-card">
                  {GLOSSARY_CATEGORIES.map((cat) => {
                    const active = draft.enabled_glossary_categories.includes(cat);
                    return (
                      <button
                        key={cat}
                        type="button"
                        aria-pressed={active}
                        className={`pf-pill-chip ${active ? "active" : ""}`}
                        onClick={() => toggleCategoryEnabled(cat)}
                      >
                        {active && <Check size={12} strokeWidth={2.3} />}
                        <span>{displayCategoryLabel(cat)}</span>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* 4. Browser Shortcut Button */}
              <section className="pf-settings-group">
                <div className="pf-settings-bookmarklet-row">
                  <div className="pf-settings-row-meta">
                    <div className="pf-settings-group-title">浏览器快捷按钮</div>
                    <div className="pf-settings-row-hint">
                      拖到书签栏，在论文网页点一下即可打开阅读
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <a
                      ref={bookmarkletLinkRef}
                      className="pf-btn pf-btn-primary pf-btn-xs"
                      style={{ textDecoration: "none", cursor: "grab", borderRadius: 999, padding: "0 12px", height: 30 }}
                      onClick={(e) => {
                        e.preventDefault();
                        onToast("info", "请按住并拖到浏览器书签栏，不要直接点击");
                      }}
                    >
                      <Bookmark size={12.5} />
                      <span>发送到 PaperFlow</span>
                    </a>
                    <CopyFeedbackButton className="pf-btn pf-btn-xs" text={bookmarkletHref} size={12.5}
                      style={{ height: 30, padding: "0 10px" }}
                      onCopied={() => onToast("success", "已复制快捷按钮代码")}
                      onCopyError={() => onToast("error", "无法写入剪贴板")}>
                      <span>复制代码</span>
                    </CopyFeedbackButton>
                  </div>
                </div>
              </section>
            </div>

            <div className="pf-modal-foot">
              <button type="button" className="pf-btn pf-btn-ghost" onClick={onClose}>
                取消
              </button>
              <button type="submit" className="pf-btn pf-btn-primary" disabled={saving}>
                {saving ? <Loader2 size={13} className="pf-spin" /> : <Check size={13} />}
                <span>保存设置</span>
              </button>
            </div>
          </form>
        ) : (
          /* 专有名词 Tab */
          <div className="pf-modal-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ fontSize: 12.5, color: "var(--pf-text-secondary)" }}>
              勾选的英文词在翻译时会保持原文
            </div>

            {/* Inline Add Bar */}
            <form
              onSubmit={handleAddTerm}
              style={{
                display: "grid",
                gridTemplateColumns: "1.2fr 1fr 96px auto auto",
                gap: 8,
                alignItems: "center",
              }}
            >
              <input
                className="pf-input"
                placeholder="英文词（如 KV Cache）"
                value={newSource}
                onChange={(e) => setNewSource(e.target.value)}
              />
              <input
                className="pf-input"
                placeholder={newKeepEn ? "保持英文原文" : "指定中文译法"}
                value={newTarget}
                onChange={(e) => setNewTarget(e.target.value)}
                disabled={newKeepEn}
              />
              <GlassSelect label="选择领域分类" value={newCategory} options={GLOSSARY_OPTIONS} onChange={setNewCategory} />
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 5,
                  fontSize: 12,
                  whiteSpace: "nowrap",
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={newKeepEn}
                  onChange={(e) => setNewKeepEn(e.target.checked)}
                />
                <span>保持原文</span>
              </label>
              <button type="submit" className="pf-btn pf-btn-primary" disabled={!newSource.trim()}>
                <Plus size={13} />
                <span>添加</span>
              </button>
            </form>

            {/* Category Filter Chips & Search */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                flexWrap: "wrap",
              }}
            >
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className={`pf-chip ${catFilter === "ALL" ? "active" : ""}`}
                  onClick={() => setCatFilter("ALL")}
                >
                  全部 ({terms.length})
                </button>
                {GLOSSARY_CATEGORIES.map((c) => (
                  <button
                    key={c}
                    type="button"
                    className={`pf-chip ${catFilter === c ? "active" : ""}`}
                    onClick={() => setCatFilter(c)}
                  >
                    {displayCategoryLabel(c)} ({terms.filter((t) => t.category === c).length})
                  </button>
                ))}
              </div>
              <input
                className="pf-input"
                style={{ width: 180, height: 28, fontSize: 12 }}
                placeholder="筛选词汇…"
                value={termSearch}
                onChange={(e) => setTermSearch(e.target.value)}
                aria-label="筛选专有名词"
              />
            </div>

            {/* Clean Hairline Table */}
            <div
              style={{
                flex: 1,
                overflowY: "auto",
                borderTop: "1px solid var(--pf-border-subtle)",
              }}
            >
              {loadingTerms ? (
                <div style={{ padding: 28, textAlign: "center", color: "var(--pf-text-muted)" }}>
                  <Loader2 size={16} className="pf-spin" />
                </div>
              ) : filteredTerms.length === 0 ? (
                <div
                  style={{
                    padding: 28,
                    textAlign: "center",
                    color: "var(--pf-text-muted)",
                    fontSize: 12.5,
                  }}
                >
                  暂无匹配的专有名词
                </div>
              ) : (
                <table className="pf-clean-table">
                  <thead>
                    <tr>
                      <th style={{ width: 48 }}>启用</th>
                      <th>词汇</th>
                      <th>处理方式</th>
                      <th style={{ width: 92 }}>领域</th>
                      <th>说明</th>
                      <th style={{ width: 76 }}>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredTerms.map((term) => {
                      const isEditing = editingTermId === term.id;
                      return (
                        <tr key={term.id} style={{ opacity: term.enabled ? 1 : 0.5 }}>
                          <td>
                            <input
                              type="checkbox"
                              checked={term.enabled}
                              aria-label={`启用 ${term.source}`}
                              onChange={async (e) => {
                                try {
                                  const updated = await api.updateGlossaryTerm(term.id, {
                                    enabled: e.target.checked,
                                  });
                                  setTerms((prev) =>
                                    prev.map((item) => (item.id === term.id ? updated : item)),
                                  );
                                } catch (err) {
                                  onToast(
                                    "error",
                                    `更新失败：${err instanceof Error ? err.message : ""}`,
                                  );
                                }
                              }}
                            />
                          </td>
                          <td style={{ fontFamily: "var(--pf-font-mono)", fontWeight: 500 }}>
                            {term.source}
                          </td>
                          <td>
                            {isEditing ? (
                              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                                <label
                                  style={{
                                    display: "inline-flex",
                                    alignItems: "center",
                                    gap: 3,
                                    fontSize: 11.5,
                                    whiteSpace: "nowrap",
                                  }}
                                >
                                  <input
                                    type="checkbox"
                                    checked={editKeepEn}
                                    onChange={(e) => setEditKeepEn(e.target.checked)}
                                  />
                                  原文
                                </label>
                                <input
                                  className="pf-input"
                                  style={{ height: 26, fontSize: 12 }}
                                  disabled={editKeepEn}
                                  value={editTarget}
                                  onChange={(e) => setEditTarget(e.target.value)}
                                  placeholder="中文译法"
                                />
                              </div>
                            ) : term.keep_english ? (
                              <span className="pf-badge pf-badge-accent">保持原文</span>
                            ) : (
                              <span>{term.target || "—"}</span>
                            )}
                          </td>
                          <td>
                            {isEditing ? (
                              <GlassSelect label="编辑领域分类" value={editCategory} options={GLOSSARY_OPTIONS} onChange={setEditCategory} />
                            ) : (
                              <span style={{ fontSize: 12, color: "var(--pf-text-secondary)" }}>
                                {displayCategoryLabel(term.category)}
                              </span>
                            )}
                          </td>
                          <td style={{ color: "var(--pf-text-secondary)", fontSize: 12 }}>
                            {isEditing ? (
                              <input
                                className="pf-input"
                                style={{ height: 26, fontSize: 12 }}
                                value={editNote}
                                onChange={(e) => setEditNote(e.target.value)}
                                placeholder="补充说明"
                              />
                            ) : (
                              term.note || "—"
                            )}
                          </td>
                          <td>
                            <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
                              {isEditing ? (
                                <>
                                  <button
                                    type="button"
                                    className="pf-icon-btn active"
                                    style={{ height: 24, minWidth: 24 }}
                                    title="保存"
                                    aria-label="保存修改"
                                    onClick={async () => {
                                      try {
                                        const updated = await api.updateGlossaryTerm(term.id, {
                                          category: editCategory,
                                          keep_english: editKeepEn,
                                          target: editKeepEn ? "" : editTarget.trim(),
                                          note: editNote.trim(),
                                        });
                                        setTerms((prev) =>
                                          prev.map((item) =>
                                            item.id === term.id ? updated : item,
                                          ),
                                        );
                                        setEditingTermId(null);
                                        onToast("success", "已更新");
                                      } catch (err) {
                                        onToast(
                                          "error",
                                          `更新失败：${err instanceof Error ? err.message : ""}`,
                                        );
                                      }
                                    }}
                                  >
                                    <Check size={12} />
                                  </button>
                                  <button
                                    type="button"
                                    className="pf-icon-btn"
                                    style={{ height: 24, minWidth: 24 }}
                                    title="取消"
                                    aria-label="取消编辑"
                                    onClick={() => setEditingTermId(null)}
                                  >
                                    <X size={12} />
                                  </button>
                                </>
                              ) : (
                                <>
                                  <button
                                    type="button"
                                    className="pf-icon-btn"
                                    style={{ height: 24, minWidth: 24 }}
                                    title="编辑"
                                    aria-label={`编辑 ${term.source}`}
                                    onClick={() => {
                                      setEditingTermId(term.id);
                                      setEditTarget(term.target);
                                      setEditKeepEn(term.keep_english);
                                      setEditCategory(term.category);
                                      setEditNote(term.note);
                                    }}
                                  >
                                    <Edit3 size={12} />
                                  </button>
                                  <button
                                    type="button"
                                    className="pf-icon-btn"
                                    style={{ height: 24, minWidth: 24 }}
                                    title="删除"
                                    aria-label={`删除 ${term.source}`}
                                    onClick={async () => {
                                      try {
                                        await api.deleteGlossaryTerm(term.id);
                                        setTerms((prev) =>
                                          prev.filter((item) => item.id !== term.id),
                                        );
                                      } catch (err) {
                                        onToast(
                                          "error",
                                          `删除失败：${err instanceof Error ? err.message : ""}`,
                                        );
                                      }
                                    }}
                                  >
                                    <Trash2 size={12} />
                                  </button>
                                </>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        )}
    </ModalSurface>
  );
}
