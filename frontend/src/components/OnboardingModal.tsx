import { AnimatePresence, m } from "motion/react";
import { useEffect, useState } from "react";
import { api } from "../lib/api";
import type { CommunityImported } from "../lib/community";
import { usePrefersReducedMotion, viewVariants } from "../lib/motion";
import type { ModelInfo, Settings } from "../types/api";
import type { CommunityCatalogItem } from "../types/community";
import { GlassDialog } from "./GlassDialog";
import { ModelCombobox } from "./ModelCombobox";
import { ChromeButton } from "./MotionSurfaces";
import { SegmentedControl } from "./SegmentedControl";

const PROVIDERS = [
  {
    value: "deepseek",
    label: "DeepSeek",
    url: "https://api.deepseek.com/v1",
    capability: "text" as const,
    capabilityBadge: "纯文本模型",
    hint: "适合 arXiv HTML 论文精读与问答；若需直接解析纯 PDF（版面与公式识别），建议选用支持视觉（VLM）的模型。",
  },
  {
    value: "openai",
    label: "OpenAI",
    url: "https://api.openai.com/v1",
    capability: "vlm" as const,
    capabilityBadge: "支持视觉 (VLM)",
    hint: "选用 GPT-4o / GPT-4.1 等多模态模型时，同时支持 arXiv HTML 与原生 PDF 视觉解析。",
  },
  {
    value: "openrouter",
    label: "OpenRouter",
    url: "https://openrouter.ai/api/v1",
    capability: "vlm" as const,
    capabilityBadge: "支持视觉 (VLM)",
    hint: "可选用 Claude / Gemini / GPT / Qwen-VL 等多模态模型，同时支持 arXiv HTML 与原生 PDF 视觉解析。",
  },
  {
    value: "ark",
    label: "火山引擎方舟",
    url: "https://ark.cn-beijing.volces.com/api/v3",
    capability: "vlm" as const,
    capabilityBadge: "支持视觉 (VLM)",
    hint: "可选用 Doubao Vision / Seed 等多模态模型，同时支持 arXiv HTML 与原生 PDF 视觉解析。",
  },
  {
    value: "custom",
    label: "自定义接口",
    url: "",
    capability: "custom" as const,
    capabilityBadge: "按所选模型",
    hint: "支持任意 OpenAI 兼容接口与本地 Ollama。arXiv HTML 论文支持纯文本模型；原生 PDF 解析需选用支持图像输入的视觉模型（VLM）。",
  },
] as const;
const PROVIDER_OPTIONS = PROVIDERS.map(({ value, label }) => ({ value, label }));
type Provider = typeof PROVIDERS[number]["value"];

export function OnboardingModal({ onClose, onSettingsSaved, onImported }: {
  onClose: () => void;
  onSettingsSaved: (settings: Settings) => void;
  onImported: CommunityImported;
}) {
  const [step, setStep] = useState<1 | 2>(1);
  const [provider, setProvider] = useState<Provider>("deepseek");
  const [base, setBase] = useState<string>(PROVIDERS[0].url);
  const [key, setKey] = useState("");
  const [model, setModel] = useState("");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [tested, setTested] = useState(false);
  const [busy, setBusy] = useState<"test" | "save" | "import" | "">("");
  const [error, setError] = useState("");
  const [showcase, setShowcase] = useState<CommunityCatalogItem[]>();
  const [selected, setSelected] = useState<string[]>([]);
  const reduce = usePrefersReducedMotion();

  useEffect(() => {
    if (step !== 2) return;
    let active = true;
    void api.getCommunityCatalog().then((catalog) => {
      if (!active) return;
      if (!catalog.configured || !catalog.reachable || !catalog.items.length) setShowcase([]);
      else setShowcase([...catalog.items].sort((a, b) => (b.ai_rating ?? 0) - (a.ai_rating ?? 0)).slice(0, 5));
    }, () => { if (active) setShowcase([]); });
    return () => { active = false; };
  }, [step]);

  function resetModels() {
    setTested(false);
    setModels([]);
    setModel("");
    setError("");
  }

  function proceed() {
    setError("");
    setKey("");
    setStep(2);
  }

  const currentProvider = PROVIDERS.find((choice) => choice.value === provider) ?? PROVIDERS[0];

  async function testConnection() {
    setBusy("test");
    setError("");
    try {
      const list = await api.testModels({ base_url: base.trim(), api_key: key.trim() });
      setModels(list);
      setTested(true);
      setModel((current) => current || list[0]?.id || "");
    } catch (err) {
      setError(err instanceof Error ? err.message : "连接失败");
    } finally {
      setBusy("");
    }
  }

  async function save() {
    setBusy("save");
    setError("");
    try {
      const trimmedKey = key.trim();
      onSettingsSaved(await api.updateSettings({
        base_url: base.trim(),
        api_key: trimmedKey,
        default_model: model.trim(),
      }));
      proceed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法保存设置");
    } finally {
      setBusy("");
    }
  }

  async function importSelected() {
    setBusy("import");
    setError("");
    const failed: string[] = [];
    try {
      for (const slug of selected) {
        try {
          await onImported(await api.importCommunity(slug), false);
        } catch {
          failed.push(slug);
        }
      }
      if (!failed.length) onClose();
      else {
        const completed = new Set(selected.filter((slug) => !failed.includes(slug)));
        setShowcase((items) => items?.filter(({ slug }) => !completed.has(slug)));
        setSelected(failed);
        setError(`${failed.length} 篇导入失败，可重试。`);
      }
    } finally {
      setBusy("");
    }
  }

  return <GlassDialog title={step === 1 ? "配置精读模型" : "从社区开始阅读"} close={onClose} busy={Boolean(busy)} footer={
    step === 1 ? <>
      <ChromeButton type="button" className="pf-btn pf-btn-ghost" disabled={Boolean(busy)}
        onClick={proceed}>先跳过，稍后配置</ChromeButton>
      <ChromeButton type="button" className="pf-btn pf-btn-primary" disabled={Boolean(busy) || !base.trim() || !model.trim()}
        onClick={() => void save()}>{busy === "save" ? "正在保存…" : "保存并继续"}</ChromeButton>
    </> : <>
      <ChromeButton type="button" className={`pf-btn ${showcase?.length ? "pf-btn-ghost" : "pf-btn-primary"}`}
        disabled={Boolean(busy)} onClick={onClose}>{showcase?.length ? "直接进入书库" : "进入书库"}</ChromeButton>
      {Boolean(showcase?.length) && <ChromeButton type="button" className="pf-btn pf-btn-primary"
        disabled={Boolean(busy) || selected.length === 0} onClick={() => void importSelected()}>
        {busy === "import" ? "正在导入…" : selected.length ? `导入 ${selected.length} 篇` : "导入所选"}
      </ChromeButton>}
    </>
  }>
    <AnimatePresence initial={false} mode="wait">
      <m.div key={step} className="pf-community-fields" variants={viewVariants(reduce, 5)} initial="initial" animate="animate" exit="exit">
        {step === 1 ? <>
          <div className="pf-onboarding-providers" inert={Boolean(busy)}>
            <SegmentedControl id="onboarding-provider" label="模型服务商" value={provider} options={PROVIDER_OPTIONS}
              onChange={(value) => {
                setProvider(value);
                setBase(PROVIDERS.find((choice) => choice.value === value)?.url ?? "");
                setKey("");
                resetModels();
              }} />
          </div>
          <div className="pf-onboarding-capability" data-capability={currentProvider.capability}>
            <span className="pf-onboarding-cap-badge">{currentProvider.capabilityBadge}</span>
            <span>{currentProvider.hint}</span>
          </div>
          <label className="pf-community-field">Base URL
            <input type="url" className="pf-input" value={base} disabled={Boolean(busy)}
              onChange={(event) => { setBase(event.target.value); resetModels(); }} />
          </label>
          <label className="pf-community-field">API Key
            <input type="password" className="pf-input" value={key} autoComplete="off" disabled={Boolean(busy)}
              onChange={(event) => { setKey(event.target.value); resetModels(); }} />
          </label>
          <div className="pf-community-actions">
            <ChromeButton type="button" className="pf-btn pf-btn-soft pf-btn-xs" disabled={Boolean(busy) || !base.trim()}
              onClick={() => void testConnection()}>{busy === "test" ? "正在测试…" : "测试连接"}</ChromeButton>
            {tested && <small role="status">连接成功 · {models.length} 个模型</small>}
          </div>
          <label className="pf-community-field">默认模型
            <ModelCombobox value={model} models={models} onChange={setModel} ariaLabel="默认模型"
              disabled={Boolean(busy)} placeholder="选择或输入模型" />
          </label>
        </> : showcase === undefined ? <p role="status">正在读取社区精选…</p> : !showcase.length ?
          <p>书库已准备好。可以随时导入论文。</p> : <>
            <p>选 1–3 篇已完成的精读，加入你的书库。</p>
            <ul className="pf-community-list">
              {showcase.map((item) => <li key={item.slug}>
                <label className="pf-community-check">
                  <input type="checkbox" checked={selected.includes(item.slug)}
                    disabled={Boolean(busy) || (selected.length >= 3 && !selected.includes(item.slug))}
                    onChange={({ target }) => setSelected((current) => target.checked ? [...current, item.slug] : current.filter((slug) => slug !== item.slug))} />
                  <span>{item.title_zh || item.title}</span>
                </label>
              </li>)}
            </ul>
          </>}
      </m.div>
    </AnimatePresence>
    {error && <p className="pf-community-error" role="alert">{error}</p>}
  </GlassDialog>;
}
