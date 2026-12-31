import type { Settings } from "../types/api";

const UNCONFIGURED_LLM_PATTERNS: readonly RegExp[] = [
  /llm\s+base_url\s+is\s+empty/i,
  /base_url\s+(?:is\s+)?(?:empty|missing|not\s+configured)/i,
  /llmconfigerror/i,
  /(?:default_model|model)\s+(?:is\s+)?(?:empty|missing|not\s+configured)/i,
  /llm\s+(?:is\s+)?not\s+configured/i,
  /api[_ ]?key\s+(?:is\s+)?(?:empty|missing|required|not\s+configured)/i,
  /模型配置不完整/,
  /尚未配置.*模型/,
  /未配置.*(?:模型|接口地址|api\s*key)/i,
  /请先在设置中.*(?:接口地址|模型|api\s*key)/i,
];

export function isLlmUnconfigured(settings: Pick<Settings, "base_url" | "api_key_configured" | "default_model">): boolean {
  return !settings.base_url.trim() || (!settings.api_key_configured && !settings.default_model.trim());
}

export function isUnconfiguredLlmError(message: string | null | undefined): boolean {
  if (!message) return false;
  return UNCONFIGURED_LLM_PATTERNS.some((pattern) => pattern.test(message));
}

export function formatIngestError(raw: string | null | undefined): {
  message: string;
  isLlmConfigError: boolean;
} {
  if (isUnconfiguredLlmError(raw)) {
    return {
      message: "尚未完成 AI 模型配置，请先在设置中填写接口地址与默认模型后再解析论文。",
      isLlmConfigError: true,
    };
  }
  return {
    message: raw?.trim() || "导入失败",
    isLlmConfigError: false,
  };
}
