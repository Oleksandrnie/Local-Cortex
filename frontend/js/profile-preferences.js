import { request } from "./api.js";
import {
  normalizeAsrBeamSize,
  normalizeAsrThreads,
  normalizePromptPreset,
  renderWhisperControls,
} from "./asr-models.js";
import { renderAsrAnalysisModeControl } from "./asr-output.js";
import { renderAsrPipelineSettings } from "./asr-settings.js";
import {
  ASR_ANALYSIS_MODE_DEFAULT,
  ASR_ANALYSIS_MODES,
  ASR_DEFAULT_BEAM_SIZE,
  ASR_DEFAULT_THREADS,
  ASR_STUDIO_DEFAULT_MODEL,
  STORAGE_KEYS,
} from "./constants.js";
import { renderQuickModelPicker } from "./model-picker.js";
import { renderModelSettings } from "./model-settings.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { renderProfileManagement, renderProfileOptions } from "./profiles.js";
import { renderRagButton } from "./rag.js";
import { openAsrPipelineSettings } from "./settings.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import { renderTtsControls } from "./tts-library.js";
import { formatTtsSpeedLabel } from "./tts-playback.js";
import { renderVisionSettings } from "./vision-settings.js";

function getActiveProfile() {
  return state.profiles.find((profile) => profile.id === state.activeProfileId) || null;
}

function getActiveProfilePreferences() {
  return getActiveProfile()?.preferences || {};
}

function activeProfileStreamingEnabled() {
  const preferences = getActiveProfilePreferences();
  const value = preferences?.settings?.streaming_enabled;
  return value === undefined || value === null ? true : Boolean(value);
}

function activeProfileChatDiagnosticsEnabled() {
  return chatDiagnosticsEnabledForProfile(state.activeProfileId);
}

function chatDiagnosticsEnabledForProfile(profileId) {
  const profile = state.profiles.find((item) => Number(item.id) === Number(profileId));
  return Boolean(profile?.preferences?.settings?.chat_console_diagnostics_enabled);
}

function activeChatImageSettings() {
  const settings = getActiveProfilePreferences()?.settings || {};
  const maxImages = Number.parseInt(settings.max_images_per_message, 10);
  const maxFileBytes = Number.parseInt(settings.chat_image_max_file_bytes, 10);
  const maxTotalBytes = Number.parseInt(settings.chat_image_max_total_bytes, 10);
  return {
    enabled: settings.chat_images_enabled !== false,
    maxImages: Math.min(10, Math.max(1, Number.isFinite(maxImages) ? maxImages : 1)),
    maxFileBytes:
      Number.isFinite(maxFileBytes) && maxFileBytes > 0 ? maxFileBytes : 20 * 1024 * 1024,
    maxTotalBytes:
      Number.isFinite(maxTotalBytes) && maxTotalBytes > 0 ? maxTotalBytes : 40 * 1024 * 1024,
  };
}

function asrFullAnalysisEnabled() {
  const preferences = getActiveProfilePreferences();
  return Boolean(preferences?.settings?.asr_full_analysis_enabled);
}

function asrDiagnosticsEnabled() {
  const preferences = getActiveProfilePreferences();
  return Boolean(preferences?.asr?.diagnostics_enabled);
}

function getAsrAnalysisModeConfig(modeId) {
  return (
    ASR_ANALYSIS_MODES.find((mode) => mode.id === modeId) ||
    ASR_ANALYSIS_MODES.find((mode) => mode.id === ASR_ANALYSIS_MODE_DEFAULT)
  );
}

function normalizeAsrAnalysisMode(modeId) {
  const mode = getAsrAnalysisModeConfig(modeId);
  if (!mode) return ASR_ANALYSIS_MODE_DEFAULT;
  if (mode.requiresFullAnalysis && !asrFullAnalysisEnabled()) {
    return ASR_ANALYSIS_MODE_DEFAULT;
  }
  return mode.id;
}

function setAsrAnalysisModeMenuOpen(open) {
  state.asrToolAnalysisModeMenuOpen = Boolean(open);
  renderAsrAnalysisModeControl();
}

function setAsrAnalysisMode(modeId) {
  const mode = getAsrAnalysisModeConfig(modeId);
  if (!mode) return;
  if (mode.requiresFullAnalysis && !asrFullAnalysisEnabled()) {
    setInlineStatus(
      els.asrToolStatus,
      "Полный анализ отключён. Его можно включить в настройках ASR после предупреждения о нагрузке.",
      "warning",
    );
    openAsrPipelineSettings();
    return;
  }
  state.asrToolAnalysisMode = mode.id;
  state.asrToolAnalysisModeMenuOpen = false;
  writeStored(STORAGE_KEYS.asrAnalysisMode, mode.id);
  renderAsrAnalysisModeControl();
}

function applyActiveProfilePreferences() {
  const preferences = getActiveProfilePreferences();
  const whisperFallback = state.asrModels[0]?.name || "medium";
  const asrStudioFallback = state.asrModels.some((item) => item.name === ASR_STUDIO_DEFAULT_MODEL)
    ? ASR_STUDIO_DEFAULT_MODEL
    : state.asrModels[0]?.name || ASR_STUDIO_DEFAULT_MODEL;
  const promptPreset = normalizePromptPreset(preferences?.asr?.prompt_preset);

  state.selectedChatWhisperModel =
    String(preferences?.chat?.dictation_model || "").trim() || whisperFallback;
  state.selectedWhisperModel =
    String(preferences?.asr?.studio_model || "").trim() || asrStudioFallback;
  state.selectedPromptPreset = promptPreset;
  state.selectedAsrBeamSize = normalizeAsrBeamSize(
    preferences?.asr?.beam_size ?? ASR_DEFAULT_BEAM_SIZE,
  );
  state.selectedAsrThreads = normalizeAsrThreads(preferences?.asr?.threads ?? ASR_DEFAULT_THREADS);
  state.selectedTtsProvider =
    String(preferences?.tts?.provider || state.selectedTtsProvider || "piper").trim() || "piper";
  state.selectedTtsVoiceId = String(preferences?.tts?.voice_id || "").trim();
  state.selectedTtsSpeed = formatTtsSpeedLabel(
    preferences?.tts?.speed || state.selectedTtsSpeed || 1,
  );

  renderRagButton();
  renderWhisperControls();
  renderTtsControls();
  renderVisionSettings();
}

function replaceProfileState(profile) {
  if (!profile?.id) return;
  state.profiles = state.profiles.map((item) => (item.id === profile.id ? profile : item));
}

function patchActiveProfileSettingsLocal(settingsPatch) {
  const profile = getActiveProfile();
  if (!profile || !settingsPatch || typeof settingsPatch !== "object") return null;
  const preferences = profile.preferences || {};
  const nextProfile = {
    ...profile,
    preferences: {
      ...preferences,
      settings: {
        ...(preferences.settings || {}),
        ...settingsPatch,
      },
    },
  };
  replaceProfileState(nextProfile);
  applyActiveProfilePreferences();
  renderModelSettings();
  return nextProfile;
}

function patchActiveProfileAsrLocal(asrPatch) {
  const profile = getActiveProfile();
  if (!profile || !asrPatch || typeof asrPatch !== "object") return null;
  const preferences = profile.preferences || {};
  const nextProfile = {
    ...profile,
    preferences: {
      ...preferences,
      asr: {
        ...(preferences.asr || {}),
        ...asrPatch,
      },
    },
  };
  replaceProfileState(nextProfile);
  applyActiveProfilePreferences();
  renderAsrPipelineSettings();
  return nextProfile;
}

async function saveActiveProfilePreferences(preferencesPatch) {
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль.", "warning");
    return null;
  }

  try {
    const updatedProfile = await request(
      `/profiles/${encodeURIComponent(state.activeProfileId)}/preferences`,
      {
        method: "PATCH",
        body: preferencesPatch,
      },
    );
    replaceProfileState(updatedProfile);
    renderProfileOptions();
    renderProfileManagement();
    if (updatedProfile?.id === state.activeProfileId) {
      applyActiveProfilePreferences();
    }
    return updatedProfile;
  } catch (error) {
    if (state.activeProfileId) {
      applyActiveProfilePreferences();
    }
    setFooter(`Не удалось сохранить настройки профиля: ${error.message || error}`, "error");
    return null;
  }
}

async function saveStreamingPreferenceFlow() {
  if (!els.streamingEnabledToggle || !state.activeProfileId) return;
  const checked = Boolean(els.streamingEnabledToggle.checked);
  const previous = activeProfileStreamingEnabled();

  patchActiveProfileSettingsLocal({ streaming_enabled: checked });
  els.streamingEnabledToggle.disabled = true;
  setInlineStatus(
    els.modelSettingsStatus,
    checked ? "Стриминг ответов включается…" : "Стриминг ответов выключается…",
    "warning",
  );

  const updatedProfile = await saveActiveProfilePreferences({
    settings: { streaming_enabled: checked },
  });
  if (!updatedProfile) {
    patchActiveProfileSettingsLocal({ streaming_enabled: previous });
    setInlineStatus(els.modelSettingsStatus, "Не удалось сохранить настройку стриминга.", "error");
    return;
  }

  setInlineStatus(
    els.modelSettingsStatus,
    checked
      ? "Стриминг ответов включён. Следующее сообщение пойдёт через SSE."
      : "Стриминг ответов выключен. Следующее сообщение дождётся полного ответа.",
    "success",
  );
  renderModelSettings();
}

async function saveChatConsoleDiagnosticsPreferenceFlow() {
  if (!els.chatConsoleDiagnosticsToggle || !state.activeProfileId) return;
  const checked = Boolean(els.chatConsoleDiagnosticsToggle.checked);
  const previous = activeProfileChatDiagnosticsEnabled();
  patchActiveProfileSettingsLocal({ chat_console_diagnostics_enabled: checked });
  els.chatConsoleDiagnosticsToggle.disabled = true;
  setInlineStatus(
    els.modelSettingsStatus,
    checked ? "Включаю диагностику чата…" : "Выключаю диагностику чата…",
    "warning",
  );
  const updatedProfile = await saveActiveProfilePreferences({
    settings: { chat_console_diagnostics_enabled: checked },
  });
  if (!updatedProfile) {
    patchActiveProfileSettingsLocal({ chat_console_diagnostics_enabled: previous });
    setInlineStatus(
      els.modelSettingsStatus,
      "Не удалось сохранить настройку диагностики чата.",
      "error",
    );
    renderModelSettings();
    return;
  }
  setInlineStatus(
    els.modelSettingsStatus,
    checked
      ? "Диагностика чата включена для этого профиля."
      : "Диагностика чата выключена для этого профиля.",
    "success",
  );
  renderModelSettings();
}

async function saveShowRouterThinkingToggleFlow() {
  if (!els.showRouterThinkingToggle || !state.activeProfileId) return;
  const checked = Boolean(els.showRouterThinkingToggle.checked);
  const previous = Boolean(
    (getActiveProfilePreferences()?.settings || {}).show_router_thinking_toggle,
  );

  patchActiveProfileSettingsLocal({ show_router_thinking_toggle: checked });
  renderQuickModelPicker();
  setInlineStatus(
    els.modelSettingsStatus,
    checked
      ? "Thinking для Auto / Smart Router будет показан в меню выбора модели."
      : "Thinking для Auto / Smart Router скрыт из меню выбора модели.",
    "warning",
  );

  const updatedProfile = await saveActiveProfilePreferences({
    settings: { show_router_thinking_toggle: checked },
  });
  if (!updatedProfile) {
    patchActiveProfileSettingsLocal({ show_router_thinking_toggle: previous });
    renderQuickModelPicker();
    setInlineStatus(
      els.modelSettingsStatus,
      "Не удалось сохранить настройку router Thinking.",
      "error",
    );
    return;
  }

  renderQuickModelPicker();
  setInlineStatus(
    els.modelSettingsStatus,
    checked
      ? "Router Thinking будет отображаться в верхнем меню."
      : "Router Thinking скрыт из верхнего меню.",
    "success",
  );
}

export {
  activeChatImageSettings,
  activeProfileChatDiagnosticsEnabled,
  activeProfileStreamingEnabled,
  applyActiveProfilePreferences,
  asrDiagnosticsEnabled,
  asrFullAnalysisEnabled,
  chatDiagnosticsEnabledForProfile,
  getActiveProfile,
  getActiveProfilePreferences,
  getAsrAnalysisModeConfig,
  normalizeAsrAnalysisMode,
  patchActiveProfileAsrLocal,
  patchActiveProfileSettingsLocal,
  replaceProfileState,
  saveActiveProfilePreferences,
  saveChatConsoleDiagnosticsPreferenceFlow,
  saveShowRouterThinkingToggleFlow,
  saveStreamingPreferenceFlow,
  setAsrAnalysisMode,
  setAsrAnalysisModeMenuOpen,
};
