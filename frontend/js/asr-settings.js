import { request } from "./api.js";
import { renderAsrTool } from "./asr-tool.js";
import {
  ASR_FULL_ANALYSIS_WARNING,
  ASR_PIPELINE_DEFAULTS,
  ASR_PIPELINE_DISABLED_VALUE,
  ASR_PIPELINE_LEGACY_MODEL_IDS,
  ASR_PIPELINE_MODEL_CATALOG,
  ASR_PIPELINE_MODEL_IDS,
  ASR_PIPELINE_RECOMMENDATIONS,
  ASR_PIPELINE_SETTINGS_MODEL_ID,
  ASR_PIPELINE_STAGES,
  STORAGE_KEYS,
} from "./constants.js";
import { normalizeOllamaThink } from "./llm-models.js";
import { parseOptionalNumber } from "./model-settings.js";
import { setInlineStatus } from "./notifications.js";
import {
  asrDiagnosticsEnabled,
  asrFullAnalysisEnabled,
  getActiveProfile,
  getActiveProfilePreferences,
  patchActiveProfileAsrLocal,
  patchActiveProfileSettingsLocal,
  saveActiveProfilePreferences,
} from "./profile-preferences.js";
import { enhanceAppSelect, queueSyncAppSelects } from "./select-controls.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import { escapeHtml } from "./text-format.js";

function asrPipelineSourceObject(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : {};
}

function normalizeAsrPipelineStage(stageKey, value = {}) {
  const defaults = ASR_PIPELINE_DEFAULTS[stageKey] || {};
  const source = asrPipelineSourceObject(value);
  const temperature = Number(source.temperature ?? defaults.temperature ?? 0.2);
  const maxTokens = Number.parseInt(source.max_tokens ?? defaults.max_tokens ?? 1200, 10);
  return {
    enabled: source.enabled === undefined ? defaults.enabled !== false : Boolean(source.enabled),
    model: String(source.model || "").trim(),
    temperature: Number.isFinite(temperature) ? temperature : Number(defaults.temperature || 0.2),
    max_tokens:
      Number.isFinite(maxTokens) && maxTokens > 0
        ? maxTokens
        : Number.parseInt(defaults.max_tokens || 1200, 10),
  };
}

function getAsrPipelineStageSettings(stageKey) {
  const defaults = asrPipelineSourceObject(state.asrPipelineSettingsState?.defaults?.pipeline);
  const effective = asrPipelineSourceObject(state.asrPipelineSettingsState?.effective?.pipeline);
  const overrides = asrPipelineSourceObject(state.asrPipelineSettingsState?.overrides?.pipeline);
  return normalizeAsrPipelineStage(stageKey, {
    ...(ASR_PIPELINE_DEFAULTS[stageKey] || {}),
    ...asrPipelineSourceObject(defaults[stageKey]),
    ...asrPipelineSourceObject(effective[stageKey]),
    ...asrPipelineSourceObject(overrides[stageKey]),
  });
}

function pipelineModelOptionsHtml(selectedValue = "", stageKey = "", stageEnabled = true) {
  const selected = String(selectedValue || "").trim();
  const installedNames = new Set(
    state.installedModels.map((item) => String(item?.name || "").trim()).filter(Boolean),
  );
  const stageRecommendation = ASR_PIPELINE_RECOMMENDATIONS[stageKey] || null;
  const fallbackLabel = stageRecommendation?.primary
    ? `Рекомендованная модель (${stageRecommendation.primary})`
    : "Модель по умолчанию";
  const options = [
    `<option value="${ASR_PIPELINE_DISABLED_VALUE}"${stageEnabled ? "" : " selected"}>Не использовать</option>`,
    `<option value=""${stageEnabled && !selected ? " selected" : ""}>${escapeHtml(fallbackLabel)}</option>`,
  ];

  if (stageEnabled && selected && !ASR_PIPELINE_MODEL_IDS.includes(selected)) {
    const legacyLabel = ASR_PIPELINE_LEGACY_MODEL_IDS.has(selected)
      ? `${selected} (legacy, замените)`
      : `${selected} (вне каталога)`;
    options.push(
      `<option value="${escapeHtml(selected)}" selected>${escapeHtml(legacyLabel)}</option>`,
    );
  }

  ASR_PIPELINE_MODEL_CATALOG.forEach((item) => {
    const markers = [];
    if (item.id === stageRecommendation?.primary) {
      markers.push("реком.");
    }
    if (!installedNames.has(item.id)) {
      markers.push("не загружена");
    }
    if (item.id === "qwen3:4b") {
      markers.push("experimental");
    }
    if (item.category === "code" || item.id.includes("coder")) {
      markers.push("code");
    }
    const label = `${item.id}${markers.length ? ` (${markers.join(", ")})` : ""}`;
    options.push(
      `<option value="${escapeHtml(item.id)}"${stageEnabled && item.id === selected ? " selected" : ""}>${escapeHtml(label)}</option>`,
    );
  });

  return options.join("");
}

function pipelineStageRecommendationHtml(stageKey, selectedModel = "") {
  const recommendation = ASR_PIPELINE_RECOMMENDATIONS[stageKey];
  if (!recommendation) return "";
  const stageSettings = getAsrPipelineStageSettings(stageKey);
  if (stageSettings.enabled === false) {
    return `
      <p class="pipeline-stage-row__recommendation">
        <strong>Стадия выключена.</strong>
      </p>
    `;
  }
  const selected = String(selectedModel || "").trim();
  const legacyWarning =
    selected && !ASR_PIPELINE_MODEL_IDS.includes(selected)
      ? ` Сейчас выбрана ${ASR_PIPELINE_LEGACY_MODEL_IDS.has(selected) ? "legacy-модель" : "модель вне pipeline-каталога"} ${selected}; лучше заменить на ${recommendation.primary}.`
      : "";
  return `
    <p class="pipeline-stage-row__recommendation">
      <span>${escapeHtml(recommendation.primary)}</span> ${escapeHtml(recommendation.text)}${escapeHtml(legacyWarning)}
    </p>
  `;
}

function clearEnhancedSelectsIn(container) {
  if (!container) return;
  state.appSelects.forEach((entry, select) => {
    if (container.contains(select) || container.contains(entry.wrapper)) {
      entry.observer?.disconnect();
      state.appSelects.delete(select);
    }
  });
}

function renderAsrPipelineSettings() {
  const profile = getActiveProfile();
  const disabled = !profile;
  const expanded = Boolean(state.asrPipelineSettingsExpanded);

  if (els.asrPipelineSettingsPanel) {
    els.asrPipelineSettingsPanel.classList.toggle("pipeline-settings-panel--collapsed", !expanded);
  }
  if (els.asrPipelineSettingsBody) {
    els.asrPipelineSettingsBody.hidden = !expanded;
  }
  if (els.asrPipelineSettingsToggleButton) {
    els.asrPipelineSettingsToggleButton.setAttribute("aria-expanded", expanded ? "true" : "false");
    els.asrPipelineSettingsToggleButton.title = expanded
      ? "Свернуть настройки анализа"
      : "Развернуть настройки анализа";
    els.asrPipelineSettingsToggleButton.setAttribute(
      "aria-label",
      expanded ? "Свернуть настройки анализа" : "Развернуть настройки анализа",
    );
  }
  if (els.asrPipelineSettingsSummary) {
    els.asrPipelineSettingsSummary.textContent = profile
      ? `${profile.name} • ASR pipeline`
      : "Профиль не выбран";
  }
  if (els.saveAsrPipelineSettingsButton) {
    els.saveAsrPipelineSettingsButton.disabled = disabled;
  }
  if (els.resetAsrPipelineSettingsButton) {
    els.resetAsrPipelineSettingsButton.disabled = disabled;
  }
  if (els.asrFullAnalysisEnabledToggle) {
    els.asrFullAnalysisEnabledToggle.disabled = !profile;
    els.asrFullAnalysisEnabledToggle.checked = asrFullAnalysisEnabled();
  }
  if (els.asrDiagnosticsEnabledToggle) {
    els.asrDiagnosticsEnabledToggle.disabled = !profile;
    els.asrDiagnosticsEnabledToggle.checked = asrDiagnosticsEnabled();
  }
  if (els.asrPipelineThinkSelect) {
    const { effective = {}, overrides = {} } = state.asrPipelineSettingsState || {};
    const rawThink = overrides.ollama_think ?? effective.ollama_think ?? "off";
    els.asrPipelineThinkSelect.disabled = !profile;
    els.asrPipelineThinkSelect.value = normalizeOllamaThink(rawThink, "off");
    queueSyncAppSelects();
  }
  if (els.asrAnalysisPromptInput && document.activeElement !== els.asrAnalysisPromptInput) {
    els.asrAnalysisPromptInput.disabled = !profile;
    els.asrAnalysisPromptInput.value = String(
      getActiveProfilePreferences()?.asr?.analysis_prompt || "",
    );
  }
  if (!els.asrPipelineSettingsGrid) return;

  clearEnhancedSelectsIn(els.asrPipelineSettingsGrid);
  els.asrPipelineSettingsGrid.innerHTML = ASR_PIPELINE_STAGES.map((stage) => {
    const settings = getAsrPipelineStageSettings(stage.key);
    const stageDisabled = settings.enabled === false;
    return `
        <article class="pipeline-stage-row">
          <div class="pipeline-stage-row__title">
            <strong>${escapeHtml(stage.label)}</strong>
            <span>${escapeHtml(stage.key)}</span>
          </div>
          <label class="field">
            <span class="field__label">Модель</span>
            <select class="field__control" data-asr-pipeline-stage="${escapeHtml(stage.key)}" data-asr-pipeline-field="model"${disabled ? " disabled" : ""}>
              ${pipelineModelOptionsHtml(settings.model, stage.key, !stageDisabled)}
            </select>
          </label>
          <label class="field">
            <span class="field__label">Temp</span>
            <input class="field__control" type="number" min="0" max="2" step="0.05" value="${escapeHtml(String(settings.temperature))}" data-asr-pipeline-stage="${escapeHtml(stage.key)}" data-asr-pipeline-field="temperature"${disabled || stageDisabled ? " disabled" : ""} />
          </label>
          <label class="field">
            <span class="field__label">Max tokens</span>
            <input class="field__control" type="number" min="1" step="1" value="${escapeHtml(String(settings.max_tokens))}" data-asr-pipeline-stage="${escapeHtml(stage.key)}" data-asr-pipeline-field="max_tokens"${disabled || stageDisabled ? " disabled" : ""} />
          </label>
          ${pipelineStageRecommendationHtml(stage.key, settings.model)}
        </article>
      `;
  }).join("");

  els.asrPipelineSettingsGrid
    .querySelectorAll("select.field__control")
    .forEach((select) => enhanceAppSelect(select));
  queueSyncAppSelects();
}

function setAsrPipelineSettingsExpanded(isExpanded, { render = true } = {}) {
  state.asrPipelineSettingsExpanded = Boolean(isExpanded);
  writeStored(STORAGE_KEYS.asrPipelineSettingsOpen, state.asrPipelineSettingsExpanded ? "1" : "");
  if (render) {
    renderAsrPipelineSettings();
  }
}

function getAsrPipelineControl(stageKey, field) {
  const controls =
    els.asrPipelineSettingsGrid?.querySelectorAll(
      "[data-asr-pipeline-stage][data-asr-pipeline-field]",
    ) || [];
  return (
    Array.from(controls).find(
      (control) =>
        control.dataset.asrPipelineStage === stageKey && control.dataset.asrPipelineField === field,
    ) || null
  );
}

function collectAsrPipelineSettingsFromControls() {
  return ASR_PIPELINE_STAGES.reduce((acc, stage) => {
    const current = getAsrPipelineStageSettings(stage.key);
    const modelControl = getAsrPipelineControl(stage.key, "model");
    const temperatureControl = getAsrPipelineControl(stage.key, "temperature");
    const maxTokensControl = getAsrPipelineControl(stage.key, "max_tokens");
    const temperature = parseOptionalNumber(temperatureControl?.value, "float");
    const maxTokens = parseOptionalNumber(maxTokensControl?.value, "int");
    const selectedModel = String(modelControl?.value ?? current.model ?? "").trim();
    const stageEnabled = selectedModel !== ASR_PIPELINE_DISABLED_VALUE;
    acc[stage.key] = {
      enabled: stageEnabled,
      model: stageEnabled
        ? selectedModel
        : String(current.model || ASR_PIPELINE_DEFAULTS[stage.key]?.model || "").trim(),
      temperature: temperature ?? current.temperature,
      max_tokens: maxTokens ?? current.max_tokens,
    };
    return acc;
  }, {});
}

async function refreshAsrPipelineSettings({ silent = false } = {}) {
  if (!state.activeProfileId) {
    state.asrPipelineSettingsState = { effective: {}, overrides: {}, defaults: {} };
    renderAsrPipelineSettings();
    if (!silent) {
      setInlineStatus(els.asrPipelineSettingsStatus, "Выберите профиль.", "warning");
    }
    return;
  }

  try {
    const data = await request(
      `/model_settings?profile_id=${encodeURIComponent(state.activeProfileId)}&model_name=${encodeURIComponent(ASR_PIPELINE_SETTINGS_MODEL_ID)}`,
    );
    state.asrPipelineSettingsState = data || { effective: {}, overrides: {}, defaults: {} };
    renderAsrPipelineSettings();
    if (!silent) {
      setInlineStatus(els.asrPipelineSettingsStatus, "Настройки анализа загружены.", "success");
    }
  } catch (error) {
    if (!silent) {
      setInlineStatus(
        els.asrPipelineSettingsStatus,
        `Не удалось загрузить настройки анализа: ${error.message || error}`,
        "error",
      );
    }
  }
}

async function saveAsrPipelineSettingsFlow() {
  if (!state.activeProfileId) {
    setInlineStatus(els.asrPipelineSettingsStatus, "Нет активного профиля.", "warning");
    return;
  }

  try {
    const data = await request("/model_settings", {
      method: "POST",
      body: {
        profile_id: state.activeProfileId,
        model_name: ASR_PIPELINE_SETTINGS_MODEL_ID,
        ollama_think: normalizeOllamaThink(els.asrPipelineThinkSelect?.value, "off"),
        pipeline: collectAsrPipelineSettingsFromControls(),
      },
    });
    state.asrPipelineSettingsState = data || state.asrPipelineSettingsState;
    renderAsrPipelineSettings();
    setInlineStatus(els.asrPipelineSettingsStatus, "Настройки анализа сохранены.", "success");
  } catch (error) {
    setInlineStatus(
      els.asrPipelineSettingsStatus,
      `Не удалось сохранить анализ: ${error.message || error}`,
      "error",
    );
  }
}

async function resetAsrPipelineSettingsFlow() {
  if (!state.activeProfileId) {
    setInlineStatus(els.asrPipelineSettingsStatus, "Нет активного профиля.", "warning");
    return;
  }

  try {
    const data = await request("/model_settings/reset_to_defaults", {
      method: "POST",
      body: {
        profile_id: state.activeProfileId,
        model_name: ASR_PIPELINE_SETTINGS_MODEL_ID,
      },
    });
    state.asrPipelineSettingsState = data || state.asrPipelineSettingsState;
    renderAsrPipelineSettings();
    setInlineStatus(
      els.asrPipelineSettingsStatus,
      "Настройки стадий сброшены к рекомендациям.",
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.asrPipelineSettingsStatus,
      `Не удалось сбросить стадии: ${error.message || error}`,
      "error",
    );
  }
}

function confirmAsrFullAnalysisRisk() {
  return window.confirm(`${ASR_FULL_ANALYSIS_WARNING}\n\nПродолжить?`);
}

async function saveAsrFullAnalysisPreferenceFlow() {
  if (!els.asrFullAnalysisEnabledToggle || !state.activeProfileId) return;
  const checked = Boolean(els.asrFullAnalysisEnabledToggle.checked);
  const previous = asrFullAnalysisEnabled();

  if (checked && !previous && !confirmAsrFullAnalysisRisk()) {
    els.asrFullAnalysisEnabledToggle.checked = false;
    return;
  }

  patchActiveProfileSettingsLocal({ asr_full_analysis_enabled: checked });
  els.asrFullAnalysisEnabledToggle.disabled = true;
  setInlineStatus(
    els.asrPipelineSettingsStatus,
    checked ? "Включаю полный анализ ASR…" : "Отключаю полный анализ ASR…",
    "warning",
  );

  const updatedProfile = await saveActiveProfilePreferences({
    settings: { asr_full_analysis_enabled: checked },
  });
  if (!updatedProfile) {
    patchActiveProfileSettingsLocal({ asr_full_analysis_enabled: previous });
    setInlineStatus(
      els.asrPipelineSettingsStatus,
      "Не удалось сохранить настройку полного анализа.",
      "error",
    );
    renderAsrPipelineSettings();
    renderAsrTool();
    return;
  }

  setInlineStatus(
    els.asrPipelineSettingsStatus,
    checked
      ? "Полный анализ включён для этого профиля. Используйте осторожно: он запускает все стадии."
      : "Полный анализ отключён. Саммари работает в облегчённом режиме.",
    "success",
  );
  renderAsrPipelineSettings();
  renderAsrTool();
}

async function saveAsrDiagnosticsPreferenceFlow() {
  if (!els.asrDiagnosticsEnabledToggle || !state.activeProfileId) return;
  const checked = Boolean(els.asrDiagnosticsEnabledToggle.checked);
  const previous = asrDiagnosticsEnabled();

  patchActiveProfileAsrLocal({ diagnostics_enabled: checked });
  els.asrDiagnosticsEnabledToggle.disabled = true;
  setInlineStatus(
    els.asrPipelineSettingsStatus,
    checked ? "Включаю ASR-логи…" : "Выключаю ASR-логи и удаляю папку diagnostics…",
    "warning",
  );

  const updatedProfile = await saveActiveProfilePreferences({
    asr: { diagnostics_enabled: checked },
  });
  if (!updatedProfile) {
    patchActiveProfileAsrLocal({ diagnostics_enabled: previous });
    setInlineStatus(
      els.asrPipelineSettingsStatus,
      "Не удалось сохранить настройку ASR-логов.",
      "error",
    );
    renderAsrPipelineSettings();
    return;
  }

  setInlineStatus(
    els.asrPipelineSettingsStatus,
    checked
      ? "ASR-логи включены. Диагностика pipeline будет записываться в папку профиля."
      : "ASR-логи выключены. Папка diagnostics для профиля удалена.",
    "success",
  );
  renderAsrPipelineSettings();
}

export {
  asrPipelineSourceObject,
  clearEnhancedSelectsIn,
  collectAsrPipelineSettingsFromControls,
  confirmAsrFullAnalysisRisk,
  getAsrPipelineControl,
  getAsrPipelineStageSettings,
  normalizeAsrPipelineStage,
  pipelineModelOptionsHtml,
  pipelineStageRecommendationHtml,
  refreshAsrPipelineSettings,
  renderAsrPipelineSettings,
  resetAsrPipelineSettingsFlow,
  saveAsrDiagnosticsPreferenceFlow,
  saveAsrFullAnalysisPreferenceFlow,
  saveAsrPipelineSettingsFlow,
  setAsrPipelineSettingsExpanded,
};
