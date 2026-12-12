import { request } from "./api.js";
import { renderAsrPipelineSettings } from "./asr-settings.js";
import { MODEL_SETTINGS_OVERRIDE_KEYS, RESIDENCY_DEFAULTS } from "./constants.js";
import { thinkingOptions, thinkingSelection } from "./model_thinking.mjs";
import {
  getModelThinkingMetadata,
  modelSupportsThinking,
  shouldShowThinkingToggleForModel,
} from "./llm-models.js";
import { closeQuickThinkingMenu, renderQuickModelPicker } from "./model-picker.js";
import { openConfirmDialog, setFooter, setInlineStatus } from "./notifications.js";
import {
  activeProfileChatDiagnosticsEnabled,
  activeProfileStreamingEnabled,
  getActiveProfile,
  getActiveProfilePreferences,
  saveActiveProfilePreferences,
} from "./profile-preferences.js";
import { queueSyncAppSelects, syncAppSelect } from "./select-controls.js";
import { els, state } from "./state.js";
import { escapeHtml } from "./text-format.js";
import { renderThinkingSegments } from "./thinking_switch_view.mjs";

function renderModelSettings() {
  const profile = getActiveProfile();
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  if (els.modelSettingsSummary) {
    els.modelSettingsSummary.textContent =
      profile && modelName ? `${profile.name} • ${modelName}` : "Профиль и модель не выбраны";
  }

  const disabled = !profile || !modelName;
  const profileDisabled = !profile;
  const { effective = {}, overrides = {} } = state.modelSettingsState || {};
  const values = {
    temperature: overrides.temperature ?? effective.temperature ?? "",
    max_tokens: overrides.max_tokens ?? effective.max_tokens ?? "",
    output_tokens:
      overrides.output_tokens ??
      effective.output_tokens ??
      overrides.max_tokens ??
      effective.max_tokens ??
      "",
    thinking_tokens: overrides.thinking_tokens ?? effective.thinking_tokens ?? "",
    num_ctx: overrides.num_ctx ?? effective.num_ctx ?? "",
    mem_turns: overrides.mem_turns ?? effective.mem_turns ?? "",
    streaming_enabled: activeProfileStreamingEnabled(),
    chat_console_diagnostics_enabled: activeProfileChatDiagnosticsEnabled(),
    ollama_keep_alive:
      overrides.ollama_keep_alive ??
      effective.ollama_keep_alive ??
      defaultKeepAliveForModel(modelName),
    ollama_think: overrides.ollama_think ?? effective.ollama_think ?? "auto",
    max_resident_target_models:
      overrides.max_resident_target_models ??
      effective.max_resident_target_models ??
      RESIDENCY_DEFAULTS.max_resident_target_models,
    allow_light_with_heavy:
      overrides.allow_light_with_heavy ??
      effective.allow_light_with_heavy ??
      RESIDENCY_DEFAULTS.allow_light_with_heavy,
    single_large_target_model:
      overrides.single_large_target_model ??
      effective.single_large_target_model ??
      RESIDENCY_DEFAULTS.single_large_target_model,
    preload_model_on_manual_select:
      overrides.preload_model_on_manual_select ??
      effective.preload_model_on_manual_select ??
      RESIDENCY_DEFAULTS.preload_model_on_manual_select,
    auto_target_keep_alive:
      overrides.auto_target_keep_alive ??
      effective.auto_target_keep_alive ??
      RESIDENCY_DEFAULTS.auto_target_keep_alive,
    manual_keep_alive:
      overrides.manual_keep_alive ??
      effective.manual_keep_alive ??
      RESIDENCY_DEFAULTS.manual_keep_alive,
    code_model_keep_alive:
      overrides.code_model_keep_alive ??
      effective.code_model_keep_alive ??
      RESIDENCY_DEFAULTS.code_model_keep_alive,
    heavy_model_keep_alive:
      overrides.heavy_model_keep_alive ??
      effective.heavy_model_keep_alive ??
      RESIDENCY_DEFAULTS.heavy_model_keep_alive,
    router_keep_alive:
      overrides.router_keep_alive ??
      effective.router_keep_alive ??
      RESIDENCY_DEFAULTS.router_keep_alive,
    show_router_thinking_toggle: Boolean(
      (getActiveProfilePreferences()?.settings || {}).show_router_thinking_toggle,
    ),
  };
  renderQuickThinkingControl(values.ollama_think);

  if (els.temperatureInput) {
    els.temperatureInput.disabled = disabled;
    els.temperatureInput.value = values.temperature === "" ? "" : String(values.temperature);
  }
  if (els.maxTokensInput) {
    els.maxTokensInput.disabled = disabled;
    els.maxTokensInput.value = values.output_tokens === "" ? "" : String(values.output_tokens);
  }
  if (els.thinkingTokensInput) {
    els.thinkingTokensInput.disabled = disabled;
    els.thinkingTokensInput.value =
      values.thinking_tokens === "" ? "" : String(values.thinking_tokens);
  }
  if (els.numCtxInput) {
    els.numCtxInput.disabled = disabled;
    els.numCtxInput.value = values.num_ctx === "" ? "" : String(values.num_ctx);
  }
  if (els.memTurnsInput) {
    els.memTurnsInput.disabled = disabled;
    els.memTurnsInput.value = values.mem_turns === "" ? "" : String(values.mem_turns);
    els.memTurnsInput.title =
      "Число последних завершённых пар user + assistant только из текущего чата. 0 отключает историю.";
  }
  if (els.streamingEnabledToggle) {
    els.streamingEnabledToggle.disabled = profileDisabled;
    els.streamingEnabledToggle.checked = Boolean(values.streaming_enabled);
    els.streamingEnabledToggle.title =
      "Применяется только к финальной answer-модели. Auto-router не отдаёт token delta.";
  }
  if (els.chatConsoleDiagnosticsToggle) {
    els.chatConsoleDiagnosticsToggle.disabled = profileDisabled;
    els.chatConsoleDiagnosticsToggle.checked = Boolean(values.chat_console_diagnostics_enabled);
  }
  if (els.ollamaKeepAliveInput) {
    const keepAlive = parseKeepAliveValue(
      values.ollama_keep_alive,
      defaultKeepAliveForModel(modelName),
    );
    els.ollamaKeepAliveInput.disabled = disabled;
    els.ollamaKeepAliveInput.value = keepAlive.amount;
    els.ollamaKeepAliveInput.title =
      "Сколько Ollama держит модель в RAM/GPU после ответа. 0 секунд — выгружать сразу.";
  }
  if (els.ollamaKeepAliveUnitSelect) {
    const keepAlive = parseKeepAliveValue(
      values.ollama_keep_alive,
      defaultKeepAliveForModel(modelName),
    );
    els.ollamaKeepAliveUnitSelect.disabled = disabled;
    els.ollamaKeepAliveUnitSelect.value = keepAlive.unit;
    queueSyncAppSelects();
  }
  if (els.maxResidentTargetModelsSelect) {
    els.maxResidentTargetModelsSelect.disabled = profileDisabled;
    els.maxResidentTargetModelsSelect.value = String(
      Math.max(
        1,
        Math.min(
          5,
          Number(values.max_resident_target_models) ||
            RESIDENCY_DEFAULTS.max_resident_target_models,
        ),
      ),
    );
    els.maxResidentTargetModelsSelect.title = "Router qwen3:0.6b в этот лимит не входит.";
  }
  if (els.allowLightWithHeavyToggle) {
    els.allowLightWithHeavyToggle.disabled = profileDisabled;
    els.allowLightWithHeavyToggle.checked = Boolean(values.allow_light_with_heavy);
    els.allowLightWithHeavyToggle.title =
      "Если выключено, при запуске Mistral Nemo остальные target-модели выгружаются.";
  }
  if (els.singleLargeTargetModelToggle) {
    els.singleLargeTargetModelToggle.disabled = profileDisabled;
    els.singleLargeTargetModelToggle.checked = Boolean(values.single_large_target_model);
    els.singleLargeTargetModelToggle.title =
      "Если включено, localCortex не держит одновременно две medium/code/heavy target-модели.";
  }
  if (els.preloadManualSelectToggle) {
    els.preloadManualSelectToggle.disabled = profileDisabled;
    els.preloadManualSelectToggle.checked = Boolean(values.preload_model_on_manual_select);
    els.preloadManualSelectToggle.title =
      "Если включено, ручной выбор модели сразу загружает её в Ollama.";
  }
  if (els.showRouterThinkingToggle) {
    els.showRouterThinkingToggle.disabled = profileDisabled;
    els.showRouterThinkingToggle.checked = Boolean(values.show_router_thinking_toggle);
    els.showRouterThinkingToggle.title =
      "Показывать switch Thinking для Auto / Smart Router в верхнем меню выбора модели.";
  }
  setKeepAliveControl(
    els.autoTargetKeepAliveInput,
    els.autoTargetKeepAliveUnitSelect,
    values.auto_target_keep_alive,
    RESIDENCY_DEFAULTS.auto_target_keep_alive,
    profileDisabled,
  );
  setKeepAliveControl(
    els.manualKeepAliveInput,
    els.manualKeepAliveUnitSelect,
    values.manual_keep_alive,
    RESIDENCY_DEFAULTS.manual_keep_alive,
    profileDisabled,
  );
  setKeepAliveControl(
    els.codeKeepAliveInput,
    els.codeKeepAliveUnitSelect,
    values.code_model_keep_alive,
    RESIDENCY_DEFAULTS.code_model_keep_alive,
    profileDisabled,
  );
  setKeepAliveControl(
    els.heavyKeepAliveInput,
    els.heavyKeepAliveUnitSelect,
    values.heavy_model_keep_alive,
    RESIDENCY_DEFAULTS.heavy_model_keep_alive,
    profileDisabled,
  );
  setKeepAliveControl(
    els.routerKeepAliveInput,
    els.routerKeepAliveUnitSelect,
    values.router_keep_alive,
    RESIDENCY_DEFAULTS.router_keep_alive,
    profileDisabled,
  );
  if (els.saveModelSettingsButton) {
    els.saveModelSettingsButton.disabled = profileDisabled || !modelName;
  }
  if (els.resetModelSettingsButton) {
    els.resetModelSettingsButton.disabled = profileDisabled || !modelName;
  }
  renderQuickThinkingControl(values.ollama_think);
  renderQuickModelPicker();
  queueSyncAppSelects();
  renderAsrPipelineSettings();
}

function renderQuickThinkingControl(rawValue = null) {
  if (!els.quickThinkingControl || !els.quickThinkingButton || !els.quickThinkingMenu) return;
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  const supported = modelSupportsThinking(modelName);
  const metadata = getModelThinkingMetadata(modelName);
  const visibleValue = thinkingSelection(rawValue, metadata);
  const options = thinkingOptions(metadata);
  const label = options.find((option) => option.value === visibleValue)?.label || "Auto";
  const disabled = !supported || !state.activeProfileId || !modelName;
  const hint = supported
    ? `Thinking — режим / уровень рассуждения: ${label}. Видимость trace не меняется; откройте >_ у ответа.`
    : "Выбранная модель не объявлена как thinking-capable; параметр не отправляется.";

  els.quickThinkingControl.dataset.thinkingMode = visibleValue;
  els.quickThinkingButton.disabled = disabled;
  const displayValue = { auto: "Auto", on: "On", off: "Off" }[visibleValue] || visibleValue;
  const buttonLabel = `Thinking: ${displayValue}`;
  els.quickThinkingButton.textContent = buttonLabel;
  els.quickThinkingButton.setAttribute("aria-label", `Thinking — режим / уровень: ${label}`);
  els.quickThinkingControl.hidden = !shouldShowThinkingToggleForModel(modelName);
  els.quickThinkingControl.classList.toggle(
    "thinking-mode-control--enabled",
    supported && visibleValue !== "off" && visibleValue !== "auto",
  );
  els.quickThinkingControl.classList.toggle("thinking-mode-control--disabled", !supported);
  els.quickThinkingControl.title = hint;

  if (els.quickThinkingMobileControl) {
    els.quickThinkingMobileControl.dataset.thinkingMode = visibleValue;
    els.quickThinkingMobileControl.hidden = !shouldShowThinkingToggleForModel(modelName);
    els.quickThinkingMobileControl.title = hint;
  }
  if (els.quickThinkingMobileButton) {
    els.quickThinkingMobileButton.textContent = buttonLabel;
    els.quickThinkingMobileButton.disabled = disabled;
    els.quickThinkingMobileButton.setAttribute(
      "aria-label",
      `Thinking — режим / уровень: ${label}`,
    );
  }

  [els.quickThinkingMenu, els.quickThinkingMobileMenu].filter(Boolean).forEach((menu) => {
    const choices = options.map((option) => ({
      ...option,
      title: option.label,
      label: { auto: "Auto", on: "On", off: "Off" }[option.value] || option.label,
    }));
    const key = JSON.stringify(choices);
    const existing = menu.querySelector?.(".thinking-segments");
    if (!existing || menu.dataset.optionsKey !== key) {
      menu.innerHTML = renderThinkingSegments(choices, visibleValue, disabled);
      menu.dataset.optionsKey = key;
    } else {
      const index = choices.findIndex((option) => option.value === visibleValue);
      existing.style.setProperty("--thinking-selected-index", Math.max(0, index));
      existing.style.setProperty("--thinking-has-selection", index >= 0 ? 1 : 0);
      menu.querySelectorAll("[data-thinking-mode]").forEach((button) => {
        const selected = button.dataset.thinkingMode === visibleValue;
        button.disabled = disabled;
        button.setAttribute("aria-checked", String(selected));
        button.tabIndex =
          selected || (index < 0 && button.dataset.thinkingMode === choices[0]?.value) ? 0 : -1;
      });
    }
  });

  if (els.ollamaThinkField) els.ollamaThinkField.hidden = !supported;
  if (els.ollamaThinkSelect) {
    const markup = options
      .map(
        (option) =>
          `<option value="${escapeHtml(option.value)}">${escapeHtml(option.label)}</option>`,
      )
      .join("");
    if (els.ollamaThinkSelect.innerHTML !== markup) els.ollamaThinkSelect.innerHTML = markup;
    els.ollamaThinkSelect.value = visibleValue;
    els.ollamaThinkSelect.disabled = disabled;
    syncAppSelect(els.ollamaThinkSelect);
  }

  if (disabled) {
    closeQuickThinkingMenu();
  }
}

function defaultKeepAliveForModel(modelName = "") {
  const target = String(modelName || "").trim();
  if (target === "qwen3:0.6b") return RESIDENCY_DEFAULTS.router_keep_alive;
  if (target === "mistral-nemo:12b") return RESIDENCY_DEFAULTS.heavy_model_keep_alive;
  if (["qwen2.5-coder:7b", "deepseek-coder:6.7b"].includes(target))
    return RESIDENCY_DEFAULTS.code_model_keep_alive;
  return RESIDENCY_DEFAULTS.manual_keep_alive;
}

function parseKeepAliveValue(value, fallback = "1m") {
  const raw = String(value || fallback || "1m")
    .trim()
    .replace(",", ".");
  const match = raw.match(/^(\d+(?:\.\d+)?)\s*([smh])?$/i);
  if (!match) {
    return parseKeepAliveValue(fallback && fallback !== raw ? fallback : "1m", "1m");
  }
  const amount = Math.max(0, Number(match[1]));
  const unit = String(match[2] || "m").toLowerCase();
  return {
    amount: Number.isInteger(amount) ? String(amount) : String(amount).replace(/\.0+$/, ""),
    unit: ["s", "m", "h"].includes(unit) ? unit : "m",
  };
}

function collectKeepAliveValue() {
  return collectKeepAliveFromControl(els.ollamaKeepAliveInput, els.ollamaKeepAliveUnitSelect);
}

function setKeepAliveControl(input, unitSelect, value, fallback = "1m", disabled = false) {
  const keepAlive = parseKeepAliveValue(value, fallback);
  if (input) {
    input.disabled = disabled;
    input.value = keepAlive.amount;
  }
  if (unitSelect) {
    unitSelect.disabled = disabled;
    unitSelect.value = keepAlive.unit;
  }
}

function collectKeepAliveFromControl(input, unitSelect) {
  const rawAmount = String(input?.value || "")
    .trim()
    .replace(",", ".");
  if (!rawAmount) return null;
  const amount = Math.max(0, Number(rawAmount));
  if (!Number.isFinite(amount)) return null;
  const unit = ["s", "m", "h"].includes(unitSelect?.value) ? unitSelect.value : "m";
  if (amount === 0) return "0s";
  const normalizedAmount = Number.isInteger(amount)
    ? String(amount)
    : String(amount).replace(/\.0+$/, "");
  return `${normalizedAmount}${unit}`;
}

function collectResidencySettings() {
  const maxResident = Number.parseInt(els.maxResidentTargetModelsSelect?.value || "", 10);
  return {
    max_resident_target_models: Number.isFinite(maxResident)
      ? Math.max(1, Math.min(5, maxResident))
      : RESIDENCY_DEFAULTS.max_resident_target_models,
    allow_light_with_heavy: Boolean(els.allowLightWithHeavyToggle?.checked),
    single_large_target_model: Boolean(els.singleLargeTargetModelToggle?.checked),
    preload_model_on_manual_select: Boolean(els.preloadManualSelectToggle?.checked),
    show_router_thinking_toggle: Boolean(els.showRouterThinkingToggle?.checked),
    auto_target_keep_alive:
      collectKeepAliveFromControl(
        els.autoTargetKeepAliveInput,
        els.autoTargetKeepAliveUnitSelect,
      ) || RESIDENCY_DEFAULTS.auto_target_keep_alive,
    manual_keep_alive:
      collectKeepAliveFromControl(els.manualKeepAliveInput, els.manualKeepAliveUnitSelect) ||
      RESIDENCY_DEFAULTS.manual_keep_alive,
    code_model_keep_alive:
      collectKeepAliveFromControl(els.codeKeepAliveInput, els.codeKeepAliveUnitSelect) ||
      RESIDENCY_DEFAULTS.code_model_keep_alive,
    heavy_model_keep_alive:
      collectKeepAliveFromControl(els.heavyKeepAliveInput, els.heavyKeepAliveUnitSelect) ||
      RESIDENCY_DEFAULTS.heavy_model_keep_alive,
    router_keep_alive:
      collectKeepAliveFromControl(els.routerKeepAliveInput, els.routerKeepAliveUnitSelect) ||
      RESIDENCY_DEFAULTS.router_keep_alive,
  };
}

function buildModelSettingsPayload(overrides = {}) {
  const existing = state.modelSettingsState?.overrides || {};
  const payload = {
    profile_id: state.activeProfileId,
    model_name: state.selectedLlmModel || els.llmModelSelect?.value || "",
  };
  MODEL_SETTINGS_OVERRIDE_KEYS.forEach((key) => {
    payload[key] = Object.prototype.hasOwnProperty.call(existing, key) ? existing[key] : null;
  });
  return { ...payload, ...overrides };
}

async function refreshModelSettings({ silent = false } = {}) {
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  if (!state.activeProfileId || !modelName) {
    state.modelSettingsState = { effective: {}, overrides: {}, defaults: {} };
    renderModelSettings();
    if (!silent) {
      setInlineStatus(els.modelSettingsStatus, "Выберите профиль и модель.", "warning");
    }
    return;
  }

  try {
    const data = await request(
      `/model_settings?profile_id=${encodeURIComponent(state.activeProfileId)}&model_name=${encodeURIComponent(modelName)}`,
    );
    state.modelSettingsState = data || { effective: {}, overrides: {}, defaults: {} };
    renderModelSettings();
    if (!silent) {
      setInlineStatus(els.modelSettingsStatus, "Настройки модели загружены.", "success");
    }
  } catch (error) {
    if (!silent) {
      setInlineStatus(
        els.modelSettingsStatus,
        `Не удалось загрузить настройки: ${error.message || error}`,
        "error",
      );
    }
  }
}

function parseOptionalNumber(value, mode = "int") {
  const raw = String(value || "").trim();
  if (!raw) return null;
  const parsed = mode === "float" ? Number(raw) : Number.parseInt(raw, 10);
  return Number.isFinite(parsed) ? parsed : null;
}

async function saveModelSettingsFlow() {
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  if (!state.activeProfileId || !modelName) {
    setInlineStatus(els.modelSettingsStatus, "Нет активного профиля или модели.", "warning");
    return;
  }

  try {
    const memTurnsValue = parseOptionalNumber(els.memTurnsInput?.value, "int");
    const residencySettings = collectResidencySettings();
    const currentResidentLimit = Number(
      state.modelSettingsState?.overrides?.max_resident_target_models ??
        state.modelSettingsState?.effective?.max_resident_target_models ??
        RESIDENCY_DEFAULTS.max_resident_target_models,
    );
    if (
      residencySettings.max_resident_target_models >= 4 &&
      residencySettings.max_resident_target_models !== currentResidentLimit
    ) {
      const approved = await openConfirmDialog({
        eyebrow: "Ollama memory",
        title: "Высокий лимит моделей в памяти",
        message:
          "Вы выбрали высокий лимит моделей в памяти.\n\nНа Mac с 16 GB RAM это может привести к повышенному расходу памяти, swap, нагреву, замедлению системы и долгой выгрузке моделей из Ollama.\n\nРекомендуемое значение для MBP M1 Pro 16GB: 2 модели.\n\nПродолжить?",
        confirmLabel: "Подтвердить",
        cancelLabel: "Отмена",
        returnFocus: els.maxResidentTargetModelsSelect,
      });
      if (!approved) {
        if (els.maxResidentTargetModelsSelect) {
          els.maxResidentTargetModelsSelect.value = String(
            currentResidentLimit || RESIDENCY_DEFAULTS.max_resident_target_models,
          );
          queueSyncAppSelects();
        }
        setInlineStatus(els.modelSettingsStatus, "Высокий лимит не сохранён.", "warning");
        return;
      }
    }
    const memTurnsWarning =
      memTurnsValue && memTurnsValue > 12
        ? "Большое значение памяти увеличивает размер prompt, замедляет ответы и может ухудшить качество. Для длинных диалогов лучше использовать summary memory."
        : "";
    if (memTurnsWarning) {
      setInlineStatus(els.modelSettingsStatus, memTurnsWarning, "warning");
    }
    const data = await request("/model_settings", {
      method: "POST",
      body: buildModelSettingsPayload({
        temperature: parseOptionalNumber(els.temperatureInput?.value, "float"),
        output_tokens: parseOptionalNumber(els.maxTokensInput?.value, "int"),
        thinking_tokens: parseOptionalNumber(els.thinkingTokensInput?.value, "int"),
        num_ctx: parseOptionalNumber(els.numCtxInput?.value, "int"),
        ollama_keep_alive: collectKeepAliveValue(),
        ollama_think: modelSupportsThinking(modelName)
          ? thinkingSelection(els.ollamaThinkSelect?.value, getModelThinkingMetadata(modelName))
          : null,
      }),
    });
    state.modelSettingsState = data || state.modelSettingsState;
    const profileSettingsPatch = {
      ...residencySettings,
      streaming_enabled: Boolean(els.streamingEnabledToggle?.checked),
      chat_console_diagnostics_enabled: activeProfileChatDiagnosticsEnabled(),
    };
    if (memTurnsValue !== null) {
      profileSettingsPatch.mem_turns = memTurnsValue;
    }
    if (Object.keys(profileSettingsPatch).length) {
      const updatedProfile = await saveActiveProfilePreferences({ settings: profileSettingsPatch });
      if (!updatedProfile) {
        throw new Error("не удалось сохранить настройки профиля");
      }
    }
    await refreshModelSettings({ silent: true });
    setInlineStatus(
      els.modelSettingsStatus,
      memTurnsWarning ? `Настройки сохранены. ${memTurnsWarning}` : "Настройки сохранены.",
      memTurnsWarning ? "warning" : "success",
    );
  } catch (error) {
    setInlineStatus(
      els.modelSettingsStatus,
      `Не удалось сохранить настройки: ${error.message || error}`,
      "error",
    );
  }
}

async function saveQuickThinkingModeFlow({ notify = true } = {}) {
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  if (!state.activeProfileId || !modelName || !modelSupportsThinking(modelName)) {
    renderQuickThinkingControl(state.modelSettingsState?.effective?.ollama_think);
    return;
  }
  const nextMode = thinkingSelection(
    els.quickThinkingControl?.dataset.thinkingMode,
    getModelThinkingMetadata(modelName),
  );
  try {
    const data = await request("/model_settings", {
      method: "POST",
      body: buildModelSettingsPayload({ ollama_think: nextMode }),
    });
    state.modelSettingsState = data || state.modelSettingsState;
    renderModelSettings();
    if (notify) setFooter(`Thinking: ${nextMode} для текущей модели.`, "success");
  } catch (error) {
    renderModelSettings();
    setFooter(`Не удалось сохранить Thinking: ${error.message || error}`, "error");
  }
}

async function resetModelSettingsFlow() {
  const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
  if (!state.activeProfileId || !modelName) {
    setInlineStatus(els.modelSettingsStatus, "Нет активного профиля или модели.", "warning");
    return;
  }

  try {
    const defaultMemTurns =
      parseOptionalNumber(state.modelSettingsState?.defaults?.mem_turns, "int") || 6;
    const defaultStreamingEnabled = state.modelSettingsState?.defaults?.streaming_enabled !== false;
    const data = await request("/model_settings/reset_to_defaults", {
      method: "POST",
      body: {
        profile_id: state.activeProfileId,
        model_name: modelName,
      },
    });
    state.modelSettingsState = data || state.modelSettingsState;
    await saveActiveProfilePreferences({
      settings: {
        mem_turns: defaultMemTurns,
        streaming_enabled: defaultStreamingEnabled,
        ...RESIDENCY_DEFAULTS,
        show_router_thinking_toggle: false,
      },
    });
    await refreshModelSettings({ silent: true });
    setInlineStatus(
      els.modelSettingsStatus,
      "Настройки модели, память диалога и resident-политика сброшены.",
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.modelSettingsStatus,
      `Не удалось сбросить настройки: ${error.message || error}`,
      "error",
    );
  }
}

export {
  buildModelSettingsPayload,
  collectKeepAliveFromControl,
  collectKeepAliveValue,
  collectResidencySettings,
  defaultKeepAliveForModel,
  parseKeepAliveValue,
  parseOptionalNumber,
  refreshModelSettings,
  renderModelSettings,
  renderQuickThinkingControl,
  resetModelSettingsFlow,
  saveModelSettingsFlow,
  saveQuickThinkingModeFlow,
  setKeepAliveControl,
};
