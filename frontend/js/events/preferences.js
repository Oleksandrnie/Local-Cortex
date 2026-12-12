import {
  isWhisperModelInstalled,
  normalizeAsrBeamSize,
  normalizeAsrThreads,
  normalizePromptPreset,
} from "../asr-models.js";
import {
  resetAsrPipelineSettingsFlow,
  saveAsrDiagnosticsPreferenceFlow,
  saveAsrFullAnalysisPreferenceFlow,
  saveAsrPipelineSettingsFlow,
  setAsrPipelineSettingsExpanded,
} from "../asr-settings.js";
import { closeAsrTool } from "../asr-tool.js";
import { ASR_PIPELINE_DISABLED_VALUE } from "../constants.js";
import { cleanupDatabaseGarbage, resetDatabaseFully } from "../maintenance.js";
import { thinkingSelection } from "../model_thinking.mjs";
import { getModelThinkingMetadata } from "../llm-models.js";
import {
  applySelectedLlmModel,
  closeQuickModelMenu,
  closeQuickThinkingMenu,
  renderQuickModelPicker,
  toggleQuickModelMenu,
  toggleQuickThinkingMenu,
} from "../model-picker.js";
import {
  renderQuickThinkingControl,
  resetModelSettingsFlow,
  saveModelSettingsFlow,
  saveQuickThinkingModeFlow,
} from "../model-settings.js";
import { setFooter } from "../notifications.js";
import {
  saveActiveProfilePreferences,
  saveChatConsoleDiagnosticsPreferenceFlow,
  saveShowRouterThinkingToggleFlow,
  saveStreamingPreferenceFlow,
} from "../profile-preferences.js";
import {
  createProfileFlow,
  deleteCurrentProfileFlow,
  saveProfileSystemPromptFlow,
} from "../profiles.js";
import { toggleComposerMenu } from "../select-controls.js";
import { els, state } from "../state.js";
import { closeVoiceModelMenu } from "../voice-recording.js";

function bindPreferencesEvents() {
  els.cleanupDatabaseButton?.addEventListener("click", async () => cleanupDatabaseGarbage());
  els.resetDatabaseButton?.addEventListener("click", async () => resetDatabaseFully());
  els.createProfileButton?.addEventListener("click", async () => createProfileFlow());
  els.saveProfileSystemPromptButton?.addEventListener("click", async () =>
    saveProfileSystemPromptFlow(),
  );
  els.deleteProfileButton?.addEventListener("click", async () => deleteCurrentProfileFlow());
  els.saveModelSettingsButton?.addEventListener("click", async () => saveModelSettingsFlow());
  els.resetModelSettingsButton?.addEventListener("click", async () => resetModelSettingsFlow());
  els.streamingEnabledToggle?.addEventListener("change", async () => saveStreamingPreferenceFlow());
  els.chatConsoleDiagnosticsToggle?.addEventListener("change", async () =>
    saveChatConsoleDiagnosticsPreferenceFlow(),
  );
  els.showRouterThinkingToggle?.addEventListener("change", async () =>
    saveShowRouterThinkingToggleFlow(),
  );
  els.ollamaThinkSelect?.addEventListener("change", () => {
    renderQuickThinkingControl(els.ollamaThinkSelect.value);
    renderQuickModelPicker();
  });
  els.quickThinkingButton?.addEventListener("click", () => {
    closeQuickModelMenu();
    closeVoiceModelMenu();
    toggleQuickThinkingMenu(undefined, "desktop");
  });
  els.quickThinkingMobileButton?.addEventListener("click", () => {
    closeQuickModelMenu();
    closeVoiceModelMenu();
    toggleQuickThinkingMenu(undefined, "mobile");
  });
  const handleQuickThinkingMenuClick = async (event) => {
    const button =
      event.target instanceof Element ? event.target.closest("[data-thinking-mode]") : null;
    if (!(button instanceof HTMLElement)) return;
    const modelName = state.selectedLlmModel || els.llmModelSelect?.value || "";
    const nextMode = thinkingSelection(
      button.dataset.thinkingMode,
      getModelThinkingMetadata(modelName),
    );
    if (!els.quickThinkingControl) return;
    const trigger =
      event.currentTarget === els.quickThinkingMobileMenu
        ? els.quickThinkingMobileButton
        : els.quickThinkingButton;
    if (!button.hasAttribute("data-thinking-segment")) {
      closeQuickThinkingMenu();
      trigger?.focus();
    }
    els.quickThinkingControl.dataset.thinkingMode = nextMode;
    if (els.quickThinkingMobileControl) {
      els.quickThinkingMobileControl.dataset.thinkingMode = nextMode;
    }
    renderQuickThinkingControl(nextMode);
    await saveQuickThinkingModeFlow({ notify: !button.hasAttribute("data-thinking-segment") });
  };
  els.quickThinkingMenu?.addEventListener("click", handleQuickThinkingMenuClick);
  els.quickThinkingMobileMenu?.addEventListener("click", handleQuickThinkingMenuClick);
  [els.quickThinkingMenu, els.quickThinkingMobileMenu].filter(Boolean).forEach((menu) => {
    menu.addEventListener("keydown", (event) => {
      if (!["ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key))
        return;
      const horizontal = ["ArrowLeft", "ArrowRight"].includes(event.key);
      const buttons = Array.from(
        menu.querySelectorAll(
          horizontal
            ? "[data-thinking-segment]:not(:disabled)"
            : "[data-thinking-mode]:not(:disabled)",
        ),
      );
      if (!buttons.length) return;
      event.preventDefault();
      const current = buttons.indexOf(document.activeElement);
      const next =
        event.key === "Home"
          ? 0
          : event.key === "End"
            ? buttons.length - 1
            : (current +
                (["ArrowDown", "ArrowRight"].includes(event.key) ? 1 : -1) +
                buttons.length) %
              buttons.length;
      buttons[next].focus();
      if (horizontal) buttons[next].click();
    });
  });
  els.saveAsrPipelineSettingsButton?.addEventListener("click", async () =>
    saveAsrPipelineSettingsFlow(),
  );
  els.resetAsrPipelineSettingsButton?.addEventListener("click", async () =>
    resetAsrPipelineSettingsFlow(),
  );
  els.asrFullAnalysisEnabledToggle?.addEventListener("change", async () =>
    saveAsrFullAnalysisPreferenceFlow(),
  );
  els.asrDiagnosticsEnabledToggle?.addEventListener("change", async () =>
    saveAsrDiagnosticsPreferenceFlow(),
  );
  els.asrPipelineSettingsToggleButton?.addEventListener("click", () => {
    setAsrPipelineSettingsExpanded(!state.asrPipelineSettingsExpanded);
  });
  els.asrPipelineSettingsGrid?.addEventListener("change", (event) => {
    const control =
      event.target instanceof Element
        ? event.target.closest("[data-asr-pipeline-field='model']")
        : null;
    if (!(control instanceof HTMLSelectElement)) return;
    const row = control.closest(".pipeline-stage-row");
    const disabledStage = control.value === ASR_PIPELINE_DISABLED_VALUE;
    row
      ?.querySelectorAll(
        "[data-asr-pipeline-field='temperature'], [data-asr-pipeline-field='max_tokens']",
      )
      .forEach((input) => {
        input.disabled = disabledStage;
      });
  });
  els.llmModelSelect?.addEventListener("change", async () => {
    await applySelectedLlmModel(els.llmModelSelect.value || "");
  });
  els.quickModelButton?.addEventListener("click", () => {
    toggleComposerMenu(false);
    closeQuickThinkingMenu();
    closeVoiceModelMenu();
    toggleQuickModelMenu(undefined, "desktop");
  });
  els.quickModelMobileButton?.addEventListener("click", () => {
    toggleComposerMenu(false);
    closeQuickThinkingMenu();
    closeVoiceModelMenu();
    toggleQuickModelMenu(undefined, "mobile");
  });
  const handleQuickModelMenuClick = async (event) => {
    if (event.target instanceof Element && event.target.closest("[data-model-help]")) {
      return;
    }
    const button =
      event.target instanceof Element ? event.target.closest("[data-quick-model]") : null;
    if (!button) return;
    const modelName = button.dataset.quickModel || "";
    if (!modelName) return;
    closeQuickModelMenu();
    await applySelectedLlmModel(modelName);
  };
  els.quickModelMenu?.addEventListener("click", handleQuickModelMenuClick);
  els.quickModelMobileMenu?.addEventListener("click", handleQuickModelMenuClick);
  els.quickModelSelect?.addEventListener("change", async () => {
    await applySelectedLlmModel(els.quickModelSelect.value || "");
  });
  els.whisperModelSelect?.addEventListener("change", async () => {
    const modelName = els.whisperModelSelect.value || "small";
    const updated = await saveActiveProfilePreferences({ asr: { studio_model: modelName } });
    if (!updated) return;
    if (state.asrModels.length && !isWhisperModelInstalled(modelName)) {
      setFooter(
        `Для профиля выбрана ASR-модель ${modelName}, но она ещё не готова локально.`,
        "warning",
      );
      return;
    }
    setFooter(`Профиль обновлён: ASR Studio использует ${modelName}`, "success");
  });
  els.promptPresetSelect?.addEventListener("change", async () => {
    const promptPreset = normalizePromptPreset(els.promptPresetSelect.value);
    const updated = await saveActiveProfilePreferences({ asr: { prompt_preset: promptPreset } });
    if (!updated) return;
    setFooter(`Профиль обновлён: ASR язык распознавания ${promptPreset}`, "success");
  });
  els.asrBeamSizeInput?.addEventListener("change", async () => {
    const beamSize = normalizeAsrBeamSize(els.asrBeamSizeInput.value);
    els.asrBeamSizeInput.value = String(beamSize);
    const updated = await saveActiveProfilePreferences({ asr: { beam_size: beamSize } });
    if (!updated) return;
    setFooter(`Профиль обновлён: ASR beam ${beamSize}`, "success");
  });
  els.asrThreadsInput?.addEventListener("change", async () => {
    const threads = normalizeAsrThreads(els.asrThreadsInput.value);
    els.asrThreadsInput.value = String(threads);
    const updated = await saveActiveProfilePreferences({ asr: { threads } });
    if (!updated) return;
    setFooter(`Профиль обновлён: ASR threads ${threads}`, "success");
  });
  els.asrAnalysisPromptInput?.addEventListener("change", async () => {
    const analysisPrompt = String(els.asrAnalysisPromptInput.value || "").trim();
    els.asrAnalysisPromptInput.value = analysisPrompt;
    const updated = await saveActiveProfilePreferences({
      asr: { analysis_prompt: analysisPrompt },
    });
    if (!updated) return;
    setFooter(
      analysisPrompt
        ? "Профиль обновлён: ASR контекст анализа сохранён."
        : "Профиль обновлён: ASR контекст анализа очищен.",
      "success",
    );
  });
  els.ttsVoiceSelect?.addEventListener("change", async () => {
    const voiceId = els.ttsVoiceSelect.value || "";
    const updated = await saveActiveProfilePreferences({ tts: { voice_id: voiceId } });
    if (!updated) return;
    setFooter(`Профиль обновлён: TTS-голос ${voiceId || "не выбран"}`, "success");
  });
  els.asrToolCloseButton?.addEventListener("click", () => closeAsrTool());
}

export { bindPreferencesEvents };
