import {
  clearAsrToolHistory,
  closeAsrHistoryContextMenu,
  deleteAsrToolTranscript,
  loadAsrToolHistory,
  openAsrHistoryContextMenu,
  renderAsrToolHistory,
} from "../asr-history.js";
import {
  isWhisperModelInstalled,
  normalizeAsrAnalysisLanguage,
  normalizePromptPreset,
} from "../asr-models.js";
import { applyAsrTextSearch, setAsrToolTab } from "../asr-output.js";
import { confirmAsrFullAnalysisRisk } from "../asr-settings.js";
import {
  clearAsrToolEditor,
  copyAsrToolText,
  deleteSelectedAsrToolTranscript,
  downloadAsrToolText,
  insertAsrToolIntoPrompt,
  minimizeAsrTool,
  regenerateAsrSummary,
  renderAsrTool,
  retranscribeAsrToolFile,
  runAsrPipelineAction,
  runAsrToolTranscription,
  runSelectedAsrAnalysisMode,
  saveAsrPipelineAsContext,
  saveAsrSpeakerOverrides,
  saveAsrToolTranscript,
  selectAsrToolTranscript,
  sendAsrToolTextToChat,
  stopAsrToolProcessing,
  toggleAsrToolFullscreen,
} from "../asr-tool.js";
import { startAsrToolDrag, startAsrToolResize } from "../asr-window.js";
import { ASR_STUDIO_DEFAULT_MODEL } from "../constants.js";
import {
  clearDropOverlay,
  handleDroppedDataTransfer,
  handleDropZoneDragEnter,
  handleDropZoneDragLeave,
  handleDropZoneDragOver,
  isFileDragEvent,
} from "../file-drop.js";
import { setAsrHistoryCollapsed } from "../layout.js";
import { setFooter, setInlineStatus } from "../notifications.js";
import {
  asrFullAnalysisEnabled,
  saveActiveProfilePreferences,
  setAsrAnalysisMode,
  setAsrAnalysisModeMenuOpen,
} from "../profile-preferences.js";
import { openAsrPipelineSettings } from "../settings.js";
import { els, state } from "../state.js";

function bindAsrEvents() {
  els.asrToolMinimizeButton?.addEventListener("click", () => minimizeAsrTool());
  els.asrToolFullscreenButton?.addEventListener("click", () => toggleAsrToolFullscreen());
  els.asrToolHeader?.addEventListener("mousedown", (event) => {
    startAsrToolDrag(event);
  });
  els.asrToolWindow?.addEventListener("dragenter", (event) => {
    handleDropZoneDragEnter(event, "asr");
  });
  els.asrToolWindow?.addEventListener("dragover", (event) => {
    handleDropZoneDragOver(event, "asr");
  });
  els.asrToolWindow?.addEventListener("dragleave", (event) => {
    handleDropZoneDragLeave(event, "asr");
  });
  els.asrToolWindow?.addEventListener("drop", async (event) => {
    if (!isFileDragEvent(event)) return;
    event.preventDefault();
    clearDropOverlay("asr");
    await handleDroppedDataTransfer("asr", event.dataTransfer);
  });
  els.asrToolResizeHandle?.addEventListener("mousedown", (event) => {
    startAsrToolResize(event);
  });
  els.asrToolModelSelect?.addEventListener("change", async () => {
    const modelName = els.asrToolModelSelect.value || ASR_STUDIO_DEFAULT_MODEL;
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
  els.asrToolPromptPresetSelect?.addEventListener("change", async () => {
    const promptPreset = normalizePromptPreset(els.asrToolPromptPresetSelect.value);
    const updated = await saveActiveProfilePreferences({ asr: { prompt_preset: promptPreset } });
    if (!updated) return;
    setFooter(`Профиль обновлён: ASR язык распознавания ${promptPreset}`, "success");
  });
  els.asrToolAnalysisLanguageSelect?.addEventListener("change", async () => {
    const analysisLanguage = normalizeAsrAnalysisLanguage(els.asrToolAnalysisLanguageSelect.value);
    els.asrToolAnalysisLanguageSelect.value = analysisLanguage;
    const updated = await saveActiveProfilePreferences({
      asr: { analysis_language: analysisLanguage },
    });
    if (!updated) return;
    const label = analysisLanguage === "auto" ? "авто" : analysisLanguage;
    setFooter(`Профиль обновлён: язык summary ${label}`, "success");
  });
  els.asrToolOutput?.addEventListener("input", () => {
    state.asrToolPipelineRun = null;
    renderAsrTool();
  });
  els.asrToolSearchInput?.addEventListener("input", () => {
    state.asrToolTextSearch = els.asrToolSearchInput.value || "";
    applyAsrTextSearch();
  });
  els.asrToolHistorySearchInput?.addEventListener("input", () => {
    state.asrToolHistorySearch = els.asrToolHistorySearchInput.value || "";
    renderAsrToolHistory();
  });
  els.asrHistoryToggleButton?.addEventListener("click", () => {
    setAsrHistoryCollapsed(!state.asrHistoryCollapsed);
  });
  els.asrHistoryReopenButton?.addEventListener("click", () => {
    setAsrHistoryCollapsed(false);
  });
  document.querySelectorAll("[data-asr-tab]").forEach((button) => {
    button.addEventListener("click", () => setAsrToolTab(button.dataset.asrTab || "text"));
  });
  els.asrToolFileCard?.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (target?.closest("button")) return;
    els.asrToolOutput?.focus({ preventScroll: true });
  });
  els.asrToolFileCard?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      els.asrToolOutput?.focus({ preventScroll: true });
    }
  });
  els.asrToolRetranscribeButton?.addEventListener("click", async () => {
    await retranscribeAsrToolFile();
  });
  els.asrToolChooseFileButton?.addEventListener("click", () => {
    els.asrToolFileInput?.click();
  });
  els.asrToolPipelineSettingsButton?.addEventListener("click", () => openAsrPipelineSettings());
  els.asrToolStopButton?.addEventListener("click", async () => {
    await stopAsrToolProcessing();
  });
  els.asrToolFileInput?.addEventListener("change", async () => {
    const file = els.asrToolFileInput.files?.[0];
    if (file) {
      await runAsrToolTranscription(file);
    }
  });
  els.asrToolRefreshHistoryButton?.addEventListener("click", async () => {
    const ok = await loadAsrToolHistory();
    if (ok) {
      setInlineStatus(els.asrToolStatus, "История ASR Studio обновлена.", "success");
      setFooter("История ASR обновлена.", "success");
    }
  });
  els.asrToolAnalysisModeButton?.addEventListener("click", (event) => {
    event.preventDefault();
    setAsrAnalysisModeMenuOpen(!state.asrToolAnalysisModeMenuOpen);
  });
  els.asrToolAnalysisModeMenu?.addEventListener("click", (event) => {
    const button =
      event.target instanceof Element ? event.target.closest("[data-asr-analysis-mode]") : null;
    if (!button) return;
    event.preventDefault();
    if (button.getAttribute("aria-disabled") === "true") {
      setAsrAnalysisMode(button.dataset.asrAnalysisMode);
      return;
    }
    setAsrAnalysisMode(button.dataset.asrAnalysisMode);
  });
  els.asrToolRunAnalysisButton?.addEventListener("click", async () => {
    await runSelectedAsrAnalysisMode();
  });
  els.asrToolCleanButton?.addEventListener("click", async () => {
    setAsrToolTab("text");
    await runAsrPipelineAction("clean", "fast");
  });
  els.asrToolSummaryButton?.addEventListener("click", async () => {
    setAsrToolTab("summary");
    await runAsrPipelineAction("summary", "balanced");
  });
  els.asrToolTasksButton?.addEventListener("click", async () => {
    setAsrToolTab("tasks");
    await runAsrPipelineAction("tasks", "balanced");
  });
  els.asrToolRolesButton?.addEventListener("click", async () => {
    setAsrToolTab("roles");
    if (!state.asrToolPipelineRun?.speaker_mapping?.length) {
      if (!asrFullAnalysisEnabled()) {
        setInlineStatus(
          els.asrToolStatus,
          "Определение ролей требует полного анализа. Включите его в настройках ASR, если готовы к повышенной нагрузке.",
          "warning",
        );
        openAsrPipelineSettings();
        return;
      }
      if (!confirmAsrFullAnalysisRisk()) return;
      await runAsrPipelineAction("full", "balanced");
    }
  });
  els.asrToolFullAnalysisButton?.addEventListener("click", async () => {
    setAsrToolTab("summary");
    if (!confirmAsrFullAnalysisRisk()) return;
    await runAsrPipelineAction("full", "balanced");
  });
  els.asrToolInsertPromptButton?.addEventListener("click", () => {
    insertAsrToolIntoPrompt();
  });
  els.asrToolOpenAnalysisButton?.addEventListener("click", () => {
    setAsrToolTab(state.asrToolPipelineRun?.structured_json ? "tasks" : "summary");
  });
  els.asrToolDownloadButton?.addEventListener("click", () => {
    downloadAsrToolText();
  });
  els.asrToolSendButton?.addEventListener("click", async () => {
    await sendAsrToolTextToChat();
  });
  els.asrToolSaveContextButton?.addEventListener("click", async () => {
    await saveAsrPipelineAsContext();
  });
  els.asrToolCopyButton?.addEventListener("click", async () => {
    await copyAsrToolText();
  });
  els.asrToolSaveSpeakersButton?.addEventListener("click", async () => {
    await saveAsrSpeakerOverrides();
  });
  els.asrToolRegenerateSummaryButton?.addEventListener("click", async () => {
    await regenerateAsrSummary();
  });
  els.asrToolSaveButton?.addEventListener("click", async () => {
    await saveAsrToolTranscript();
  });
  els.asrToolClearButton?.addEventListener("click", () => {
    clearAsrToolEditor();
  });
  els.asrToolDeleteButton?.addEventListener("click", async () => {
    await deleteSelectedAsrToolTranscript();
  });
  els.asrToolClearHistoryButton?.addEventListener("click", async () => {
    await clearAsrToolHistory();
  });
  els.asrToolHistoryList?.addEventListener("click", async (event) => {
    closeAsrHistoryContextMenu();
    const deleteButton =
      event.target instanceof Element ? event.target.closest("[data-asr-history-delete-id]") : null;
    if (deleteButton) {
      event.preventDefault();
      event.stopPropagation();
      await deleteAsrToolTranscript(deleteButton.dataset.asrHistoryDeleteId);
      return;
    }
    const button =
      event.target instanceof Element ? event.target.closest("[data-asr-history-id]") : null;
    if (!button) return;
    await selectAsrToolTranscript(button.dataset.asrHistoryId);
  });
  els.asrToolHistoryList?.addEventListener("contextmenu", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const deleteButton = target?.closest("[data-asr-history-delete-id]");
    if (deleteButton) return;
    const button = target?.closest("[data-asr-history-id]");
    const transcriptId = button?.getAttribute("data-asr-history-id");
    if (!transcriptId) return;
    event.preventDefault();
    openAsrHistoryContextMenu(transcriptId, event.clientX, event.clientY);
  });
}

export { bindAsrEvents };
