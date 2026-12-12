import { request } from "../api.js";
import {
  checkAsrModelUpdate,
  deleteAsrModel,
  isWhisperModelInstalled,
  loadWhisperModels,
  prepareAsrModel,
} from "../asr-models.js";
import { cancelDownload, startModelDownload } from "../downloads.js";
import { deleteCurrentModel, loadModels } from "../model-catalog.js";
import { renderLibraryPanels, setLibraryOpen } from "../model-library.js";
import { applySelectedLlmModel } from "../model-picker.js";
import {
  cleanupModelTransferUploads,
  inspectModelImport,
  openModelExportDialog,
  saveModelsDir,
} from "../model-transfer.js";
import { setFooter, setInlineStatus } from "../notifications.js";
import { parseOllamaInstallInput } from "../ollama_install.mjs";
import { saveActiveProfilePreferences } from "../profile-preferences.js";
import { els, state } from "../state.js";
import {
  deleteTtsVoice,
  downloadTtsVoice,
  previewTtsVoice,
  renderTtsVoiceLibrary,
} from "../tts-library.js";
import {
  cleanupVisionCache,
  loadVisionCache,
  resetVisionSettingsFlow,
  saveVisionSettingsFlow,
  visionSettingsValues,
} from "../vision-settings.js";

function bindModelLibraryEvents() {
  els.refreshModelsButton?.addEventListener("click", async () => {
    await loadModels();
    setFooter("Список моделей обновлён.", "success");
  });
  els.chatLibraryToggle?.addEventListener("click", () => {
    setLibraryOpen("chat", !state.libraryPanels.chat);
  });
  els.asrLibraryToggle?.addEventListener("click", () => {
    setLibraryOpen("asr", !state.libraryPanels.asr);
  });
  els.ttsLibraryToggle?.addEventListener("click", () => {
    const nextOpen = !state.libraryPanels.tts;
    setLibraryOpen("tts", nextOpen);
    if (nextOpen) {
      els.ttsVoiceSearchInput?.focus();
    }
  });
  els.ttsVoiceSearchInput?.addEventListener("input", () => {
    state.ttsVoiceSearch = els.ttsVoiceSearchInput.value || "";
    renderLibraryPanels();
    renderTtsVoiceLibrary();
  });
  els.refreshAsrModelsButton?.addEventListener("click", async () => {
    const ok = await loadWhisperModels();
    if (ok) {
      setFooter("Список ASR-моделей обновлён.", "success");
    }
  });
  els.downloadModelButton?.addEventListener("click", async () => {
    try {
      const parsed = parseOllamaInstallInput(els.downloadModelInput?.value || "");
      const started = await startModelDownload(parsed.model);
      if (started) {
        if (els.ollamaInstaller) els.ollamaInstaller.open = true;
        setInlineStatus(
          els.ollamaInstallerStatus,
          `Загрузка ${parsed.model} запущена. Прогресс — ниже; модель не запускается автоматически.`,
          "success",
        );
      } else if (started === false) {
        setInlineStatus(
          els.ollamaInstallerStatus,
          "Загрузка не запущена: подтверждение отменено.",
          "warning",
        );
      } else {
        setInlineStatus(
          els.ollamaInstallerStatus,
          "Не удалось запустить загрузку. Подробности — в строке состояния приложения.",
          "error",
        );
      }
      if (parsed.ignoredRun && started) {
        setInlineStatus(
          els.ollamaInstallerStatus,
          `Команда run проигнорирована. Загружается ${parsed.model}; после загрузки выбери модель вручную.`,
          "success",
        );
      }
    } catch (error) {
      setInlineStatus(els.ollamaInstallerStatus, error.message, "error");
    }
  });
  els.deleteModelButton?.addEventListener("click", async () => {
    await deleteCurrentModel();
  });
  els.recommendedModels?.addEventListener("click", async (event) => {
    if (event.target instanceof Element && event.target.closest("[data-model-help]")) {
      return;
    }
    const button = event.target.closest("[data-recommended-model]");
    if (!button) return;
    const modelName = button.dataset.recommendedModel || "";
    const isUtility = button.dataset.utilityModel === "1";
    const isInstalled = state.installedModels.some((item) => item.name === modelName);
    if (isUtility) {
      if (!isInstalled) {
        await startModelDownload(modelName);
        return;
      }
      setFooter(
        `${button.querySelector(".chip-button__label")?.textContent || modelName} используется как служебная router-модель. Для чата выберите Auto / Smart Router.`,
        "info",
      );
      return;
    }
    if (isInstalled) {
      await applySelectedLlmModel(modelName);
      return;
    }
    await startModelDownload(modelName);
  });
  els.chatModelLibrary?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-chat-model-action]");
    if (!button) return;
    const action = button.dataset.chatModelAction || "";
    const modelName = button.dataset.chatModel || "";
    if (!modelName) return;
    if (action === "select") {
      await applySelectedLlmModel(modelName);
      return;
    }
    if (action === "download") {
      await startModelDownload(modelName);
      return;
    }
    if (action === "update") {
      await startModelDownload(modelName, { mode: "update" });
      return;
    }
    if (action === "delete") {
      await deleteCurrentModel(modelName);
    }
  });
  els.visionModelLibrary?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-vision-model-action]");
    if (!button) return;
    const action = button.dataset.visionModelAction || "";
    const modelName = button.dataset.visionModel || "";
    if (!modelName) return;
    if (action === "select") {
      await saveVisionSettingsFlow({
        ...visionSettingsValues(),
        vision_model: modelName,
      });
      return;
    }
    if (action === "download") {
      await startModelDownload(modelName);
      return;
    }
    if (action === "update") {
      await startModelDownload(modelName, { mode: "update" });
      return;
    }
    if (action === "delete") {
      await deleteCurrentModel(modelName);
    }
  });
  els.refreshVisionButton?.addEventListener("click", async () => {
    await loadModels();
    await loadVisionCache({ silent: true });
    setInlineStatus(els.visionSettingsStatus, "Vision runtime и каталог обновлены.", "success");
  });
  els.saveVisionSettingsButton?.addEventListener("click", () => saveVisionSettingsFlow());
  els.resetVisionSettingsButton?.addEventListener("click", resetVisionSettingsFlow);
  els.refreshVisionCacheButton?.addEventListener("click", () => loadVisionCache());
  els.cleanupVisionOrphansButton?.addEventListener("click", () => cleanupVisionCache("orphans"));
  els.cleanupVisionCacheButton?.addEventListener("click", () => cleanupVisionCache("profile"));
  els.asrModelLibrary?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-asr-model-action]");
    if (!button) return;
    const action = button.dataset.asrModelAction || "";
    const modelName = button.dataset.asrModel || "";
    if (!modelName) return;
    if (action === "select") {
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
      return;
    }
    if (action === "download") {
      await prepareAsrModel(modelName, { force: button.dataset.asrForce === "1" });
      return;
    }
    if (action === "check") {
      await checkAsrModelUpdate(modelName);
      return;
    }
    if (action === "delete") {
      await deleteAsrModel(modelName);
    }
  });
  els.ttsVoiceLibrary?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-tts-voice-action]");
    if (!button) return;
    const action = button.dataset.ttsVoiceAction || "";
    const voiceKey = button.dataset.ttsVoiceKey || "";
    const voiceId = button.dataset.ttsVoiceId || "";

    if (action === "select" && voiceId) {
      const updated = await saveActiveProfilePreferences({ tts: { voice_id: voiceId } });
      if (!updated) return;
      setFooter(`Профиль обновлён: TTS-голос ${voiceId}`, "success");
      return;
    }
    if (action === "preview") {
      await previewTtsVoice(voiceKey);
      return;
    }
    if (action === "download") {
      await downloadTtsVoice(voiceKey, { force: button.dataset.ttsForce === "1" });
      return;
    }
    if (action === "delete") {
      await deleteTtsVoice(voiceKey);
    }
  });
  els.downloadList?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-cancel-download]");
    if (!button) return;
    await cancelDownload(button.dataset.cancelDownload || "");
  });
  els.ollamaInstallerDownloads?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-cancel-download]");
    if (button) await cancelDownload(button.dataset.cancelDownload || "");
  });
  els.applyModelsDirButton?.addEventListener("click", async () => {
    await saveModelsDir(false);
  });
  els.moveModelsDirButton?.addEventListener("click", async () => {
    await saveModelsDir(true);
  });
  els.exportModelsButton?.addEventListener("click", openModelExportDialog);
  els.importModelsButton?.addEventListener("click", () => els.importModelsInput?.click());
  els.importModelsInput?.addEventListener("change", () => {
    const file = els.importModelsInput?.files?.[0];
    if (file) void inspectModelImport(file);
  });
  els.cancelModelTransferButton?.addEventListener("click", async () => {
    if (state.modelTransferTaskId) {
      await request(
        `/model-transfer/tasks/${encodeURIComponent(state.modelTransferTaskId)}/cancel`,
        { method: "POST" },
      );
    }
  });
  els.cleanupModelTransferUploadsButton?.addEventListener(
    "click",
    () => void cleanupModelTransferUploads(),
  );
}

export { bindModelLibraryEvents };
