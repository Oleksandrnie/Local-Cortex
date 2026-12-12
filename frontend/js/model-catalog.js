// Loads the shared Ollama inventory and coordinates the LLM and Vision views.
import { getModelId } from "./model-runtime.js";
import { getCatalogModels, getSelectableChatModels } from "./llm-models.js";
import { request } from "./api.js";
import { renderChatModelNotice } from "./composer.js";
import { AUTO_MODEL_ID, LOCAL_CALCULATOR_MODEL_ID, STORAGE_KEYS } from "./constants.js";
import { renderDownloads, syncDownloadsPolling } from "./downloads.js";
import { renderModelControls } from "./model-picker.js";
import { refreshModelSettings } from "./model-settings.js";
import { setFooter } from "./notifications.js";
import { els, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";
import { renderVisionSettings } from "./vision-settings.js";

async function loadModels({ silent = false } = {}) {
  try {
    const data = await request("/models");
    state.installedModels = Array.isArray(data?.installed) ? data.installed : [];
    state.recommendedModels = Array.isArray(data?.catalog)
      ? data.catalog
      : Array.isArray(data?.recommended)
        ? data.recommended
        : [];
    state.utilityModels = Array.isArray(data?.utility) ? data.utility : [];
    state.visionModels = Array.isArray(data?.vision_catalog) ? data.vision_catalog : [];
    state.downloads = Array.isArray(data?.downloads) ? data.downloads : [];
    state.modelDiagnostics = data?.diagnostics || null;
    state.chatModelsError = data?.error || null;
    const savedModel = readStored(STORAGE_KEYS.llmModel, "");
    const installedModelNames = new Set(state.installedModels.map((item) => item.name));
    const isSelectableNow = (modelName) =>
      modelName === AUTO_MODEL_ID ||
      modelName === LOCAL_CALCULATOR_MODEL_ID ||
      installedModelNames.has(modelName);
    const catalogIds = new Set(getSelectableChatModels().map((item) => getModelId(item)));
    catalogIds.add(AUTO_MODEL_ID);
    catalogIds.add(LOCAL_CALCULATOR_MODEL_ID);
    const installedCatalogModel = getCatalogModels().find((item) =>
      state.installedModels.some((installed) => installed.name === getModelId(item)),
    );
    if (state.selectedLlmModel && !catalogIds.has(state.selectedLlmModel)) {
      state.selectedLlmModel = "";
    }
    if (state.selectedLlmModel && !isSelectableNow(state.selectedLlmModel)) {
      state.selectedLlmModel = "";
    }
    if (!state.selectedLlmModel) {
      state.selectedLlmModel =
        savedModel && catalogIds.has(savedModel) && isSelectableNow(savedModel)
          ? savedModel
          : getModelId(installedCatalogModel) || "";
    }
    if (!state.selectedLlmModel) {
      writeStored(STORAGE_KEYS.llmModel, "");
    } else {
      writeStored(STORAGE_KEYS.llmModel, state.selectedLlmModel);
    }
    renderModelControls();
    renderVisionSettings();
    renderDownloads();
    void refreshModelSettings({ silent: true });
    syncDownloadsPolling();
  } catch (error) {
    state.chatModelsError = error.message || String(error);
    renderChatModelNotice();
    if (!silent) {
      setFooter(`Не удалось получить список моделей: ${error.message || error}`, "error");
    }
  }
}

async function ensureModelInstalled(modelName) {
  const target = String(modelName || "").trim();
  if (!target) {
    setFooter("Модель не выбрана. Выберите модель и повторите отправку.", "warning");
    return false;
  }
  if (target === AUTO_MODEL_ID) {
    return true;
  }
  if (target === LOCAL_CALCULATOR_MODEL_ID) {
    return true;
  }
  if (state.installedModels.some((item) => item.name === target)) {
    return true;
  }
  setFooter("Модель не загружена. Загрузите модель и повторите отправку.", "warning");
  return false;
}

async function deleteCurrentModel(modelNameOverride = null) {
  const modelName = (modelNameOverride || els.llmModelSelect?.value || "").trim();
  if (!modelName) return;
  if (!window.confirm(`Удалить модель ${modelName}?`)) return;

  try {
    await request(`/models/${encodeURIComponent(modelName)}`, { method: "DELETE" });
    if (state.selectedLlmModel === modelName) {
      state.selectedLlmModel = "";
      writeStored(STORAGE_KEYS.llmModel, "");
    }
    await loadModels();
    setFooter(`Модель ${modelName} удалена.`, "success");
  } catch (error) {
    setFooter(`Не удалось удалить модель: ${error.message || error}`, "error");
  }
}

export { deleteCurrentModel, ensureModelInstalled, loadModels };
