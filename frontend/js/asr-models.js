import { request } from "./api.js";
import { renderAsrTool } from "./asr-tool.js";
import {
  ASR_ANALYSIS_LANGUAGE_DEFAULT,
  ASR_ANALYSIS_LANGUAGES,
  ASR_DEFAULT_BEAM_SIZE,
  ASR_DEFAULT_THREADS,
  ASR_PROMPT_PRESETS,
  ASR_STUDIO_DEFAULT_MODEL,
  ASR_STUDIO_DEFAULT_PROMPT_PRESET,
  WHISPER_MODELS,
} from "./constants.js";
import { renderDownloads, syncDownloadsPolling } from "./downloads.js";
import { renderLibraryPanels } from "./model-library.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import {
  applyActiveProfilePreferences,
  getActiveProfilePreferences,
} from "./profile-preferences.js";
import { queueSyncAppSelects } from "./select-controls.js";
import { els, state } from "./state.js";
import { escapeHtml } from "./text-format.js";
import { renderVoiceModelMenu, renderVoiceRecordButton } from "./voice-recording.js";

function getWhisperItems() {
  return state.asrModels.length
    ? state.asrModels
    : WHISPER_MODELS.map((name) => ({ name, installed: false }));
}

function isWhisperItemReady(item) {
  if (!item) return false;
  if (Object.prototype.hasOwnProperty.call(item, "ready")) {
    return Boolean(item.ready);
  }
  if (Object.prototype.hasOwnProperty.call(item, "runtime_installed")) {
    return Boolean(item.installed && item.runtime_installed);
  }
  return Boolean(item.installed);
}

function getWhisperItemWarnings(item) {
  return Array.isArray(item?.warnings) ? item.warnings.filter(Boolean).map(String) : [];
}

function isWhisperModelInstalled(modelName) {
  const target = String(modelName || "").trim();
  if (!target) return false;
  const item = state.asrModels.find((entry) => entry.name === target);
  return isWhisperItemReady(item);
}

function normalizePromptPreset(promptPreset) {
  const preset = String(promptPreset || "")
    .trim()
    .toLowerCase();
  return ASR_PROMPT_PRESETS.includes(preset) ? preset : ASR_STUDIO_DEFAULT_PROMPT_PRESET;
}

function normalizeAsrAnalysisLanguage(value) {
  const language = String(value || "")
    .trim()
    .toLowerCase();
  return ASR_ANALYSIS_LANGUAGES.includes(language) ? language : ASR_ANALYSIS_LANGUAGE_DEFAULT;
}

function languageForPromptPreset(promptPreset) {
  const preset = normalizePromptPreset(promptPreset);
  if (preset === "ru" || preset === "en") {
    return preset;
  }
  return "auto";
}

function normalizeAsrBeamSize(value) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return ASR_DEFAULT_BEAM_SIZE;
  return Math.min(10, Math.max(1, parsed));
}

function normalizeAsrThreads(value) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return ASR_DEFAULT_THREADS;
  return Math.min(32, Math.max(0, parsed));
}

function renderWhisperControls() {
  if (!els.whisperModelSelect || !els.promptPresetSelect) return;
  const items = getWhisperItems();
  const names = items.map((item) => item.name);
  if (!names.includes(state.selectedWhisperModel)) {
    state.selectedWhisperModel = names.includes(ASR_STUDIO_DEFAULT_MODEL)
      ? ASR_STUDIO_DEFAULT_MODEL
      : names[0] || ASR_STUDIO_DEFAULT_MODEL;
  }
  els.whisperModelSelect.innerHTML = names
    .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
    .join("");
  els.whisperModelSelect.value = state.selectedWhisperModel;
  els.promptPresetSelect.value = normalizePromptPreset(state.selectedPromptPreset);
  if (els.asrBeamSizeInput) {
    els.asrBeamSizeInput.value = String(normalizeAsrBeamSize(state.selectedAsrBeamSize));
  }
  if (els.asrThreadsInput) {
    els.asrThreadsInput.value = String(normalizeAsrThreads(state.selectedAsrThreads));
  }
  if (els.asrAnalysisPromptInput && document.activeElement !== els.asrAnalysisPromptInput) {
    els.asrAnalysisPromptInput.value = String(
      getActiveProfilePreferences()?.asr?.analysis_prompt || "",
    );
  }

  if (els.asrSettingsStatus) {
    const selectedItem = items.find((item) => item.name === state.selectedWhisperModel);
    const isInstalled = Boolean(selectedItem?.installed);
    const isReady = isWhisperItemReady(selectedItem);
    const warning = getWhisperItemWarnings(selectedItem)[0] || "";
    const analysisLanguage = normalizeAsrAnalysisLanguage(
      getActiveProfilePreferences()?.asr?.analysis_language,
    );
    const asrProfileSummary = `язык распознавания ${normalizePromptPreset(state.selectedPromptPreset)}, язык анализа ${analysisLanguage}, beam ${normalizeAsrBeamSize(state.selectedAsrBeamSize)}, threads ${normalizeAsrThreads(state.selectedAsrThreads)}`;
    setInlineStatus(
      els.asrSettingsStatus,
      isReady
        ? `ASR Studio профиля использует модель ${state.selectedWhisperModel}; ${asrProfileSummary}.`
        : isInstalled
          ? `ASR-модель ${state.selectedWhisperModel} скачана, но runtime не готов. ${warning || "Нажмите «Проверить», чтобы доскачать и собрать недостающие файлы."}`
          : `Для ASR Studio профиля выбрана модель ${state.selectedWhisperModel}, но она ещё не загружена локально.`,
      isReady ? "success" : "warning",
    );
  }

  renderLibraryPanels();
  renderAsrModelLibrary();
  renderAsrTool();
  renderVoiceModelMenu();
  renderVoiceRecordButton();
  queueSyncAppSelects();
}

function renderAsrModelLibrary() {
  if (!els.asrModelLibrary) return;
  if (!state.libraryPanels.asr) {
    els.asrModelLibrary.innerHTML = "";
    return;
  }
  const items = getWhisperItems().map((item) => ({ repo_id: "", ...item }));

  els.asrModelLibrary.innerHTML = items
    .map((item) => {
      const active = state.selectedWhisperModel === item.name;
      const isInstalled = Boolean(item.installed);
      const isReady = isWhisperItemReady(item);
      const warnings = getWhisperItemWarnings(item);
      const task =
        item.active_task ||
        state.asrDownloads.find(
          (entry) => entry.model === item.name && ["pending", "running"].includes(entry.state),
        );
      const update = state.asrUpdateChecks[item.name];
      let badge = '<span class="status-badge">Не загружена</span>';
      if (task) {
        const percent =
          typeof task.percent === "number" && task.percent > 0
            ? ` ${Math.round(task.percent)}%`
            : "";
        badge = `<span class="status-badge status-badge--warning">${escapeHtml((task.state || "running") + percent)}</span>`;
      } else if (update?.status === "update_available") {
        badge = '<span class="status-badge status-badge--warning">Есть обновление</span>';
      } else if (isReady) {
        badge = '<span class="status-badge status-badge--success">Готова</span>';
      } else if (isInstalled) {
        badge = '<span class="status-badge status-badge--warning">Требует CLI</span>';
      }
      const meta = [
        item.repo_id || null,
        item.local_revision ? `rev ${String(item.local_revision).slice(0, 8)}` : null,
      ]
        .filter(Boolean)
        .join(" • ");
      const note =
        task?.message ||
        update?.message ||
        warnings[0] ||
        (isReady
          ? "Whisper-модель готова к транскрибации."
          : "Нажмите «Проверить», чтобы скачать модель и собрать whisper-cli.");
      const downloadLabel = isReady ? "Обновить" : isInstalled ? "Дособрать" : "Загрузить";
      const forceDownload = isReady ? "1" : "0";
      return `
        <article class="model-card${isInstalled ? " model-card--installed" : ""}${active ? " model-card--active" : ""}">
          <div class="model-card__head">
            <div>
              <h5 class="model-card__title">${escapeHtml(item.name)}</h5>
              <p class="model-card__meta">${escapeHtml(meta || "Whisper model")}</p>
            </div>
            <div class="model-card__badges">${badge}${active ? '<span class="status-badge status-badge--active">Активна</span>' : ""}</div>
          </div>
          <p class="model-card__note">${escapeHtml(note)}</p>
          <div class="button-row">
            <button class="button ${active ? "button--primary" : "button--ghost"}" type="button" data-asr-model-action="select" data-asr-model="${escapeHtml(item.name)}">Выбрать</button>
            <button class="button button--ghost" type="button" data-asr-model-action="download" data-asr-model="${escapeHtml(item.name)}" data-asr-force="${forceDownload}">${downloadLabel}</button>
            <button class="button button--ghost" type="button" data-asr-model-action="check" data-asr-model="${escapeHtml(item.name)}">Проверить</button>
            ${isInstalled ? `<button class="button button--ghost" type="button" data-asr-model-action="delete" data-asr-model="${escapeHtml(item.name)}">Удалить</button>` : ""}
          </div>
        </article>
      `;
    })
    .join("");
}

async function loadWhisperModels({ silent = false } = {}) {
  try {
    const data = await request("/whisper/models");
    state.asrModels = Array.isArray(data?.items) ? data.items : [];
    state.asrDownloads = Array.isArray(data?.downloads) ? data.downloads : [];
    if (state.activeProfileId) {
      applyActiveProfilePreferences();
    } else if (!state.selectedWhisperModel) {
      state.selectedWhisperModel = data?.studio_default || ASR_STUDIO_DEFAULT_MODEL;
      state.selectedChatWhisperModel = data?.default || state.asrModels[0]?.name || "medium";
    }
    renderWhisperControls();
    renderDownloads();
    syncDownloadsPolling();
    return true;
  } catch (error) {
    if (!silent) {
      setInlineStatus(
        els.asrSettingsStatus,
        `Не удалось получить список ASR-моделей: ${error.message || error}`,
        "error",
      );
      setFooter(`Не удалось получить список ASR-моделей: ${error.message || error}`, "error");
    }
    return false;
  }
}

async function prepareAsrModel(modelName, { force = false } = {}) {
  const target = (modelName || "").trim();
  if (!target) return;
  try {
    await request("/whisper/models/prepare", {
      method: "POST",
      body: { model: target, force: Boolean(force) },
    });
    await loadWhisperModels({ silent: true });
    renderDownloads();
    setFooter(`${force ? "Обновление" : "Подготовка"} ASR-модели ${target} запущена.`, "success");
  } catch (error) {
    setFooter(`Не удалось подготовить ASR-модель: ${error.message || error}`, "error");
  }
}

async function checkAsrModelUpdate(modelName) {
  const target = (modelName || "").trim();
  if (!target) return;
  try {
    const result = await request(`/whisper/models/update-check/${encodeURIComponent(target)}`);
    state.asrUpdateChecks = { ...state.asrUpdateChecks, [target]: result };
    renderWhisperControls();
    if (result?.prepare_required) {
      setFooter(
        result?.message || `ASR-модель ${target} требует подготовки. Запускаю загрузку/сборку.`,
        "warning",
      );
      await prepareAsrModel(target, { force: false });
      return;
    }
    const status = String(result?.status || "");
    const tone =
      status === "update_available" ? "warning" : status === "up_to_date" ? "success" : "warning";
    setFooter(result?.message || `Статус модели ${target} обновлён.`, tone);
  } catch (error) {
    setFooter(`Не удалось проверить обновление ASR-модели: ${error.message || error}`, "error");
  }
}

async function deleteAsrModel(modelName) {
  const target = (modelName || "").trim();
  if (!target) return;
  if (!window.confirm(`Удалить локальную ASR-модель ${target}?`)) return;
  try {
    await request(`/whisper/models/${encodeURIComponent(target)}`, { method: "DELETE" });
    state.asrUpdateChecks = { ...state.asrUpdateChecks, [target]: null };
    await loadWhisperModels({ silent: true });
    setFooter(`ASR-модель ${target} удалена.`, "success");
  } catch (error) {
    setFooter(`Не удалось удалить ASR-модель: ${error.message || error}`, "error");
  }
}

export {
  checkAsrModelUpdate,
  deleteAsrModel,
  getWhisperItemWarnings,
  getWhisperItems,
  isWhisperItemReady,
  isWhisperModelInstalled,
  languageForPromptPreset,
  loadWhisperModels,
  normalizeAsrAnalysisLanguage,
  normalizeAsrBeamSize,
  normalizeAsrThreads,
  normalizePromptPreset,
  prepareAsrModel,
  renderAsrModelLibrary,
  renderWhisperControls,
};
