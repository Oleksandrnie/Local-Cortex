import { privilegedRequest, request } from "./api.js";
import { loadWhisperModels } from "./asr-models.js";
import { syncMobileScrollLock } from "./layout.js";
import { loadModels } from "./model-catalog.js";
import { openConfirmDialog, setFooter, setInlineStatus } from "./notifications.js";
import { els, state } from "./state.js";
import { escapeHtml, formatBytes } from "./text-format.js";
import { loadTtsSettings } from "./tts-library.js";

function renderModelTransfer() {
  if (!els.modelTransferList) return;
  const models = state.modelTransferModels || [];
  els.modelTransferList.innerHTML = models.length
    ? models
        .map(
          (item) => `
        <label class="model-transfer__item">
          <input type="checkbox" data-model-transfer-id="${escapeHtml(item.id)}"
            ${item.selectable && state.modelTransferSelectedIds.has(item.id) ? "checked" : ""}
            ${item.selectable ? "" : "disabled"} />
          <span><strong>${escapeHtml(item.model_id)}</strong><br><small>${escapeHtml(item.family)}${item.reason ? ` • ${escapeHtml(item.reason)}` : ""}</small></span>
          <span>${formatBytes(item.size || 0)}</span>
        </label>`,
        )
        .join("")
    : `<p class="subtle">${state.modelTransferPreviewLoaded ? "Готовые локальные модели не найдены." : "Проверяю локальные модели…"}</p>`;
  renderModelExportSelectionState();
  if (els.exportModelsButton) els.exportModelsButton.disabled = state.modelTransferBusy;
  if (els.importModelsButton) els.importModelsButton.disabled = state.modelTransferBusy;
  if (els.cancelModelTransferButton)
    els.cancelModelTransferButton.hidden = !state.modelTransferTaskId;
  if (els.modelTransferUploadsSummary) {
    const uploads = state.modelTransferUploads;
    els.modelTransferUploadsSummary.textContent = state.modelTransferUploadsLoading
      ? "Проверяю хранилище…"
      : uploads
        ? uploads.file_count
          ? `${uploads.file_count} ${archiveCountLabel(uploads.file_count)} · ${formatBytes(uploads.total_size || 0)}`
          : "Временных архивов нет."
        : "Не удалось получить сведения о временных архивах.";
  }
  if (els.cleanupModelTransferUploadsButton) {
    els.cleanupModelTransferUploadsButton.disabled =
      state.modelTransferBusy ||
      state.modelTransferUploadsLoading ||
      !state.modelTransferUploads?.file_count;
  }
}

function renderModelExportSelectionState() {
  const selectable = (state.modelTransferModels || []).filter((item) => item.selectable);
  const selectedCount = selectable.filter((item) =>
    state.modelTransferSelectedIds.has(item.id),
  ).length;
  if (els.selectAllModelExportInput) {
    els.selectAllModelExportInput.disabled =
      state.modelTransferPreviewLoading || selectable.length === 0;
    els.selectAllModelExportInput.checked =
      selectable.length > 0 && selectedCount === selectable.length;
    els.selectAllModelExportInput.indeterminate =
      selectedCount > 0 && selectedCount < selectable.length;
  }
  if (els.modelExportSelectionSummary) {
    const size = state.modelTransferTotalUniqueSize
      ? ` · весь набор ${formatBytes(state.modelTransferTotalUniqueSize)}`
      : "";
    els.modelExportSelectionSummary.textContent = state.modelTransferPreviewLoading
      ? "Модели загружаются…"
      : `Выбрано ${selectedCount} из ${selectable.length}${size}`;
  }
  if (els.confirmModelExportButton) {
    els.confirmModelExportButton.disabled =
      state.modelTransferBusy || state.modelTransferPreviewLoading || selectedCount === 0;
  }
}

async function loadModelTransferPreview() {
  if (state.modelTransferPreviewLoading) return;
  state.modelTransferPreviewLoading = true;
  renderModelExportSelectionState();
  setInlineStatus(els.modelTransferStatus, "Проверяю локальные модели…", "warning");
  try {
    const data = await request("/model-transfer/export-preview");
    state.modelTransferModels = data.models || [];
    state.modelTransferTotalUniqueSize = Number(data.total_unique_size || 0);
    state.modelTransferSelectedIds = new Set(
      state.modelTransferModels.filter((item) => item.selectable).map((item) => item.id),
    );
    state.modelTransferPreviewLoaded = true;
    renderModelTransfer();
    setInlineStatus(
      els.modelTransferStatus,
      `Готово моделей: ${data.complete_count || 0}. Общий уникальный размер: ${formatBytes(data.total_unique_size || 0)}.`,
      "success",
    );
  } catch (error) {
    state.modelTransferPreviewLoaded = false;
    setInlineStatus(
      els.modelTransferStatus,
      `Не удалось получить модели: ${error.message || error}`,
      "error",
    );
  } finally {
    state.modelTransferPreviewLoading = false;
    renderModelExportSelectionState();
  }
}

function ensureModelTransferPreview() {
  if (!state.modelTransferPreviewLoaded && !state.modelTransferPreviewLoading) {
    void loadModelTransferPreview();
  }
}

async function loadModelTransferUploads() {
  if (state.modelTransferUploadsLoading) return;
  state.modelTransferUploadsLoading = true;
  renderModelTransfer();
  try {
    state.modelTransferUploads = await request("/model-transfer/uploads");
  } catch (error) {
    state.modelTransferUploads = null;
  } finally {
    state.modelTransferUploadsLoading = false;
    renderModelTransfer();
  }
}

function ensureModelTransferUploads() {
  if (!state.modelTransferUploads && !state.modelTransferUploadsLoading) {
    void loadModelTransferUploads();
  }
}

function archiveCountLabel(count) {
  const lastTwo = count % 100;
  const last = count % 10;
  if (lastTwo >= 11 && lastTwo <= 14) return "архивов";
  if (last === 1) return "архив";
  if (last >= 2 && last <= 4) return "архива";
  return "архивов";
}

function formatModelTransferRuntimeRequirements(requirements = []) {
  const labels = {
    ollama_runtime: "Ollama",
    faster_whisper_runtime: "faster-whisper",
    whisper_cpp_cli: "whisper.cpp CLI",
    whisper_cpp_vad: "Silero VAD для whisper.cpp",
    piper_runtime: "Piper",
  };
  return requirements.map((item) => labels[item] || item).join(", ");
}

async function cleanupModelTransferUploads() {
  const uploads = state.modelTransferUploads;
  if (!uploads?.file_count) return;
  const approved = await openConfirmDialog({
    eyebrow: "Временные архивы",
    title: `Удалить ${uploads.file_count} ${archiveCountLabel(uploads.file_count)}?`,
    message: `Будет освобождено ${formatBytes(uploads.total_size || 0)}. Установленные модели и экспортированные bundle-файлы не будут затронуты.`,
    confirmLabel: "Удалить архивы",
    cancelLabel: "Отмена",
    returnFocus: els.cleanupModelTransferUploadsButton,
  });
  if (!approved) return;
  state.modelTransferBusy = true;
  renderModelTransfer();
  try {
    const result = await request("/model-transfer/uploads", { method: "DELETE" });
    state.modelTransferUploads = { file_count: 0, total_size: 0 };
    setInlineStatus(
      els.modelTransferStatus,
      `Удалено архивов: ${result.deleted_files || 0}. Освобождено ${formatBytes(result.freed_size || 0)}.`,
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.modelTransferStatus,
      `Не удалось очистить временные архивы: ${error.message || error}`,
      "error",
    );
  } finally {
    state.modelTransferBusy = false;
    renderModelTransfer();
  }
}

function openModelExportDialog() {
  if (!els.modelExportBackdrop) return;
  state.modelTransferSelectedIds = new Set(
    (state.modelTransferModels || []).filter((item) => item.selectable).map((item) => item.id),
  );
  renderModelTransfer();
  els.modelExportBackdrop.hidden = false;
  syncMobileScrollLock();
  ensureModelTransferPreview();
  window.setTimeout(() => {
    if (!els.selectAllModelExportInput?.disabled) {
      els.selectAllModelExportInput.focus();
    } else {
      els.closeModelExportButton?.focus();
    }
  }, 0);
}

function closeModelExportDialog({ restoreFocus = true } = {}) {
  if (!els.modelExportBackdrop || els.modelExportBackdrop.hidden) return;
  els.modelExportBackdrop.hidden = true;
  syncMobileScrollLock();
  if (restoreFocus) {
    window.setTimeout(() => els.exportModelsButton?.focus(), 0);
  }
}

async function pollModelTransferTask(taskId) {
  const task = await request(`/model-transfer/tasks/${encodeURIComponent(taskId)}`);
  if (task.status === "running") {
    setInlineStatus(
      els.modelTransferStatus,
      `Упаковка: ${task.processed_files || 0}/${task.total_files || "?"} файлов, ${formatBytes(task.processed_bytes || 0)}.`,
      "warning",
    );
    window.setTimeout(() => void pollModelTransferTask(taskId), 500);
    return;
  }
  state.modelTransferBusy = false;
  state.modelTransferTaskId = null;
  renderModelTransfer();
  if (task.status === "completed") {
    setInlineStatus(els.modelTransferStatus, "Bundle готов. Начинаю скачивание…", "success");
    window.location.assign(`/model-transfer/exports/${encodeURIComponent(taskId)}/download`);
  } else {
    setInlineStatus(
      els.modelTransferStatus,
      task.status === "cancelled"
        ? "Экспорт отменён."
        : `Ошибка экспорта: ${task.error_code || "unknown"}`,
      "error",
    );
  }
}

async function startModelExport() {
  const selected = Array.from(state.modelTransferSelectedIds);
  if (!selected.length) {
    if (els.modelExportSelectionSummary) {
      els.modelExportSelectionSummary.textContent = "Выберите хотя бы одну готовую модель.";
    }
    return;
  }
  closeModelExportDialog({ restoreFocus: false });
  state.modelTransferBusy = true;
  renderModelTransfer();
  try {
    const task = await request("/model-transfer/exports", {
      method: "POST",
      body: { models: selected },
    });
    state.modelTransferTaskId = task.task_id;
    renderModelTransfer();
    await pollModelTransferTask(task.task_id);
  } catch (error) {
    state.modelTransferBusy = false;
    renderModelTransfer();
    setInlineStatus(
      els.modelTransferStatus,
      `Не удалось начать экспорт: ${error.message || error}`,
      "error",
    );
  }
}

async function inspectModelImport(file) {
  const form = new FormData();
  form.append("bundle", file);
  state.modelTransferBusy = true;
  renderModelTransfer();
  setInlineStatus(els.modelTransferStatus, `Проверяю ${file.name}…`, "warning");
  try {
    const result = await request("/model-transfer/import-inspect", { method: "POST", body: form });
    const runtimeRequirements = formatModelTransferRuntimeRequirements(
      result.runtime_requirements || [],
    );
    const runtimeNotice = runtimeRequirements
      ? ` На целевом устройстве потребуются локальные runtime: ${runtimeRequirements}.`
      : "";
    setInlineStatus(
      els.modelTransferStatus,
      `Bundle исправен: ${result.models?.length || 0} моделей, ${formatBytes(result.total_size || 0)}.${runtimeNotice} Ожидается подтверждение.`,
      "success",
    );
    const approved = await openConfirmDialog({
      eyebrow: "Импорт моделей",
      title: `Импортировать ${result.models?.length || 0} моделей?`,
      message: `localCortex повторно проверит bundle и добавит веса в текущие пути моделей. Существующие отличающиеся файлы не будут заменены.${runtimeNotice}`,
      confirmLabel: "Импортировать",
      cancelLabel: "Отмена",
      returnFocus: els.importModelsButton,
    });
    if (!approved) {
      await request(`/model-transfer/uploads/${encodeURIComponent(result.upload_id)}`, {
        method: "DELETE",
      });
      setInlineStatus(els.modelTransferStatus, "Импорт отменён до изменения хранилища.", "warning");
      return;
    }
    setInlineStatus(els.modelTransferStatus, "Повторно проверяю и импортирую модели…", "warning");
    const applied = await request("/model-transfer/imports", {
      method: "POST",
      body: { upload_id: result.upload_id },
    });
    const appliedRequirements = formatModelTransferRuntimeRequirements(
      applied.runtime_requirements || [],
    );
    const appliedNotice = appliedRequirements
      ? ` Проверьте локальные runtime: ${appliedRequirements}.`
      : "";
    setInlineStatus(
      els.modelTransferStatus,
      `Импорт завершён: добавлено файлов ${applied.published_files || 0}, идентичных пропущено ${applied.skipped_files || 0}.${appliedNotice}`,
      "success",
    );
    await Promise.all([
      loadModels({ silent: true }),
      loadWhisperModels({ silent: true }),
      loadTtsSettings({ silent: true }),
      loadModelTransferPreview(),
      loadModelTransferUploads(),
    ]);
  } catch (error) {
    setInlineStatus(
      els.modelTransferStatus,
      `Bundle не принят: ${error.message || error}`,
      "error",
    );
  } finally {
    state.modelTransferBusy = false;
    if (els.importModelsInput) els.importModelsInput.value = "";
    renderModelTransfer();
  }
}

async function loadStoragePaths() {
  try {
    const data = await privilegedRequest("/storage/paths", {}, { interactive: false });
    if (!data) return;
    state.modelsDir = data?.paths?.base || state.modelsDir || "";
    if (els.modelsDirInput) {
      els.modelsDirInput.value = state.modelsDir;
    }
  } catch {
    // ignore
  }
}

async function saveModelsDir(moveExisting) {
  const target = (els.modelsDirInput?.value || "").trim();
  if (!target) {
    setFooter("Укажите путь к папке моделей.", "warning");
    return;
  }

  try {
    const data = await privilegedRequest("/storage/paths", {
      method: "POST",
      body: { models_dir: target, move_existing: moveExisting },
    });
    state.modelsDir = data?.paths?.base || target;
    if (els.modelsDirInput) {
      els.modelsDirInput.value = state.modelsDir;
    }
    setFooter(`Путь к моделям обновлён: ${state.modelsDir}`, "success");
  } catch (error) {
    setFooter(`Не удалось сохранить путь к моделям: ${error.message || error}`, "error");
  }
}

export {
  archiveCountLabel,
  cleanupModelTransferUploads,
  closeModelExportDialog,
  ensureModelTransferPreview,
  ensureModelTransferUploads,
  formatModelTransferRuntimeRequirements,
  inspectModelImport,
  loadModelTransferPreview,
  loadModelTransferUploads,
  loadStoragePaths,
  openModelExportDialog,
  pollModelTransferTask,
  renderModelExportSelectionState,
  renderModelTransfer,
  saveModelsDir,
  startModelExport,
};
