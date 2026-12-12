import { privilegedRequest, request } from "./api.js";
import { loadAsrToolHistory } from "./asr-history.js";
import { loadWhisperModels } from "./asr-models.js";
import { renderAsrTool } from "./asr-tool.js";
import { STORAGE_KEYS } from "./constants.js";
import { loadHealth } from "./health.js";
import { renderContextSummary, renderMessages } from "./messages.js";
import { loadModels } from "./model-catalog.js";
import { openConfirmDialog, setFooter, setHealthBadge, setInlineStatus } from "./notifications.js";
import { loadProfiles } from "./profiles.js";
import { loadRagStatus, renderRagPanel } from "./rag.js";
import { loadSessions, renderSessionList } from "./sessions.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import { loadTtsSettings } from "./tts-library.js";
import { sleep } from "./utilities.js";

function renderDatabaseMaintenance() {
  const busy = Boolean(state.databaseMaintenanceBusy);
  if (els.cleanupDatabaseButton) {
    els.cleanupDatabaseButton.disabled = busy;
    els.cleanupDatabaseButton.textContent = busy ? "Очистка…" : "Очистить мусор";
  }
  if (els.resetDatabaseButton) {
    els.resetDatabaseButton.disabled = busy;
    els.resetDatabaseButton.textContent = busy ? "Очистка…" : "Полная очистка";
  }
}

function renderAppRuntimeMaintenance() {
  const busy = Boolean(state.appRuntimeBusy);
  if (els.restartBackendButton) {
    els.restartBackendButton.disabled = busy;
    els.restartBackendButton.textContent = busy ? "Перезапуск…" : "Перезапустить backend";
  }
  if (els.shutdownButton) {
    els.shutdownButton.disabled = busy;
    els.shutdownButton.textContent = busy ? "Остановка…" : "Остановить приложение";
  }
}

function isExpectedShutdownError(error) {
  const raw = String(error?.message || error || "").toLowerCase();
  return (
    raw.includes("failed to fetch") ||
    raw.includes("load failed") ||
    raw.includes("networkerror") ||
    raw.includes("network request failed") ||
    raw.includes("the network connection was lost")
  );
}

async function waitForBackendRestart() {
  await sleep(900);
  for (let attempt = 0; attempt < 24; attempt += 1) {
    try {
      await request("/health");
      await loadHealth({ silent: true });
      return true;
    } catch {
      state.serverHealthy = false;
      setHealthBadge("Перезапуск…", "warning");
    }
    await sleep(500);
  }
  return false;
}

async function restartBackendRuntime() {
  const approved = await openConfirmDialog({
    eyebrow: "Приложение",
    title: "Перезапустить backend?",
    message:
      "Backend localCortex будет перезапущен. Текущие генерации, транскрибации и TTS-задачи будут остановлены. Страница попробует восстановить соединение автоматически.",
    confirmLabel: "Перезапустить",
    cancelLabel: "Отмена",
    returnFocus: els.restartBackendButton,
  });
  if (!approved) return;

  state.appRuntimeBusy = true;
  renderAppRuntimeMaintenance();
  setInlineStatus(els.appRuntimeStatus, "Перезапуск backend…", "warning");
  setFooter("Перезапуск backend…", "warning");
  setHealthBadge("Перезапуск…", "warning");

  try {
    await privilegedRequest("/runtime/restart", { method: "POST", body: {} });
  } catch (error) {
    if (!isExpectedShutdownError(error)) {
      setInlineStatus(
        els.appRuntimeStatus,
        `Не удалось запустить перезапуск: ${error.message || error}`,
        "error",
      );
      setFooter(`Не удалось перезапустить backend: ${error.message || error}`, "error");
      state.appRuntimeBusy = false;
      renderAppRuntimeMaintenance();
      return;
    }
  }

  const ok = await waitForBackendRestart();
  state.appRuntimeBusy = false;
  renderAppRuntimeMaintenance();
  if (ok) {
    setInlineStatus(els.appRuntimeStatus, "Backend перезапущен.", "success");
    setFooter("Backend перезапущен.", "success");
    await Promise.all([
      loadModels({ silent: true }),
      loadWhisperModels({ silent: true }),
      loadTtsSettings({ silent: true }),
      loadProfiles(),
    ]);
    return;
  }
  setInlineStatus(
    els.appRuntimeStatus,
    "Backend не ответил после перезапуска. Проверьте launcher или терминал.",
    "error",
  );
  setFooter("Backend не ответил после перезапуска.", "error");
}

async function shutdownRuntime() {
  const approved = await openConfirmDialog({
    eyebrow: "Приложение",
    title: "Остановить приложение?",
    message:
      "Backend будет остановлен. После этого текущая страница потеряет связь с API; для нового старта понадобится launcher или ручной запуск.",
    confirmLabel: "Остановить",
    cancelLabel: "Отмена",
    returnFocus: els.shutdownButton,
  });
  if (!approved) return;

  state.appRuntimeBusy = true;
  renderAppRuntimeMaintenance();
  setInlineStatus(els.appRuntimeStatus, "Остановка приложения…", "warning");
  try {
    await privilegedRequest("/runtime/shutdown", { method: "POST", body: {} });
    setFooter("Остановка запущена. Для нового старта снова откройте launcher.", "warning");
    setHealthBadge("Остановка…", "error");
  } catch (error) {
    if (isExpectedShutdownError(error)) {
      setFooter("Остановка запущена. Для нового старта снова откройте launcher.", "warning");
      setHealthBadge("Остановлено", "error");
      return;
    }
    setFooter(`Не удалось остановить приложение: ${error.message || error}`, "error");
    setInlineStatus(
      els.appRuntimeStatus,
      `Не удалось остановить: ${error.message || error}`,
      "error",
    );
    state.appRuntimeBusy = false;
    renderAppRuntimeMaintenance();
  }
}

function formatDatabaseDeleted(result, emptyMessage = "Удалять нечего.") {
  const labels = {
    profiles: "профилей",
    chat_sessions: "чатов",
    chat_messages: "сообщений",
    transcripts: "транскриптов",
    transcript_pipeline_runs: "pipeline-запусков",
    session_summaries: "summary",
    source_documents: "документов индекса",
    document_chunks: "chunks",
    document_embeddings: "embeddings",
    model_settings: "настроек моделей",
  };
  const deleted = result?.deleted && typeof result.deleted === "object" ? result.deleted : {};
  const parts = Object.entries(deleted)
    .map(([key, value]) => [labels[key] || key, Number(value) || 0])
    .filter(([, value]) => value > 0)
    .map(([label, value]) => `${label}: ${value}`);
  return parts.length ? `Удалено: ${parts.join(" • ")}.` : emptyMessage;
}

function clearClientDatabaseState() {
  writeStored(STORAGE_KEYS.activeProfileId, "");
  writeStored(STORAGE_KEYS.activeSessionId, "");
  state.activeProfileId = null;
  state.currentSessionId = null;
  state.sessions = [];
  state.messages = [];
  state.latestTranscript = null;
  state.asrToolHistory = [];
  state.asrToolSelectedTranscriptId = null;
  state.asrToolSelectedTranscript = null;
  state.asrToolPipelineRun = null;
  state.ragStatus = null;
  renderSessionList();
  renderMessages();
  renderContextSummary();
  renderAsrTool();
  renderRagPanel();
}

async function cleanupDatabaseGarbage() {
  const approved = await openConfirmDialog({
    eyebrow: "База данных",
    title: "Очистить данные и артефакты?",
    message:
      "Будут удалены осиротевшие записи БД и временные артефакты сборки/проверок из .temporary. Отчёты и файлы в temporary, модели и данные приложения сохраняются.",
    confirmLabel: "Очистить",
    returnFocus: els.cleanupDatabaseButton,
  });
  if (!approved) return;

  state.databaseMaintenanceBusy = true;
  renderDatabaseMaintenance();
  setInlineStatus(els.databaseStatus, "Очистка БД…", "warning");

  try {
    const result = await privilegedRequest("/database/cleanup", {
      method: "POST",
      body: { vacuum: true },
    });
    setInlineStatus(
      els.databaseStatus,
      `${formatDatabaseDeleted(result, "Мусор БД не найден.")} ${result.cleaned_artifacts?.length ? `Удалены артефакты: ${result.cleaned_artifacts.join(", ")}.` : "Артефакты сборки и проверок не найдены."}`,
      "success",
    );
    setFooter("Очистка БД завершена.", "success");
    await Promise.all([
      loadSessions({ preferredSessionId: state.currentSessionId }),
      loadAsrToolHistory({ silent: true }),
      loadRagStatus({ silent: true }),
    ]);
  } catch (error) {
    setInlineStatus(els.databaseStatus, `Ошибка очистки БД: ${error.message || error}`, "error");
    setFooter(`Не удалось очистить БД: ${error.message || error}`, "error");
  } finally {
    state.databaseMaintenanceBusy = false;
    renderDatabaseMaintenance();
  }
}

async function resetDatabaseFully() {
  const approved = await openConfirmDialog({
    eyebrow: "База данных",
    title: "Сбросить LocalCortex до заводского состояния?",
    message:
      "Будут удалены все профили и данные приложения: чаты, транскрипты, RAG-файлы, вложения, история и аудио TTS, временные файлы и артефакты. Выберите, удалять ли скачанные модели.",
    confirmLabel: "Удалить модели",
    secondaryLabel: "Сохранить модели",
    secondaryValue: "keep_models",
    dismissValue: "cancel",
    returnFocus: els.resetDatabaseButton,
  });
  if (approved === "cancel" || approved === false) return;
  const deleteModels = approved !== "keep_models";

  state.databaseMaintenanceBusy = true;
  renderDatabaseMaintenance();
  setInlineStatus(els.databaseStatus, "Сброс приложения…", "warning");

  try {
    const result = await privilegedRequest("/database/reset", {
      method: "POST",
      body: { confirm: "RESET_DATABASE", vacuum: true, delete_models: deleteModels },
    });
    clearClientDatabaseState();
    await loadProfiles();
    await Promise.all([
      loadModels({ silent: true }),
      loadRagStatus({ silent: true }),
      loadAsrToolHistory({ silent: true }),
    ]);
    setInlineStatus(
      els.databaseStatus,
      `${formatDatabaseDeleted(result)} Создан новый профиль Default.`,
      "success",
    );
    setFooter(
      deleteModels
        ? "LocalCortex сброшен. Скачанные модели удалены."
        : "LocalCortex сброшен. Скачанные модели сохранены.",
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.databaseStatus,
      `Ошибка полной очистки: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось полностью очистить БД: ${error.message || error}`, "error");
  } finally {
    state.databaseMaintenanceBusy = false;
    renderDatabaseMaintenance();
  }
}

export {
  cleanupDatabaseGarbage,
  clearClientDatabaseState,
  formatDatabaseDeleted,
  isExpectedShutdownError,
  renderAppRuntimeMaintenance,
  renderDatabaseMaintenance,
  resetDatabaseFully,
  restartBackendRuntime,
  shutdownRuntime,
  waitForBackendRestart,
};
