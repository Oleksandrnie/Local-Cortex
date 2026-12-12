import { request } from "./api.js";
import { syncKnowledgeSearchControl } from "./composer.js";
import { syncMobileScrollLock } from "./layout.js";
import { renderContextSummary, renderTranscriptStrip } from "./messages.js";
import { closeQuickModelMenu } from "./model-picker.js";
import { openConfirmDialog, setFooter, setInlineStatus } from "./notifications.js";
import {
  getActiveProfilePreferences,
  saveActiveProfilePreferences,
} from "./profile-preferences.js";
import { describeRagUploadError, ragUploadReport, uploadRagBatches } from "./rag_upload.mjs";
import { toggleComposerMenu } from "./select-controls.js";
import { els, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";
import { escapeHtml } from "./text-format.js";
import { sleep } from "./utilities.js";
import { closeVoiceModelMenu } from "./voice-recording.js";

function activeProfileRagEnabled() {
  const preferences = getActiveProfilePreferences();
  const value = preferences?.settings?.rag_enabled;
  if (typeof value === "string") {
    return value.trim().toLowerCase() === "true";
  }
  return value === true || value === 1;
}

function renderRagButton() {
  if (!els.openRagButton) return;
  const enabled = activeProfileRagEnabled();
  els.openRagButton.classList.toggle("rag-status-button--on", enabled);
  els.openRagButton.setAttribute("aria-pressed", enabled ? "true" : "false");
  els.openRagButton.setAttribute(
    "aria-label",
    enabled ? "Открыть RAG, включён" : "Открыть RAG, выключен",
  );
  els.openRagButton.title = enabled
    ? "RAG включён для активного профиля"
    : "RAG выключен для активного профиля";
}

function closeRagQuickMenu() {
  if (!els.ragQuickMenu) return;
  els.ragQuickMenu.hidden = true;
  els.ragQuickMenu.style.left = "";
  els.ragQuickMenu.style.top = "";
  state.ragQuickMenuPosition = null;
}

function positionRagQuickMenu(clientX, clientY) {
  if (!els.ragQuickMenu || els.ragQuickMenu.hidden) return;
  const rect = els.ragQuickMenu.getBoundingClientRect();
  const padding = 12;
  const left = Math.max(padding, Math.min(clientX, window.innerWidth - rect.width - padding));
  const top = Math.max(padding, Math.min(clientY, window.innerHeight - rect.height - padding));
  els.ragQuickMenu.style.left = `${left}px`;
  els.ragQuickMenu.style.top = `${top}px`;
}

function renderRagQuickMenu() {
  syncKnowledgeSearchControl();
  renderRagButton();
  if (!els.ragQuickEnabledToggle) return;
  els.ragQuickEnabledToggle.disabled = !state.activeProfileId;
  els.ragQuickEnabledToggle.checked = activeProfileRagEnabled();
  if (!els.ragQuickMenu?.hidden && state.ragQuickMenuPosition) {
    positionRagQuickMenu(state.ragQuickMenuPosition.x, state.ragQuickMenuPosition.y);
  }
}

function ragReindexErrorLabel(code) {
  return (
    {
      rag_embedding_configuration_error: "Проверьте настройки embedding provider.",
      rag_embedding_provider_unavailable: "Локальная embedding-модель недоступна.",
      rag_embedding_provider_incompatible: "Embedding provider вернул несовместимые векторы.",
      rag_embedding_source_changed:
        "Источники изменились во время работы. Запустите переиндексацию ещё раз.",
      rag_embedding_reindex_failed: "Переиндексация завершилась ошибкой.",
    }[String(code || "")] || "Переиндексация завершилась ошибкой."
  );
}

function renderRagEmbeddingGeneration(status) {
  const generation = status?.embedding_generation || {};
  const operation = generation.operation || null;
  const operationActive = ["queued", "running"].includes(String(operation?.status || ""));
  const failedOperation = operation?.status === "failed" && generation.status !== "ready";
  const stateName = operationActive
    ? String(operation.status)
    : failedOperation
      ? "failed"
      : String(generation.status || "unknown");
  const labels = {
    ready: "Готов",
    ingest_required: "Сначала индексируйте файлы",
    reindex_required: "Нужна переиндексация",
    configuration_error: "Ошибка настройки",
    queued: "В очереди",
    running: "Переиндексация…",
    failed: "Ошибка переиндексации",
    unknown: "Статус неизвестен",
  };
  const descriptor = status?.embedding || operation?.embedding || {};
  const lexicalOnly = descriptor.provider === "local_hash";
  const provider = [descriptor.provider, descriptor.model, descriptor.version]
    .map((value) => String(value || "").trim())
    .filter(Boolean)
    .join(" • ");
  const indexed = Number(generation.indexed_chunks || 0);
  const total = Number(generation.total_chunks || 0);
  const missing = Number(generation.missing_chunks || 0);
  const pendingSources = Number(generation.pending_sources || 0);
  let details = provider || "Embedding provider не настроен.";
  if (operationActive) {
    const processed = Number(operation.processed_chunks || 0);
    const operationTotal = Number(operation.total_chunks || total || 0);
    details = `${details} • обработано ${processed} из ${operationTotal}`;
  } else if (failedOperation) {
    details = `${details} • ${ragReindexErrorLabel(operation.error_code)}`;
  } else if (generation.status === "ingest_required") {
    details = `${details} • изменённых или новых файлов: ${pendingSources}`;
  } else if (generation.status === "reindex_required") {
    details = `${details} • готово ${indexed} из ${total}, отсутствует ${missing}`;
  } else if (generation.status === "ready") {
    details = total
      ? `${details} • готово ${indexed} из ${total}`
      : `${details} • источников пока нет`;
  } else if (generation.error_code) {
    details = `${details} • ${ragReindexErrorLabel(generation.error_code)}`;
  }
  if (els.ragEmbeddingCard) {
    els.ragEmbeddingCard.dataset.state = stateName;
  }
  if (els.ragEmbeddingState) {
    els.ragEmbeddingState.textContent =
      stateName === "ready" && lexicalOnly
        ? "Лексический индекс готов"
        : labels[stateName] || labels.unknown;
  }
  if (els.ragEmbeddingDetails) {
    els.ragEmbeddingDetails.textContent =
      details + (lexicalOnly ? " • семантические embeddings не настроены" : "");
  }
  if (els.ragReindexProgress) {
    els.ragReindexProgress.hidden = !operationActive;
    if (operationActive) {
      const processed = Number(operation.processed_chunks || 0);
      const operationTotal = Number(operation.total_chunks || total || 0);
      if (operationTotal > 0) {
        els.ragReindexProgress.value = Math.min(
          100,
          Math.round((processed / operationTotal) * 100),
        );
      } else {
        els.ragReindexProgress.removeAttribute("value");
      }
    } else {
      els.ragReindexProgress.value = 0;
    }
  }
  return operationActive;
}

function renderRagPanel() {
  if (els.ragUploadReport) {
    const report = state.ragUploadReport;
    const visible = report && String(report.profileId) === String(state.activeProfileId);
    els.ragUploadReport.hidden = !visible;
    setInlineStatus(
      els.ragUploadReport,
      visible ? report.details : "",
      visible ? report.tone : "neutral",
    );
  }
  const status = state.ragStatus || {};
  const reindexActive = renderRagEmbeddingGeneration(status);
  renderRagButton();
  if (els.ragSourceDirValue) {
    els.ragSourceDirValue.textContent = status.source_dir || "rag_sources";
  }
  if (els.ragEnabledToggle) {
    els.ragEnabledToggle.disabled = !state.activeProfileId || state.ragBusy;
    els.ragEnabledToggle.checked = activeProfileRagEnabled();
  }
  [els.ragAddFilesButton, els.ragIngestButton, els.ragRefreshButton]
    .filter(Boolean)
    .forEach((button) => {
      button.disabled =
        state.ragBusy ||
        reindexActive ||
        (!state.activeProfileId && button !== els.ragRefreshButton);
    });
  if (els.ragIngestButton) {
    els.ragIngestButton.textContent = state.ragBusy ? "Индексация…" : "Индексировать файлы";
  }
  if (els.ragReindexButton) {
    const canReindex = status?.embedding_generation?.status === "reindex_required";
    els.ragReindexButton.disabled =
      state.ragBusy || reindexActive || !state.activeProfileId || !canReindex;
    els.ragReindexButton.textContent = reindexActive ? "Переиндексация…" : "Переиндексировать";
    els.ragReindexButton.title = canReindex
      ? "Создать configured embedding generation для всех chunks"
      : "Переиндексация доступна, когда статус показывает отсутствующее generation";
  }
  if (els.ragStatusText) {
    const stats = status.stats || {};
    const contextCount = Array.isArray(status.contexts) ? status.contexts.length : 0;
    els.ragStatusText.textContent = state.ragBusy
      ? "RAG обновляется…"
      : `Файлов: ${status.file_count ?? 0} • контекстов: ${contextCount} • документов: ${stats.documents ?? 0} • chunks: ${stats.chunks ?? 0} • embeddings: ${stats.embeddings ?? 0}`;
  }
  if (els.ragFileList) {
    const files = Array.isArray(status.files) ? status.files : [];
    const contexts = Array.isArray(status.contexts) ? status.contexts : [];
    const contextMarkup = contexts.length
      ? [
          '<p class="rag-file-list__section">Контекст</p>',
          ...contexts.slice(0, 100).map((item) => {
            const sourceId = String(item?.source_id || "").trim();
            const title = String(item?.title || sourceId || "ASR context").trim();
            return `
            <div class="rag-file-list__item">
              <span>${escapeHtml(title)}</span>
              <button class="rag-file-list__delete" type="button" data-rag-delete-context="${escapeHtml(sourceId)}" aria-label="Удалить ${escapeHtml(title)}">✕</button>
            </div>
          `;
          }),
        ].join("")
      : "";
    const fileMarkup = files.length
      ? [
          '<p class="rag-file-list__section">Файлы</p>',
          ...files.slice(0, 100).map(
            (file) => `
        <div class="rag-file-list__item">
          <span>${escapeHtml(file)}</span>
          <button class="rag-file-list__delete" type="button" data-rag-delete-file="${escapeHtml(file)}" aria-label="Удалить ${escapeHtml(file)}">✕</button>
        </div>
      `,
          ),
        ].join("")
      : "";
    els.ragFileList.innerHTML =
      contextMarkup || fileMarkup
        ? `${contextMarkup}${fileMarkup}`
        : '<p class="subtle">Для активного профиля RAG-источников нет. Добавьте файлы или сохраните ASR результат как контекст.</p>';
  }
}

function renderEmbeddingSetup() {
  const setup = state.embeddingSetup;
  if (!els.embeddingSetupAction) return;
  const current = setup && Number(setup.profile_id) === Number(state.activeProfileId);
  const download = current ? setup.download : null;
  const downloading = ["pending", "running"].includes(download?.state);
  const indexing = current && ["queued", "running"].includes(setup?.operation?.status);
  if (els.embeddingSetupCancel) els.embeddingSetupCancel.hidden = !downloading;
  els.embeddingSetupAction.disabled =
    !current || state.embeddingSetupBusy || downloading || indexing || setup.active;
  els.embeddingSetupAction.textContent = !current
    ? "Проверить модель"
    : state.embeddingSetupBusy
      ? "Настройка…"
      : downloading
        ? "Модель загружается…"
        : indexing
          ? "Строится индекс…"
          : setup.active
            ? "Семантический поиск включён"
            : setup.installed
              ? "Включить семантический поиск"
              : `Установить ${setup.model}`;
  if (els.embeddingSetupDetails)
    els.embeddingSetupDetails.textContent = !current
      ? "Проверьте доступность локального Ollama."
      : setup.operation?.status === "failed"
        ? "Переиндексация не завершена. Прежний индекс сохранён; проверьте модель и повторите настройку."
        : download?.state === "error"
          ? `Не удалось скачать ${setup.model}: ${download.message || "проверьте соединение и повторите"}`
          : download?.state === "canceled" && !setup.installed
            ? "Загрузка остановлена. Можно установить модель повторно."
            : indexing
              ? "Создаётся новый индекс. До завершения используется прежний; другие профили не меняются."
              : downloading
                ? `${setup.model}: ${download.message || "загрузка весов"}`
                : setup.active
                  ? `Активна локальная модель ${setup.provider.model}. Настройка сохранена для текущего профиля.`
                  : setup.installed
                    ? `${setup.model} установлена. Следующий шаг — локальная переиндексация текущего профиля.`
                    : `${setup.model} отсутствует. Загрузите веса в Ollama, затем включите семантический индекс. Источники не отправляются во внешние сервисы.`;
  if (els.embeddingSetupProgress) {
    els.embeddingSetupProgress.hidden = !downloading && !indexing;
    const total = downloading ? download.total : setup?.operation?.total_chunks;
    const done = downloading ? download.completed : setup?.operation?.processed_chunks;
    if (Number(total) > 0)
      els.embeddingSetupProgress.value = Math.round((Number(done || 0) / Number(total)) * 100);
    else els.embeddingSetupProgress.removeAttribute("value");
  }
  if (els.embeddingSetupLexical)
    els.embeddingSetupLexical.hidden = !current || !(setup.configured || setup.active);
}

async function loadEmbeddingSetup({ notify = false } = {}) {
  const profileId = state.activeProfileId;
  if (!profileId) return null;
  window.clearTimeout(state.embeddingSetupTimer);
  try {
    const setup = await request(`/rag/embedding-setup?profile_id=${encodeURIComponent(profileId)}`);
    if (Number(state.activeProfileId) !== Number(profileId)) return null;
    state.embeddingSetup = setup;
    renderEmbeddingSetup();
    if (
      ["pending", "running"].includes(setup.download?.state) ||
      ["queued", "running"].includes(setup.operation?.status)
    ) {
      state.embeddingSetupTimer = window.setTimeout(() => void loadEmbeddingSetup(), 1500);
    } else if (setup.active && state.ragStatus?.embedding?.provider !== "ollama") {
      void loadRagStatus({ silent: true });
    }
    return setup;
  } catch (error) {
    if (Number(state.activeProfileId) === Number(profileId)) {
      state.embeddingSetup = null;
      renderEmbeddingSetup();
      if (els.embeddingSetupDetails)
        els.embeddingSetupDetails.textContent = `Не удалось проверить модель: ${error.message || error}`;
      if (notify) setFooter("Не удалось проверить локальную embedding-модель.", "error");
    }
    return null;
  }
}

async function runEmbeddingSetup({ skipDownloadConfirm = false } = {}) {
  const profileId = state.activeProfileId;
  const setup = await loadEmbeddingSetup({ notify: true });
  if (!setup || Number(state.activeProfileId) !== Number(profileId) || setup.active) return;
  const action = setup.installed ? "activate" : "install";
  const approved =
    action === "install" && skipDownloadConfirm
      ? true
      : await openConfirmDialog({
          eyebrow: "Семантический поиск",
          title:
            action === "install" ? "Установить embedding-модель?" : "Включить семантический поиск?",
          message:
            action === "install"
              ? `Ollama скачает веса ${setup.model} из реестра. Это не отправляет ваши документы в интернет. После загрузки индекс включается отдельным действием.`
              : `Будет построен индекс ${setup.model} только для текущего профиля. Данные обрабатывает локальный Ollama. Прежний поиск работает до успешного завершения; остальные профили не меняются.`,
          confirmLabel: action === "install" ? "Установить" : "Построить индекс",
          returnFocus: els.embeddingSetupAction,
        });
  if (!approved || Number(state.activeProfileId) !== Number(profileId)) return;
  state.embeddingSetupBusy = true;
  renderEmbeddingSetup();
  try {
    const result = await request(
      `/rag/embedding-setup/${action}?profile_id=${encodeURIComponent(profileId)}`,
      { method: "POST", body: {} },
    );
    if (Number(state.activeProfileId) !== Number(profileId)) return;
    if (action === "activate") void pollRagReindexTask(result.task_id, profileId);
    await loadEmbeddingSetup();
  } catch (error) {
    if (Number(state.activeProfileId) === Number(profileId))
      setFooter(`Настройка семантического поиска: ${error.message || error}`, "error");
  } finally {
    state.embeddingSetupBusy = false;
    if (Number(state.activeProfileId) === Number(profileId)) renderEmbeddingSetup();
  }
}

async function offerEmbeddingSetup() {
  const setup = await loadEmbeddingSetup();
  if (
    !setup ||
    setup.active ||
    state.isSending ||
    state.confirmResolver ||
    (els.promptInput?.value || "").trim()
  )
    return;
  const profileId = state.activeProfileId;
  const key = `localcortex-semantic-setup:${profileId}:${setup.model}`;
  if (readStored(key)) return;
  writeStored(key, "offered");
  const approved = await openConfirmDialog({
    eyebrow: "Настройка поиска",
    title: setup.installed
      ? "Включить поиск по смыслу?"
      : "Установить модель для поиска по смыслу?",
    message: setup.installed
      ? "Локальная embedding-модель уже установлена. Откройте «Знания», чтобы построить индекс текущего профиля."
      : `Для семантического поиска нужна ${setup.model}. Можно скачать веса через Ollama; ваши источники останутся локально. Поиск по словам доступен и без установки.`,
    confirmLabel: setup.installed ? "Открыть настройку" : "Установить",
    cancelLabel: "Позже",
    returnFocus: els.promptInput,
  });
  if (!approved || Number(state.activeProfileId) !== Number(profileId)) return;
  await openRagPanel();
  if (!setup.installed) await runEmbeddingSetup({ skipDownloadConfirm: true });
}

async function loadRagStatus({ silent = false, resumeReindex = true } = {}) {
  try {
    const query = state.activeProfileId
      ? `?profile_id=${encodeURIComponent(state.activeProfileId)}${state.currentSessionId ? `&session_id=${encodeURIComponent(state.currentSessionId)}` : ""}`
      : "";
    state.ragStatus = await request(`/rag/status${query}`);
    renderRagPanel();
    void loadEmbeddingSetup();
    const operation = state.ragStatus?.embedding_generation?.operation;
    if (
      resumeReindex &&
      operation?.task_id &&
      ["queued", "running"].includes(String(operation.status || "")) &&
      !state.ragReindexPolling
    ) {
      void pollRagReindexTask(String(operation.task_id), Number(state.activeProfileId));
    }
  } catch (error) {
    if (!silent) {
      setFooter(`Не удалось загрузить статус RAG: ${error.message || error}`, "error");
    }
  }
}

async function pollRagReindexTask(taskId, profileId) {
  if (!taskId || !profileId || state.ragReindexPolling) return;
  state.ragReindexPolling = true;
  try {
    while (Number(state.activeProfileId) === Number(profileId)) {
      const query = new URLSearchParams({ profile_id: String(profileId) });
      const task = await request(`/rag/reindex/${encodeURIComponent(taskId)}?${query.toString()}`);
      state.ragStatus = state.ragStatus || {};
      state.ragStatus.embedding_generation = {
        ...(state.ragStatus.embedding_generation || {}),
        operation: task,
      };
      renderRagPanel();
      if (["completed", "failed"].includes(String(task.status || ""))) {
        await loadRagStatus({ silent: true, resumeReindex: false });
        if (task.status === "completed") {
          setFooter(
            `RAG: переиндексация завершена, chunks ${task.processed_chunks || 0}.`,
            "success",
          );
        } else {
          setFooter(`RAG: ${ragReindexErrorLabel(task.error_code)}`, "error");
        }
        break;
      }
      await sleep(600);
    }
  } catch (error) {
    await loadRagStatus({ silent: true, resumeReindex: false });
    setFooter(
      error?.status === 404
        ? "RAG: backend был перезапущен; состояние индекса пересчитано по локальной базе."
        : `Не удалось получить прогресс RAG: ${error.message || error}`,
      error?.status === 404 ? "warning" : "error",
    );
  } finally {
    state.ragReindexPolling = false;
    renderRagPanel();
  }
}

async function startRagReindex(returnFocus = null) {
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль для RAG.", "warning");
    return;
  }
  const generation = state.ragStatus?.embedding_generation || {};
  if (generation.status !== "reindex_required") {
    setFooter("Переиндексация сейчас не требуется.", "warning");
    return;
  }
  const descriptor = state.ragStatus?.embedding || {};
  const model = String(
    descriptor.model || state.ragStatus?.embedding_model || "configured provider",
  );
  const approved = await openConfirmDialog({
    eyebrow: "RAG",
    title: "Переиндексировать семантический индекс?",
    message: `Будут обработаны все ${generation.total_chunks || 0} chunks моделью ${model}. Операция запускается локально и может временно увеличить нагрузку.`,
    confirmLabel: "Переиндексировать",
    cancelLabel: "Отмена",
    returnFocus,
  });
  if (!approved) return;
  state.ragBusy = true;
  renderRagPanel();
  try {
    const task = await request("/rag/reindex", {
      method: "POST",
      body: { profile_id: state.activeProfileId },
    });
    state.ragStatus = state.ragStatus || {};
    state.ragStatus.embedding_generation = {
      ...(state.ragStatus.embedding_generation || {}),
      operation: task,
    };
    setFooter("RAG: переиндексация запущена локально.", "success");
    void pollRagReindexTask(String(task.task_id || ""), Number(state.activeProfileId));
  } catch (error) {
    setFooter(
      error?.message === "rag_embedding_reindex_in_progress"
        ? "RAG: другая переиндексация уже выполняется."
        : `Не удалось запустить переиндексацию RAG: ${error.message || error}`,
      "error",
    );
  } finally {
    state.ragBusy = false;
    renderRagPanel();
  }
}

async function openRagPanel() {
  if (!els.ragBackdrop) return;
  closeRagQuickMenu();
  els.ragBackdrop.hidden = false;
  syncMobileScrollLock();
  renderRagPanel();
  await loadRagStatus({ silent: true });
}

function closeRagPanel() {
  if (!els.ragBackdrop) return;
  els.ragBackdrop.hidden = true;
  syncMobileScrollLock();
}

function openRagQuickMenu() {
  if (!els.ragQuickMenu) return;
  closeRagPanel();
  closeQuickModelMenu();
  closeVoiceModelMenu();
  toggleComposerMenu(false);
  const buttonRect = els.openRagButton?.getBoundingClientRect();
  state.ragQuickMenuPosition = {
    x: Math.round(buttonRect?.left || 12),
    y: Math.round((buttonRect?.bottom || 0) + 10),
  };
  renderRagQuickMenu();
  els.ragQuickMenu.hidden = false;
  positionRagQuickMenu(state.ragQuickMenuPosition.x, state.ragQuickMenuPosition.y);
  window.setTimeout(() => els.ragQuickEnabledToggle?.focus(), 0);
}

async function ingestRagSources(force = false) {
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль для RAG.", "warning");
    return;
  }
  state.ragBusy = true;
  renderRagPanel();
  try {
    const result = await request("/rag/ingest", {
      method: "POST",
      body: { profile_id: state.activeProfileId, force },
    });
    state.ragStatus = {
      ...(state.ragStatus || {}),
      source_dir: result.source_dir,
      supported_suffixes: result.supported_suffixes,
      stats: result.stats,
    };
    await loadRagStatus({ silent: true });
    const errorCount = Array.isArray(result.errors) ? result.errors.length : 0;
    setFooter(
      `RAG индекс готов: файлов ${result.indexed}, chunks ${result.chunks_indexed}${errorCount ? `, ошибок ${errorCount}` : ""}.`,
      errorCount ? "warning" : "success",
    );
  } catch (error) {
    setFooter(`Не удалось индексировать RAG: ${error.message || error}`, "error");
  } finally {
    state.ragBusy = false;
    renderRagPanel();
  }
}

async function uploadRagFiles(files) {
  const selectedFiles = Array.from(files || []);
  if (!selectedFiles.length) return;
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль для RAG.", "warning");
    return;
  }
  const profileId = state.activeProfileId;
  state.ragUploadReport = null;
  state.ragBusy = true;
  renderRagPanel();
  try {
    const result = await uploadRagBatches(
      selectedFiles,
      async (batch) => {
        const formData = new FormData();
        batch.forEach((file) => formData.append("files", file));
        return request(`/rag/files?profile_id=${encodeURIComponent(profileId)}`, {
          method: "POST",
          body: formData,
        });
      },
      {
        onProgress: (progress) => {
          state.ragUploadReport = {
            profileId,
            tone: "neutral",
            details: `RAG: обработано ${progress.processed}/${progress.total}, добавлено ${progress.saved.length}, ошибок ${progress.errors.length}.`,
          };
          renderRagPanel();
        },
        onFileError: (failure) =>
          console.error("[RAG upload] Файл отклонён", {
            code: failure.code || failure.error || "unknown_upload_error",
            reason: failure.message || failure.error || "Неизвестная ошибка загрузки",
          }),
        onBatchError: (error) =>
          console.error("[RAG upload] Ошибка запроса", {
            code: error.code || "rag_upload_request_failed",
            reason: error.message || "Неизвестная ошибка запроса",
            status: error.status || null,
          }),
      },
    );
    const report = ragUploadReport(result);
    state.ragUploadReport = { ...report, profileId };
    if (String(state.activeProfileId) === String(profileId)) {
      state.ragStatus = result?.status || state.ragStatus;
      await loadRagStatus({ silent: true });
      setFooter(report.summary, report.tone);
    }
  } catch (error) {
    console.error("[RAG upload] Ошибка запроса", {
      code: error.code || "rag_upload_request_failed",
      reason: error.message || "Неизвестная ошибка запроса",
      status: error.status || null,
    });
    const details = describeRagUploadError({
      code: error.code || error.message,
      message: error.message,
    });
    state.ragUploadReport = { profileId, details, tone: "error" };
    if (String(state.activeProfileId) === String(profileId)) {
      setFooter(`Не удалось добавить RAG-файлы: ${error.message || error}`, "error");
    }
  } finally {
    state.ragBusy = false;
    renderRagPanel();
    if (els.ragFileInput) {
      els.ragFileInput.value = "";
    }
  }
}

async function deleteRagFile(sourceId, returnFocus = null) {
  const target = String(sourceId || "").trim();
  if (!target || !state.activeProfileId) return;
  const approved = await openConfirmDialog({
    eyebrow: "RAG",
    title: "Удалить RAG-файл?",
    message: `Файл «${target}» будет удалён из папки активного профиля и из индекса.`,
    confirmLabel: "Удалить",
    cancelLabel: "Отмена",
    returnFocus,
  });
  if (!approved) return;
  state.ragBusy = true;
  renderRagPanel();
  try {
    const query = new URLSearchParams({ profile_id: String(state.activeProfileId), path: target });
    const result = await request(`/rag/files?${query.toString()}`, { method: "DELETE" });
    state.ragStatus = result?.status || state.ragStatus;
    await loadRagStatus({ silent: true });
    const deleted = Array.isArray(result?.deleted) ? result.deleted : [target];
    setFooter(`RAG: удалено файлов ${deleted.length}.`, "success");
  } catch (error) {
    setFooter(`Не удалось удалить RAG-файл: ${error.message || error}`, "error");
  } finally {
    state.ragBusy = false;
    renderRagPanel();
  }
}

async function deleteRagContext(sourceId, returnFocus = null) {
  const target = String(sourceId || "").trim();
  if (!target || !state.activeProfileId || !state.currentSessionId) return;
  const approved = await openConfirmDialog({
    eyebrow: "RAG",
    title: "Удалить контекст?",
    message:
      "ASR context будет удалён из RAG-индекса и из подключённых transcript/context записей.",
    confirmLabel: "Удалить",
    cancelLabel: "Отмена",
    returnFocus,
  });
  if (!approved) return;
  state.ragBusy = true;
  renderRagPanel();
  try {
    const query = new URLSearchParams({
      profile_id: String(state.activeProfileId),
      session_id: String(state.currentSessionId),
      source_id: target,
    });
    const result = await request(`/rag/contexts?${query.toString()}`, { method: "DELETE" });
    state.ragStatus = result?.status || state.ragStatus;
    await loadRagStatus({ silent: true });
    if (state.latestTranscript?.id && target === `transcript:${state.latestTranscript.id}`) {
      state.latestTranscript = null;
      renderTranscriptStrip();
      renderContextSummary();
    }
    setFooter("RAG: контекст удалён.", "success");
  } catch (error) {
    setFooter(`Не удалось удалить RAG-контекст: ${error.message || error}`, "error");
  } finally {
    state.ragBusy = false;
    renderRagPanel();
  }
}

async function toggleRagForActiveProfile(enabled, { notify = true } = {}) {
  const updated = await saveActiveProfilePreferences({
    settings: { rag_enabled: Boolean(enabled) },
  });
  if (updated) {
    renderRagPanel();
    renderRagQuickMenu();
    if (notify) {
      setFooter(
        enabled
          ? "RAG включён: локальный контекст будет подмешиваться в каждый chat prompt активного профиля."
          : "RAG выключен: локальные документы не будут использоваться в chat prompt.",
        "success",
      );
    }
  } else {
    renderRagPanel();
    renderRagQuickMenu();
  }
}

export {
  activeProfileRagEnabled,
  closeRagPanel,
  closeRagQuickMenu,
  deleteRagContext,
  deleteRagFile,
  ingestRagSources,
  loadEmbeddingSetup,
  loadRagStatus,
  offerEmbeddingSetup,
  openRagPanel,
  openRagQuickMenu,
  pollRagReindexTask,
  positionRagQuickMenu,
  ragReindexErrorLabel,
  renderEmbeddingSetup,
  renderRagButton,
  renderRagEmbeddingGeneration,
  renderRagPanel,
  renderRagQuickMenu,
  runEmbeddingSetup,
  startRagReindex,
  toggleRagForActiveProfile,
  uploadRagFiles,
};
