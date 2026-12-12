import { request } from "./api.js";
import { loadWhisperModels } from "./asr-models.js";
import { ACTIVE_DOWNLOAD_STATES } from "./constants.js";
import { loadModels } from "./model-catalog.js";
import { openConfirmDialog, setFooter } from "./notifications.js";
import { renderSettings } from "./settings.js";
import { els, state } from "./state.js";
import { escapeHtml, formatBytes } from "./text-format.js";
import { loadTtsLibrary } from "./tts-library.js";

let downloadsPollTimer = null;

function collectModelOperations() {
  const chat = (state.downloads || []).map((item) => ({ ...item, source: "chat" }));
  const asr = (state.asrDownloads || []).map((item) => ({
    ...item,
    source: "asr",
    task_id: item.task_id || item.id,
  }));
  const tts = (state.ttsVoiceDownloads || []).map((item) => ({
    ...item,
    source: "tts",
    task_id: item.id || item.task_id,
    model: item.voice_key,
  }));
  return [...chat, ...asr, ...tts].sort((left, right) => {
    const leftTs = Number(left.started_at || left.created_at || 0);
    const rightTs = Number(right.started_at || right.created_at || 0);
    return rightTs - leftTs;
  });
}

function isActiveDownloadState(stateValue) {
  return ACTIVE_DOWNLOAD_STATES.has(String(stateValue || "").trim());
}

function getActiveChatDownload(modelName = "") {
  const target = String(modelName || "").trim();
  return (
    (state.downloads || []).find(
      (item) => isActiveDownloadState(item.state) && (!target || item.model === target),
    ) || null
  );
}

function hasActiveDownload(modelName) {
  return Boolean(getActiveChatDownload(modelName));
}

function syncDownloadsPolling() {
  const hasRunning = collectModelOperations().some((item) => isActiveDownloadState(item.state));
  if (!hasRunning && downloadsPollTimer) {
    window.clearInterval(downloadsPollTimer);
    downloadsPollTimer = null;
    return;
  }
  if (hasRunning && !downloadsPollTimer) {
    downloadsPollTimer = window.setInterval(() => {
      loadModels({ silent: true });
      loadWhisperModels({ silent: true });
      loadTtsLibrary({ silent: true });
    }, 2500);
  }
}

function renderDownloads() {
  renderOllamaInstallerDownloads();
  if (!els.downloadList) return;
  const items = collectModelOperations();
  if (!items.length) {
    els.downloadList.innerHTML = '<p class="subtle">Активных загрузок нет.</p>';
    return;
  }

  els.downloadList.innerHTML = items
    .map((item) => {
      const percent =
        typeof item.percent === "number" ? Math.max(0, Math.min(100, item.percent)) : 0;
      const eta = item.eta_seconds ? ` • ETA ${item.eta_seconds}s` : "";
      const downloaded =
        item.downloaded_bytes || item.completed
          ? formatBytes(item.downloaded_bytes || item.completed)
          : "";
      const total =
        item.total_bytes || item.total ? formatBytes(item.total_bytes || item.total) : "";
      const transfer =
        downloaded && total ? ` • ${downloaded} / ${total}` : downloaded ? ` • ${downloaded}` : "";
      const canCancel = item.source === "chat" && isActiveDownloadState(item.state);
      const sourceLabel = item.source === "asr" ? "ASR" : item.source === "tts" ? "TTS" : "CHAT";
      const outputTail =
        Array.isArray(item.output_tail) && item.output_tail.length
          ? `<pre class="download-card__log">${escapeHtml(item.output_tail.slice(-4).join("\n"))}</pre>`
          : "";
      return `
        <article class="download-card">
          <div class="download-card__top">
            <strong>${escapeHtml(item.model || item.voice_key || "модель")}</strong>
            <span class="subtle">${escapeHtml(sourceLabel)} • ${escapeHtml(item.state || "")}</span>
          </div>
          <div class="download-progress"><div class="download-progress__bar" style="width:${percent}%;"></div></div>
          <div class="subtle">${escapeHtml(item.message || "Ожидание")}${escapeHtml(eta)}${escapeHtml(transfer)}</div>
          ${outputTail}
          ${canCancel ? `<div class="button-row"><button class="button button--ghost" type="button" data-cancel-download="${escapeHtml(item.task_id || "")}">Остановить</button></div>` : ""}
        </article>
      `;
    })
    .join("");
}

function renderOllamaInstallerDownloads() {
  if (!els.ollamaInstallerDownloads) return;
  const allItems = state.downloads || [];
  const activeCount = allItems.filter((item) => isActiveDownloadState(item.state)).length;
  if (els.ollamaInstallerActivity) {
    els.ollamaInstallerActivity.textContent = activeCount
      ? `Активных загрузок: ${activeCount}`
      : "";
  }
  const items = allItems.slice(0, 3);
  if (!items.length) {
    els.ollamaInstallerDownloads.innerHTML = '<p class="subtle">Загрузок Ollama пока нет.</p>';
    return;
  }
  els.ollamaInstallerDownloads.innerHTML = items
    .map((item) => {
      const percent =
        typeof item.percent === "number" ? Math.max(0, Math.min(100, item.percent)) : 0;
      const downloaded = Number(item.downloaded_bytes || item.completed || 0);
      const total = Number(item.total_bytes || item.total || 0);
      const transfer =
        downloaded && total
          ? `${formatBytes(downloaded)} / ${formatBytes(total)}`
          : downloaded
            ? formatBytes(downloaded)
            : "";
      const eta =
        Number(item.eta_seconds) > 0
          ? ` • Осталось около ${Math.ceil(Number(item.eta_seconds))} с`
          : "";
      const canCancel = isActiveDownloadState(item.state);
      return `
      <article class="download-card ollama-installer__download">
        <div class="download-card__top">
          <strong>${escapeHtml(item.model || "Модель Ollama")}</strong>
          <span class="subtle">${escapeHtml(item.state || "")}${percent ? ` • ${percent}%` : ""}</span>
        </div>
        <div class="download-progress" role="progressbar" aria-label="Прогресс загрузки ${escapeHtml(item.model || "модели")}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}"><div class="download-progress__bar" style="width:${percent}%;"></div></div>
        <div class="subtle">${escapeHtml(item.message || "Ожидание")}${transfer ? ` • ${escapeHtml(transfer)}` : ""}${escapeHtml(eta)}</div>
        ${canCancel ? `<div class="button-row"><button class="button button--ghost" type="button" data-cancel-download="${escapeHtml(item.task_id || "")}">Остановить</button></div>` : ""}
      </article>
    `;
    })
    .join("");
}

async function startModelDownload(modelName, { mode = "download" } = {}) {
  const target = (modelName || "").trim();
  if (!target) {
    setFooter("Укажите модель Ollama для загрузки.", "warning");
    return;
  }
  if (hasActiveDownload(target)) {
    renderDownloads();
    return;
  }

  const isUpdate = mode === "update";
  const confirmed = await openConfirmDialog({
    eyebrow: isUpdate ? "Обновление модели" : "Загрузка модели",
    title: isUpdate ? "Обновить модель?" : "Загрузить модель?",
    message: `Будет запущен ollama pull для модели: ${target}`,
    confirmLabel: isUpdate ? "Обновить" : "Загрузить",
  });
  if (!confirmed) return false;

  try {
    await request("/models/pull", { method: "POST", body: { model: target } });
    await loadModels({ silent: true });
    renderSettings();
    return true;
  } catch (error) {
    setFooter(
      `Не удалось запустить ${isUpdate ? "обновление" : "загрузку"} модели: ${error.message || error}`,
      "error",
    );
    return null;
  }
}

async function cancelDownload(taskId) {
  if (!taskId) return;
  try {
    await request(`/models/pull/${encodeURIComponent(taskId)}/cancel`, {
      method: "POST",
      body: {},
    });
    await loadModels();
    setFooter("Загрузка остановлена.", "warning");
  } catch (error) {
    setFooter(`Не удалось остановить загрузку: ${error.message || error}`, "error");
  }
}

export {
  cancelDownload,
  collectModelOperations,
  downloadsPollTimer,
  getActiveChatDownload,
  hasActiveDownload,
  isActiveDownloadState,
  renderDownloads,
  renderOllamaInstallerDownloads,
  startModelDownload,
  syncDownloadsPolling,
};
