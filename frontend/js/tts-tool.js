import { request } from "./api.js";
import { DEFAULT_TTS_SPEED_OPTIONS } from "./constants.js";
import {
  applyTtsHistoryCollapsedState,
  isMobileLayout,
  setTtsHistoryCollapsed,
  syncMobileScrollLock,
} from "./layout.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { queueSyncAppSelects } from "./select-controls.js";
import { els, state } from "./state.js";
import {
  escapeHtml,
  formatDateTime,
  normalizeTextForSpeech,
  stripRichTextToPlain,
} from "./text-format.js";
import { renderToolDock } from "./tool-dock.js";
import {
  findLatestAssistantMessage,
  formatTtsSpeedLabel,
  getProcessedTtsPayload,
  getSelectedTtsSpeed,
  waitForTtsRecord,
} from "./tts-playback.js";
import {
  setTtsToolWindowBounds,
  shouldForceTtsToolFullscreen,
  stopTtsToolDrag,
  stopTtsToolResize,
  syncTtsToolWindowMode,
} from "./tts-window.js";

function stopTtsToolPlayer() {
  if (!els.ttsToolPlayer) return;
  try {
    els.ttsToolPlayer.pause();
  } catch {
    // ignore
  }
  els.ttsToolPlayer.removeAttribute("src");
  els.ttsToolPlayer.hidden = true;
  try {
    els.ttsToolPlayer.load();
  } catch {
    // ignore
  }
}

function syncTtsToolPlayer(record) {
  if (!els.ttsToolPlayer) return;
  const selectedSpeed = getSelectedTtsSpeed();
  const processedOutput =
    selectedSpeed === 1 ? null : getProcessedTtsPayload(record, selectedSpeed);
  const audioUrl = processedOutput?.url || record?.base_output_url || "";
  if (!audioUrl) {
    stopTtsToolPlayer();
    return;
  }

  if ((els.ttsToolPlayer.getAttribute("src") || "") === audioUrl) {
    els.ttsToolPlayer.hidden = false;
    return;
  }

  els.ttsToolPlayer.src = audioUrl;
  els.ttsToolPlayer.hidden = false;
  try {
    els.ttsToolPlayer.load();
  } catch {
    // ignore
  }
}

function getTtsToolDownloadUrl(record) {
  const selectedSpeed = getSelectedTtsSpeed();
  const baseUrl =
    selectedSpeed === 1
      ? record?.base_output_url || ""
      : getProcessedTtsPayload(record, selectedSpeed)?.url || "";
  if (!baseUrl) return "";
  const url = new URL(baseUrl, window.location.origin);
  url.searchParams.set("download", "true");
  return `${url.pathname}${url.search}`;
}

function renderTtsToolHistory() {
  if (!els.ttsToolHistoryList) return;
  if (!state.ttsHistory.length) {
    els.ttsToolHistoryList.innerHTML = '<p class="subtle">Записей озвучки пока нет.</p>';
    return;
  }

  const selectedId = state.ttsToolSelectedRecordId;
  const prioritized = selectedId
    ? [
        ...state.ttsHistory.filter((item) => item.id === selectedId),
        ...state.ttsHistory.filter((item) => item.id !== selectedId),
      ]
    : [...state.ttsHistory];
  const visibleItems = prioritized.slice(0, 4);

  els.ttsToolHistoryList.innerHTML = visibleItems
    .map((item) => {
      const active = item.id === selectedId ? " tool-history__item--active" : "";
      const voiceLabel = item.voice_name || item.voice_id || "voice";
      const meta = [
        voiceLabel,
        item.status || "",
        formatDateTime(item.updated_at || item.created_at),
      ]
        .filter(Boolean)
        .join(" • ");
      const preview = stripRichTextToPlain(item.preview || "Без текста");
      return `
        <button class="tool-history__item${active}" type="button" data-tts-history-id="${escapeHtml(item.id)}">
          <span class="tool-history__title">${escapeHtml(preview || "Без текста")}</span>
          <span class="tool-history__meta">${escapeHtml(meta)}</span>
        </button>
      `;
    })
    .join("");
}

function renderTtsTool() {
  if (!els.ttsToolWindow) return;

  const selectedRecord = state.ttsToolSelectedRecord;
  const latestAssistantMessage = findLatestAssistantMessage();
  let selectedVoiceId = String(state.selectedTtsVoiceId || "").trim();
  const selectedVoiceExists = state.ttsVoices.some((voice) => voice.id === selectedVoiceId);
  if (!selectedVoiceExists) {
    selectedVoiceId = String(state.ttsVoices[0]?.id || "").trim();
    if (selectedVoiceId !== state.selectedTtsVoiceId) {
      state.selectedTtsVoiceId = selectedVoiceId;
    }
  }
  const hasText = Boolean((els.ttsToolText?.value || "").trim());
  const hasVoice = Boolean(selectedVoiceId);
  const selectedSpeed = getSelectedTtsSpeed();
  const canDownload = Boolean(
    selectedRecord?.base_output_url ||
    (selectedSpeed !== 1 && getProcessedTtsPayload(selectedRecord, selectedSpeed)?.url),
  );

  if (els.ttsToolProviderSelect) {
    els.ttsToolProviderSelect.value = (state.selectedTtsProvider || "piper").trim() || "piper";
    els.ttsToolProviderSelect.disabled = true;
  }

  if (els.ttsToolVoiceSelect) {
    if (!state.ttsVoices.length) {
      els.ttsToolVoiceSelect.innerHTML = '<option value="">Нет локальных голосов</option>';
      els.ttsToolVoiceSelect.value = "";
      els.ttsToolVoiceSelect.disabled = true;
    } else {
      els.ttsToolVoiceSelect.innerHTML = state.ttsVoices
        .map(
          (voice) =>
            `<option value="${escapeHtml(voice.id)}">${escapeHtml(voice.label || voice.name || voice.id)}</option>`,
        )
        .join("");
      els.ttsToolVoiceSelect.value = selectedVoiceId || state.ttsVoices[0]?.id || "";
      els.ttsToolVoiceSelect.disabled = false;
    }
  }
  if (els.ttsToolSpeedSelect) {
    const options = (state.ttsSpeedOptions || DEFAULT_TTS_SPEED_OPTIONS)
      .map((item) => Number(item))
      .filter(Number.isFinite);
    els.ttsToolSpeedSelect.innerHTML = options
      .map(
        (item) =>
          `<option value="${formatTtsSpeedLabel(item)}">${formatTtsSpeedLabel(item)}x</option>`,
      )
      .join("");
    els.ttsToolSpeedSelect.value = formatTtsSpeedLabel(selectedSpeed);
    els.ttsToolSpeedSelect.disabled = state.isSpeaking;
  }

  if (els.ttsToolGenerateButton) {
    els.ttsToolGenerateButton.disabled = state.isSpeaking || !hasText || !hasVoice;
    els.ttsToolGenerateButton.textContent = state.isSpeaking ? "Генерация…" : "Озвучить";
  }
  if (els.ttsToolUseAssistantButton) {
    els.ttsToolUseAssistantButton.disabled = !latestAssistantMessage;
  }
  if (els.ttsToolRefreshButton) {
    els.ttsToolRefreshButton.disabled = state.isSpeaking;
  }
  if (els.ttsToolDeleteButton) {
    els.ttsToolDeleteButton.disabled = state.isSpeaking || !selectedRecord;
  }
  if (els.ttsToolClearButton) {
    els.ttsToolClearButton.disabled = state.isSpeaking || !state.ttsHistory.length;
  }
  if (els.ttsToolDownloadButton) {
    els.ttsToolDownloadButton.disabled = !canDownload;
  }
  if (els.ttsToolFullscreenButton) {
    els.ttsToolFullscreenButton.setAttribute(
      "aria-pressed",
      els.ttsToolWindow.classList.contains("tool-window--fullscreen") ? "true" : "false",
    );
  }
  if (els.ttsToolMeta) {
    const metaParts = [
      selectedRecord?.voice_name ||
        selectedRecord?.voice_id ||
        selectedVoiceId ||
        "Голос не выбран",
      `Скорость ${formatTtsSpeedLabel(selectedSpeed)}x`,
      selectedRecord?.status || (hasVoice ? "Готово к генерации" : "Выберите голос в настройках"),
      formatDateTime(selectedRecord?.updated_at || selectedRecord?.created_at),
    ].filter(Boolean);
    els.ttsToolMeta.textContent = metaParts.join(" • ");
  }

  syncTtsToolPlayer(selectedRecord);
  applyTtsHistoryCollapsedState();
  renderTtsToolHistory();
  queueSyncAppSelects();
}

async function ensureTtsToolSpeed(record, { silent = false, manageBusy = true } = {}) {
  const selectedSpeed = getSelectedTtsSpeed();
  if (!record?.id || selectedSpeed === 1) {
    return record;
  }

  if (getProcessedTtsPayload(record, selectedSpeed)?.url) {
    return record;
  }

  const alreadyBusy = state.isSpeaking;
  if (manageBusy && !alreadyBusy) {
    state.isSpeaking = true;
    renderTtsTool();
  }

  if (!silent) {
    setInlineStatus(
      els.ttsToolStatus,
      `Применяю скорость ${formatTtsSpeedLabel(selectedSpeed)}x…`,
      "warning",
    );
    setFooter(`Применяю скорость ${formatTtsSpeedLabel(selectedSpeed)}x…`);
  }

  try {
    await request("/tts/process-speed", {
      method: "POST",
      body: {
        id: record.id,
        speed: selectedSpeed,
      },
    });
    const updated = await waitForTtsRecord(record.id);
    state.ttsToolSelectedRecordId = updated.id;
    state.ttsToolSelectedRecord = updated;
    await loadTtsHistory({ silent: true });
    return updated;
  } finally {
    if (manageBusy && !alreadyBusy) {
      state.isSpeaking = false;
      renderTtsTool();
    }
  }
}

async function loadTtsHistory({ silent = false } = {}) {
  try {
    const data = await request("/tts/history");
    state.ttsHistory = Array.isArray(data?.items) ? data.items : [];
    if (
      state.ttsToolSelectedRecordId &&
      !state.ttsHistory.some((item) => item.id === state.ttsToolSelectedRecordId)
    ) {
      state.ttsToolSelectedRecordId = null;
      state.ttsToolSelectedRecord = null;
    }
    renderTtsTool();
    return true;
  } catch (error) {
    state.ttsHistory = [];
    renderTtsTool();
    if (!silent) {
      setFooter(`Не удалось загрузить историю TTS: ${error.message || error}`, "error");
    }
    return false;
  }
}

async function selectTtsToolRecord(recordId, { silent = false } = {}) {
  const target = String(recordId || "").trim();
  if (!target) return;

  try {
    const record = await request(`/tts/history/${encodeURIComponent(target)}`);
    state.ttsToolSelectedRecordId = record.id;
    state.ttsToolSelectedRecord = record;
    if (els.ttsToolText) {
      els.ttsToolText.value = record.text || "";
    }
    const preparedRecord = await ensureTtsToolSpeed(record, { silent: true });
    state.ttsToolSelectedRecord = preparedRecord;
    if (isMobileLayout()) {
      setTtsHistoryCollapsed(true);
    }
    setInlineStatus(
      els.ttsToolStatus,
      preparedRecord.status === "completed"
        ? "Запись загружена. Можно скачать файл или сгенерировать заново."
        : `Статус записи: ${preparedRecord.status || "unknown"}`,
      preparedRecord.status === "completed"
        ? "success"
        : preparedRecord.status === "error"
          ? "error"
          : "warning",
    );
    renderTtsTool();
  } catch (error) {
    if (!silent) {
      setFooter(`Не удалось открыть запись озвучки: ${error.message || error}`, "error");
      setInlineStatus(
        els.ttsToolStatus,
        `Не удалось открыть запись: ${error.message || error}`,
        "error",
      );
    }
  }
}

function fillTtsToolWithLatestAssistant({ silent = false } = {}) {
  const message = findLatestAssistantMessage();
  if (!message) {
    if (!silent) {
      setInlineStatus(els.ttsToolStatus, "Пока нет ответа ассистента для подстановки.", "warning");
      setFooter("Пока нет ответа, который можно подставить в Voice Studio.", "warning");
    }
    return false;
  }

  state.ttsToolSelectedRecordId = null;
  state.ttsToolSelectedRecord = null;
  stopTtsToolPlayer();
  if (els.ttsToolText) {
    els.ttsToolText.value = normalizeTextForSpeech(message.content || "");
  }
  setInlineStatus(els.ttsToolStatus, "Последний ответ подставлен в Voice Studio.", "success");
  renderTtsTool();
  return true;
}

async function openTtsTool({ focusText = false } = {}) {
  if (!els.ttsToolWindow) return;
  setTtsHistoryCollapsed(true);
  state.ttsToolIsOpen = true;
  state.ttsToolIsMinimized = false;
  els.ttsToolWindow.hidden = false;
  syncMobileScrollLock();
  syncTtsToolWindowMode();
  setTtsToolWindowBounds();

  setInlineStatus(
    els.ttsToolStatus,
    state.ttsToolSelectedRecord
      ? "Запись готова к прослушиванию или скачиванию."
      : "Введите текст, выберите голос и нажмите «Озвучить».",
    state.ttsToolSelectedRecord ? "success" : "warning",
  );
  renderTtsTool();
  await loadTtsHistory({ silent: true });

  if (focusText && !isMobileLayout()) {
    try {
      els.ttsToolText?.focus({ preventScroll: true });
    } catch {
      els.ttsToolText?.focus();
    }
  }
  renderToolDock();
}

function closeTtsTool() {
  if (!els.ttsToolWindow) return;
  stopTtsToolDrag();
  stopTtsToolResize();
  state.ttsToolIsOpen = false;
  state.ttsToolIsMinimized = false;
  els.ttsToolWindow.hidden = true;
  els.ttsToolWindow.classList.remove("tool-window--fullscreen");
  syncMobileScrollLock();
  stopTtsToolPlayer();
  renderToolDock();
}

function minimizeTtsTool() {
  if (!els.ttsToolWindow) return;
  stopTtsToolDrag();
  stopTtsToolResize();
  state.ttsToolIsOpen = false;
  state.ttsToolIsMinimized = true;
  els.ttsToolWindow.hidden = true;
  els.ttsToolWindow.classList.remove("tool-window--fullscreen");
  syncMobileScrollLock();
  stopTtsToolPlayer();
  renderToolDock();
}

function toggleTtsToolFullscreen() {
  if (!els.ttsToolWindow) return;
  stopTtsToolDrag();
  stopTtsToolResize();
  if (shouldForceTtsToolFullscreen()) {
    els.ttsToolWindow.classList.add("tool-window--fullscreen");
    els.ttsToolWindow.dataset.autoFullscreen = "1";
    renderTtsTool();
    return;
  }
  delete els.ttsToolWindow.dataset.autoFullscreen;
  els.ttsToolWindow.classList.toggle("tool-window--fullscreen");
  if (!els.ttsToolWindow.classList.contains("tool-window--fullscreen")) {
    setTtsToolWindowBounds();
  }
  renderTtsTool();
}

async function generateFromTtsTool() {
  const text = normalizeTextForSpeech(els.ttsToolText?.value || "");
  const voiceId = String(
    els.ttsToolVoiceSelect?.value || state.selectedTtsVoiceId || state.ttsVoices[0]?.id || "",
  ).trim();
  if (!text) {
    setInlineStatus(els.ttsToolStatus, "Введите текст для озвучки.", "warning");
    return;
  }
  if (els.ttsToolText && els.ttsToolText.value !== text) {
    els.ttsToolText.value = text;
  }
  if (voiceId !== state.selectedTtsVoiceId) {
    state.selectedTtsVoiceId = voiceId;
  }
  if (!voiceId) {
    setInlineStatus(els.ttsToolStatus, "Сначала выберите локальный голос в настройках.", "warning");
    return;
  }
  if (state.isSpeaking) return;

  state.isSpeaking = true;
  renderTtsTool();
  setInlineStatus(els.ttsToolStatus, "Генерирую локальную озвучку…", "warning");
  setFooter("Генерирую локальную озвучку…");

  try {
    const created = await request("/tts/generate", {
      method: "POST",
      body: {
        text,
        voice_id: voiceId,
        provider: state.selectedTtsProvider || "piper",
      },
    });
    let record = await waitForTtsRecord(created?.id);
    record = await ensureTtsToolSpeed(record, { silent: true, manageBusy: false });
    await loadTtsHistory({ silent: true });
    state.ttsToolSelectedRecordId = record.id;
    state.ttsToolSelectedRecord = record;
    syncTtsToolPlayer(record);
    setInlineStatus(
      els.ttsToolStatus,
      "Озвучка готова. Можно прослушать или скачать файл.",
      "success",
    );
    setFooter("Озвучка готова.", "success");
  } catch (error) {
    setInlineStatus(els.ttsToolStatus, `Ошибка озвучки: ${error.message || error}`, "error");
    setFooter(`Ошибка озвучки: ${error.message || error}`, "error");
  } finally {
    state.isSpeaking = false;
    renderTtsTool();
  }
}

async function deleteSelectedTtsToolRecord() {
  const record = state.ttsToolSelectedRecord;
  if (!record?.id) {
    setInlineStatus(els.ttsToolStatus, "Сначала выберите запись в истории.", "warning");
    return;
  }
  if (!window.confirm("Удалить выбранную запись озвучки?")) return;

  try {
    await request(`/tts/history/${encodeURIComponent(record.id)}`, { method: "DELETE" });
    state.ttsToolSelectedRecordId = null;
    state.ttsToolSelectedRecord = null;
    stopTtsToolPlayer();
    await loadTtsHistory({ silent: true });
    setInlineStatus(els.ttsToolStatus, "Запись озвучки удалена.", "success");
    setFooter("Запись озвучки удалена.", "success");
  } catch (error) {
    setInlineStatus(
      els.ttsToolStatus,
      `Не удалось удалить запись: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось удалить запись озвучки: ${error.message || error}`, "error");
  }
}

async function clearAllTtsToolHistory() {
  if (!state.ttsHistory.length) {
    setInlineStatus(els.ttsToolStatus, "История озвучки уже пуста.", "warning");
    return;
  }
  if (!window.confirm("Удалить все генерации озвучки из Voice Studio?")) return;

  try {
    const result = await request("/tts/history", { method: "DELETE" });
    state.ttsToolSelectedRecordId = null;
    state.ttsToolSelectedRecord = null;
    stopTtsToolPlayer();
    await loadTtsHistory({ silent: true });
    const deleted = Number(result?.deleted || 0);
    setInlineStatus(
      els.ttsToolStatus,
      deleted > 0
        ? `История озвучки очищена. Удалено записей: ${deleted}.`
        : "История озвучки очищена.",
      "success",
    );
    setFooter(
      deleted > 0 ? `История TTS очищена. Удалено записей: ${deleted}.` : "История TTS очищена.",
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.ttsToolStatus,
      `Не удалось очистить историю: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось очистить историю TTS: ${error.message || error}`, "error");
  }
}

async function downloadSelectedTtsToolRecord() {
  try {
    let record = state.ttsToolSelectedRecord;
    if (!record) {
      setInlineStatus(
        els.ttsToolStatus,
        "Для скачивания сначала выберите готовую запись.",
        "warning",
      );
      return;
    }

    record = await ensureTtsToolSpeed(record, { silent: false });
    const url = getTtsToolDownloadUrl(record);
    if (!url) {
      setInlineStatus(
        els.ttsToolStatus,
        "Для скачивания сначала выберите готовую запись.",
        "warning",
      );
      return;
    }

    const link = document.createElement("a");
    link.href = url;
    link.download = "";
    document.body.append(link);
    link.click();
    link.remove();
    setInlineStatus(els.ttsToolStatus, "Скачивание записи запущено.", "success");
    setFooter("Скачивание записи запущено.", "success");
  } catch (error) {
    setInlineStatus(
      els.ttsToolStatus,
      `Не удалось подготовить файл: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось подготовить файл: ${error.message || error}`, "error");
  }
}

export {
  clearAllTtsToolHistory,
  closeTtsTool,
  deleteSelectedTtsToolRecord,
  downloadSelectedTtsToolRecord,
  ensureTtsToolSpeed,
  fillTtsToolWithLatestAssistant,
  generateFromTtsTool,
  getTtsToolDownloadUrl,
  loadTtsHistory,
  minimizeTtsTool,
  openTtsTool,
  renderTtsTool,
  renderTtsToolHistory,
  selectTtsToolRecord,
  stopTtsToolPlayer,
  syncTtsToolPlayer,
  toggleTtsToolFullscreen,
};
