import { request } from "./api.js";
import {
  deleteAsrToolTranscript,
  loadAsrToolHistory,
  renderAsrToolHistory,
} from "./asr-history.js";
import {
  getWhisperItems,
  languageForPromptPreset,
  normalizeAsrAnalysisLanguage,
  normalizeAsrBeamSize,
  normalizeAsrThreads,
  normalizePromptPreset,
} from "./asr-models.js";
import {
  formatAsrPipelineRun,
  formatAsrTasksOutput,
  getAsrActionLabel,
  getAsrToolSelectedContent,
  getAsrTranscriptTitle,
  renderAsrAnalysisModeControl,
  renderAsrFileCard,
  renderAsrMarkdownOutput,
  renderAsrPipelineSteps,
  renderAsrTabs,
  renderAsrWorkflow,
  setAsrToolTab,
} from "./asr-output.js";
import { confirmAsrFullAnalysisRisk } from "./asr-settings.js";
import { setAsrToolWindowBounds, stopAsrToolDrag, stopAsrToolResize } from "./asr-window.js";
import { sendPromptText } from "./chat-send.js";
import { isAbortError } from "./chat-tasks.js";
import {
  ASR_PIPELINE_SETTINGS_MODEL_ID,
  ASR_STUDIO_DEFAULT_MODEL,
  ASR_TOOL_ORIGIN,
} from "./constants.js";
import { clearDropOverlay } from "./file-drop.js";
import { isMobileLayout, setAsrHistoryCollapsed, syncMobileScrollLock } from "./layout.js";
import { renderContextSummary, renderTranscriptStrip } from "./messages.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import {
  asrFullAnalysisEnabled,
  getActiveProfilePreferences,
  getAsrAnalysisModeConfig,
  normalizeAsrAnalysisMode,
} from "./profile-preferences.js";
import { activeProfileRagEnabled, loadRagStatus, toggleRagForActiveProfile } from "./rag.js";
import { queueSyncAppSelects } from "./select-controls.js";
import { openAsrPipelineSettings } from "./settings.js";
import { els, state } from "./state.js";
import { escapeHtml, formatDateTime, stripRichTextToPlain } from "./text-format.js";
import { renderToolDock } from "./tool-dock.js";
import { copyText } from "./utilities.js";
import {
  insertPromptText,
  transcriptionTimeoutForFile,
  waitForVoiceTranscriptionTask,
} from "./voice-recording.js";

function downloadAsrToolText() {
  const text = getAsrToolSelectedContent() || String(els.asrToolOutput?.value || "").trim();
  if (!text) {
    setInlineStatus(els.asrToolStatus, "Нет текста для скачивания.", "warning");
    return;
  }
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  const title =
    getAsrTranscriptTitle(state.asrToolSelectedTranscript)
      .replace(/[^\p{L}\p{N}_-]+/gu, "_")
      .slice(0, 80) || "transcript";
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = `${title}.txt`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function retranscribeAsrToolFile() {
  if (!state.asrToolLastFile) {
    setInlineStatus(
      els.asrToolStatus,
      "Исходный файл доступен только в текущей сессии. Выберите файл заново.",
      "warning",
    );
    return;
  }
  await runAsrToolTranscription(state.asrToolLastFile);
}

function renderAsrTool() {
  if (!els.asrToolWindow) return;

  const historyCount = state.asrToolHistory.length;
  const hasSelectedTranscript = Boolean(state.asrToolSelectedTranscript);
  const hasOutput = Boolean((els.asrToolOutput?.value || "").trim());
  const selectedContent = getAsrToolSelectedContent();

  if (els.asrToolModelSelect) {
    const items = getWhisperItems();
    const names = items.map((item) => item.name);
    els.asrToolModelSelect.innerHTML = names
      .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
      .join("");
    els.asrToolModelSelect.value = names.includes(state.selectedWhisperModel)
      ? state.selectedWhisperModel
      : names.includes(ASR_STUDIO_DEFAULT_MODEL)
        ? ASR_STUDIO_DEFAULT_MODEL
        : names[0] || ASR_STUDIO_DEFAULT_MODEL;
  }

  if (els.asrToolPromptPresetSelect) {
    els.asrToolPromptPresetSelect.value = normalizePromptPreset(state.selectedPromptPreset);
  }
  if (els.asrToolAnalysisLanguageSelect) {
    els.asrToolAnalysisLanguageSelect.value = normalizeAsrAnalysisLanguage(
      getActiveProfilePreferences()?.asr?.analysis_language,
    );
    els.asrToolAnalysisLanguageSelect.disabled =
      state.asrToolIsTranscribing ||
      state.asrToolPipelineBusy ||
      state.asrToolStopping ||
      !state.activeProfileId;
  }

  renderAsrAnalysisModeControl();

  if (els.asrToolChooseFileButton) {
    els.asrToolChooseFileButton.disabled =
      state.asrToolIsTranscribing || state.asrToolStopping || !state.activeProfileId;
    els.asrToolChooseFileButton.textContent = state.asrToolIsTranscribing
      ? "Транскрибация…"
      : "Выбрать файл";
  }
  if (els.asrToolPipelineSettingsButton) {
    els.asrToolPipelineSettingsButton.disabled = !state.activeProfileId;
  }
  if (els.asrToolRefreshHistoryButton) {
    els.asrToolRefreshHistoryButton.disabled =
      state.asrToolIsTranscribing || state.asrToolStopping || !state.activeProfileId;
  }
  if (els.asrToolStopButton) {
    const canStop =
      state.asrToolIsTranscribing ||
      state.asrToolPipelineBusy ||
      state.asrToolTaskId ||
      state.asrToolStartController ||
      state.asrToolPipelineController;
    els.asrToolStopButton.disabled = !canStop || state.asrToolStopping;
    els.asrToolStopButton.textContent = state.asrToolStopping ? "Останавливаю…" : "Остановить";
  }
  if (els.asrToolInsertPromptButton) {
    els.asrToolInsertPromptButton.disabled = !selectedContent;
  }
  if (els.asrToolSendButton) {
    els.asrToolSendButton.disabled =
      !formatAsrPipelineRun(state.asrToolPipelineRun) || state.isSending;
  }
  if (els.asrToolFullAnalysisButton) {
    const fullEnabled = asrFullAnalysisEnabled();
    els.asrToolFullAnalysisButton.hidden = !fullEnabled;
    els.asrToolFullAnalysisButton.title = fullEnabled
      ? "Запускает все стадии pipeline и может заметно нагревать Mac."
      : "Полный анализ отключён в настройках ASR.";
  }
  if (els.asrToolRolesButton) {
    const rolesAvailable =
      asrFullAnalysisEnabled() || Boolean(state.asrToolPipelineRun?.speaker_mapping?.length);
    els.asrToolRolesButton.hidden = !rolesAvailable;
    els.asrToolRolesButton.title = rolesAvailable
      ? "Открыть роли участников."
      : "Роли требуют полного анализа; включите его в настройках ASR.";
  }
  [
    els.asrToolCleanButton,
    els.asrToolSummaryButton,
    els.asrToolTasksButton,
    els.asrToolRolesButton,
    els.asrToolFullAnalysisButton,
  ]
    .filter(Boolean)
    .forEach((button) => {
      button.disabled =
        !hasOutput ||
        !state.activeProfileId ||
        state.asrToolIsTranscribing ||
        state.asrToolPipelineBusy ||
        state.asrToolStopping;
    });
  if (els.asrToolOpenAnalysisButton) {
    els.asrToolOpenAnalysisButton.disabled = !hasOutput && !state.asrToolPipelineRun;
  }
  if (els.asrToolDownloadButton) {
    els.asrToolDownloadButton.disabled = !selectedContent && !hasOutput;
  }
  if (els.asrToolRetranscribeButton) {
    els.asrToolRetranscribeButton.disabled =
      !state.asrToolLastFile || state.asrToolIsTranscribing || state.asrToolStopping;
  }
  if (els.asrToolSaveContextButton) {
    els.asrToolSaveContextButton.disabled = !state.asrToolPipelineRun || !state.activeProfileId;
  }
  if (els.asrToolCopyButton) {
    els.asrToolCopyButton.disabled = !selectedContent && !hasOutput;
  }
  if (els.asrToolSaveSpeakersButton) {
    els.asrToolSaveSpeakersButton.disabled =
      !state.asrToolPipelineRun || state.asrToolPipelineBusy || state.asrToolStopping;
  }
  if (els.asrToolRegenerateSummaryButton) {
    els.asrToolRegenerateSummaryButton.disabled =
      !state.asrToolPipelineRun || state.asrToolPipelineBusy || state.asrToolStopping;
  }
  if (els.asrToolSaveButton) {
    els.asrToolSaveButton.disabled =
      !hasOutput || !state.activeProfileId || state.asrToolIsTranscribing || state.asrToolStopping;
  }
  if (els.asrToolClearButton) {
    els.asrToolClearButton.disabled = !hasOutput && !hasSelectedTranscript;
  }
  if (els.asrToolDeleteButton) {
    els.asrToolDeleteButton.disabled =
      !hasSelectedTranscript || state.asrToolIsTranscribing || state.asrToolStopping;
  }
  if (els.asrToolClearHistoryButton) {
    els.asrToolClearHistoryButton.disabled =
      !historyCount || state.asrToolIsTranscribing || state.asrToolStopping;
  }
  if (els.asrToolFullscreenButton) {
    els.asrToolFullscreenButton.setAttribute(
      "aria-pressed",
      els.asrToolWindow.classList.contains("tool-window--fullscreen") ? "true" : "false",
    );
  }
  if (els.asrToolMeta) {
    const metaParts = [
      state.selectedWhisperModel || "Whisper модель не выбрана",
      hasSelectedTranscript
        ? state.asrToolSelectedTranscript?.language || "Язык auto"
        : "Отдельная база ASR Studio",
      hasSelectedTranscript
        ? formatDateTime(
            state.asrToolSelectedTranscript?.updated_at ||
              state.asrToolSelectedTranscript?.created_at,
          )
        : `${historyCount} записей`,
    ].filter(Boolean);
    els.asrToolMeta.textContent = metaParts.join(" • ");
  }
  if (els.asrToolPipelinePanel && els.asrToolPipelineOutput && els.asrToolPipelineMeta) {
    const run = state.asrToolPipelineRun;
    const text = formatAsrPipelineRun(run);
    const busyText = state.asrToolPipelineBusy ? "Обработка выполняется..." : "";
    const emptyText =
      state.asrToolActiveTab === "summary" ? "Саммари появится после анализа транскрипта." : "";
    const outputText = text || busyText || emptyText;
    els.asrToolPipelinePanel.hidden = !outputText;
    els.asrToolPipelineOutput.dataset.plainText = outputText;
    els.asrToolPipelineOutput.innerHTML = renderAsrMarkdownOutput(outputText, emptyText);
    els.asrToolPipelineMeta.textContent = run
      ? `${run.preset || "balanced"} • ${getAsrActionLabel(run.action || "full")} • ${formatDateTime(run.updated_at || run.created_at)}`
      : state.asrToolPipelineBusy
        ? `${state.asrToolPipelinePreset || "balanced"} • ${getAsrActionLabel(state.asrToolPipelineAction || "full")}`
        : "";
    renderAsrPipelineSteps(run);
    renderAsrSpeakerEditor(run);
  }
  if (els.asrToolTasksOutput) {
    const tasksText = formatAsrTasksOutput(state.asrToolPipelineRun);
    els.asrToolTasksOutput.dataset.plainText = tasksText;
    els.asrToolTasksOutput.innerHTML = renderAsrMarkdownOutput(
      tasksText,
      "Задачи появятся после анализа транскрипта.",
    );
  }

  renderAsrToolHistory();
  renderAsrFileCard();
  renderAsrWorkflow();
  renderAsrTabs();
  queueSyncAppSelects();
}

function transcriptScopeUrl(transcriptId, suffix = "", transcript = null) {
  const targetId = String(transcriptId || "");
  const candidate =
    transcript ||
    (String(state.asrToolSelectedTranscript?.id || "") === targetId
      ? state.asrToolSelectedTranscript
      : null) ||
    (String(state.latestTranscript?.id || "") === targetId ? state.latestTranscript : null);
  const query = new URLSearchParams({ profile_id: String(state.activeProfileId) });
  if (candidate?.session_id) query.set("session_id", String(candidate.session_id));
  return `/transcripts/${encodeURIComponent(targetId)}${suffix}?${query.toString()}`;
}

async function selectAsrToolTranscript(transcriptId, { silent = false } = {}) {
  const target = Number(transcriptId || 0);
  if (!Number.isFinite(target) || target <= 0) return;

  try {
    const transcript = await request(transcriptScopeUrl(target));
    if (String(transcript?.labels?.origin || "") !== ASR_TOOL_ORIGIN) {
      throw new Error("Эта запись не относится к ASR Studio.");
    }
    state.asrToolSelectedTranscriptId = transcript.id;
    state.asrToolSelectedTranscript = transcript;
    state.asrToolPipelineRun = null;
    if (els.asrToolOutput) {
      els.asrToolOutput.value = transcript.content || "";
    }
    try {
      const latestRun = await request(transcriptScopeUrl(target, "/pipeline/latest", transcript));
      state.asrToolPipelineRun = latestRun || null;
    } catch {
      state.asrToolPipelineRun = null;
    }
    setInlineStatus(
      els.asrToolStatus,
      "Транскрипт загружен. Можно редактировать и отправить в чат.",
      "success",
    );
    setAsrHistoryCollapsed(true);
    renderAsrTool();
    if (!isMobileLayout()) {
      requestAnimationFrame(() => els.asrToolOutput?.focus({ preventScroll: true }));
    }
  } catch (error) {
    if (!silent) {
      setInlineStatus(
        els.asrToolStatus,
        `Не удалось открыть транскрипт: ${error.message || error}`,
        "error",
      );
      setFooter(`Не удалось открыть транскрипт: ${error.message || error}`, "error");
    }
  }
}

async function openAsrTool({ focusText = false } = {}) {
  if (!els.asrToolWindow) return;
  state.asrToolIsOpen = true;
  state.asrToolIsMinimized = false;
  els.asrToolWindow.hidden = false;
  els.asrToolWindow.classList.add("tool-window--fullscreen");
  syncMobileScrollLock();
  if (!els.asrToolWindow.classList.contains("tool-window--fullscreen")) {
    setAsrToolWindowBounds();
  }
  setInlineStatus(
    els.asrToolStatus,
    state.asrToolSelectedTranscript
      ? "Транскрипт загружен. Можно редактировать и отправить в чат."
      : "Выберите аудио или видео для транскрибации.",
    state.asrToolSelectedTranscript ? "success" : "warning",
  );
  renderAsrTool();
  await loadAsrToolHistory({ silent: true });
  if (focusText && !isMobileLayout()) {
    try {
      els.asrToolOutput?.focus({ preventScroll: true });
    } catch {
      els.asrToolOutput?.focus();
    }
  }
  renderToolDock();
}

function closeAsrTool() {
  if (!els.asrToolWindow) return;
  stopAsrToolDrag();
  stopAsrToolResize();
  clearDropOverlay("asr");
  state.asrToolIsOpen = false;
  state.asrToolIsMinimized = false;
  els.asrToolWindow.hidden = true;
  els.asrToolWindow.classList.remove("tool-window--fullscreen");
  syncMobileScrollLock();
  renderToolDock();
}

function minimizeAsrTool() {
  if (!els.asrToolWindow) return;
  stopAsrToolDrag();
  stopAsrToolResize();
  clearDropOverlay("asr");
  state.asrToolIsOpen = false;
  state.asrToolIsMinimized = true;
  els.asrToolWindow.hidden = true;
  els.asrToolWindow.classList.remove("tool-window--fullscreen");
  syncMobileScrollLock();
  renderToolDock();
}

function toggleAsrToolFullscreen() {
  if (!els.asrToolWindow) return;
  stopAsrToolDrag();
  stopAsrToolResize();
  els.asrToolWindow.classList.toggle("tool-window--fullscreen");
  if (!els.asrToolWindow.classList.contains("tool-window--fullscreen")) {
    setAsrToolWindowBounds();
  }
  renderAsrTool();
}

async function runAsrToolTranscription(file) {
  if (!file) return false;
  if (state.asrToolIsTranscribing) {
    setInlineStatus(els.asrToolStatus, "ASR Studio уже обрабатывает другой файл.", "warning");
    setFooter("ASR Studio уже обрабатывает другой файл.", "warning");
    return false;
  }
  if (!state.activeProfileId) {
    setInlineStatus(els.asrToolStatus, "Сначала выберите профиль.", "warning");
    return false;
  }

  state.asrToolIsTranscribing = true;
  state.asrToolLastFile = file;
  renderAsrTool();
  setInlineStatus(els.asrToolStatus, `Транскрибирую ${file.name}…`, "warning");
  setFooter(`ASR Studio: транскрибация ${file.name}…`);

  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("profile_id", String(state.activeProfileId));
    formData.append("model", state.selectedWhisperModel || ASR_STUDIO_DEFAULT_MODEL);
    formData.append("prompt_preset", normalizePromptPreset(state.selectedPromptPreset));
    formData.append("language", languageForPromptPreset(state.selectedPromptPreset));
    formData.append("beam_size", String(normalizeAsrBeamSize(state.selectedAsrBeamSize)));
    formData.append("threads", String(normalizeAsrThreads(state.selectedAsrThreads)));
    formData.append("store_result", "true");
    formData.append("origin", ASR_TOOL_ORIGIN);

    const controller = new AbortController();
    state.asrToolStartController = controller;
    const task = await request("/transcribe/tasks", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    state.asrToolStartController = null;
    state.asrToolTaskId = task?.id || null;

    const result = await waitForVoiceTranscriptionTask(task?.id || "", {
      timeoutMs: transcriptionTimeoutForFile(file),
    });
    if (result?.cancelled) {
      setInlineStatus(els.asrToolStatus, "Транскрибация остановлена.", "warning");
      return;
    }

    if (els.asrToolOutput) {
      els.asrToolOutput.value = result?.text || "";
    }
    await loadAsrToolHistory({ silent: true });
    if (result?.transcript_id) {
      await selectAsrToolTranscript(result.transcript_id, { silent: true });
    } else {
      renderAsrTool();
    }
    setInlineStatus(els.asrToolStatus, `Транскрибация готова: ${file.name}`, "success");
    setFooter(`ASR Studio: ${file.name} готово.`, "success");
    return true;
  } catch (error) {
    if (!isAbortError(error)) {
      setInlineStatus(
        els.asrToolStatus,
        `Ошибка транскрибации: ${error.message || error}`,
        "error",
      );
      setFooter(`Ошибка ASR Studio: ${error.message || error}`, "error");
    }
    return false;
  } finally {
    state.asrToolTaskId = null;
    state.asrToolStartController = null;
    state.asrToolIsTranscribing = false;
    renderAsrTool();
    if (els.asrToolFileInput) {
      els.asrToolFileInput.value = "";
    }
  }
}

async function stopAsrToolProcessing() {
  if (state.asrToolStopping) return;
  const hasLocalWork =
    state.asrToolIsTranscribing ||
    state.asrToolPipelineBusy ||
    state.asrToolTaskId ||
    state.asrToolStartController ||
    state.asrToolPipelineController;
  if (!hasLocalWork) {
    setInlineStatus(els.asrToolStatus, "Активных процессов ASR Studio нет.", "warning");
    return;
  }

  state.asrToolStopping = true;
  renderAsrTool();
  setInlineStatus(els.asrToolStatus, "Останавливаю ASR Studio…", "warning");
  setFooter("Останавливаю ASR Studio…", "warning");

  try {
    state.asrToolStartController?.abort();
    state.asrToolPipelineController?.abort();
    if (state.asrToolTaskId) {
      try {
        await request(`/transcribe/tasks/${encodeURIComponent(state.asrToolTaskId)}/cancel`, {
          method: "POST",
          body: {},
        });
      } catch (error) {
        if ((error?.status || 0) !== 404) throw error;
      }
    }
    await request("/asr/stop", { method: "POST", body: {} });
    state.asrToolTaskId = null;
    state.asrToolStartController = null;
    state.asrToolPipelineController = null;
    state.asrToolIsTranscribing = false;
    state.asrToolPipelineBusy = false;
    state.asrToolPipelineAction = "";
    state.asrToolPipelinePreset = "";
    setInlineStatus(
      els.asrToolStatus,
      "ASR Studio остановлена. Если модель уже была внутри текущего LLM-вызова, дождитесь освобождения Ollama.",
      "warning",
    );
    setFooter("ASR Studio остановлена.", "warning");
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось остановить ASR Studio: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось остановить ASR Studio: ${error.message || error}`, "error");
  } finally {
    state.asrToolStopping = false;
    renderAsrTool();
  }
}

async function saveAsrToolTranscript() {
  const content = String(els.asrToolOutput?.value || "").trim();
  if (!content) {
    setInlineStatus(els.asrToolStatus, "Введите текст перед сохранением.", "warning");
    return;
  }
  if (!state.activeProfileId) {
    setInlineStatus(els.asrToolStatus, "Сначала выберите профиль.", "warning");
    return;
  }

  try {
    let transcript;
    if (state.asrToolSelectedTranscriptId) {
      transcript = await request(transcriptScopeUrl(state.asrToolSelectedTranscriptId), {
        method: "PATCH",
        body: { content },
      });
    } else {
      transcript = await request("/transcripts", {
        method: "POST",
        body: {
          profile_id: state.activeProfileId,
          name: "Ручная транскрибация",
          content,
          labels: { origin: ASR_TOOL_ORIGIN },
        },
      });
    }
    state.asrToolSelectedTranscriptId = transcript.id;
    state.asrToolSelectedTranscript = transcript;
    await loadAsrToolHistory({ silent: true });
    setInlineStatus(els.asrToolStatus, "Транскрипт сохранён.", "success");
    setFooter("Транскрипт сохранён.", "success");
    renderAsrTool();
    return transcript;
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось сохранить транскрипт: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось сохранить транскрипт: ${error.message || error}`, "error");
  }
}

function clearAsrToolEditor() {
  state.asrToolSelectedTranscriptId = null;
  state.asrToolSelectedTranscript = null;
  state.asrToolPipelineRun = null;
  if (els.asrToolOutput) {
    els.asrToolOutput.value = "";
  }
  setInlineStatus(els.asrToolStatus, "Редактор ASR Studio очищен.", "warning");
  renderAsrTool();
}

async function deleteSelectedAsrToolTranscript() {
  if (!state.asrToolSelectedTranscriptId) {
    setInlineStatus(els.asrToolStatus, "Сначала выберите запись в истории.", "warning");
    return;
  }
  await deleteAsrToolTranscript(state.asrToolSelectedTranscriptId, { clearIfSelected: true });
}

function insertAsrToolIntoPrompt() {
  const text = getAsrToolSelectedContent();
  if (!text) {
    setInlineStatus(els.asrToolStatus, "Нет выбранного содержимого для вставки.", "warning");
    return;
  }
  insertPromptText(text, { append: true });
  setInlineStatus(els.asrToolStatus, "Выбранное содержимое вставлено в поле ввода.", "success");
  setFooter("ASR содержимое вставлено в поле ввода.", "success");
}

async function sendAsrToolTextToChat() {
  const text = getAsrToolChatPayload();
  if (!text) {
    setInlineStatus(els.asrToolStatus, "Сначала обработайте транскрипт.", "warning");
    return;
  }
  await sendPromptText(text, { clearInput: false });
}

function renderAsrSpeakerEditor(run) {
  if (!els.asrToolSpeakerEditor) return;
  const mapping = Array.isArray(run?.speaker_mapping) ? run.speaker_mapping : [];
  if (!mapping.length) {
    els.asrToolSpeakerEditor.innerHTML =
      '<p class="subtle">Роли появятся после анализа транскрипта.</p>';
    if (els.asrToolSpeakerPanel) {
      els.asrToolSpeakerPanel.hidden = false;
    }
    return;
  }
  if (els.asrToolSpeakerPanel) {
    els.asrToolSpeakerPanel.hidden = false;
  }
  els.asrToolSpeakerEditor.innerHTML = mapping
    .slice(0, 24)
    .map((item) => {
      const segmentId = item.segment_id;
      const speaker = item.speaker || "Unknown speaker";
      const confidence =
        typeof item.confidence === "number" ? ` • ${Math.round(item.confidence * 100)}%` : "";
      const uncertain = item.uncertain ? " • неуверенно" : "";
      const text = stripRichTextToPlain(item.text || "").slice(0, 700);
      return `
      <label class="speaker-editor__row">
        <span class="speaker-editor__meta">#${escapeHtml(segmentId)}${escapeHtml(confidence)}${escapeHtml(uncertain)}</span>
        <input class="field__control" data-speaker-segment="${escapeHtml(segmentId)}" value="${escapeHtml(speaker)}" aria-label="Говорящий в сегменте ${escapeHtml(segmentId)}" />
        <span class="speaker-editor__text">${escapeHtml(text)}</span>
      </label>
    `;
    })
    .join("");
}

function getAsrToolChatPayload() {
  return formatAsrPipelineRun(state.asrToolPipelineRun);
}

async function ensureAsrToolTranscriptSaved() {
  if (state.asrToolSelectedTranscriptId) {
    const content = String(els.asrToolOutput?.value || "").trim();
    if (content && content !== String(state.asrToolSelectedTranscript?.content || "")) {
      return saveAsrToolTranscript();
    }
    return state.asrToolSelectedTranscript;
  }
  return saveAsrToolTranscript();
}

async function runSelectedAsrAnalysisMode() {
  const mode = getAsrAnalysisModeConfig(normalizeAsrAnalysisMode(state.asrToolAnalysisMode));
  if (!mode) return;
  if (mode.requiresFullAnalysis && !confirmAsrFullAnalysisRisk()) return;
  setAsrToolTab(mode.tab || "summary");
  await runAsrPipelineAction(mode.action, mode.preset);
}

async function runAsrPipelineAction(action, preset = "balanced") {
  if (state.asrToolPipelineBusy) return;
  if (action === "full" && !asrFullAnalysisEnabled()) {
    setInlineStatus(
      els.asrToolStatus,
      "Полный анализ отключён. Его можно включить в настройках ASR после предупреждения о нагрузке.",
      "warning",
    );
    openAsrPipelineSettings();
    return;
  }
  const content = String(els.asrToolOutput?.value || "").trim();
  if (!content) {
    setInlineStatus(els.asrToolStatus, "Нет текста для обработки.", "warning");
    return;
  }
  const transcript = await ensureAsrToolTranscriptSaved();
  if (!transcript?.id) return;

  state.asrToolPipelineBusy = true;
  state.asrToolPipelineAction = action;
  state.asrToolPipelinePreset = preset;
  const controller = new AbortController();
  state.asrToolPipelineController = controller;
  renderAsrTool();
  setInlineStatus(els.asrToolStatus, "Идёт обработка транскрипта…", "warning");
  try {
    const run = await request(transcriptScopeUrl(transcript.id, "/pipeline", transcript), {
      method: "POST",
      body: { action, preset, model_name: ASR_PIPELINE_SETTINGS_MODEL_ID },
      signal: controller.signal,
    });
    state.asrToolPipelineRun = run;
    if (action === "clean" && run?.cleaned_transcript && els.asrToolOutput) {
      els.asrToolOutput.value = run.cleaned_transcript;
    }
    try {
      state.asrToolSelectedTranscript = await request(
        transcriptScopeUrl(transcript.id, "", transcript),
      );
      state.asrToolSelectedTranscriptId = state.asrToolSelectedTranscript?.id || transcript.id;
      await loadAsrToolHistory({ silent: true });
    } catch {
      // Pipeline result is still usable even if the history refresh failed.
    }
    setInlineStatus(els.asrToolStatus, "Обработка готова.", "success");
    setFooter("ASR обработка готова.", "success");
  } catch (error) {
    if (isAbortError(error)) {
      setInlineStatus(els.asrToolStatus, "ASR обработка остановлена.", "warning");
      setFooter("ASR обработка остановлена.", "warning");
    } else if (error?.code === "asr_full_analysis_disabled") {
      setInlineStatus(els.asrToolStatus, "Полный анализ отключён в настройках ASR.", "warning");
      setFooter("Полный анализ ASR отключён.", "warning");
      openAsrPipelineSettings();
    } else if (error?.code === "asr_summary_stage_disabled") {
      setInlineStatus(
        els.asrToolStatus,
        "Стадия саммари выключена в настройках ASR. Включите её или выберите другой маршрут.",
        "warning",
      );
      setFooter("ASR summary выключено в настройках стадий.", "warning");
      openAsrPipelineSettings();
    } else {
      setInlineStatus(els.asrToolStatus, `Ошибка обработки: ${error.message || error}`, "error");
      setFooter(`Ошибка ASR обработки: ${error.message || error}`, "error");
    }
  } finally {
    state.asrToolPipelineBusy = false;
    state.asrToolPipelineAction = "";
    state.asrToolPipelinePreset = "";
    if (state.asrToolPipelineController === controller) {
      state.asrToolPipelineController = null;
    }
    renderAsrTool();
  }
}

async function saveAsrPipelineAsContext() {
  const text = getAsrToolChatPayload();
  if (!text || !state.activeProfileId) return;
  try {
    const transcript = await request("/transcripts", {
      method: "POST",
      body: {
        profile_id: state.activeProfileId,
        session_id: state.currentSessionId || undefined,
        name: "ASR обработанный контекст",
        content: text,
        labels: { origin: "asr_context", source_run_id: state.asrToolPipelineRun?.id || null },
      },
    });
    state.latestTranscript = transcript;
    renderTranscriptStrip();
    renderContextSummary();
    const ragIndex = transcript?.rag_index || null;
    const ragWasEnabled = activeProfileRagEnabled();
    if (!ragWasEnabled) {
      await toggleRagForActiveProfile(true, { notify: false });
    }
    await loadRagStatus({ silent: true });
    const chunks = Number(ragIndex?.chunks_indexed || 0);
    const ragNote = chunks ? ` RAG chunks: ${chunks}.` : "";
    const enabledNote = ragWasEnabled ? "" : " RAG включён.";
    setInlineStatus(
      els.asrToolStatus,
      `Контекст сохранён и проиндексирован.${ragNote}${enabledNote}`,
      "success",
    );
    setFooter(`ASR контекст сохранён, подключён к чату и добавлен в RAG.${enabledNote}`, "success");
    return transcript;
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось сохранить контекст: ${error.message || error}`,
      "error",
    );
  }
}

async function copyAsrToolText() {
  const text = getAsrToolSelectedContent() || String(els.asrToolOutput?.value || "").trim();
  if (!text) return;
  try {
    await copyText(text);
    setInlineStatus(els.asrToolStatus, "Текст скопирован.", "success");
  } catch {
    setInlineStatus(els.asrToolStatus, "Не удалось скопировать текст.", "error");
  }
}

async function saveAsrSpeakerOverrides() {
  const run = state.asrToolPipelineRun;
  const transcriptId = state.asrToolSelectedTranscriptId;
  if (!run?.id || !transcriptId || !els.asrToolSpeakerEditor) return;
  const overrides = {};
  els.asrToolSpeakerEditor.querySelectorAll("[data-speaker-segment]").forEach((input) => {
    const segmentId = input.dataset.speakerSegment;
    const value = String(input.value || "").trim();
    if (segmentId && value) {
      overrides[segmentId] = value;
    }
  });
  state.asrToolPipelineBusy = true;
  renderAsrTool();
  try {
    const updated = await request(
      transcriptScopeUrl(transcriptId, `/pipeline/${encodeURIComponent(run.id)}/speakers`),
      { method: "PATCH", body: { overrides } },
    );
    state.asrToolPipelineRun = updated;
    setInlineStatus(els.asrToolStatus, "Роли сохранены.", "success");
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось сохранить роли: ${error.message || error}`,
      "error",
    );
  } finally {
    state.asrToolPipelineBusy = false;
    renderAsrTool();
  }
}

async function regenerateAsrSummary() {
  const run = state.asrToolPipelineRun;
  const transcriptId = state.asrToolSelectedTranscriptId;
  if (!run?.id || !transcriptId) return;
  state.asrToolPipelineBusy = true;
  state.asrToolPipelineAction = "summary";
  state.asrToolPipelinePreset = run.preset || "balanced";
  const controller = new AbortController();
  state.asrToolPipelineController = controller;
  renderAsrTool();
  try {
    const updated = await request(
      transcriptScopeUrl(transcriptId, `/pipeline/${encodeURIComponent(run.id)}/summary`),
      { method: "POST", body: { save_memory: true }, signal: controller.signal },
    );
    state.asrToolPipelineRun = updated;
    try {
      state.asrToolSelectedTranscript = await request(transcriptScopeUrl(transcriptId));
      await loadAsrToolHistory({ silent: true });
    } catch {
      // Summary was regenerated; stale history title is non-blocking.
    }
    setInlineStatus(els.asrToolStatus, "Саммари пересобрано с учётом ролей.", "success");
  } catch (error) {
    if (isAbortError(error)) {
      setInlineStatus(els.asrToolStatus, "Пересборка саммари остановлена.", "warning");
    } else {
      setInlineStatus(
        els.asrToolStatus,
        `Не удалось пересобрать саммари: ${error.message || error}`,
        "error",
      );
    }
  } finally {
    state.asrToolPipelineBusy = false;
    state.asrToolPipelineAction = "";
    state.asrToolPipelinePreset = "";
    if (state.asrToolPipelineController === controller) {
      state.asrToolPipelineController = null;
    }
    renderAsrTool();
  }
}

export {
  clearAsrToolEditor,
  closeAsrTool,
  copyAsrToolText,
  deleteSelectedAsrToolTranscript,
  downloadAsrToolText,
  ensureAsrToolTranscriptSaved,
  getAsrToolChatPayload,
  insertAsrToolIntoPrompt,
  minimizeAsrTool,
  openAsrTool,
  regenerateAsrSummary,
  renderAsrSpeakerEditor,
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
  transcriptScopeUrl,
};
