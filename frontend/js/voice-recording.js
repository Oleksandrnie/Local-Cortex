import { request } from "./api.js";
import {
  getWhisperItems,
  getWhisperItemWarnings,
  isWhisperModelInstalled,
  languageForPromptPreset,
  loadWhisperModels,
  normalizeAsrBeamSize,
  normalizeAsrThreads,
  normalizePromptPreset,
} from "./asr-models.js";
import { isAbortError } from "./chat-tasks.js";
import { autoResizePrompt, updateSendButtonState } from "./composer.js";
import { setLibraryOpen } from "./model-library.js";
import { setFooter } from "./notifications.js";
import { toggleComposerMenu } from "./select-controls.js";
import { createSessionForCurrentContext, loadSessions } from "./sessions.js";
import { openSettings, setSettingsTab } from "./settings.js";
import { els, state, VOICE_RECORD_ICON } from "./state.js";
import { escapeHtml } from "./text-format.js";

function getSelectedChatWhisperModel() {
  const items = getWhisperItems();
  const names = items.map((item) => item.name);
  if (!names.includes(state.selectedChatWhisperModel)) {
    state.selectedChatWhisperModel = state.selectedWhisperModel || names[0] || "medium";
  }
  return state.selectedChatWhisperModel || state.selectedWhisperModel || names[0] || "medium";
}

function closeVoiceModelMenu() {
  if (!els.voiceModelMenu) return;
  els.voiceModelMenu.hidden = true;
  els.voiceModelMenu.style.left = "";
  els.voiceModelMenu.style.top = "";
  state.voiceModelMenuPosition = null;
}

function positionVoiceModelMenu(clientX, clientY) {
  if (!els.voiceModelMenu || els.voiceModelMenu.hidden) return;
  const rect = els.voiceModelMenu.getBoundingClientRect();
  const padding = 12;
  const left = Math.max(padding, Math.min(clientX, window.innerWidth - rect.width - padding));
  const top = Math.max(padding, Math.min(clientY, window.innerHeight - rect.height - padding));
  els.voiceModelMenu.style.left = `${left}px`;
  els.voiceModelMenu.style.top = `${top}px`;
}

function renderVoiceModelMenu() {
  if (!els.voiceModelMenu) return;
  const items = getWhisperItems();
  const activeModel = getSelectedChatWhisperModel();
  const availabilityKnown = state.asrModels.length > 0;

  els.voiceModelMenu.innerHTML = [
    '<div class="voice-model-menu__header">Модель диктовки чата</div>',
    ...items.map((item) => {
      const active = item.name === activeModel;
      const meta = availabilityKnown
        ? item.installed
          ? "Загружена"
          : "Не загружена"
        : "Проверяю наличие";
      return `
        <button
          class="voice-model-menu__item${active ? " voice-model-menu__item--active" : ""}"
          type="button"
          role="menuitemradio"
          aria-checked="${active ? "true" : "false"}"
          data-voice-model="${escapeHtml(item.name)}"
        >
          <span class="voice-model-menu__name">${escapeHtml(item.name)}</span>
          <span class="voice-model-menu__meta">${escapeHtml(meta)}</span>
        </button>
      `;
    }),
    '<div class="voice-model-menu__hint">Это влияет только на диктовку в чате. ASR Studio остаётся на своей модели.</div>',
  ].join("");

  if (!els.voiceModelMenu.hidden && state.voiceModelMenuPosition) {
    positionVoiceModelMenu(state.voiceModelMenuPosition.x, state.voiceModelMenuPosition.y);
  }
}

function openVoiceModelMenu({ clientX, clientY }) {
  if (!els.voiceModelMenu) return;
  if (state.isRecordingVoice || state.isVoiceTranscribing) {
    setFooter("Сначала остановите запись или распознавание, затем выберите модель.", "warning");
    return;
  }
  toggleComposerMenu(false);
  state.voiceModelMenuPosition = {
    x: Number.isFinite(clientX) ? clientX : 0,
    y: Number.isFinite(clientY) ? clientY : 0,
  };
  renderVoiceModelMenu();
  els.voiceModelMenu.hidden = false;
  positionVoiceModelMenu(state.voiceModelMenuPosition.x, state.voiceModelMenuPosition.y);
  if (!state.asrModels.length) {
    void loadWhisperModels({ silent: true });
  }
}

function renderVoiceRecordButton() {
  if (!els.voiceRecordButton) return;
  const isBusy = state.isVoiceTranscribing;
  const isRecording = state.isRecordingVoice;
  const selectedModel = getSelectedChatWhisperModel();
  const modelTitle =
    state.asrModels.length && !isWhisperModelInstalled(selectedModel)
      ? `${selectedModel} (не загружена)`
      : selectedModel;
  els.voiceRecordButton.disabled = false;
  els.voiceRecordButton.setAttribute("aria-disabled", "false");
  els.voiceRecordButton.classList.toggle("input-mic-button--recording", isRecording);
  els.voiceRecordButton.classList.toggle("input-mic-button--busy", isBusy);
  els.voiceRecordButton.classList.toggle("input-mic-button--transcribing", isBusy);
  if (isRecording) {
    if (els.voiceRecordButton.innerHTML !== VOICE_RECORD_ICON) {
      els.voiceRecordButton.innerHTML = VOICE_RECORD_ICON;
    }
    els.voiceRecordButton.setAttribute("aria-label", "Остановить запись");
    els.voiceRecordButton.title = "Остановить запись";
    return;
  }
  if (isBusy) {
    els.voiceRecordButton.innerHTML =
      '<span class="input-mic-spinner" aria-hidden="true"><span class="input-mic-spinner__stop"></span></span>';
    els.voiceRecordButton.setAttribute("aria-label", "Остановить распознавание");
    els.voiceRecordButton.title = "Остановить распознавание";
    return;
  }
  if (els.voiceRecordButton.innerHTML !== VOICE_RECORD_ICON) {
    els.voiceRecordButton.innerHTML = VOICE_RECORD_ICON;
  }
  els.voiceRecordButton.setAttribute(
    "aria-label",
    `Записать голос. Текущая модель диктовки: ${selectedModel}`,
  );
  els.voiceRecordButton.title = `Записать голос. Модель диктовки: ${modelTitle}. ПКМ: выбрать модель.`;
}

function pickVoiceRecorderMimeType() {
  if (!window.MediaRecorder?.isTypeSupported) {
    return "";
  }
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return candidates.find((value) => window.MediaRecorder.isTypeSupported(value)) || "";
}

function audioExtensionForMimeType(mimeType) {
  const normalized = String(mimeType || "").toLowerCase();
  if (normalized.includes("mp4") || normalized.includes("m4a")) return "m4a";
  if (normalized.includes("ogg")) return "ogg";
  if (normalized.includes("mpeg") || normalized.includes("mp3")) return "mp3";
  return "webm";
}

function stopVoiceStreamTracks() {
  if (!state.voiceStream) return;
  state.voiceStream.getTracks().forEach((track) => track.stop());
  state.voiceStream = null;
}

function insertPromptText(text, { append = true } = {}) {
  const nextText = String(text || "").trim();
  if (!els.promptInput || !nextText) return;
  const current = els.promptInput.value.trim();
  els.promptInput.value = append && current ? `${current}\n${nextText}` : nextText;
  autoResizePrompt();
  updateSendButtonState();
  els.promptInput.focus();
  const length = els.promptInput.value.length;
  els.promptInput.setSelectionRange(length, length);
}

function insertVoiceTranscript(text) {
  insertPromptText(text, { append: true });
}

function showPromptPlaceholderHint(text, durationMs = 2500) {
  if (!els.promptInput) return;
  state.promptPlaceholderHint = String(text || "").trim();
  if (state.promptPlaceholderHintTimer) window.clearTimeout(state.promptPlaceholderHintTimer);
  updateSendButtonState();
  state.promptPlaceholderHintTimer = window.setTimeout(() => {
    state.promptPlaceholderHint = "";
    state.promptPlaceholderHintTimer = null;
    updateSendButtonState();
  }, durationMs);
}

function isEmptyVoiceTranscriptionError(error) {
  const message = String(error?.message || error || "").toLowerCase();
  return message.includes("пустую транскрипцию") || message.includes("пустой текст");
}

const VOICE_TRANSCRIPTION_TIMEOUT_MS = 5 * 60 * 1000;

const MIN_VOICE_RECORDING_MS = 700;

const FILE_TRANSCRIPTION_TIMEOUT_MS = 30 * 60 * 1000;

const MAX_TRANSCRIPTION_TIMEOUT_MS = 60 * 60 * 1000;

function transcriptionTimeoutForFile(file) {
  const sizeMb = Number(file?.size || 0) / (1024 * 1024);
  const sizeBudget = 10 * 60 * 1000 + sizeMb * 90 * 1000;
  return Math.min(
    MAX_TRANSCRIPTION_TIMEOUT_MS,
    Math.max(FILE_TRANSCRIPTION_TIMEOUT_MS, sizeBudget),
  );
}

async function waitForVoiceTranscriptionTask(
  taskId,
  { timeoutMs = VOICE_TRANSCRIPTION_TIMEOUT_MS } = {},
) {
  const startedAt = Date.now();
  while (Date.now() - startedAt < timeoutMs) {
    const task = await request(`/transcribe/tasks/${encodeURIComponent(taskId)}`);
    const taskState = String(task?.state || "");
    if (taskState === "completed") {
      return task?.result || null;
    }
    if (taskState === "cancelled") {
      return { cancelled: true };
    }
    if (taskState === "error") {
      throw new Error(task?.message || "Транскрибация завершилась ошибкой.");
    }
    await new Promise((resolve) => window.setTimeout(resolve, 700));
  }
  throw new Error(
    "Истекло время ожидания транскрибации. Если это первый запуск модели, повторите проверку истории через минуту.",
  );
}

async function cancelVoiceTranscription() {
  const controller = state.voiceTranscriptionStartController;
  const taskId = state.voiceTranscriptionTaskId;

  if (!controller && !taskId) {
    return;
  }

  setFooter("Останавливаю распознавание голоса…", "warning");

  if (controller) {
    controller.abort();
  }

  if (taskId) {
    try {
      await request(`/transcribe/tasks/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
        body: {},
      });
    } catch (error) {
      if ((error?.status || 0) !== 404) {
        setFooter(`Не удалось остановить распознавание: ${error.message || error}`, "error");
        return;
      }
    }
  }

  state.voiceTranscriptionTaskId = null;
  state.voiceTranscriptionStartController = null;
  state.isVoiceTranscribing = false;
  renderVoiceRecordButton();
  setFooter("Распознавание голоса остановлено.", "warning");
}

async function transcribeVoiceBlob(blob, mimeType) {
  state.isVoiceTranscribing = true;
  state.voiceTranscriptionTaskId = null;
  const controller = new AbortController();
  state.voiceTranscriptionStartController = controller;
  renderVoiceRecordButton();
  setFooter("Распознаю голос… Нажмите квадрат, чтобы остановить.", "warning");

  try {
    const extension = audioExtensionForMimeType(mimeType || blob.type);
    const promptPreset = normalizePromptPreset(state.selectedPromptPreset);
    const formData = new FormData();
    formData.append("file", blob, `voice-note.${extension}`);
    formData.append("model", getSelectedChatWhisperModel() || "medium");
    formData.append("prompt_preset", promptPreset);
    formData.append("language", languageForPromptPreset(promptPreset));
    formData.append("store_result", "false");

    const task = await request("/transcribe/tasks", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    state.voiceTranscriptionStartController = null;
    state.voiceTranscriptionTaskId = task?.id || null;

    const result = await waitForVoiceTranscriptionTask(task?.id || "", {
      timeoutMs: VOICE_TRANSCRIPTION_TIMEOUT_MS,
    });
    if (result?.cancelled) {
      setFooter("Распознавание голоса остановлено.", "warning");
      return;
    }

    const text = String(result?.text || "").trim();
    if (!text) {
      throw new Error("Whisper вернул пустой текст.");
    }
    insertVoiceTranscript(text);
    setFooter("Текст из микрофона добавлен в поле ввода.", "success");
  } catch (error) {
    if (isAbortError(error)) {
      setFooter("Распознавание голоса остановлено.", "warning");
    } else if (isEmptyVoiceTranscriptionError(error)) {
      showPromptPlaceholderHint("Речь не распознана — проверьте микрофон и повторите запись.");
    } else {
      setFooter(`Ошибка голосовой транскрибации: ${error.message || error}`, "error");
    }
  } finally {
    state.voiceTranscriptionTaskId = null;
    state.voiceTranscriptionStartController = null;
    state.isVoiceTranscribing = false;
    renderVoiceRecordButton();
  }
}

async function startVoiceRecording() {
  if (state.isRecordingVoice || state.isVoiceTranscribing) return;
  const selectedModel = getSelectedChatWhisperModel();
  if (state.asrModels.length && !isWhisperModelInstalled(selectedModel)) {
    const item = state.asrModels.find((entry) => entry.name === selectedModel);
    const warning = getWhisperItemWarnings(item)[0] || "модель или whisper.cpp runtime не готовы";
    setFooter(
      `Диктовка ${selectedModel} недоступна: ${warning}. Открываю ASR-библиотеку — нажмите «Дособрать» или «Загрузить».`,
      "warning",
    );
    setSettingsTab("asr", { render: false });
    openSettings();
    setLibraryOpen("asr", true);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    setFooter("Запись с микрофона не поддерживается в этом браузере.", "warning");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = pickVoiceRecorderMimeType();
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    const chunks = [];
    const recordingStartedAt = Date.now();

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    });

    recorder.addEventListener("stop", async () => {
      const outputType = recorder.mimeType || mimeType || "audio/webm";
      const durationMs = Date.now() - recordingStartedAt;
      stopVoiceStreamTracks();
      state.voiceRecorder = null;
      const blob = new Blob(chunks, { type: outputType });
      if (!blob.size) {
        setFooter("Запись пустая, попробуйте ещё раз.", "warning");
        renderVoiceRecordButton();
        return;
      }
      if (durationMs < MIN_VOICE_RECORDING_MS) {
        showPromptPlaceholderHint("Запись слишком короткая — говорите хотя бы около секунды.");
        renderVoiceRecordButton();
        return;
      }
      await transcribeVoiceBlob(blob, outputType);
    });

    recorder.addEventListener("error", () => {
      stopVoiceStreamTracks();
      state.voiceRecorder = null;
      state.isRecordingVoice = false;
      renderVoiceRecordButton();
      setFooter("Не удалось записать звук с микрофона.", "error");
    });

    state.voiceStream = stream;
    state.voiceRecorder = recorder;
    state.isRecordingVoice = true;
    renderVoiceRecordButton();
    recorder.start();
    setFooter("Запись началась. Нажмите на микрофон ещё раз, чтобы остановить.", "warning");
  } catch (error) {
    stopVoiceStreamTracks();
    state.voiceRecorder = null;
    state.isRecordingVoice = false;
    renderVoiceRecordButton();
    setFooter(`Микрофон недоступен: ${error.message || error}`, "error");
  }
}

function stopVoiceRecording() {
  if (!state.voiceRecorder || state.voiceRecorder.state === "inactive") return;
  state.isRecordingVoice = false;
  renderVoiceRecordButton();
  state.voiceRecorder.stop();
  setFooter("Запись остановлена. Начинаю распознавание…");
}

async function toggleVoiceRecording() {
  if (state.isVoiceTranscribing) {
    await cancelVoiceTranscription();
    return;
  }
  if (state.isRecordingVoice) {
    stopVoiceRecording();
    return;
  }
  await startVoiceRecording();
}

async function handleTranscription(file) {
  if (!file || state.isTranscribing) return;
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль.", "warning");
    return;
  }

  state.isTranscribing = true;
  if (els.composerMenuButton) {
    els.composerMenuButton.disabled = true;
  }
  setFooter(`Транскрибация ${file.name}…`);

  try {
    const sessionId = state.currentSessionId || (await createSessionForCurrentContext());
    const formData = new FormData();
    formData.append("file", file);
    formData.append("profile_id", String(state.activeProfileId));
    formData.append("session_id", sessionId);
    formData.append("model", getSelectedChatWhisperModel() || "small");
    formData.append("prompt_preset", normalizePromptPreset(state.selectedPromptPreset));
    formData.append("language", languageForPromptPreset(state.selectedPromptPreset));
    formData.append("beam_size", String(normalizeAsrBeamSize(state.selectedAsrBeamSize)));
    formData.append("threads", String(normalizeAsrThreads(state.selectedAsrThreads)));

    formData.append("store_result", "true");

    const task = await request("/transcribe/tasks", { method: "POST", body: formData });
    const data = await waitForVoiceTranscriptionTask(task?.id || "", {
      timeoutMs: transcriptionTimeoutForFile(file),
    });
    if (data?.cancelled) {
      setFooter("Транскрибация остановлена.", "warning");
      return;
    }
    await loadSessions({ preferredSessionId: sessionId });
    setFooter(
      `Транскрипт прикреплён: ${file.name} • ${(data?.text || "").length} символов`,
      "success",
    );
  } catch (error) {
    setFooter(`Ошибка транскрибации: ${error.message || error}`, "error");
  } finally {
    state.isTranscribing = false;
    if (els.composerMenuButton) {
      els.composerMenuButton.disabled = false;
    }
    if (els.transcribeInput) {
      els.transcribeInput.value = "";
    }
  }
}

export {
  FILE_TRANSCRIPTION_TIMEOUT_MS,
  MAX_TRANSCRIPTION_TIMEOUT_MS,
  MIN_VOICE_RECORDING_MS,
  VOICE_TRANSCRIPTION_TIMEOUT_MS,
  audioExtensionForMimeType,
  cancelVoiceTranscription,
  closeVoiceModelMenu,
  getSelectedChatWhisperModel,
  handleTranscription,
  insertPromptText,
  insertVoiceTranscript,
  isEmptyVoiceTranscriptionError,
  openVoiceModelMenu,
  pickVoiceRecorderMimeType,
  positionVoiceModelMenu,
  renderVoiceModelMenu,
  renderVoiceRecordButton,
  showPromptPlaceholderHint,
  startVoiceRecording,
  stopVoiceRecording,
  stopVoiceStreamTracks,
  toggleVoiceRecording,
  transcribeVoiceBlob,
  transcriptionTimeoutForFile,
  waitForVoiceTranscriptionTask,
};
