import { request } from "./api.js";
import { setFooter } from "./notifications.js";
import { openSettings } from "./settings.js";
import { state } from "./state.js";

function formatTtsSpeedLabel(value) {
  const num = Number(value || 1);
  if (!Number.isFinite(num)) return "1";
  return num.toFixed(2).replace(/\.?0+$/, "");
}

function getSelectedTtsSpeed() {
  const parsed = Number(state.selectedTtsSpeed || 1);
  if (!Number.isFinite(parsed)) return 1;
  if ((state.ttsSpeedOptions || []).some((item) => Number(item) === parsed)) {
    return parsed;
  }
  return Number(state.ttsSpeedOptions?.[0] || 1) || 1;
}

function getProcessedTtsPayload(record, speedValue) {
  const normalizedLabel = formatTtsSpeedLabel(speedValue);
  const outputs = record?.processed_outputs || {};
  if (outputs[normalizedLabel]?.url) {
    return outputs[normalizedLabel];
  }
  return (
    Object.values(outputs).find(
      (item) => Number(item?.speed) === Number(speedValue) && item?.url,
    ) || null
  );
}

function findLatestAssistantMessage() {
  return [...state.messages]
    .reverse()
    .find((message) => message.role === "assistant" && String(message.content || "").trim());
}

function stopTtsPlayback() {
  if (!state.ttsAudio) return;
  state.ttsAudio.pause();
  state.ttsAudio.currentTime = 0;
  state.ttsAudio = null;
}

async function playTtsAudio(url) {
  if (!url) {
    throw new Error("Файл озвучки не найден.");
  }

  stopTtsPlayback();
  const audio = new Audio(url);
  state.ttsAudio = audio;

  audio.addEventListener("ended", () => {
    if (state.ttsAudio === audio) {
      state.ttsAudio = null;
    }
    setFooter("Озвучивание завершено.", "success");
  });

  audio.addEventListener("error", () => {
    if (state.ttsAudio === audio) {
      state.ttsAudio = null;
    }
    setFooter("Не удалось воспроизвести озвучку.", "error");
  });

  try {
    await audio.play();
  } catch (error) {
    if (state.ttsAudio === audio) {
      state.ttsAudio = null;
    }
    throw error;
  }
}

async function waitForTtsRecord(recordId, timeoutMs = 120000) {
  const startedAt = Date.now();
  while (Date.now() - startedAt < timeoutMs) {
    const data = await request(`/tts/history/${encodeURIComponent(recordId)}`);
    const status = String(data?.status || "");
    if (status === "completed") {
      return data;
    }
    if (status === "error") {
      throw new Error(data?.error || "Локальная озвучка завершилась с ошибкой.");
    }
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
  }
  throw new Error("Истекло время ожидания локальной озвучки.");
}

async function speakLatestAssistantMessage() {
  const message = findLatestAssistantMessage();
  if (!message) {
    setFooter("Пока нет ответа, который можно озвучить.", "warning");
    return;
  }

  if (state.isSpeaking) {
    setFooter("Локальная озвучка уже выполняется.", "warning");
    return;
  }

  if (!state.selectedTtsVoiceId) {
    setFooter("Сначала выберите локальный голос в настройках.", "warning");
    openSettings();
    return;
  }

  state.isSpeaking = true;
  setFooter("Генерирую локальную озвучку последнего ответа…");

  try {
    const created = await request("/tts/generate", {
      method: "POST",
      body: {
        text: String(message.content || "").trim(),
        voice_id: state.selectedTtsVoiceId,
        provider: state.selectedTtsProvider || "piper",
      },
    });
    const record = await waitForTtsRecord(created?.id);
    await playTtsAudio(record?.base_output_url);
    setFooter("Озвучивание запущено.", "success");
  } catch (error) {
    const messageText = error?.message || error;
    setFooter(`Ошибка озвучки: ${messageText}`, "error");
  } finally {
    state.isSpeaking = false;
  }
}

export {
  findLatestAssistantMessage,
  formatTtsSpeedLabel,
  getProcessedTtsPayload,
  getSelectedTtsSpeed,
  playTtsAudio,
  speakLatestAssistantMessage,
  stopTtsPlayback,
  waitForTtsRecord,
};
