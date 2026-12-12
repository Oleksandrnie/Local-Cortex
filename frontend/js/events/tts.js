import { openAsrTool } from "../asr-tool.js";
import { setTtsHistoryCollapsed } from "../layout.js";
import { setFooter, setInlineStatus } from "../notifications.js";
import { saveActiveProfilePreferences } from "../profile-preferences.js";
import { els, state } from "../state.js";
import { loadTtsLibrary, loadTtsSettings } from "../tts-library.js";
import { formatTtsSpeedLabel } from "../tts-playback.js";
import {
  clearAllTtsToolHistory,
  closeTtsTool,
  deleteSelectedTtsToolRecord,
  downloadSelectedTtsToolRecord,
  ensureTtsToolSpeed,
  fillTtsToolWithLatestAssistant,
  generateFromTtsTool,
  loadTtsHistory,
  minimizeTtsTool,
  openTtsTool,
  renderTtsTool,
  selectTtsToolRecord,
  toggleTtsToolFullscreen,
} from "../tts-tool.js";
import { startTtsToolDrag, startTtsToolResize } from "../tts-window.js";

function bindTtsEvents() {
  els.refreshTtsVoicesButton?.addEventListener("click", async () => {
    const ok = await loadTtsSettings();
    if (ok) {
      setFooter("Список локальных TTS-голосов обновлён.", "success");
    }
  });
  els.refreshTtsLibraryButton?.addEventListener("click", async () => {
    const ok = await loadTtsLibrary({ forceRefresh: true });
    if (ok) {
      setFooter("Каталог TTS-голосов обновлён.", "success");
    }
  });
  els.ttsToolCloseButton?.addEventListener("click", () => closeTtsTool());
  els.ttsToolMinimizeButton?.addEventListener("click", () => minimizeTtsTool());
  els.ttsToolFullscreenButton?.addEventListener("click", () => toggleTtsToolFullscreen());
  els.ttsToolHeader?.addEventListener("mousedown", (event) => {
    startTtsToolDrag(event);
  });
  els.ttsToolResizeHandle?.addEventListener("mousedown", (event) => {
    startTtsToolResize(event);
  });
  els.ttsToolVoiceSelect?.addEventListener("change", async () => {
    const voiceId = els.ttsToolVoiceSelect.value || "";
    const updated = await saveActiveProfilePreferences({ tts: { voice_id: voiceId } });
    if (!updated) return;
    setFooter(`Профиль обновлён: TTS-голос ${voiceId || "не выбран"}`, "success");
  });
  els.ttsToolText?.addEventListener("input", () => {
    renderTtsTool();
  });
  els.ttsToolGenerateButton?.addEventListener("click", async () => {
    await generateFromTtsTool();
  });
  els.ttsToolUseAssistantButton?.addEventListener("click", () => {
    fillTtsToolWithLatestAssistant();
  });
  els.ttsToolRefreshButton?.addEventListener("click", async () => {
    const [settingsOk] = await Promise.all([
      loadTtsSettings({ silent: true }),
      loadTtsHistory({ silent: true }),
    ]);
    await loadTtsLibrary({ silent: true, forceRefresh: true });
    if (settingsOk) {
      setInlineStatus(els.ttsToolStatus, "Голоса и история Voice Studio обновлены.", "success");
      setFooter("Голоса TTS обновлены.", "success");
    }
  });
  els.ttsToolSpeedSelect?.addEventListener("change", async () => {
    const nextSpeed = formatTtsSpeedLabel(els.ttsToolSpeedSelect.value || 1);
    const updated = await saveActiveProfilePreferences({ tts: { speed: nextSpeed } });
    if (!updated) return;
    renderTtsTool();
    if (state.ttsToolSelectedRecord) {
      try {
        const updated = await ensureTtsToolSpeed(state.ttsToolSelectedRecord, { silent: false });
        state.ttsToolSelectedRecord = updated;
        renderTtsTool();
      } catch (error) {
        setInlineStatus(
          els.ttsToolStatus,
          `Не удалось применить скорость: ${error.message || error}`,
          "error",
        );
        setFooter(`Не удалось применить скорость: ${error.message || error}`, "error");
      }
    }
  });
  els.ttsToolDownloadButton?.addEventListener("click", async () => {
    await downloadSelectedTtsToolRecord();
  });
  els.ttsToolDeleteButton?.addEventListener("click", async () => {
    await deleteSelectedTtsToolRecord();
  });
  els.ttsToolClearButton?.addEventListener("click", async () => {
    await clearAllTtsToolHistory();
  });
  els.ttsHistoryToggleButton?.addEventListener("click", () => {
    setTtsHistoryCollapsed(!state.ttsHistoryCollapsed);
  });
  els.ttsToolHistoryList?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-tts-history-id]");
    if (!button) return;
    await selectTtsToolRecord(button.dataset.ttsHistoryId);
  });
  els.toolDock?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-tool-dock]");
    if (!button) return;
    const kind = button.dataset.toolDock || "";
    if (kind === "asr") {
      await openAsrTool({ focusText: true });
      return;
    }
    if (kind === "tts") {
      await openTtsTool({ focusText: true });
    }
  });
}

export { bindTtsEvents };
