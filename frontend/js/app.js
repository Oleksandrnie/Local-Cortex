// Application startup and feature composition.
import { cachedAdminToken, privilegedRequest } from "./api.js";
import { initAnalytics } from "./analytics.js";
import { loadWhisperModels, renderWhisperControls } from "./asr-models.js";
import { renderAsrTool } from "./asr-tool.js";
import { autoResizePrompt, updateSendButtonState } from "./composer.js";
import { bindEvents } from "./events/index.js";
import { loadHealth } from "./health.js";
import { applyAsrHistoryCollapsedState, applySidebarOpenState } from "./layout.js";
import { createMcpSettings } from "./mcp_settings.mjs";
import { renderContextSummary, renderMessages, renderTranscriptStrip } from "./messages.js";
import { loadModels } from "./model-catalog.js";
import { renderQuickModelPicker } from "./model-picker.js";
import { loadStoragePaths } from "./model-transfer.js";
import { setFooter } from "./notifications.js";
import { renderOcrEditor } from "./ocr.js";
import { loadProfiles } from "./profiles.js";
import { offerEmbeddingSetup } from "./rag.js";
import { initAppSelects } from "./select-controls.js";
import { runtimeControllers, state } from "./state.js";
import { initTheme } from "./theme.js";
import { renderToolDock } from "./tool-dock.js";
import { loadTtsLibrary, loadTtsSettings, renderTtsControls } from "./tts-library.js";
import { renderVoiceRecordButton } from "./voice-recording.js";

let healthPollTimer = null;

async function bootstrap() {
  initTheme();
  applySidebarOpenState();
  applyAsrHistoryCollapsedState();
  initAppSelects();
  renderWhisperControls();
  renderTtsControls();
  renderAsrTool();
  renderOcrEditor();
  renderToolDock();
  renderVoiceRecordButton();
  renderQuickModelPicker();
  autoResizePrompt();
  updateSendButtonState();
  bindEvents();
  initAnalytics();
  runtimeControllers.mcpSettings = createMcpSettings({
    request: (path, options, auth = {}) =>
      privilegedRequest(path, options, {
        interactive: auth.interactive ?? true,
        retry: auth.retry ?? true,
      }),
    canAutoLoad: () => Boolean(cachedAdminToken()),
    getActiveProfileId: () => state.activeProfileId,
    getActiveSessionId: () => state.currentSessionId,
  });
  await loadHealth();
  // History must not wait for optional voice/ASR/storage services.
  await Promise.allSettled([loadModels(), loadProfiles()]);
  void offerEmbeddingSetup();
  await loadWhisperModels({ silent: true });
  await loadStoragePaths();
  await loadTtsSettings({ silent: true });
  await loadTtsLibrary({ silent: true });
  renderMessages();
  renderTranscriptStrip();
  renderContextSummary();

  healthPollTimer = window.setInterval(() => {
    loadHealth({ silent: true });
  }, 30000);
}

bootstrap().catch((error) => {
  setFooter(`Ошибка запуска интерфейса: ${error.message || error}`, "error");
});

export { bootstrap, healthPollTimer };
