import { loadWhisperModels, renderWhisperControls } from "./asr-models.js";
import { loadAnalytics, renderAnalyticsProfiles } from "./analytics.js";
import { refreshAsrPipelineSettings, setAsrPipelineSettingsExpanded } from "./asr-settings.js";
import { STORAGE_KEYS } from "./constants.js";
import { renderDownloads } from "./downloads.js";
import { isMobileLayout, isOverlayOpen, syncMobileScrollLock } from "./layout.js";
import { renderAppRuntimeMaintenance, renderDatabaseMaintenance } from "./maintenance.js";
import { renderLibraryPanels } from "./model-library.js";
import { renderModelControls } from "./model-picker.js";
import { refreshModelSettings, renderModelSettings } from "./model-settings.js";
import {
  ensureModelTransferPreview,
  ensureModelTransferUploads,
  renderModelTransfer,
} from "./model-transfer.js";
import { loadPlugins, renderPlugins } from "./plugins.js";
import { renderProfileManagement, renderProfileOptions } from "./profiles.js";
import { renderSessionList } from "./sessions.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import { loadTtsLibrary, loadTtsSettings, renderTtsControls } from "./tts-library.js";
import { loadVisionCache, renderVisionSettings } from "./vision-settings.js";

function setSettingsTab(tabName, { persist = true, render = true } = {}) {
  const allowed = new Set([
    "profile",
    "models",
    "vision",
    "asr",
    "tts",
    "plugins",
    "analytics",
    "system",
  ]);
  const next = allowed.has(tabName) ? tabName : "profile";
  state.activeSettingsTab = next;
  if (persist) {
    writeStored(STORAGE_KEYS.settingsTab, next);
  }
  if (render) {
    renderSettingsTabs();
    if (isMobileLayout() && isOverlayOpen(els.settingsBackdrop)) {
      els.settingsBackdrop
        ?.querySelector(".settings-panel__content")
        ?.scrollTo({ top: 0, left: 0, behavior: "smooth" });
    }
  }
  if (next === "system") {
    ensureModelTransferPreview();
    ensureModelTransferUploads();
  }
  if (next === "analytics") void loadAnalytics();
}

function renderSettingsTabs() {
  const active = state.activeSettingsTab || "profile";
  let activeButton = null;
  document.querySelectorAll("[data-settings-tab]").forEach((button) => {
    const selected = button.getAttribute("data-settings-tab") === active;
    button.classList.toggle("settings-tab--active", selected);
    button.setAttribute("aria-selected", selected ? "true" : "false");
    button.setAttribute("tabindex", selected ? "0" : "-1");
    if (selected) {
      activeButton = button;
    }
  });
  document.querySelectorAll("[data-settings-tab-panel]").forEach((panel) => {
    panel.hidden = panel.getAttribute("data-settings-tab-panel") !== active;
  });
  if (activeButton && isMobileLayout() && isOverlayOpen(els.settingsBackdrop)) {
    requestAnimationFrame(() => {
      activeButton.scrollIntoView({ block: "nearest", inline: "center" });
    });
  }
}

function renderSettings() {
  renderAnalyticsProfiles();
  renderSettingsTabs();
  renderProfileOptions();
  renderProfileManagement();
  renderSessionList();
  renderLibraryPanels();
  renderModelControls();
  renderModelSettings();
  renderVisionSettings();
  renderWhisperControls();
  renderTtsControls();
  renderDownloads();
  renderPlugins();
  renderDatabaseMaintenance();
  renderAppRuntimeMaintenance();
  renderModelTransfer();

  if (els.modelsDirInput && !els.modelsDirInput.value && state.modelsDir) {
    els.modelsDirInput.value = state.modelsDir;
  }
}

function openSettings({ mcpOnly = false } = {}) {
  if (!els.settingsBackdrop) return;
  els.settingsBackdrop.hidden = false;
  syncMobileScrollLock();
  renderSettings();
  if (mcpOnly) return;
  void refreshModelSettings({ silent: true });
  void refreshAsrPipelineSettings({ silent: true });
  void loadWhisperModels({ silent: true });
  void loadTtsSettings({ silent: true });
  void loadTtsLibrary({ silent: true });
  void loadPlugins({ silent: true });
  void loadVisionCache({ silent: true });
  if (state.activeSettingsTab === "analytics") void loadAnalytics();
  if (state.activeSettingsTab === "system") {
    ensureModelTransferPreview();
  }
}

function openAsrPipelineSettings() {
  setSettingsTab("asr", { render: false });
  setAsrPipelineSettingsExpanded(true, { render: false });
  openSettings();
  window.setTimeout(() => {
    els.asrPipelineSettingsPanel?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, 80);
}

function closeSettings() {
  if (!els.settingsBackdrop) return;
  els.settingsBackdrop.hidden = true;
  syncMobileScrollLock();
}

export {
  closeSettings,
  openAsrPipelineSettings,
  openSettings,
  renderSettings,
  renderSettingsTabs,
  setSettingsTab,
};
