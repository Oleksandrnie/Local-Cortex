import {
  closeModelExportDialog,
  renderModelExportSelectionState,
  startModelExport,
} from "../model-transfer.js";
import { setFooter } from "../notifications.js";
import {
  closeRagPanel,
  deleteRagContext,
  deleteRagFile,
  ingestRagSources,
  loadRagStatus,
  openRagPanel,
  openRagQuickMenu,
  startRagReindex,
  toggleRagForActiveProfile,
  uploadRagFiles,
} from "../rag.js";
import { closeSettings, openSettings, setSettingsTab } from "../settings.js";
import { els, state } from "../state.js";
import { toggleTheme } from "../theme.js";

function bindSettingsDialogsEvents() {
  const openRagQuickFromPointer = (event) => {
    event.preventDefault();
    event.stopPropagation();
    openRagQuickMenu();
  };
  els.openSettingsButton?.addEventListener("click", () => openSettings());
  els.openRagButton?.addEventListener("click", async () => openRagPanel());
  els.openRagButton?.addEventListener("mousedown", (event) => {
    if (event.button === 2) {
      openRagQuickFromPointer(event);
    }
  });
  els.openRagButton?.addEventListener("contextmenu", openRagQuickFromPointer);
  els.themeToggleButton?.addEventListener("click", () => toggleTheme());
  els.chatModelNoticeSettingsButton?.addEventListener("click", () => openSettings());
  els.closeSettingsButton?.addEventListener("click", () => closeSettings());
  els.settingsTabList?.addEventListener("click", (event) => {
    const button =
      event.target instanceof Element ? event.target.closest("[data-settings-tab]") : null;
    if (!button) return;
    setSettingsTab(button.getAttribute("data-settings-tab") || "profile");
  });
  els.settingsBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.settingsBackdrop) {
      closeSettings();
    }
  });
  els.closeModelExportButton?.addEventListener("click", () => closeModelExportDialog());
  els.cancelModelExportButton?.addEventListener("click", () => closeModelExportDialog());
  els.modelExportBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.modelExportBackdrop) {
      closeModelExportDialog();
    }
  });
  els.selectAllModelExportInput?.addEventListener("change", () => {
    const selectable = (state.modelTransferModels || []).filter((item) => item.selectable);
    state.modelTransferSelectedIds = els.selectAllModelExportInput.checked
      ? new Set(selectable.map((item) => item.id))
      : new Set();
    els.modelTransferList?.querySelectorAll("[data-model-transfer-id]").forEach((input) => {
      if (!input.disabled) input.checked = els.selectAllModelExportInput.checked;
    });
    renderModelExportSelectionState();
  });
  els.modelTransferList?.addEventListener("change", (event) => {
    const input =
      event.target instanceof HTMLInputElement
        ? event.target.closest("[data-model-transfer-id]")
        : null;
    if (!input) return;
    const modelId = input.getAttribute("data-model-transfer-id");
    if (input.checked) {
      state.modelTransferSelectedIds.add(modelId);
    } else {
      state.modelTransferSelectedIds.delete(modelId);
    }
    renderModelExportSelectionState();
  });
  els.confirmModelExportButton?.addEventListener("click", () => void startModelExport());
  els.closeRagButton?.addEventListener("click", () => closeRagPanel());
  els.ragBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.ragBackdrop) {
      closeRagPanel();
    }
  });
  els.ragQuickEnabledToggle?.addEventListener("change", async () => {
    await toggleRagForActiveProfile(Boolean(els.ragQuickEnabledToggle.checked), { notify: false });
  });
  els.ragRefreshButton?.addEventListener("click", async () => {
    await loadRagStatus();
    setFooter("RAG: список файлов и статистика обновлены.", "success");
  });
  els.ragAddFilesButton?.addEventListener("click", () => {
    els.ragFileInput?.click();
  });
  els.ragFileInput?.addEventListener("change", async () => {
    await uploadRagFiles(els.ragFileInput.files);
  });
  els.ragIngestButton?.addEventListener("click", async () => ingestRagSources(true));
  els.ragReindexButton?.addEventListener("click", async () =>
    startRagReindex(els.ragReindexButton),
  );
  els.ragEnabledToggle?.addEventListener("change", async () => {
    await toggleRagForActiveProfile(Boolean(els.ragEnabledToggle.checked));
  });
  els.ragFileList?.addEventListener("click", async (event) => {
    const fileButton = event.target.closest("[data-rag-delete-file]");
    if (fileButton) {
      await deleteRagFile(fileButton.dataset.ragDeleteFile, fileButton);
      return;
    }
    const contextButton = event.target.closest("[data-rag-delete-context]");
    if (contextButton) {
      await deleteRagContext(contextButton.dataset.ragDeleteContext, contextButton);
    }
  });
}

export { bindSettingsDialogsEvents };
