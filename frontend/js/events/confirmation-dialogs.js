import { restartBackendRuntime, shutdownRuntime } from "../maintenance.js";
import {
  closeReasoningDialog,
  closeVisionRagDialog,
  saveVisionContextToRag,
} from "../message-dialogs.js";
import { resolveConfirmDialog } from "../notifications.js";
import { loadPlugins, setPluginEnabled } from "../plugins.js";
import { deleteCurrentContext } from "../sessions.js";
import { els } from "../state.js";

function bindConfirmationDialogsEvents() {
  els.confirmCancelButton?.addEventListener("click", () => {
    resolveConfirmDialog(false);
  });
  els.confirmDismissButton?.addEventListener("click", () => {
    resolveConfirmDialog(false);
  });
  els.confirmApproveButton?.addEventListener("click", () => {
    resolveConfirmDialog(true);
  });
  els.confirmBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.confirmBackdrop) {
      resolveConfirmDialog(false);
    }
  });
  els.visionRagCloseButton?.addEventListener("click", closeVisionRagDialog);
  els.visionRagCancelButton?.addEventListener("click", closeVisionRagDialog);
  els.visionRagSaveButton?.addEventListener("click", saveVisionContextToRag);
  els.visionRagBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.visionRagBackdrop) closeVisionRagDialog();
  });
  els.reasoningCloseButton?.addEventListener("click", closeReasoningDialog);
  els.reasoningBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.reasoningBackdrop) closeReasoningDialog();
  });
  els.clearContextButton?.addEventListener("click", async () => deleteCurrentContext());
  els.refreshPluginsButton?.addEventListener("click", async () => loadPlugins());
  els.pluginsList?.addEventListener("change", async (event) => {
    const input =
      event.target instanceof Element ? event.target.closest("[data-plugin-toggle]") : null;
    if (!(input instanceof HTMLInputElement)) return;
    await setPluginEnabled(input.getAttribute("data-plugin-toggle"), Boolean(input.checked));
  });
  els.restartBackendButton?.addEventListener("click", async () => restartBackendRuntime());
  els.shutdownButton?.addEventListener("click", async () => shutdownRuntime());
}

export { bindConfirmationDialogsEvents };
