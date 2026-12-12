import { closeAsrHistoryContextMenu, renameAsrToolTranscriptById } from "../asr-history.js";
import { CREATE_PROFILE_VALUE, STORAGE_KEYS } from "../constants.js";
import { cancelKnowledgeSearch } from "../knowledge-search.js";
import { closeSidebar, toggleMobileSidebar, toggleSidebarCollapse } from "../layout.js";
import { setInlineStatus } from "../notifications.js";
import { enterProfileCreateMode, renderProfileManagement, setActiveProfile } from "../profiles.js";
import {
  closeSessionContextMenu,
  deleteSessionById,
  openSession,
  openSessionContextMenu,
  renameSessionById,
} from "../sessions.js";
import { els, state } from "../state.js";
import { writeStored } from "../storage.js";

function bindNavigationEvents() {
  els.toggleSidebarButton?.addEventListener("click", () => toggleMobileSidebar());
  els.sidebarBackdrop?.addEventListener("click", () => closeSidebar());
  els.sidebarCollapseButton?.addEventListener("click", () => toggleSidebarCollapse());
  els.newChatButton?.addEventListener("click", async () => {
    cancelKnowledgeSearch({ silent: true });
    state.currentSessionId = null;
    writeStored(STORAGE_KEYS.activeSessionId, "");
    await openSession(null);
    closeSidebar();
  });
  els.sessionList?.addEventListener("click", async (event) => {
    closeSessionContextMenu();
    closeAsrHistoryContextMenu();
    const target = event.target instanceof Element ? event.target : null;
    const openButton = target?.closest("[data-action='open']");
    const deleteButton = target?.closest("[data-action='delete']");
    const card = target?.closest("[data-session-id]");

    if (deleteButton) {
      await deleteSessionById(deleteButton.dataset.sessionId);
      return;
    }

    const sessionId = openButton?.dataset.sessionId || card?.dataset.sessionId;
    if (sessionId) {
      await openSession(sessionId);
      closeSidebar();
    }
  });
  els.sessionList?.addEventListener("contextmenu", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const card = target?.closest("[data-session-id]");
    const sessionId = card?.dataset.sessionId;
    if (!sessionId) return;
    event.preventDefault();
    openSessionContextMenu(sessionId, event.clientX, event.clientY);
  });
  els.renameSessionMenuItem?.addEventListener("click", async () => {
    const sessionId = state.sessionContextMenuSessionId;
    closeSessionContextMenu();
    if (sessionId) {
      await renameSessionById(sessionId);
    }
  });
  els.renameAsrTranscriptMenuItem?.addEventListener("click", async () => {
    const transcriptId = state.asrHistoryContextMenuTranscriptId;
    closeAsrHistoryContextMenu();
    if (transcriptId) {
      await renameAsrToolTranscriptById(transcriptId);
    }
  });
  els.profileSelect?.addEventListener("change", async () => {
    const nextId = Number(els.profileSelect.value);
    if (Number.isFinite(nextId)) {
      await setActiveProfile(nextId);
    }
  });
  els.profileManagementSelect?.addEventListener("change", async () => {
    const value = els.profileManagementSelect.value;
    if (value === CREATE_PROFILE_VALUE) {
      enterProfileCreateMode();
      setInlineStatus(els.profileStatus, "", "neutral");
      return;
    }
    const nextId = Number(value);
    if (Number.isFinite(nextId)) {
      await setActiveProfile(nextId);
    }
  });
  els.profileNameInput?.addEventListener("input", () => renderProfileManagement());
}

export { bindNavigationEvents };
