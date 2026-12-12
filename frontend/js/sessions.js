import { request } from "./api.js";
import { refreshAsrPipelineSettings } from "./asr-settings.js";
import { transcriptScopeUrl } from "./asr-tool.js";
import { clearChatAttachments } from "./chat-attachments.js";
import { recoverActiveChatTaskFromMessages } from "./chat-tasks.js";
import { STORAGE_KEYS } from "./constants.js";
import { cancelKnowledgeSearch } from "./knowledge-search.js";
import { closeSidebar, scrollMessagesToBottom } from "./layout.js";
import { renderContextSummary, renderMessages, renderTranscriptStrip } from "./messages.js";
import { renderQuickModelPicker } from "./model-picker.js";
import { refreshModelSettings } from "./model-settings.js";
import { openConfirmDialog, setFooter } from "./notifications.js";
import { renderSettings } from "./settings.js";
import { els, runtimeControllers, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";
import { escapeHtml, formatDateTime } from "./text-format.js";

function renderSessionList() {
  if (!els.sessionList) return;
  if (!state.sessions.length) {
    els.sessionList.innerHTML =
      '<div class="session-card"><p class="subtle">Пока нет диалогов.</p></div>';
    return;
  }

  els.sessionList.innerHTML = state.sessions
    .map((session) => {
      const active = session.id === state.currentSessionId ? " session-card--active" : "";
      const metaParts = [session.model_name, formatDateTime(session.updated_at)].filter(Boolean);
      return `
        <article class="session-card${active}" data-session-id="${escapeHtml(session.id)}">
          <div class="session-card__top">
            <div>
              <h3 class="session-card__title">${escapeHtml(session.title || "Новый чат")}</h3>
              <p class="session-card__meta">${escapeHtml(metaParts.join(" • "))}</p>
            </div>
            <div class="session-card__actions">
              <button class="session-mini-button" type="button" data-action="open" data-session-id="${escapeHtml(session.id)}" aria-label="Открыть чат">↗</button>
              <button class="session-mini-button" type="button" data-action="delete" data-session-id="${escapeHtml(session.id)}" aria-label="Удалить чат">✕</button>
            </div>
          </div>
        </article>
      `;
    })
    .join("");
}

function closeSessionContextMenu() {
  state.sessionContextMenuSessionId = null;
  if (els.sessionContextMenu) {
    els.sessionContextMenu.hidden = true;
  }
}

function openSessionContextMenu(sessionId, clientX, clientY) {
  const session = state.sessions.find((item) => item.id === sessionId);
  if (!session || !els.sessionContextMenu) return;
  state.sessionContextMenuSessionId = sessionId;
  els.sessionContextMenu.hidden = false;

  const rect = els.sessionContextMenu.getBoundingClientRect();
  const margin = 10;
  const left = Math.min(Math.max(margin, clientX), window.innerWidth - rect.width - margin);
  const top = Math.min(Math.max(margin, clientY), window.innerHeight - rect.height - margin);
  els.sessionContextMenu.style.left = `${left}px`;
  els.sessionContextMenu.style.top = `${top}px`;
}

function applyCurrentSessionMeta() {
  const session = state.sessions.find((item) => item.id === state.currentSessionId);
  const title = session?.title || "Новый чат";
  state.selectedLlmModel = session?.model_name || state.selectedLlmModel || "";
  writeStored(STORAGE_KEYS.llmModel, state.selectedLlmModel || "");
  if (els.chatTitle) {
    els.chatTitle.textContent = title;
  }
  renderQuickModelPicker();
  renderContextSummary();
  renderSettings();
  void refreshModelSettings({ silent: true });
  void refreshAsrPipelineSettings({ silent: true });
}

async function openSession(sessionId) {
  if (
    state.knowledgeSearchRequest &&
    state.knowledgeSearchRequest.sessionId !== (sessionId || null)
  ) {
    cancelKnowledgeSearch({ silent: true });
  }
  if (state.currentSessionId !== (sessionId || null) && state.chatAttachments.length) {
    await clearChatAttachments({ deleteRemote: true });
  }
  const profileId = state.activeProfileId;
  const previousSessionId = state.currentSessionId;
  state.currentSessionId = sessionId || null;
  runtimeControllers.mcpSettings?.refreshProfile();
  if (!sessionId || previousSessionId !== state.currentSessionId) {
    state.autoScrollPinned = true;
    state.messageScrollLastTop = 0;
    state.messageScrollRevision = (state.messageScrollRevision || 0) + 1;
  }
  if (previousSessionId !== state.currentSessionId) {
    state.messages = [];
    state.messageAttachments = {};
    state.latestTranscript = null;
    renderMessages();
  }
  writeStored(STORAGE_KEYS.activeSessionId, state.currentSessionId || "");

  if (!sessionId) {
    state.messages = [];
    state.messageAttachments = {};
    state.latestTranscript = null;
    if (els.chatTitle) {
      els.chatTitle.textContent = "Новый чат";
    }
    renderMessages();
    renderTranscriptStrip();
    renderSessionList();
    renderContextSummary();
    closeSidebar();
    return;
  }

  const session = state.sessions.find((item) => item.id === sessionId);
  if (session) {
    state.selectedLlmModel = session.model_name || state.selectedLlmModel;
  }

  renderSessionList();
  applyCurrentSessionMeta();

  try {
    const [messagesResult, transcriptsResult, attachmentsResult] = await Promise.allSettled([
      request(
        `/sessions/${encodeURIComponent(sessionId)}/messages?profile_id=${encodeURIComponent(profileId)}`,
      ),
      request(
        `/transcripts?profile_id=${encodeURIComponent(profileId)}&session_id=${encodeURIComponent(sessionId)}`,
      ),
      request(
        `/chat/attachments?profile_id=${encodeURIComponent(profileId)}&session_id=${encodeURIComponent(sessionId)}`,
      ),
    ]);

    if (state.currentSessionId !== sessionId || String(state.activeProfileId) !== String(profileId))
      return;
    if (messagesResult.status === "rejected") throw messagesResult.reason;
    const messagesData = messagesResult.value;
    state.messages = Array.isArray(messagesData?.messages) ? messagesData.messages : [];
    if (attachmentsResult.status === "fulfilled") {
      const attachmentsData = attachmentsResult.value;
      state.messageAttachments = (
        Array.isArray(attachmentsData?.attachments) ? attachmentsData.attachments : []
      ).reduce((groups, attachment) => {
        const key = String(attachment?.message_id ?? "");
        if (!key) return groups;
        groups[key] = [...(groups[key] || []), attachment];
        return groups;
      }, {});
    }
    if (transcriptsResult.status === "fulfilled") {
      const transcripts = transcriptsResult.value?.transcripts;
      state.latestTranscript = Array.isArray(transcripts) ? transcripts[0] || null : null;
    }
    if (attachmentsResult.status === "rejected" || transcriptsResult.status === "rejected") {
      setFooter(
        "Сообщения загружены; часть вложений или транскриптов временно недоступна.",
        "warning",
      );
    }
    renderMessages();
    renderTranscriptStrip();
    scrollMessagesToBottom({ force: previousSessionId !== sessionId });
    void recoverActiveChatTaskFromMessages();
  } catch (error) {
    if (
      state.currentSessionId === sessionId &&
      String(state.activeProfileId) === String(profileId)
    ) {
      setFooter(`Не удалось загрузить чат: ${error.message || error}`, "error");
    }
  } finally {
    closeSidebar();
  }
}

async function loadSessions({ preferredSessionId = null, isCurrent = null } = {}) {
  if (!state.activeProfileId) return;
  const profileId = state.activeProfileId;
  try {
    const data = await request(`/sessions?profile_id=${encodeURIComponent(profileId)}`);
    if (isCurrent && !isCurrent()) return;
    if (String(state.activeProfileId) !== String(profileId)) return;
    state.sessions = Array.isArray(data?.sessions) ? data.sessions : [];
    renderSessionList();

    const savedSessionId = preferredSessionId || readStored(STORAGE_KEYS.activeSessionId, "");
    const nextSession =
      state.sessions.find((item) => item.id === savedSessionId)?.id ||
      (state.currentSessionId && state.sessions.some((item) => item.id === state.currentSessionId)
        ? state.currentSessionId
        : null) ||
      state.sessions[0]?.id ||
      null;

    if (nextSession && state.sessions.some((item) => item.id === nextSession)) {
      await openSession(nextSession);
    } else if (!state.currentSessionId) {
      await openSession(null);
    } else if (!state.sessions.some((item) => item.id === state.currentSessionId)) {
      await openSession(state.sessions[0]?.id || null);
    }
  } catch (error) {
    if (isCurrent && !isCurrent()) return;
    setFooter(`Не удалось загрузить список диалогов: ${error.message || error}`, "error");
  }
}

async function createSessionForCurrentContext() {
  if (!state.activeProfileId) {
    throw new Error("Сначала выберите профиль");
  }

  const payload = {
    profile_id: state.activeProfileId,
    title: "Новый чат",
    model_name: String(state.selectedLlmModel || "").trim(),
  };

  const session = await request("/sessions", { method: "POST", body: payload });
  await loadSessions({ preferredSessionId: session.id });
  return session.id;
}

async function updateCurrentSessionMeta(patch) {
  if (!state.currentSessionId) return;
  try {
    const updated = await request(
      `/sessions/${encodeURIComponent(state.currentSessionId)}?profile_id=${encodeURIComponent(state.activeProfileId)}`,
      {
        method: "PATCH",
        body: patch,
      },
    );
    state.sessions = state.sessions.map((item) => (item.id === updated.id ? updated : item));
    renderSessionList();
    applyCurrentSessionMeta();
  } catch (error) {
    setFooter(`Не удалось обновить настройки чата: ${error.message || error}`, "error");
  }
}

async function renameSessionById(sessionId) {
  const session = state.sessions.find((item) => item.id === sessionId);
  if (!session) return;
  const currentTitle = session.title || "Новый чат";
  const nextTitle = window.prompt("Новое название чата", currentTitle);
  if (nextTitle === null) return;
  const title = nextTitle.trim();
  if (!title) {
    setFooter("Название чата не может быть пустым.", "warning");
    return;
  }
  if (title === currentTitle) return;

  try {
    const updated = await request(
      `/sessions/${encodeURIComponent(sessionId)}?profile_id=${encodeURIComponent(state.activeProfileId)}`,
      {
        method: "PATCH",
        body: { title },
      },
    );
    state.sessions = state.sessions.map((item) => (item.id === updated.id ? updated : item));
    renderSessionList();
    if (updated.id === state.currentSessionId) {
      applyCurrentSessionMeta();
    }
    setFooter("Чат переименован.", "success");
  } catch (error) {
    setFooter(`Не удалось переименовать чат: ${error.message || error}`, "error");
  }
}

async function deleteSessionById(sessionId) {
  if (!sessionId) return;
  if (!window.confirm("Удалить этот диалог и историю сообщений?")) return;

  try {
    await request(
      `/sessions/${encodeURIComponent(sessionId)}?profile_id=${encodeURIComponent(state.activeProfileId)}`,
      { method: "DELETE" },
    );
    const nextSession = state.sessions.find((item) => item.id !== sessionId)?.id || null;
    state.sessions = state.sessions.filter((item) => item.id !== sessionId);
    if (state.currentSessionId === sessionId) {
      state.currentSessionId = null;
      writeStored(STORAGE_KEYS.activeSessionId, "");
    }
    renderSessionList();
    await openSession(nextSession);
    setFooter("Диалог удалён.", "warning");
  } catch (error) {
    setFooter(`Не удалось удалить диалог: ${error.message || error}`, "error");
  }
}

async function deleteCurrentContext() {
  const transcriptId = state.latestTranscript?.id;
  if (!transcriptId) return;
  const approved = await openConfirmDialog({
    eyebrow: "Context",
    title: "Удалить подключённый context?",
    message: "Запись transcript/context будет удалена из базы для текущего чата.",
    confirmLabel: "Удалить",
    cancelLabel: "Отмена",
    returnFocus: els.clearContextButton,
  });
  if (!approved) return;
  try {
    await request(transcriptScopeUrl(transcriptId, "", state.latestTranscript), {
      method: "DELETE",
    });
    state.latestTranscript = null;
    renderTranscriptStrip();
    renderContextSummary();
    setFooter("Подключённый context удалён.", "success");
  } catch (error) {
    setFooter(`Не удалось удалить context: ${error.message || error}`, "error");
  }
}

export {
  applyCurrentSessionMeta,
  closeSessionContextMenu,
  createSessionForCurrentContext,
  deleteCurrentContext,
  deleteSessionById,
  loadSessions,
  openSession,
  openSessionContextMenu,
  renameSessionById,
  renderSessionList,
  updateCurrentSessionMeta,
};
