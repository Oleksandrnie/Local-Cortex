import { request } from "./api.js";
import { cancelCurrentChatGeneration } from "./chat-tasks.js";
import { autoResizePrompt, updateSendButtonState } from "./composer.js";
import {
  knowledgeSearchWaitSeconds,
  logRuntimeDiagnostic,
  runtimeDiagnosticContext,
} from "./diagnostics.js";
import { waitForKnowledgeSearch } from "./knowledge_search_client.mjs";
import { renderMessages } from "./messages.js";
import { openConfirmDialog, resolveConfirmDialog, setFooter } from "./notifications.js";
import { offerEmbeddingSetup } from "./rag.js";
import { loadSessions } from "./sessions.js";
import { els, state } from "./state.js";

function closeKnowledgeSearchWaitDialog(operation) {
  if (operation?.waitDialogResolver && state.confirmResolver === operation.waitDialogResolver) {
    resolveConfirmDialog(true);
  }
  if (operation) operation.waitDialogResolver = null;
}

function askKnowledgeSearchContinue(operation, visible) {
  if (!visible() || state.confirmResolver) return Promise.resolve(null);
  const decision = openConfirmDialog({
    eyebrow: "Поиск в базе",
    title: "Поиск ещё выполняется",
    message:
      "Поиск занимает больше времени, чем задано в настройках. Продолжить ожидание? Пока окно открыто, поиск продолжает работать.",
    confirmLabel: "Продолжить поиск",
    cancelLabel: "Отменить поиск",
    returnFocus: els.promptInput,
  });
  const owner = state.confirmResolver;
  operation.waitDialogResolver = owner;
  return decision
    .then((answer) => {
      // Opening another application dialog dismisses the old one with false.
      // That replacement is not an explicit request to cancel this search.
      return state.confirmResolver && state.confirmResolver !== owner ? null : answer;
    })
    .finally(() => {
      if (operation.waitDialogResolver === owner) operation.waitDialogResolver = null;
    });
}

function cancelKnowledgeSearch({ silent = false } = {}) {
  const operation = state.knowledgeSearchRequest;
  if (!operation) return;
  state.knowledgeSearchRequest = null;
  closeKnowledgeSearchWaitDialog(operation);
  operation.controller.abort();
  state.pendingChatMessage = null;
  state.isSending = false;
  if (!silent && operation.clearInput && els.promptInput && !els.promptInput.value.trim()) {
    els.promptInput.value = operation.query;
    autoResizePrompt();
  }
  if (els.knowledgeSearchStatus) {
    els.knowledgeSearchStatus.textContent = state.knowledgeSearchMode
      ? "План → поиск → цитаты"
      : "";
  }
  renderMessages();
  updateSendButtonState();
  if (!silent)
    setFooter("Поиск остановлен. Уже сохранённые результаты останутся в исходном чате.", "warning");
}

async function sendKnowledgeSearch(rawQuery, { clearInput = false, attachmentIds = [] } = {}) {
  if (state.isSending) {
    await cancelCurrentChatGeneration();
    return;
  }
  const query = String(rawQuery || "").trim();
  if (!query) return;
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль.", "warning");
    return;
  }
  if (attachmentIds.length || state.chatAttachments.length) {
    setFooter(
      "Поиск принимает текст. Уберите изображения из поля ввода или отключите поиск.",
      "warning",
    );
    return;
  }
  if (query.length > 4000) {
    setFooter("Запрос поиска ограничен 4000 символами. Сократите запрос.", "warning");
    return;
  }
  const operation = {
    profileId: state.activeProfileId,
    sessionId: state.currentSessionId,
    initialSessionId: state.currentSessionId,
    controller: new AbortController(),
    query,
    clearInput,
  };
  const visible = () =>
    state.knowledgeSearchRequest === operation &&
    state.knowledgeSearchMode &&
    String(state.activeProfileId) === String(operation.profileId) &&
    [operation.initialSessionId, operation.sessionId].includes(state.currentSessionId);
  const diagnosticContext = runtimeDiagnosticContext({
    profile_id: Number(operation.profileId),
    session_id: operation.initialSessionId,
  });
  logRuntimeDiagnostic("search.started", {}, diagnosticContext);
  state.knowledgeSearchRequest = operation;
  state.isSending = true;
  state.pendingChatMessage = {
    id: `knowledge-pending-${Date.now()}`,
    role: "user",
    content: query,
    pending: true,
    status: "completed",
    profileId: operation.profileId,
    sessionId: operation.sessionId,
    acceptedSessionId: operation.sessionId,
    knowledgeSearchMode: true,
    showWaitingDots: true,
  };
  if (els.knowledgeSearchStatus)
    els.knowledgeSearchStatus.textContent = "Планирую запрос и ищу в базе…";
  renderMessages();
  if (clearInput && els.promptInput) {
    els.promptInput.value = "";
    autoResizePrompt();
  }
  updateSendButtonState();
  try {
    const result = await waitForKnowledgeSearch({
      intervalMs: knowledgeSearchWaitSeconds() * 1000,
      request,
      body: {
        query,
        profile_id: operation.profileId,
        session_id: operation.initialSessionId,
        model_name: String(state.selectedLlmModel || ""),
      },
      signal: operation.controller.signal,
      onTask: (task) => {
        operation.serverTaskId = task.task_id;
        diagnosticContext.task_id = task.task_id;
      },
      askContinue: () => askKnowledgeSearchContinue(operation, visible),
      onCancel: async () => {
        if (!visible()) return;
        if (operation.serverTaskId) {
          const params = new URLSearchParams({ profile_id: String(operation.profileId) });
          if (operation.initialSessionId) params.set("session_id", operation.initialSessionId);
          try {
            const snapshot = await request(
              `/chat/knowledge-search/tasks/${encodeURIComponent(operation.serverTaskId)}/cancel?${params}`,
              { method: "POST", body: {}, signal: AbortSignal.timeout(5000) },
            );
            if (snapshot.state === "completed") return;
          } catch {
            /* Local cancellation still releases the UI if the server is unavailable. */
          }
        }
        if (visible()) cancelKnowledgeSearch();
      },
      onMonitorStop: () => closeKnowledgeSearchWaitDialog(operation),
    });
    logRuntimeDiagnostic(
      result.planner?.status === "unavailable" || result.semantic?.status !== "ready"
        ? "search.degraded"
        : "search.completed",
      { result },
      diagnosticContext,
      result.planner?.status === "unavailable" || result.semantic?.status !== "ready"
        ? "warn"
        : "info",
    );
    if (!visible()) return;
    const searchDetails =
      result.semantic?.status === "ready"
        ? "слова + семантика"
        : "по словам · семантика не настроена";
    const statusText =
      result.status === "matches"
        ? `Фрагменты найдены · ${searchDetails}`
        : result.status === "empty_index"
          ? "Индекс пуст · добавьте и проиндексируйте источники"
          : "Совпадений не найдено";
    if (els.knowledgeSearchStatus) els.knowledgeSearchStatus.textContent = statusText;
    operation.sessionId = result.session_id;
    state.pendingChatMessage.persistedId = result.user_message_id;
    state.pendingChatMessage.acceptedSessionId = result.session_id;
    await loadSessions({ preferredSessionId: result.session_id, isCurrent: visible });
    if (visible()) {
      setFooter(statusText, result.status === "matches" ? "success" : "warning");
      if (result.semantic?.status === "not_configured") void offerEmbeddingSetup();
    }
  } catch (error) {
    logRuntimeDiagnostic(
      "search.failed",
      { error },
      diagnosticContext,
      error.name === "AbortError" ? "info" : "error",
    );
    if (!visible()) return;
    if (clearInput && els.promptInput && !els.promptInput.value.trim()) {
      els.promptInput.value = query;
      autoResizePrompt();
    }
    if (els.knowledgeSearchStatus)
      els.knowledgeSearchStatus.textContent = "Ошибка поиска · повторите запрос";
    setFooter(`Ошибка поиска в базе: ${error.message || error}`, "error");
  } finally {
    // A cancelled/old request must never clear a newer request or repaint a
    // different profile, chat or composer mode.
    if (state.knowledgeSearchRequest === operation) {
      state.knowledgeSearchRequest = null;
      state.pendingChatMessage = null;
      state.isSending = false;
      renderMessages();
      updateSendButtonState();
    }
  }
}

export {
  askKnowledgeSearchContinue,
  cancelKnowledgeSearch,
  closeKnowledgeSearchWaitDialog,
  sendKnowledgeSearch,
};
