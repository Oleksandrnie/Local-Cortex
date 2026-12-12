import { request } from "./api.js";
import { clearChatAttachments, renderChatAttachments } from "./chat-attachments.js";
import {
  cancelCurrentChatGeneration,
  clearChatTaskReplay,
  clearChatTypingStreams,
  closeChatTaskEventSource,
  isAbortError,
  waitForChatTask,
  waitForChatTaskEvents,
} from "./chat-tasks.js";
import { autoResizePrompt, updateSendButtonState } from "./composer.js";
import { AUTO_MODEL_ID, STORAGE_KEYS } from "./constants.js";
import { logRuntimeDiagnostic, runtimeDiagnosticContext } from "./diagnostics.js";
import { sendKnowledgeSearch } from "./knowledge-search.js";
import { scrollMessagesToBottom } from "./layout.js";
import { renderMessages } from "./messages.js";
import { ensureModelInstalled } from "./model-catalog.js";
import { setFooter } from "./notifications.js";
import { activeProfileStreamingEnabled } from "./profile-preferences.js";
import { loadSessions } from "./sessions.js";
import { openSettings, setSettingsTab } from "./settings.js";
import { els, runtimeControllers, state } from "./state.js";
import { writeStored } from "./storage.js";

async function sendPromptText(
  rawQuery,
  { clearInput = false, attachmentIds = [], consumeComposerAttachments = false } = {},
) {
  if (String(rawQuery ?? "").trim() === "/mcp") {
    setSettingsTab("plugins");
    openSettings({ mcpOnly: true });
    if (runtimeControllers.mcpSettings) await runtimeControllers.mcpSettings.load();
    return;
  }
  if (state.knowledgeSearchMode) {
    await sendKnowledgeSearch(rawQuery, { clearInput, attachmentIds });
    return;
  }
  const normalizedAttachmentIds = Array.from(
    new Set(
      (Array.isArray(attachmentIds) ? attachmentIds : [])
        .map((item) => String(item || "").trim())
        .filter(Boolean),
    ),
  );
  const query =
    String(rawQuery || "").trim() ||
    (normalizedAttachmentIds.length ? "Проанализируй прикреплённое изображение." : "");
  if (state.isSending) {
    await cancelCurrentChatGeneration();
    return;
  }
  if (!query) return;
  if (!state.activeProfileId) {
    setFooter("Сначала выберите профиль.", "warning");
    return;
  }

  const selectedModel = String(state.selectedLlmModel || els.llmModelSelect?.value || "").trim();
  const modelAvailable = await ensureModelInstalled(selectedModel);
  if (!modelAvailable) {
    return;
  }

  const profileId = state.activeProfileId;
  const sessionId = state.currentSessionId;
  const chatDiagnosticContext = runtimeDiagnosticContext({
    profile_id: Number(profileId),
    session_id: sessionId,
    model: selectedModel,
  });
  logRuntimeDiagnostic("chat.started", {}, chatDiagnosticContext);
  const pendingMessage = {
    id: `pending-${Date.now()}`,
    role: "user",
    content: query,
    status: "completed",
    pending: true,
    profileId,
    sessionId,
    acceptedSessionId: sessionId,
    knowledgeSearchMode: false,
    showWaitingDots: true,
  };
  state.pendingChatMessage = pendingMessage;
  state.isSending = true;
  state.chatTaskId = null;
  const controller = new AbortController();
  state.chatTaskStartController = controller;
  updateSendButtonState();
  renderMessages();
  renderChatAttachments();
  if (clearInput && els.promptInput) {
    els.promptInput.value = "";
    autoResizePrompt();
    updateSendButtonState();
  }

  let activeTaskId = "";
  const contextVisible = () =>
    String(state.activeProfileId) === String(profileId) &&
    [sessionId, pendingMessage.acceptedSessionId].includes(state.currentSessionId) &&
    !state.knowledgeSearchMode &&
    state.pendingChatMessage === pendingMessage;
  try {
    const payload = {
      query,
      profile_id: profileId,
      model: selectedModel,
      model_name: selectedModel,
      stream: activeProfileStreamingEnabled(),
    };
    if (normalizedAttachmentIds.length) {
      payload.attachment_ids = normalizedAttachmentIds;
    }

    if (sessionId) payload.session_id = sessionId;

    const task = await request("/chat/tasks", {
      method: "POST",
      body: payload,
      signal: controller.signal,
    });
    if (controller.signal.aborted || !contextVisible()) return;
    if (consumeComposerAttachments && normalizedAttachmentIds.length) {
      await clearChatAttachments({ deleteRemote: false });
    }
    activeTaskId = task?.id || task?.task_id || "";
    state.chatTaskStartController = null;
    state.chatTaskId = activeTaskId || null;
    const nextSessionId = task?.session_id || sessionId;
    if (state.pendingChatMessage === pendingMessage) {
      pendingMessage.persistedId = task?.user_message_id;
      pendingMessage.acceptedSessionId = nextSessionId;
      pendingMessage.taskId = task?.id || task?.task_id || "";
      pendingMessage.assistantMessageId = task?.assistant_message_id || "";
    }
    if (contextVisible()) {
      state.selectedLlmModel =
        selectedModel === AUTO_MODEL_ID ? AUTO_MODEL_ID : task?.model_name || selectedModel;
      writeStored(STORAGE_KEYS.llmModel, state.selectedLlmModel || "");
    }

    if (nextSessionId && contextVisible()) {
      await loadSessions({ preferredSessionId: nextSessionId });
    }

    if (String(task?.state || "") === "completed") {
      logRuntimeDiagnostic(
        "chat.task_terminal",
        { task },
        chatDiagnosticContext,
        "info",
        `task:${activeTaskId}:completed`,
      );
      return;
    }

    let completedTask = null;
    const shouldUseSse = Boolean(payload.stream && task?.id);
    if (shouldUseSse) {
      try {
        completedTask = await waitForChatTaskEvents(task);
      } catch (streamError) {
        if (streamError?.chatTaskFailed) {
          throw streamError;
        }
        setFooter("Поток ответа прервался, жду финальный результат…", "warning");
        completedTask = await waitForChatTask(task);
      }
    } else {
      completedTask = await waitForChatTask(task);
    }
    state.chatTaskId = null;

    if (String(completedTask?.state || "") === "cancelled") {
      pendingMessage.showWaitingDots = false;
      renderMessages();
      if (nextSessionId && contextVisible()) {
        await loadSessions({
          preferredSessionId:
            String(state.currentSessionId || "") === String(nextSessionId) ? nextSessionId : null,
        });
      }
      setFooter("Генерация ответа остановлена.", "warning");
      return;
    }

    if (nextSessionId && contextVisible()) {
      await loadSessions({
        preferredSessionId:
          String(state.currentSessionId || "") === String(nextSessionId) ? nextSessionId : null,
      });
    }
  } catch (error) {
    logRuntimeDiagnostic(
      "chat.failed",
      { error },
      chatDiagnosticContext,
      error.name === "AbortError" ? "info" : "error",
    );
    pendingMessage.showWaitingDots = false;
    if (state.pendingChatMessage === pendingMessage) renderMessages();
    if (clearInput && els.promptInput && !els.promptInput.value.trim() && contextVisible()) {
      els.promptInput.value = query;
      autoResizePrompt();
    }
    if (isAbortError(error)) {
      setFooter("Генерация ответа остановлена.", "warning");
      return;
    }
    if (state.currentSessionId && contextVisible()) {
      await loadSessions({ preferredSessionId: state.currentSessionId });
    }
    setFooter(`Ошибка чата: ${error.message || error}`, "error");
  } finally {
    if (state.pendingChatMessage === pendingMessage) {
      const shouldFollowCurrentContext = contextVisible();
      state.pendingChatMessage = null;
      renderMessages();
      state.chatTaskId = null;
      state.chatTaskStartController = null;
      closeChatTaskEventSource();
      clearChatTaskReplay();
      clearChatTypingStreams(activeTaskId);
      state.isSending = false;
      updateSendButtonState();
      renderChatAttachments();
      if (shouldFollowCurrentContext) scrollMessagesToBottom();
    }
  }
}

async function sendCurrentPrompt() {
  const query = (els.promptInput?.value || "").trim();
  const attachmentIds = state.chatAttachments
    .filter((item) => item.status === "ready" && item.server?.id)
    .map((item) => item.server.id);
  await sendPromptText(query, {
    clearInput: true,
    attachmentIds,
    consumeComposerAttachments: true,
  });
}

export { sendCurrentPrompt, sendPromptText };
