import { request } from "./api.js";
import { updateSendButtonState } from "./composer.js";
import {
  MESSAGE_FINAL_STATUSES,
  MESSAGE_STATUSES,
  STREAM_TYPEWRITER_BACKLOG_STEP,
  STREAM_TYPEWRITER_FINAL_FLUSH_CHARS,
  STREAM_TYPEWRITER_INTERVAL_MS,
  STREAM_TYPEWRITER_MAX_CHARS,
  STREAM_TYPEWRITER_MIN_CHARS,
} from "./constants.js";
import { logRuntimeDiagnostic, runtimeDiagnosticContext } from "./diagnostics.js";
import { cancelKnowledgeSearch } from "./knowledge-search.js";
import { scrollMessagesToBottom } from "./layout.js";
import { renderMessages } from "./messages.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { activeProfileStreamingEnabled } from "./profile-preferences.js";
import { loadSessions } from "./sessions.js";
import { els, state } from "./state.js";

function isAbortError(error) {
  return (
    error?.name === "AbortError" ||
    String(error?.message || error || "")
      .toLowerCase()
      .includes("aborted")
  );
}

function parseSsePayload(event) {
  try {
    return JSON.parse(event?.data || "{}");
  } catch {
    return {};
  }
}

function closeChatTaskEventSource(source = state.chatTaskEventSource) {
  if (!source) return;
  try {
    source.close();
  } catch {
    // Ignore close errors from browser EventSource implementations.
  }
  if (state.chatTaskEventSource === source) {
    state.chatTaskEventSource = null;
  }
}

function interruptChatTaskEventStream(message = "SSE-соединение закрыто.") {
  if (typeof state.chatTaskStreamAbort === "function") {
    state.chatTaskStreamAbort(message);
    return;
  }
  closeChatTaskEventSource();
  clearChatTaskReplay();
}

function chatTaskIdFrom(taskOrMessage) {
  return String(taskOrMessage?.task_id || taskOrMessage?.id || "").trim();
}

function findAssistantMessageForTask(taskOrMessage) {
  const taskId = chatTaskIdFrom(taskOrMessage);
  const assistantMessageId = String(
    taskOrMessage?.assistant_message_id || taskOrMessage?.id || "",
  ).trim();
  return (
    state.messages.find((message) => {
      if (message?.role !== "assistant") return false;
      if (taskId && String(message.task_id || "") === taskId) return true;
      return Boolean(assistantMessageId && String(message.id || "") === assistantMessageId);
    }) || null
  );
}

function clearChatTaskReplay(taskId = "") {
  const target = String(taskId || "").trim();
  if (!state.chatTaskReplay) return;
  if (!target || state.chatTaskReplay.taskId === target) {
    state.chatTaskReplay = null;
  }
}

function prepareChatTaskReplay(task, baseContent = null) {
  const taskId = chatTaskIdFrom(task);
  if (!taskId) {
    state.chatTaskReplay = null;
    return;
  }
  const message = findAssistantMessageForTask(task);
  const content = baseContent === null ? String(message?.content || "") : String(baseContent || "");
  const reasoning = String(message?.live_reasoning || "");
  state.chatTaskReplay = {
    taskId,
    baseContent: content,
    replayedText: "",
    caughtUp: content.length === 0,
    lastSequence: 0,
    baseReasoning: reasoning,
    replayedReasoning: "",
    reasoningCaughtUp: reasoning.length === 0,
    lastReasoningSequence: 0,
  };
}

function normalizeChatDeltaSequence(sequence) {
  const numeric = Number(sequence);
  return Number.isFinite(numeric) && numeric > 0 ? numeric : null;
}

function consumeChatTaskDelta(task, text, sequence = null) {
  const taskId = chatTaskIdFrom(task);
  const delta = String(text || "");
  if (!delta) return "";
  const replay = state.chatTaskReplay;
  const deltaSequence = normalizeChatDeltaSequence(sequence);
  if (replay && replay.taskId === taskId && deltaSequence !== null) {
    if (deltaSequence <= (replay.lastSequence || 0)) {
      return null;
    }
    replay.lastSequence = deltaSequence;
  }
  if (!replay || replay.taskId !== taskId || replay.caughtUp) {
    return delta;
  }

  const previousReplay = replay.replayedText;
  const nextReplay = `${previousReplay}${delta}`;
  const baseContent = replay.baseContent || "";
  replay.replayedText = nextReplay;

  if (baseContent.startsWith(nextReplay)) {
    return null;
  }
  if (nextReplay.startsWith(baseContent)) {
    replay.caughtUp = true;
    const appendFrom = Math.max(0, baseContent.length - previousReplay.length);
    return delta.slice(appendFrom) || null;
  }

  // If persisted partial content was normalized unexpectedly, avoid duplicating old replayed chunks.
  replay.caughtUp = true;
  return null;
}

function consumeChatTaskReasoning(task, text, sequence = null) {
  const taskId = chatTaskIdFrom(task);
  const chunk = String(text || "");
  if (!chunk) return "";
  const replay = state.chatTaskReplay;
  const chunkSequence = normalizeChatDeltaSequence(sequence);
  if (replay && replay.taskId === taskId && chunkSequence !== null) {
    if (chunkSequence <= (replay.lastReasoningSequence || 0)) return null;
    replay.lastReasoningSequence = chunkSequence;
  }
  if (!replay || replay.taskId !== taskId || replay.reasoningCaughtUp) return chunk;

  const previousReplay = replay.replayedReasoning;
  const nextReplay = `${previousReplay}${chunk}`;
  const baseReasoning = replay.baseReasoning || "";
  replay.replayedReasoning = nextReplay;
  if (baseReasoning.startsWith(nextReplay)) return null;
  if (nextReplay.startsWith(baseReasoning)) {
    replay.reasoningCaughtUp = true;
    const appendFrom = Math.max(0, baseReasoning.length - previousReplay.length);
    return chunk.slice(appendFrom) || null;
  }
  replay.reasoningCaughtUp = true;
  return null;
}

function chatTypingStreamKey(taskOrPayload) {
  return chatTaskIdFrom(taskOrPayload) || String(taskOrPayload?.assistant_message_id || "").trim();
}

function splitTypewriterChunk(text, { finalFlush = false } = {}) {
  const chars = Array.from(String(text || ""));
  if (!chars.length) return ["", ""];
  const maxChars = finalFlush ? STREAM_TYPEWRITER_FINAL_FLUSH_CHARS : STREAM_TYPEWRITER_MAX_CHARS;
  const backlogBoost = Math.ceil(chars.length / STREAM_TYPEWRITER_BACKLOG_STEP);
  const count = Math.max(STREAM_TYPEWRITER_MIN_CHARS, Math.min(maxChars, backlogBoost));
  return [chars.slice(0, count).join(""), chars.slice(count).join("")];
}

function appendAssistantTypingDelta(stream, delta) {
  const text = String(delta || "");
  if (!text) return;
  updateAssistantMessageFromTask(stream.task, {
    ...stream.latestPayload,
    status: "streaming",
    delta: text,
  });
}

function stopChatTypingStream(key, { flush = false } = {}) {
  const stream = state.chatTypingStreams.get(key);
  if (!stream) return;
  if (stream.timer) {
    window.clearInterval(stream.timer);
  }
  if (flush && stream.pendingText) {
    appendAssistantTypingDelta(stream, stream.pendingText);
  }
  state.chatTypingStreams.delete(key);
}

function drainChatTypingStream(key) {
  const stream = state.chatTypingStreams.get(key);
  if (!stream) return;
  const [chunk, rest] = splitTypewriterChunk(stream.pendingText, { finalFlush: stream.finalFlush });
  stream.pendingText = rest;
  appendAssistantTypingDelta(stream, chunk);

  if (!stream.pendingText) {
    if (stream.timer) {
      window.clearInterval(stream.timer);
      stream.timer = null;
    }
    if (stream.onDrained) {
      const onDrained = stream.onDrained;
      state.chatTypingStreams.delete(key);
      onDrained();
    }
  }
}

function scheduleChatTypingStream(key) {
  const stream = state.chatTypingStreams.get(key);
  if (!stream || stream.timer) return;
  stream.timer = window.setInterval(
    () => drainChatTypingStream(key),
    STREAM_TYPEWRITER_INTERVAL_MS,
  );
}

function queueAssistantTypingDelta(task, payload, delta) {
  const key = chatTypingStreamKey(task) || chatTypingStreamKey(payload);
  const text = String(delta || "");
  if (!key || !text) return;
  const existing = state.chatTypingStreams.get(key);
  const stream = existing || {
    task,
    latestPayload: {},
    pendingText: "",
    timer: null,
    onDrained: null,
    finalFlush: false,
  };
  stream.task = { ...stream.task, ...task };
  stream.latestPayload = { ...stream.latestPayload, ...payload, status: "streaming" };
  stream.pendingText = `${stream.pendingText || ""}${text}`;
  state.chatTypingStreams.set(key, stream);
  scheduleChatTypingStream(key);
}

function finishChatTypingStream(task, onDrained, { finalFlush = true } = {}) {
  const key = chatTypingStreamKey(task);
  const stream = key ? state.chatTypingStreams.get(key) : null;
  if (!stream || !stream.pendingText) {
    if (key) {
      stopChatTypingStream(key);
    }
    onDrained();
    return;
  }
  stream.onDrained = onDrained;
  stream.finalFlush = finalFlush;
  scheduleChatTypingStream(key);
}

function clearChatTypingStreams(taskOrId = "", { flush = false } = {}) {
  const key =
    typeof taskOrId === "string" ? String(taskOrId || "").trim() : chatTypingStreamKey(taskOrId);
  if (key) {
    stopChatTypingStream(key, { flush });
    return;
  }
  [...state.chatTypingStreams.keys()].forEach((itemKey) =>
    stopChatTypingStream(itemKey, { flush }),
  );
}

function normalizeMessageStatus(message) {
  const status = String(message?.status || "")
    .trim()
    .toLowerCase();
  if (MESSAGE_STATUSES.has(status)) return status;
  if (message?.role === "assistant" && message?._optimisticThinking) return "generating";
  return "completed";
}

function isAssistantMessageActive(message) {
  const status = normalizeMessageStatus(message);
  return message?.role === "assistant" && !MESSAGE_FINAL_STATUSES.has(status);
}

function assistantStatusMeta(status) {
  if (status === "streaming") {
    return { label: "Генерирует", text: "Генерирую дальше…" };
  }
  if (status === "failed") {
    return { label: "Ошибка", text: "Генерация ответа завершилась ошибкой." };
  }
  if (status === "cancelled") {
    return { label: "Остановлено", text: "Генерация ответа остановлена." };
  }
  if (status === "generating") {
    return { label: "Генерация", text: "Генерирую ответ..." };
  }
  return { label: "", text: "" };
}

function findMessageIndexById(messageId) {
  const target = String(messageId ?? "");
  if (!target) return -1;
  return state.messages.findIndex((message) => String(message?.id ?? "") === target);
}

function taskConversationId(taskOrPayload) {
  return (
    taskOrPayload?.conversation_id || taskOrPayload?.session_id || state.currentSessionId || ""
  );
}

function updateAssistantMessageFromTask(task, updates = {}) {
  const assistantMessageId = updates.assistant_message_id || task?.assistant_message_id;
  const conversationId = taskConversationId(updates) || taskConversationId(task);
  if (
    conversationId &&
    state.currentSessionId &&
    String(conversationId) !== String(state.currentSessionId)
  ) {
    return;
  }

  let index = findMessageIndexById(assistantMessageId);
  if (index < 0 && assistantMessageId) {
    state.messages = [
      ...state.messages,
      {
        id: assistantMessageId,
        session_id: conversationId || state.currentSessionId,
        role: "assistant",
        content: "",
        status: "generating",
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      },
    ];
    index = state.messages.length - 1;
  }
  if (index < 0) return;

  const current = state.messages[index] || {};
  const requestedStatus = String(updates.status || "").toLowerCase();
  const status = ["preparing", "analyzing", "loading_model"].includes(requestedStatus)
    ? "generating"
    : updates.status || current.status || "generating";
  const nextContent = Object.prototype.hasOwnProperty.call(updates, "content")
    ? String(updates.content || "")
    : `${current.content || ""}${updates.delta || ""}`;
  const nextReasoning = Object.prototype.hasOwnProperty.call(updates, "reasoning")
    ? String(updates.reasoning || "")
    : `${current.live_reasoning || ""}${updates.reasoning_delta || ""}`;
  const nextMessage = {
    ...current,
    status,
    content: nextContent,
    live_reasoning: nextReasoning,
    has_reasoning: Boolean(current.has_reasoning || nextReasoning || updates.has_reasoning),
    model: updates.model || current.model || task?.model_name || "",
    error: Object.prototype.hasOwnProperty.call(updates, "error") ? updates.error : current.error,
    task_id: task?.id || task?.task_id || current.task_id,
    is_partial: !MESSAGE_FINAL_STATUSES.has(String(status)),
    updated_at: new Date().toISOString(),
  };

  state.messages = state.messages.map((message, itemIndex) =>
    itemIndex === index ? nextMessage : message,
  );
  const shouldRenderMessages = !updates.reasoning_delta || !current.has_reasoning;
  if (shouldRenderMessages) {
    renderMessages();
  }
  if (
    String(state.reasoningMessageId || "") === String(nextMessage.id || "") &&
    !els.reasoningBackdrop?.hidden
  ) {
    if (els.reasoningContent) {
      els.reasoningContent.textContent = nextReasoning;
      els.reasoningContent.scrollTop = els.reasoningContent.scrollHeight;
    }
    const isActiveReasoning = isAssistantMessageActive(nextMessage);
    setInlineStatus(
      els.reasoningStatus,
      isActiveReasoning
        ? "Reasoning дополняется во время генерации…"
        : "Reasoning сохранён для выбранного ответа.",
      isActiveReasoning ? "warning" : "success",
    );
  }
}

function chatTaskScopedUrl(taskId, suffix = "", task = null) {
  const profileId = task?.profile_id ?? state.activeProfileId;
  const sessionId = task?.session_id || task?.conversation_id || state.currentSessionId;
  const params = new URLSearchParams({
    profile_id: String(profileId ?? ""),
    session_id: String(sessionId || ""),
  });
  return `/chat/tasks/${encodeURIComponent(taskId)}${suffix}?${params.toString()}`;
}

function chatTaskWaitTimeoutMs(task) {
  const timeoutSeconds = Number(task?.timeout_seconds);
  if (!Number.isFinite(timeoutSeconds) || timeoutSeconds <= 0) return 300000;
  const createdAt = Date.parse(task?.created_at || "");
  const elapsedMs = Number.isFinite(createdAt) ? Math.max(0, Date.now() - createdAt) : 0;
  // Let the backend publish its terminal state after terminating a timed-out worker.
  return Math.max(1000, timeoutSeconds * 1000 - elapsedMs + 30000);
}

async function waitForChatTask(taskOrId, { timeoutMs = chatTaskWaitTimeoutMs(taskOrId) } = {}) {
  const taskId = typeof taskOrId === "object" ? taskOrId?.id || taskOrId?.task_id || "" : taskOrId;
  const taskScope = typeof taskOrId === "object" ? taskOrId : null;
  const diagnosticScope = runtimeDiagnosticContext({
    profile_id: taskScope?.profile_id,
    session_id: taskScope?.session_id,
    model: taskScope?.model_name,
  });
  const startedAt = Date.now();
  while (Date.now() - startedAt < timeoutMs) {
    const task = await request(chatTaskScopedUrl(taskId, "", taskScope));
    const taskState = String(task?.state || "");
    if (["completed", "failed", "error", "cancelled"].includes(taskState))
      logRuntimeDiagnostic(
        "chat.task_terminal",
        { task },
        diagnosticScope,
        ["failed", "error"].includes(taskState) ? "error" : "info",
        `task:${taskId}:${taskState}`,
      );
    if (taskState === "completed" || taskState === "cancelled") {
      return task;
    }
    if (taskState === "error" || taskState === "failed") {
      const error = new Error(task?.message || "Генерация ответа завершилась ошибкой.");
      error.code = task?.error_code || null;
      throw error;
    }
    await new Promise((resolve) => window.setTimeout(resolve, 700));
  }
  throw new Error("Истекло время ожидания генерации ответа.");
}

function waitForChatTaskEvents(
  task,
  { timeoutMs = chatTaskWaitTimeoutMs(task), replayBaseContent = null } = {},
) {
  const taskId = task?.id || task?.task_id || "";
  const diagnosticScope = runtimeDiagnosticContext({
    profile_id: task?.profile_id,
    session_id: task?.session_id,
    model: task?.model_name,
  });
  if (!taskId || typeof window.EventSource !== "function") {
    return Promise.reject(new Error("SSE недоступен в этом браузере."));
  }

  return new Promise((resolve, reject) => {
    interruptChatTaskEventStream("Открывается новое SSE-соединение.");
    prepareChatTaskReplay(task, replayBaseContent);
    const source = new window.EventSource(chatTaskScopedUrl(taskId, "/events", task));
    let settled = false;
    let terminalEventReceived = false;
    let timeoutId = null;

    const finish = (callback) => {
      if (settled) return;
      settled = true;
      if (timeoutId) {
        window.clearTimeout(timeoutId);
      }
      closeChatTaskEventSource(source);
      if (state.chatTaskStreamAbort === rejectStreamConnection) {
        state.chatTaskStreamAbort = null;
      }
      clearChatTaskReplay(taskId);
      clearChatTypingStreams(taskId);
      callback();
    };

    const rejectStreamConnection = (message) => {
      if (settled) return;
      const error = new Error(message || "SSE-соединение прервалось.");
      error.streamConnectionFailed = true;
      clearChatTypingStreams(task, { flush: true });
      finish(() => reject(error));
    };

    timeoutId = window.setTimeout(() => {
      rejectStreamConnection("Истекло время ожидания генерации ответа.");
    }, timeoutMs);

    state.chatTaskEventSource = source;
    state.chatTaskStreamAbort = rejectStreamConnection;

    source.addEventListener("status", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      const status = String(data.status || "generating");
      updateAssistantMessageFromTask(task, {
        ...data,
        status,
      });
    });

    source.addEventListener("model_selected", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      updateAssistantMessageFromTask(task, {
        ...data,
        model: data.model,
      });
    });

    source.addEventListener("delta", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      const delta = consumeChatTaskDelta(task, data.text, data.sequence);
      if (delta === null) return;
      if (delta) {
        queueAssistantTypingDelta(task, data, delta);
      } else {
        updateAssistantMessageFromTask(task, {
          ...data,
          status: "streaming",
        });
      }
    });

    source.addEventListener("reasoning", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      const chunk = consumeChatTaskReasoning(task, data.text, data.sequence);
      if (chunk === null || !chunk) return;
      updateAssistantMessageFromTask(task, {
        ...data,
        reasoning_delta: chunk,
        has_reasoning: true,
      });
    });

    source.addEventListener("done", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      terminalEventReceived = true;
      logRuntimeDiagnostic(
        "chat.stream_completed",
        { task: { ...task, ...data, state: "completed" } },
        diagnosticScope,
        "info",
        `task:${taskId}:completed`,
      );
      finishChatTypingStream(task, () => {
        updateAssistantMessageFromTask(task, {
          ...data,
          status: "completed",
        });
        finish(() => resolve({ ...task, ...data, state: "completed" }));
      });
    });

    source.addEventListener("cancelled", (event) => {
      if (settled) return;
      const data = parseSsePayload(event);
      terminalEventReceived = true;
      clearChatTypingStreams(task, { flush: true });
      updateAssistantMessageFromTask(task, {
        ...data,
        status: "cancelled",
      });
      finish(() => resolve({ ...task, ...data, state: "cancelled" }));
    });

    source.addEventListener("error", (event) => {
      if (settled) return;
      if (typeof event?.data !== "string") {
        return;
      }
      const data = parseSsePayload(event);
      terminalEventReceived = true;
      clearChatTypingStreams(task, { flush: true });
      updateAssistantMessageFromTask(task, {
        ...data,
        status: "failed",
        error: data.message || "Генерация ответа завершилась ошибкой.",
      });
      const error = new Error(data.message || "Генерация ответа завершилась ошибкой.");
      error.code = data.code || null;
      logRuntimeDiagnostic(
        "chat.stream_failed",
        { error, task: { ...task, ...data, state: "failed", error_code: data.code } },
        diagnosticScope,
        "error",
      );
      error.chatTaskFailed = true;
      finish(() => reject(error));
    });

    source.onerror = () => {
      if (settled) return;
      if (terminalEventReceived) return;
      rejectStreamConnection("SSE-соединение прервалось.");
    };
  });
}

function isFinalChatTaskState(taskState) {
  return ["completed", "failed", "error", "cancelled"].includes(
    String(taskState || "").toLowerCase(),
  );
}

function latestActiveAssistantMessageWithTask(messages = state.messages) {
  return (
    [...(messages || [])]
      .reverse()
      .find(
        (message) =>
          message?.role === "assistant" && message?.task_id && isAssistantMessageActive(message),
      ) || null
  );
}

function taskFromAssistantMessage(message) {
  const taskId = String(message?.task_id || "").trim();
  return {
    id: taskId,
    task_id: taskId,
    state: normalizeMessageStatus(message),
    session_id: message?.session_id || state.currentSessionId,
    conversation_id: message?.session_id || state.currentSessionId,
    assistant_message_id: message?.id,
    model_name: message?.model || state.selectedLlmModel || "",
    stream: activeProfileStreamingEnabled(),
  };
}

async function refreshCurrentSessionMessages({
  sessionId = state.currentSessionId,
  scroll = false,
} = {}) {
  const targetSessionId = String(sessionId || "").trim();
  const profileId = state.activeProfileId;
  if (!targetSessionId) return false;
  const data = await request(
    `/sessions/${encodeURIComponent(targetSessionId)}/messages?profile_id=${encodeURIComponent(profileId)}`,
  );
  if (
    String(state.currentSessionId || "") !== targetSessionId ||
    String(state.activeProfileId) !== String(profileId)
  ) {
    return false;
  }
  state.messages = Array.isArray(data?.messages) ? data.messages : [];
  renderMessages();
  if (scroll) {
    scrollMessagesToBottom();
  }
  return true;
}

async function recoverActiveChatTaskFromMessages() {
  const activeMessage = latestActiveAssistantMessageWithTask();
  const taskId = String(activeMessage?.task_id || "").trim();
  if (!activeMessage || !taskId) return;
  if (state.chatTaskId === taskId) return;

  const fallbackTask = taskFromAssistantMessage(activeMessage);
  const sessionId = activeMessage.session_id || state.currentSessionId;
  // eslint-disable-next-line no-useless-assignment -- Preserve existing behavior during module extraction.
  let task = fallbackTask;
  state.chatTaskId = taskId;
  state.isSending = true;
  renderMessages();
  updateSendButtonState();

  try {
    task = {
      ...fallbackTask,
      ...(await request(chatTaskScopedUrl(taskId, "", fallbackTask))),
      assistant_message_id: activeMessage.id,
    };
    if (isFinalChatTaskState(task.state)) {
      await refreshCurrentSessionMessages({ sessionId, scroll: false });
      return;
    }

    let completedTask = null;
    const shouldUseSse = Boolean(task.stream && task.id);
    if (shouldUseSse) {
      try {
        completedTask = await waitForChatTaskEvents(task, {
          replayBaseContent: activeMessage.content || "",
        });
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

    await refreshCurrentSessionMessages({ sessionId, scroll: true });
    if (String(completedTask?.state || "") === "cancelled") {
      setFooter("Генерация ответа остановлена.", "warning");
    }
  } catch (error) {
    if ((error?.status || 0) === 404) {
      await refreshCurrentSessionMessages({ sessionId, scroll: false });
      setFooter(
        "Генерация больше не активна: task не найден, сообщение помечено как ошибка.",
        "warning",
      );
      return;
    }
    await refreshCurrentSessionMessages({ sessionId, scroll: false }).catch(() => false);
    setFooter(`Не удалось восстановить генерацию: ${error.message || error}`, "error");
  } finally {
    if (state.chatTaskId === taskId) {
      state.chatTaskId = null;
      state.isSending = false;
      closeChatTaskEventSource();
      clearChatTaskReplay(taskId);
      clearChatTypingStreams(taskId);
      renderMessages();
      updateSendButtonState();
    }
  }
}

async function cancelCurrentChatGeneration() {
  if (state.knowledgeSearchRequest) {
    cancelKnowledgeSearch();
    return;
  }
  const controller = state.chatTaskStartController;
  const taskId = state.chatTaskId;

  if (!controller && !taskId) {
    return;
  }

  const pendingBeforeCancel = state.pendingChatMessage;
  const wasWaiting = pendingBeforeCancel?.showWaitingDots;
  state.isCancellingChatTask = true;
  if (pendingBeforeCancel) pendingBeforeCancel.showWaitingDots = false;
  renderMessages();
  setFooter("Останавливаю генерацию ответа…", "warning");

  if (controller) {
    controller.abort();
  }

  if (taskId) {
    try {
      await request(chatTaskScopedUrl(taskId, "/cancel"), {
        method: "POST",
        body: {},
      });
    } catch (error) {
      if ((error?.status || 0) !== 404) {
        state.isCancellingChatTask = false;
        if (state.pendingChatMessage === pendingBeforeCancel && pendingBeforeCancel)
          pendingBeforeCancel.showWaitingDots = wasWaiting;
        renderMessages();
        setFooter(`Не удалось остановить генерацию: ${error.message || error}`, "error");
        return;
      }
    }
  }

  state.chatTaskId = null;
  state.chatTaskStartController = null;
  closeChatTaskEventSource();
  clearChatTaskReplay();
  clearChatTypingStreams(taskId, { flush: true });
  state.isCancellingChatTask = false;
  state.isSending = false;
  renderMessages();
  if (state.currentSessionId) {
    await loadSessions({ preferredSessionId: state.currentSessionId });
  }
  updateSendButtonState();
  scrollMessagesToBottom();
  setFooter("Генерация ответа остановлена.", "warning");
}

export {
  appendAssistantTypingDelta,
  assistantStatusMeta,
  cancelCurrentChatGeneration,
  chatTaskIdFrom,
  chatTaskScopedUrl,
  chatTaskWaitTimeoutMs,
  chatTypingStreamKey,
  clearChatTaskReplay,
  clearChatTypingStreams,
  closeChatTaskEventSource,
  consumeChatTaskDelta,
  consumeChatTaskReasoning,
  drainChatTypingStream,
  findAssistantMessageForTask,
  findMessageIndexById,
  finishChatTypingStream,
  interruptChatTaskEventStream,
  isAbortError,
  isAssistantMessageActive,
  isFinalChatTaskState,
  latestActiveAssistantMessageWithTask,
  normalizeChatDeltaSequence,
  normalizeMessageStatus,
  parseSsePayload,
  prepareChatTaskReplay,
  queueAssistantTypingDelta,
  recoverActiveChatTaskFromMessages,
  refreshCurrentSessionMessages,
  scheduleChatTypingStream,
  splitTypewriterChunk,
  stopChatTypingStream,
  taskConversationId,
  taskFromAssistantMessage,
  updateAssistantMessageFromTask,
  waitForChatTask,
  waitForChatTaskEvents,
};
