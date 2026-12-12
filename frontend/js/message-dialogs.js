import { request } from "./api.js";
import {
  findMessageIndexById,
  isAssistantMessageActive,
  normalizeMessageStatus,
} from "./chat-tasks.js";
import { syncMobileScrollLock } from "./layout.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { loadRagStatus } from "./rag.js";
import { els, state } from "./state.js";

function visionSourceUserMessageForIndex(messageIndex) {
  for (let index = Number(messageIndex) - 1; index >= 0; index -= 1) {
    const message = state.messages[index];
    if (message?.role !== "user") continue;
    return (state.messageAttachments[String(message.id)] || []).length ? message : null;
  }
  return null;
}

function closeVisionRagDialog() {
  state.visionRagSourceMessageId = null;
  state.visionRagExportKind = null;
  if (els.visionRagBackdrop) els.visionRagBackdrop.hidden = true;
  syncMobileScrollLock();
  const returnFocus = state.visionRagReturnFocus;
  state.visionRagReturnFocus = null;
  window.setTimeout(() => returnFocus?.focus?.(), 0);
}

function closeReasoningDialog() {
  const messageId = state.reasoningMessageId;
  if (els.reasoningBackdrop) els.reasoningBackdrop.hidden = true;
  if (els.reasoningContent) els.reasoningContent.textContent = "";
  state.reasoningMessageId = null;
  syncMobileScrollLock();
  const returnFocus = state.reasoningReturnFocus;
  state.reasoningReturnFocus = null;
  window.setTimeout(() => {
    const currentTrigger = Array.from(
      document.querySelectorAll("[data-reasoning-message-id]"),
    ).find((button) => String(button.dataset.reasoningMessageId || "") === String(messageId || ""));
    (currentTrigger || returnFocus)?.focus?.();
  }, 0);
}

function mergeReasoningSnapshot(currentValue, incomingValue) {
  const current = String(currentValue || "");
  const incoming = String(incomingValue || "");
  if (!current) return incoming;
  if (!incoming || current.startsWith(incoming)) return current;
  if (incoming.startsWith(current)) return incoming;
  return incoming;
}

async function openReasoningDialog(messageId, trigger = null) {
  const id = Number(messageId || 0);
  if (!id || !state.activeProfileId) return;
  state.reasoningReturnFocus = trigger;
  state.reasoningMessageId = id;
  const messageIndex = findMessageIndexById(id);
  const message = messageIndex >= 0 ? state.messages[messageIndex] : null;
  const localReasoning = String(message?.live_reasoning || "");
  if (els.reasoningContent) els.reasoningContent.textContent = localReasoning;
  setInlineStatus(
    els.reasoningStatus,
    isAssistantMessageActive(message)
      ? "Reasoning дополняется во время генерации…"
      : "Загружаю reasoning…",
    "warning",
  );
  if (els.reasoningBackdrop) els.reasoningBackdrop.hidden = false;
  syncMobileScrollLock();
  if (isAssistantMessageActive(message)) {
    window.setTimeout(() => els.reasoningContent?.focus(), 0);
    return;
  }
  try {
    const result = await request(
      `/chat/messages/${encodeURIComponent(id)}/reasoning?profile_id=${encodeURIComponent(state.activeProfileId)}&session_id=${encodeURIComponent(state.currentSessionId)}`,
    );
    const currentIndex = findMessageIndexById(id);
    const currentMessage = currentIndex >= 0 ? state.messages[currentIndex] : null;
    const mergedReasoning = mergeReasoningSnapshot(
      currentMessage?.live_reasoning,
      result.reasoning,
    );
    if (currentIndex >= 0) {
      state.messages[currentIndex] = {
        ...currentMessage,
        live_reasoning: mergedReasoning,
        has_reasoning: Boolean(mergedReasoning),
      };
    }
    if (state.reasoningMessageId === id && els.reasoningContent) {
      els.reasoningContent.textContent = mergedReasoning;
    }
    const isActiveReasoning = isAssistantMessageActive(currentMessage);
    setInlineStatus(
      els.reasoningStatus,
      isActiveReasoning
        ? "Reasoning дополняется во время генерации…"
        : "Reasoning показан только для выбранного ответа.",
      isActiveReasoning ? "warning" : "success",
    );
    window.setTimeout(() => els.reasoningContent?.focus(), 0);
  } catch (error) {
    const currentIndex = findMessageIndexById(id);
    const accumulatedReasoning =
      currentIndex >= 0
        ? String(state.messages[currentIndex]?.live_reasoning || "")
        : localReasoning;
    if (accumulatedReasoning) {
      setInlineStatus(
        els.reasoningStatus,
        "Показываю накопленный reasoning; live-обновление продолжается.",
        "warning",
      );
    } else {
      setInlineStatus(
        els.reasoningStatus,
        `Не удалось открыть reasoning: ${error.message || error}`,
        "error",
      );
    }
  }
}

function openVisionRagDialog(messageIndex, trigger = null) {
  const index = Number(messageIndex);
  const assistantMessage = Number.isFinite(index) ? state.messages[index] : null;
  const sourceMessage = visionSourceUserMessageForIndex(index);
  if (!assistantMessage || !sourceMessage || !String(assistantMessage.content || "").trim()) {
    setFooter("Для этого ответа нет image-контекста для экспорта.", "warning");
    return;
  }
  state.visionRagSourceMessageId = Number(sourceMessage.id);
  state.visionRagExportKind = "vision";
  state.visionRagReturnFocus = trigger;
  if (els.visionRagTitleInput) {
    els.visionRagTitleInput.value = String(sourceMessage.content || "Vision context")
      .trim()
      .slice(0, 160);
  }
  if (els.visionRagTextInput) {
    els.visionRagTextInput.value = String(assistantMessage.content || "").trim();
  }
  setInlineStatus(
    els.visionRagStatus,
    "Проверьте и при необходимости отредактируйте производный текст.",
    "warning",
  );
  if (els.visionRagBackdrop) els.visionRagBackdrop.hidden = false;
  syncMobileScrollLock();
  window.setTimeout(() => els.visionRagTextInput?.focus(), 0);
}

function openChatRagDialog(messageIndex, trigger = null) {
  const index = Number(messageIndex);
  const message = Number.isFinite(index) ? state.messages[index] : null;
  const role = message?.role === "user" ? "user" : message?.role === "assistant" ? "assistant" : "";
  const status = normalizeMessageStatus(message);
  const content = String(message?.content || "").trim();
  if (!message || !content || !role || (role === "assistant" && status !== "completed")) {
    setFooter("В RAG можно добавить user-сообщение или завершённый ответ localCortex.", "warning");
    return;
  }
  state.visionRagSourceMessageId = Number(message.id);
  state.visionRagExportKind = "chat";
  state.visionRagReturnFocus = trigger;
  if (els.visionRagTitleInput) {
    const prefix = role === "user" ? "Chat: вопрос" : "Chat: ответ";
    els.visionRagTitleInput.value = `${prefix} — ${content}`.slice(0, 160);
  }
  if (els.visionRagTextInput) els.visionRagTextInput.value = content;
  setInlineStatus(
    els.visionRagStatus,
    "Проверьте и при необходимости отредактируйте текст перед добавлением.",
    "warning",
  );
  if (els.visionRagBackdrop) els.visionRagBackdrop.hidden = false;
  syncMobileScrollLock();
  window.setTimeout(() => els.visionRagTextInput?.focus(), 0);
}

async function saveVisionContextToRag() {
  const messageId = Number(state.visionRagSourceMessageId || 0);
  const text = String(els.visionRagTextInput?.value || "").trim();
  if (!messageId || !state.activeProfileId || !state.currentSessionId || !text) {
    setInlineStatus(els.visionRagStatus, "Нужен непустой текст и активный чат.", "warning");
    return;
  }
  els.visionRagSaveButton.disabled = true;
  setInlineStatus(els.visionRagStatus, "Индексирую только текстовый контекст…", "warning");
  try {
    const isChatExport = state.visionRagExportKind === "chat";
    await request(isChatExport ? "/rag/chat-contexts" : "/rag/vision-contexts", {
      method: "POST",
      body: {
        profile_id: state.activeProfileId,
        session_id: state.currentSessionId,
        message_id: messageId,
        title: String(els.visionRagTitleInput?.value || "").trim(),
        text,
      },
    });
    await loadRagStatus();
    closeVisionRagDialog();
    setFooter(
      isChatExport ? "Сообщение добавлено в RAG." : "Текстовый vision-контекст сохранён в RAG.",
      "success",
    );
  } catch (error) {
    setInlineStatus(
      els.visionRagStatus,
      `Не удалось сохранить: ${error.message || error}`,
      "error",
    );
  } finally {
    els.visionRagSaveButton.disabled = false;
  }
}

export {
  closeReasoningDialog,
  closeVisionRagDialog,
  mergeReasoningSnapshot,
  openChatRagDialog,
  openReasoningDialog,
  openVisionRagDialog,
  saveVisionContextToRag,
  visionSourceUserMessageForIndex,
};
