import { sendPromptText } from "./chat-send.js";
import {
  assistantStatusMeta,
  isAssistantMessageActive,
  normalizeMessageStatus,
} from "./chat-tasks.js";
import { logRuntimeDiagnostic, runtimeDiagnosticContext } from "./diagnostics.js";
import { observeMessageScrollEnd, syncMessageScrollState } from "./layout.js";
import { visionSourceUserMessageForIndex } from "./message-dialogs.js";
import { setFooter } from "./notifications.js";
import { els, state } from "./state.js";
import { escapeHtml, formatDateTime, formatRichMessage } from "./text-format.js";

function renderContextSummary() {
  if (!els.contextStatus) return;
  if (state.latestTranscript) {
    const parts = [
      state.latestTranscript.language || "auto",
      `${(state.latestTranscript.content || "").length} символов`,
    ];
    els.contextStatus.textContent = `Транскрипт подключён • ${parts.join(" • ")}`;
    els.contextStatus.hidden = false;
    if (els.clearContextButton) {
      els.clearContextButton.hidden = false;
    }
    return;
  }

  els.contextStatus.textContent = "";
  els.contextStatus.hidden = true;
  if (els.clearContextButton) {
    els.clearContextButton.hidden = true;
  }
}

function renderTranscriptStrip() {
  renderContextSummary();
}

function chatWaitingDotsMarkup() {
  return `<span class="message-waiting-dots" aria-hidden="true">
    <span class="message-waiting-dots__dot" aria-hidden="true"></span>
    <span class="message-waiting-dots__dot" aria-hidden="true"></span>
    <span class="message-waiting-dots__dot" aria-hidden="true"></span>
  </span>`;
}

function updateChatWaitingStatus(operationId, label = "") {
  const nextId = String(operationId || "");
  if (!nextId) {
    if (state.chatWaitingStatusOperationId) {
      if (els.chatWaitingStatus) els.chatWaitingStatus.textContent = "";
      state.chatWaitingStatusOperationId = null;
    }
    return;
  }
  if (state.chatWaitingStatusOperationId === nextId) return;
  state.chatWaitingStatusOperationId = nextId;
  if (els.chatWaitingStatus) els.chatWaitingStatus.textContent = label;
}

function pendingChatContextMatches(pending, { profileId, sessionId, knowledgeSearchMode }) {
  if (!pending || String(pending.profileId ?? "") !== String(profileId ?? "")) return false;
  const sessions = [pending.sessionId, pending.acceptedSessionId].map((value) =>
    String(value ?? ""),
  );
  if (!sessions.includes(String(sessionId ?? ""))) return false;
  return Boolean(pending.knowledgeSearchMode) === Boolean(knowledgeSearchMode);
}

function assistantMessageMatchesPending(message, pending, sessionId = state.currentSessionId) {
  if (message?.role !== "assistant" || !pending) return false;
  if (String(message.session_id ?? sessionId ?? "") !== String(sessionId ?? "")) return false;
  const taskId = String(pending.taskId || "");
  const assistantMessageId = String(pending.assistantMessageId || "");
  return Boolean(
    (taskId && String(message.task_id || "") === taskId) ||
    (assistantMessageId && String(message.id || "") === assistantMessageId),
  );
}

function shouldShowPendingChatWaitingDots({
  pending = state.pendingChatMessage,
  messages = state.messages,
  isSending = state.isSending,
  profileId = state.activeProfileId,
  sessionId = state.currentSessionId,
  knowledgeSearchMode = state.knowledgeSearchMode,
} = {}) {
  if (!pending?.showWaitingDots || !isSending) return false;
  if (!pendingChatContextMatches(pending, { profileId, sessionId, knowledgeSearchMode }))
    return false;
  return !(messages || []).some((message) =>
    assistantMessageMatchesPending(message, pending, sessionId),
  );
}

function shouldShowAssistantWaitingDots(
  message,
  {
    pending = state.pendingChatMessage,
    chatTaskId = state.chatTaskId,
    isSending = state.isSending,
    profileId = state.activeProfileId,
    sessionId = state.currentSessionId,
    knowledgeSearchMode = state.knowledgeSearchMode,
    isCancelling = state.isCancellingChatTask,
  } = {},
) {
  if (
    message?.role !== "assistant" ||
    !isSending ||
    isCancelling ||
    !isAssistantMessageActive(message)
  )
    return false;
  if (String(message.session_id ?? sessionId ?? "") !== String(sessionId ?? "")) return false;
  if (
    String(message.content || "").trim() ||
    message.has_reasoning ||
    String(message.live_reasoning || "").trim()
  ) {
    return false;
  }
  const pendingIsCurrent = pendingChatContextMatches(pending, {
    profileId,
    sessionId,
    knowledgeSearchMode,
  });
  if (pending && !pendingIsCurrent) return false;
  if (pendingIsCurrent && !pending.showWaitingDots) return false;
  const taskId = String(message.task_id || "");
  const currentTaskMatches = Boolean(chatTaskId && taskId && String(chatTaskId) === taskId);
  const pendingMatches =
    pendingIsCurrent &&
    pending.showWaitingDots &&
    assistantMessageMatchesPending(message, pending, sessionId);
  return currentTaskMatches || pendingMatches;
}

function renderMessages() {
  if (!els.messageList || !els.emptyState) return;

  const scrollTop = els.messageScroll?.scrollTop || 0;
  // A scrollbar drag can move the viewport before its scroll event is delivered.
  syncMessageScrollState({ userScroll: true });
  const followBottom = state.autoScrollPinned;
  const pending = state.pendingChatMessage;
  const stored = state.messages || [];
  const pendingVisible =
    pending &&
    String(pending.profileId) === String(state.activeProfileId) &&
    [pending.sessionId, pending.acceptedSessionId].includes(state.currentSessionId) &&
    !stored.some(
      (message) => pending.persistedId && String(message.id) === String(pending.persistedId),
    );
  const items = pendingVisible ? [...stored, pending] : stored;
  const pendingWaitingDotsVisible = shouldShowPendingChatWaitingDots();
  const waitingAssistant =
    stored.find((message) => shouldShowAssistantWaitingDots(message)) || null;
  const waitingPendingForStatus = pendingWaitingDotsVisible
    ? pending
    : waitingAssistant &&
        pendingChatContextMatches(pending, {
          profileId: state.activeProfileId,
          sessionId: state.currentSessionId,
          knowledgeSearchMode: state.knowledgeSearchMode,
        }) &&
        assistantMessageMatchesPending(waitingAssistant, pending)
      ? pending
      : null;
  const waitingStatusId = waitingPendingForStatus?.id
    ? `pending:${waitingPendingForStatus.id}`
    : waitingAssistant
      ? `task:${waitingAssistant.task_id || waitingAssistant.id}`
      : "";
  const waitingStatusLabel =
    waitingPendingForStatus?.knowledgeSearchMode || waitingAssistant?.model === "knowledge_search"
      ? "Ищу в базе знаний"
      : "Готовлю ответ";
  updateChatWaitingStatus(waitingStatusId, waitingStatusLabel);
  const waitingSearch = Boolean(pending?.knowledgeSearchMode);
  const pendingWaitingMarkup = pendingWaitingDotsVisible
    ? `
    <div class="message-row message-row--assistant message-row--waiting message-row--pending-waiting">
      <article class="message-card">
        <div class="message-card__top">
          <span class="message-card__author-group">
            <span class="message-card__author">${waitingSearch ? "База знаний" : "localCortex"}</span>
          </span>
        </div>
        <div class="message-card__body">${chatWaitingDotsMarkup()}</div>
      </article>
    </div>
  `
    : "";
  state.renderedCodeBlocks = [];
  els.emptyState.hidden = items.length > 0;
  els.messageList.innerHTML =
    items
      .map((message, index) => {
        const role =
          message.role === "user" ? "user" : message.role === "assistant" ? "assistant" : "system";
        const author =
          role === "user"
            ? "Вы"
            : role === "assistant"
              ? message.model === "knowledge_search"
                ? "База знаний"
                : "localCortex"
              : "Система";
        const blockedTransport =
          role === "assistant" &&
          message.model !== "knowledge_search" &&
          /\[(?:END_)?LOCALCORTEX_DATA_ENVELOPE/.test(String(message.content || ""));
        const status = blockedTransport ? "failed" : normalizeMessageStatus(message);
        if (blockedTransport)
          logRuntimeDiagnostic(
            "chat.service_format",
            { code: "service_format_in_answer", reasoning_present: Boolean(message.has_reasoning) },
            runtimeDiagnosticContext({
              model: message.model,
              session_id: message.session_id,
              thinking: null,
              output_tokens: null,
              thinking_tokens: null,
            }),
            "error",
            `envelope:${message.id}`,
          );
        const statusMeta =
          role === "assistant" ? assistantStatusMeta(status) : { label: "", text: "" };
        const content = blockedTransport ? "" : String(message.content || "");
        const errorText = blockedTransport
          ? "Модель вернула служебный формат вместо ответа. Повторите запрос."
          : String(message.error || "").trim();
        const hasContent = Boolean(content.trim());
        const isActive = isAssistantMessageActive(message);
        const canCopy = !message.pending && hasContent && (role === "user" || role === "assistant");
        const hasReasoning =
          role === "assistant" &&
          Boolean(message.has_reasoning || String(message.live_reasoning || "").trim());
        const showAssistantWaitingDots =
          !blockedTransport && shouldShowAssistantWaitingDots(message);
        const waitingDotsMarkup = chatWaitingDotsMarkup();
        const canExportVision =
          role === "assistant" &&
          status === "completed" &&
          hasContent &&
          Boolean(visionSourceUserMessageForIndex(index));
        const canExportChat =
          !message.pending &&
          hasContent &&
          (role === "user" || (role === "assistant" && status === "completed"));
        const body = (() => {
          if (role !== "assistant") return formatRichMessage(content);
          if (status === "failed") {
            return [
              hasContent ? formatRichMessage(content) : "",
              `<p class="message-status-text message-status-text--error">${escapeHtml(errorText || statusMeta.text)}</p>`,
            ]
              .filter(Boolean)
              .join("");
          }
          if (status === "cancelled") {
            return [
              hasContent ? formatRichMessage(content) : "",
              `<p class="message-status-text">${escapeHtml(statusMeta.text)}</p>`,
            ]
              .filter(Boolean)
              .join("");
          }
          if (showAssistantWaitingDots) {
            return waitingDotsMarkup;
          }
          if (!hasContent && status === "generating") {
            return `<p class="message-status-text">${escapeHtml(statusMeta.text)}</p>`;
          }
          if (isActive) {
            return [
              hasContent
                ? formatRichMessage(content)
                : `<p class="message-status-text">${escapeHtml(statusMeta.text)}</p>`,
              `<span class="message-streaming-indicator" aria-label="${escapeHtml(statusMeta.text)}"></span>`,
            ].join("");
          }
          return formatRichMessage(content);
        })();
        const attachments =
          role === "user" ? state.messageAttachments[String(message.id)] || [] : [];
        const attachmentsMarkup = attachments.length
          ? `<div class="message-attachments" role="list" aria-label="Прикреплённые изображения">
            ${attachments
              .map(
                (attachment) => `
              <a class="message-attachment" role="listitem" href="${escapeHtml(attachment.media_url || "")}" target="_blank" rel="noreferrer">
                <img src="${escapeHtml(attachment.thumbnail_url || "")}" alt="${escapeHtml(attachment.original_name || "Изображение")}" />
                <span>${escapeHtml(attachment.original_name || "Изображение")}</span>
              </a>
            `,
              )
              .join("")}
          </div>`
          : "";
        return `
        <div class="message-row message-row--${role} ${role === "assistant" ? `message-row--status-${escapeHtml(status)}${showAssistantWaitingDots ? " message-row--waiting" : ""}` : ""}">
          <article class="message-card">
            <div class="message-card__top">
              <span class="message-card__author-group">
                <span class="message-card__author">${escapeHtml(author)}</span>
                ${hasReasoning ? `<button class="message-reasoning-button" type="button" data-reasoning-message-id="${escapeHtml(String(message.id))}" aria-label="Открыть reasoning ответа localCortex" title="Открыть reasoning">&gt;_</button>` : ""}
              </span>
              <span class="message-card__top-meta">
                ${role === "assistant" && statusMeta.label ? `<span class="message-status-badge message-status-badge--${escapeHtml(status)}">${escapeHtml(statusMeta.label)}</span>` : ""}
                <span class="message-card__time">${escapeHtml(formatDateTime(message.created_at))}</span>
              </span>
            </div>
            ${attachmentsMarkup}
            <div class="message-card__body">${body}</div>
            ${
              canCopy ||
              canExportVision ||
              canExportChat ||
              (role === "assistant" && status === "failed")
                ? `<div class="message-card__actions">
                  ${role === "assistant" && status === "failed" ? `<button class="message-copy-button" type="button" data-retry-message-index="${index}">Повторить</button>` : ""}
                  ${canExportVision ? `<button class="message-copy-button" type="button" data-vision-rag-index="${index}">В RAG</button>` : ""}
                  ${canExportChat ? `<button class="message-copy-button" type="button" data-chat-rag-index="${index}">Добавить в RAG</button>` : ""}
                  ${canCopy ? `<button class="message-copy-button" type="button" data-copy-index="${index}">Скопировать</button>` : ""}
                </div>`
                : ""
            }
          </article>
        </div>
      `;
      })
      .join("") + pendingWaitingMarkup;
  if (els.messageScroll) {
    els.messageScroll.scrollTo({
      top: followBottom ? els.messageScroll.scrollHeight : scrollTop,
      behavior: "instant",
    });
  }
  syncMessageScrollState();
  requestAnimationFrame(() => {
    observeMessageScrollEnd();
  });
}

async function retryFailedAssistantMessage(messageIndex) {
  const index = Number(messageIndex);
  if (!Number.isFinite(index) || index < 0) return;
  let userMessage = null;
  for (let cursor = index - 1; cursor >= 0; cursor -= 1) {
    if (
      state.messages[cursor]?.role === "user" &&
      String(state.messages[cursor]?.content || "").trim()
    ) {
      userMessage = state.messages[cursor];
      break;
    }
  }
  if (!userMessage) {
    setFooter("Не нашёл исходное сообщение для повтора.", "warning");
    return;
  }
  await sendPromptText(userMessage.content, { clearInput: false });
}

export {
  assistantMessageMatchesPending,
  chatWaitingDotsMarkup,
  pendingChatContextMatches,
  renderContextSummary,
  renderMessages,
  renderTranscriptStrip,
  retryFailedAssistantMessage,
  shouldShowAssistantWaitingDots,
  shouldShowPendingChatWaitingDots,
  updateChatWaitingStatus,
};
