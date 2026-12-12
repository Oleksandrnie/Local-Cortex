import { AUTO_MODEL_ID, LOCAL_CALCULATOR_MODEL_ID } from "./constants.js";
import { getActiveChatDownload } from "./downloads.js";
import { els, state } from "./state.js";

function autoResizePrompt() {
  if (!els.promptInput) return;
  els.promptInput.style.height = "0px";
  const nextHeight = Math.min(Math.max(els.promptInput.scrollHeight, 44), 132);
  els.promptInput.style.height = `${nextHeight}px`;
}

function syncKnowledgeSearchControl() {
  if (els.knowledgeSearchToggle) {
    els.knowledgeSearchToggle.checked = Boolean(state.knowledgeSearchMode);
    els.knowledgeSearchToggle.disabled =
      !state.activeProfileId || (state.isSending && !state.knowledgeSearchRequest);
  }
  const status = els.knowledgeSearchStatus?.textContent || "План → поиск → цитаты";
  if (els.knowledgeSearchIndicator) {
    els.knowledgeSearchIndicator.hidden = !state.knowledgeSearchMode;
    els.knowledgeSearchIndicator.title = `Поиск по базе включён. ${status}`;
    els.knowledgeSearchIndicator.setAttribute(
      "aria-label",
      `Поиск по базе включён. ${status}. Открыть настройки поиска`,
    );
  }
  els.promptInput
    ?.closest?.(".composer__input-wrap")
    ?.classList.toggle(
      "composer__input-wrap--knowledge-search",
      Boolean(state.knowledgeSearchMode),
    );
}

function updateSendButtonState() {
  syncKnowledgeSearchControl();
  if (!els.sendButton) return;
  const hasText = Boolean((els.promptInput?.value || "").trim());
  const hasReadyAttachments = state.chatAttachments.some(
    (item) => item.status === "ready" && item.server?.id,
  );
  const hasBlockedAttachments = state.chatAttachments.some((item) => item.status !== "ready");
  if (state.knowledgeSearchMode) {
    if (els.promptInput) {
      els.promptInput.disabled = false;
      els.promptInput.placeholder = "Найдите слова, дату или ID в базе знаний…";
    }
    els.sendButton.disabled = !state.isSending && (!hasText || state.chatAttachments.length > 0);
    els.sendButton.textContent = state.isSending ? "Стоп" : "Найти";
    els.sendButton.classList.toggle("send-button--stopping", state.isSending);
    els.sendButton.setAttribute(
      "aria-label",
      state.isSending ? "Остановить поиск" : "Найти в базе знаний",
    );
    return;
  }
  const selectedModel = String(state.selectedLlmModel || els.llmModelSelect?.value || "").trim();
  const selectedIsLocalCalculator = selectedModel === LOCAL_CALCULATOR_MODEL_ID;
  const hasInstalledChatModel = state.installedModels.length > 0 || selectedIsLocalCalculator;
  const selectedInstalled =
    Boolean(selectedModel) &&
    (selectedModel === AUTO_MODEL_ID ||
      selectedModel === LOCAL_CALCULATOR_MODEL_ID ||
      state.installedModels.some((item) => item.name === selectedModel));
  if (els.promptInput) {
    els.promptInput.disabled = false;
    const defaultPlaceholder = !hasInstalledChatModel
      ? "Нет доступных моделей. Загрузите модель, чтобы отправлять сообщения."
      : !selectedModel
        ? "Выберите модель, чтобы отправлять сообщения."
        : "Напишите сообщение…";
    els.promptInput.placeholder = state.promptPlaceholderHint || defaultPlaceholder;
  }
  els.sendButton.disabled = state.isSending
    ? false
    : (!hasText && !hasReadyAttachments) || hasBlockedAttachments || !selectedInstalled;
  els.sendButton.textContent = state.isSending ? "Стоп" : "Отправить";
  els.sendButton.classList.toggle("send-button--stopping", state.isSending);
  els.sendButton.setAttribute(
    "aria-label",
    state.isSending ? "Остановить генерацию" : "Отправить сообщение",
  );
}

function renderChatModelNotice() {
  if (!els.chatModelNotice) return;
  const selectedModel = String(state.selectedLlmModel || "").trim();
  const activeDownload = getActiveChatDownload(selectedModel) || getActiveChatDownload();
  const selectedIsLocalCalculator = selectedModel === LOCAL_CALCULATOR_MODEL_ID;
  const hasInstalledChatModel = state.installedModels.length > 0 || selectedIsLocalCalculator;
  const selectedInstalled =
    Boolean(selectedModel) &&
    (selectedModel === AUTO_MODEL_ID ||
      selectedModel === LOCAL_CALCULATOR_MODEL_ID ||
      state.installedModels.some((item) => item.name === selectedModel));
  const missing =
    !hasInstalledChatModel || !selectedModel || (Boolean(selectedModel) && !selectedInstalled);
  els.chatModelNotice.hidden = state.knowledgeSearchMode || !missing;
  if (missing) {
    const title = els.chatModelNotice.querySelector("strong");
    const text = els.chatModelNotice.querySelector("span");
    if (activeDownload && (!selectedModel || !selectedInstalled)) {
      if (title) title.textContent = "Модель загружается.";
      if (text)
        text.textContent =
          activeDownload.message ||
          "Прогресс показан в карточке загрузки. Чат станет доступен после установки модели.";
    } else if (!hasInstalledChatModel) {
      if (title) title.textContent = "Нет доступных моделей.";
      if (text)
        text.textContent = "Загрузите модель в настройках, чтобы отправлять сообщения в чат.";
    } else if (!selectedModel) {
      if (title) title.textContent = "Модель не выбрана.";
      if (text)
        text.textContent =
          "Выберите установленную модель в селекте или добавьте модель из каталога.";
    } else {
      if (title) title.textContent = "Модель не загружена.";
      if (text) text.textContent = "Выберите локальную модель или загрузите выбранную модель.";
    }
  }
  updateSendButtonState();
}

export {
  autoResizePrompt,
  renderChatModelNotice,
  syncKnowledgeSearchControl,
  updateSendButtonState,
};
